"""Move the maps added since the index was built into a new copy of it.

`python -m server.merge OUTPUT` reads the run, the catalogs and the cache of the
server, and writes OUTPUT/run and OUTPUT/data. It changes nothing in use: the server
takes the new files after pointing it to them and restarting it. Maps already merged
can stay in the cache, where they are ignored while the index has the same version."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl

from core.artifacts import RunArtifacts, validate_catalogs, validate_run
from core.index import pack_embeddings, write_index
from core.modes import MODES
from server.runtime import (
    BEATMAPS_PATH,
    RUN_DIR,
    SEARCH_COLUMNS,
    STRAINS_PATH,
    CachedEmbedding,
    Runtime,
    RuntimeRegistry,
    _release_memory,
)

DATES = ("last_updated", "ranked_date", "submitted_date")


def merge_index(
    runtime: Runtime, artifacts: RunArtifacts
) -> tuple[list[CachedEmbedding], set[int]]:
    """Write the index with the added maps. Returns them, and the maps left out."""
    index, static = runtime.index, runtime.static
    added = list(runtime._dynamic_entries.values())
    # Replaced maps and leftovers of ranked sets. Maps without metadata, and those
    # deleted from osu!, are hidden too, but can still be searched from.
    known_set = runtime.static_metadata["beatmapset_id"].is_not_null().to_numpy()
    removed = np.isin(static.ids, list(runtime.cache.removed_ids()))
    kept = np.flatnonzero((static.set_ids != -1) | ~known_set | removed)
    kept = kept[~np.isin(static.ids[kept], [entry.beatmap_id for entry in added])]
    ids, packed, densities = (
        index.ids[kept],
        index.packed.take(kept),
        index.densities[kept],
    )
    if added:
        vectors = np.stack([entry.embedding for entry in added])
        ids = np.concatenate([ids, [entry.beatmap_id for entry in added]])
        packed = packed.concat(pack_embeddings(vectors, index.format))
        densities = np.concatenate([densities, [entry.density for entry in added]])
    write_index(artifacts, ids, packed, densities.astype(np.float32))
    print(f"{runtime.mode}: {len(index.ids):,} + {len(added):,} -> {len(ids):,} maps")
    return added, set(index.ids.tolist()) - set(ids.tolist())


def merge_catalogs(
    data: Path, added: dict[str, list[CachedEmbedding]], removed: set[int]
) -> None:
    beatmaps = pl.read_parquet(BEATMAPS_PATH)
    schema = beatmaps.schema
    rows = [
        {
            **entry.metadata,
            "id": entry.beatmap_id,
            "mode": MODES[mode].label,
        }
        for mode, entries in added.items()
        for entry in entries
    ]
    fresh = pl.DataFrame(
        rows, schema={name: schema[name] for name in SEARCH_COLUMNS}, strict=False
    ).with_columns(
        # As the catalog writes them, for polars to parse the column as a whole.
        pl.col(name).str.replace("T", " ", literal=True).str.replace(r"Z$", "+00:00")
        for name in DATES
    )
    ids = fresh["id"].implode()
    # Keep what only the catalog knows, such as the tags.
    rest = beatmaps.select("id", pl.exclude(SEARCH_COLUMNS)).unique("id")
    fresh = fresh.join(rest, on="id", how="left").select(schema.names())
    merged = pl.concat([beatmaps.filter(~pl.col("id").is_in(ids)), fresh])
    if removed:
        merged = merged.with_columns(
            pl.when(pl.col("id").is_in(list(removed)))
            .then(pl.coalesce("deleted_at", pl.lit("removed")))
            .otherwise("deleted_at")
            .alias("deleted_at")
        )
    data.mkdir(parents=True, exist_ok=True)
    merged.write_parquet(data / BEATMAPS_PATH.name, compression="zstd")
    # The star ratings of the older versions. The new ones come with the metadata.
    strains = pl.scan_parquet(STRAINS_PATH).filter(~pl.col("beatmap_id").is_in(ids))
    strains.collect().write_parquet(data / STRAINS_PATH.name, compression="zstd")
    print(f"catalog: {beatmaps.height:,} -> {merged.height:,} maps")


def merge(output: Path) -> None:
    run, data = output / "run", output / "data"
    shutil.copytree(RUN_DIR.resolve(), run, ignore=shutil.ignore_patterns("data", ".*"))
    registry = RuntimeRegistry()
    added, removed = {}, set()
    for mode, runtime in registry.runtimes.items():
        added[mode], dropped = merge_index(runtime, RunArtifacts(run, mode))
        # Those left out count as removed too, or they would be downloaded again.
        removed |= runtime.cache.removed_ids() | dropped
    # The catalogs need about as much memory as the index.
    del registry, runtime
    _release_memory()
    merge_catalogs(data, added, removed)
    validate_run(run)
    validate_catalogs(data)


if __name__ == "__main__":
    merge(Path(sys.argv[1]))

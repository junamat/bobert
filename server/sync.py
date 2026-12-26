from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from itertools import batched
from typing import Any

import httpx
from starlette.concurrency import run_in_threadpool

from core.modes import MODES
from server.osu import (
    METADATA_BATCH_SIZE,
    STARS_TOLERANCE,
    BeatmapUnavailableError,
    OsuClient,
    UnexpectedResponseError,
)
from server.runtime import (
    REMOVED,
    CachedEmbedding,
    Runtime,
    RuntimeRegistry,
    is_current,
    metadata_complete,
    metadata_mode,
    same_file,
)

log = logging.getLogger("uvicorn.error")

SYNC_HOURS = float(os.getenv("BOBERT_SYNC_HOURS", "0"))
BACKFILL = os.getenv("BOBERT_BACKFILL", "0") == "1"
STARS_URL = os.getenv("BOBERT_STARS_URL", "")
STARS_TIMEOUT_SECONDS = 120
START_DELAY_SECONDS = 60
BACKFILL_LOG_MAPS = 1000
MAX_CONSECUTIVE_FAILURES = 10
BACKFILL_RETRY_SECONDS = 30 * 60
LISTINGS = ("ranked", "loved", "graveyard")
# The index can miss maps ranked shortly before its newest one.
OVERLAP = timedelta(days=14)
# Maps go to the graveyard when this long has passed since their last update.
GRAVEYARD_AGE = timedelta(days=28)
GRAVEYARD_OVERLAP = timedelta(days=3)
BATCH_SIZE = 25
SONG_ATTEMPTS = 3
CHECK_MAPS = 20 * METADATA_BATCH_SIZE
CHECK_INTERVAL = timedelta(days=30)
MAP_CHECK = "check"
# The check above updates the songs of the maps that are not ranked, before this.
SONG_MAX_AGE = timedelta(days=45)


class StarCalculator:
    """Star ratings with every combination of mods, from the service in `stars/`.

    The first result of each ruleset is compared with osu!. If they differ, the
    service uses an older formula, so its results for that ruleset are ignored.
    """

    def __init__(self, osu: OsuClient):
        self.osu = osu
        self.available = bool(STARS_URL)
        self.trusted: dict[str, bool] = {}

    def require(self) -> None:
        if STARS_URL and not self.available:
            raise RuntimeError("the star calculator is unavailable")

    def usable(self, ruleset: str) -> bool:
        return self.available and self.trusted.get(ruleset, True)

    def wanted(self, beatmap_id: int, ruleset: str) -> bool:
        return self.usable(ruleset) and not self.osu.has_all_stars(beatmap_id, ruleset)

    async def rate(
        self, metadata: dict[str, Any], ruleset: str, content: bytes
    ) -> bool:
        beatmap_id = metadata["id"]
        try:
            response = await self.osu.client.post(
                f"{STARS_URL}/stars", content=content, timeout=STARS_TIMEOUT_SECONDS
            )
        except httpx.ConnectError:
            log.warning("map sync cannot reach the star calculator")
            self.available = False
            return False
        except httpx.HTTPError as exc:
            raise ValueError(f"the star calculator failed: {exc!r}") from exc
        if response.is_error:
            raise ValueError(f"the star calculator answered {response.status_code}")
        result = response.json()
        empty = result["stars"][""] == 0 and (metadata["difficulty_rating"] or 0) > 0
        if result["ruleset"] != ruleset or empty:
            raise ValueError("invalid star ratings")
        if ruleset not in self.trusted:
            official = await self.osu.patiently(
                self.osu.official_stars, beatmap_id, ruleset, ["DT"]
            )
            difference = abs(official - result["stars"]["DT"])
            self.trusted[ruleset] = difference <= STARS_TOLERANCE
            if not self.trusted[ruleset]:
                log.warning(
                    "star calculator is outdated for %s: off by %.3f on beatmap %d",
                    ruleset,
                    difference,
                    beatmap_id,
                )
        if self.trusted[ruleset]:
            self.osu.store_stars(beatmap_id, ruleset, result["stars"])
        return self.trusted[ruleset]


async def update_maps(registry: RuntimeRegistry, osu: OsuClient) -> None:
    """Bring the maps up to date every `SYNC_HOURS`, or only once without them."""
    await asyncio.sleep(START_DELAY_SECONDS)
    while True:
        next_sync = math.inf
        if SYNC_HOURS > 0:
            next_sync = time.monotonic() + SYNC_HOURS * 60 * 60
        try:
            async with asyncio.timeout(
                None if next_sync == math.inf else remaining(next_sync)
            ):
                await catch_up(registry, osu)
            log.info("all maps are up to date")
        except TimeoutError:
            log.info("time for the next map sync, the backfill continues after it")
        if next_sync == math.inf:
            return
        await asyncio.sleep(remaining(next_sync))


async def catch_up(registry: RuntimeRegistry, osu: OsuClient) -> None:
    """Add all the missing maps and star ratings. What fails is tried again later,
    and each step continues where it was left."""
    # Maps that failed wait for a last attempt, or they would block every retry.
    failed: set[int] = set()
    steps = [
        lambda: sync_maps(registry, osu),
        lambda: update_songs(registry, osu),
        lambda: backfill_maps(registry, osu, failed),
        lambda: check_maps(registry, osu),
        lambda: backfill_stars(registry, osu, failed),
    ]
    pending, last_attempt = steps, False
    while pending:
        unfinished = []
        for step in pending:
            try:
                await step()
            except Exception:
                log.exception("map update stopped, trying again later")
                unfinished.append(step)
        pending = unfinished
        if pending:
            await asyncio.sleep(BACKFILL_RETRY_SECONDS)
        elif failed and not last_attempt:
            log.info("trying the %d maps that failed once more", len(failed))
            failed.clear()
            pending, last_attempt = steps[1:], True


def remaining(deadline: float) -> float:
    return max(0.0, deadline - time.monotonic())


class Batches:
    """Maps to add to the index. Adding some rebuilds all the added ones, so the
    batches grow with them."""

    def __init__(self, registry: RuntimeRegistry):
        self.registry = registry
        self.pending: dict[str, list[CachedEmbedding]] = {}

    def append(self, mode: str, entry: CachedEmbedding | None) -> None:
        if entry is not None:
            self.pending.setdefault(mode, []).append(entry)

    async def flush(self, final: bool = False) -> None:
        for mode, entries in list(self.pending.items()):
            added = self.registry.get(mode).dynamic_count
            if final or len(entries) >= max(BATCH_SIZE, added // 20):
                del self.pending[mode]
                await run_in_threadpool(self.registry.add_entries, mode, entries)


async def backfill_maps(
    registry: RuntimeRegistry, osu: OsuClient, failed: set[int]
) -> Counter[str]:
    """Add the maps of the catalog that the index was built without."""
    calculator = StarCalculator(osu)
    counts: Counter[str] = Counter()
    batches = Batches(registry)
    failures = 0
    try:
        for mode, runtime in registry.runtimes.items():
            missing = await run_in_threadpool(runtime.missing_maps)
            missing = [beatmap_id for beatmap_id in missing if beatmap_id not in failed]
            log.info("map backfill of %s: %d maps to add", mode, len(missing))
            for ids in batched(missing, METADATA_BATCH_SIZE):
                found = {
                    metadata["id"]: metadata
                    for metadata in await osu.patiently(osu.metadata_batch, ids)
                    if metadata_mode(metadata) == mode
                }
                for beatmap_id in ids:
                    calculator.require()
                    try:
                        if beatmap_id not in found:
                            raise BeatmapUnavailableError(REMOVED)
                        entry = await store_map(
                            runtime, calculator, found[beatmap_id], counts
                        )
                        batches.append(mode, entry)
                        failures = 0
                    except Exception as exc:  # one bad map must not stop the rest
                        counts["failed"] += 1
                        if is_permanent(exc):
                            await run_in_threadpool(
                                runtime.cache.mark_unavailable, beatmap_id, str(exc)
                            )
                            continue
                        log.warning("beatmap %d not added: %r", beatmap_id, exc)
                        failed.add(beatmap_id)
                        failures += 1
                        if failures >= MAX_CONSECUTIVE_FAILURES:
                            raise RuntimeError("too many failures in a row") from exc
                    if counts["added"] and counts["added"] % BACKFILL_LOG_MAPS == 0:
                        log.info("map backfill of %s: %s", mode, dict(counts))
                await batches.flush()
    finally:
        await batches.flush(final=True)
    log.info("map backfill done %s", dict(counts))
    return counts


def is_permanent(error: Exception) -> bool:
    """Whether a map cannot be added because of the map itself."""
    return isinstance(error, ValueError) and not isinstance(
        error, UnexpectedResponseError
    )


async def update_songs(registry: RuntimeRegistry, osu: OsuClient) -> None:
    """Ask osu! about the songs not known yet, or only by old data."""
    try:
        await osu.update_disallowed_artists()
    except (httpx.HTTPError, ValueError) as exc:
        log.warning("list of disallowed artists not updated: %r", exc)
    known = osu.songs_known_since(time.time() - SONG_MAX_AGE.total_seconds())
    for mode, runtime in registry.runtimes.items():
        maps = await run_in_threadpool(runtime.indexed_maps)
        sets: dict[int, list[int]] = {}
        for beatmap_id, set_id, _ in maps.iter_rows():
            if set_id not in known:
                sets.setdefault(set_id, []).append(beatmap_id)
        log.info("songs of %s: %d mapsets to ask about", mode, len(sets))
        # One map of each set, and another one if it was deleted.
        for attempt in range(SONG_ATTEMPTS):
            asked = [ids[attempt] for ids in sets.values() if len(ids) > attempt]
            for position, ids in enumerate(batched(asked, METADATA_BATCH_SIZE)):
                for metadata in await osu.patiently(osu.metadata_batch, ids):
                    sets.pop(metadata["beatmapset_id"], None)
                if (position + 1) % 400 == 0:
                    log.info("songs of %s: %d mapsets left", mode, len(sets))
    log.info("songs done")


async def find_in_osu(
    osu: OsuClient, beatmap_ids: Iterable[int]
) -> dict[int, dict[str, Any]]:
    found: dict[int, dict[str, Any]] = {}
    for ids in batched(beatmap_ids, METADATA_BATCH_SIZE):
        for metadata in await osu.patiently(osu.metadata_batch, ids):
            found[metadata["id"]] = metadata
    return found


async def missing_in_osu(osu: OsuClient, beatmap_ids: Iterable[int]) -> list[int]:
    beatmap_ids = list(beatmap_ids)
    found = await find_in_osu(osu, beatmap_ids)
    return [beatmap_id for beatmap_id in beatmap_ids if beatmap_id not in found]


async def check_maps(registry: RuntimeRegistry, osu: OsuClient) -> Counter[str]:
    """Ask osu! about the indexed maps that are not ranked, every
    `CHECK_INTERVAL`. Those deleted are left out of the searches, and those with
    another status or a newer file are updated."""
    calculator = StarCalculator(osu)
    counts: Counter[str] = Counter()
    batches = Batches(registry)
    try:
        for mode, runtime in registry.runtimes.items():
            last = await run_in_threadpool(runtime.cache.last_sync, MAP_CHECK)
            if last is not None and datetime.now(UTC) - last < CHECK_INTERVAL:
                continue
            maps = await run_in_threadpool(runtime.maps_to_check)
            log.info("map check of %s: %d maps to check", mode, len(maps))
            for position, ids in enumerate(batched(maps, CHECK_MAPS), start=1):
                found = await find_in_osu(osu, ids)
                # Asked twice, not to hide a map because of an incomplete answer.
                missing = await missing_in_osu(
                    osu, [beatmap_id for beatmap_id in ids if beatmap_id not in found]
                )
                await run_in_threadpool(runtime.remove, missing)
                counts["removed"] += len(missing)
                for metadata in found.values():
                    if metadata_mode(metadata) == mode:
                        batches.append(
                            mode, await sync_map(runtime, calculator, metadata, counts)
                        )
                await batches.flush()
                runtime.cache.checked_through = ids[-1]
                if position % 20 == 0:
                    log.info(
                        "map check of %s: %d of %d, %s",
                        mode,
                        position * CHECK_MAPS,
                        len(maps),
                        dict(counts),
                    )
            await run_in_threadpool(
                runtime.cache.mark_synced, MAP_CHECK, datetime.now(UTC)
            )
            runtime.cache.checked_through = 0
    finally:
        await batches.flush(final=True)
    log.info("map check done %s", dict(counts))
    return counts


async def backfill_stars(
    registry: RuntimeRegistry, osu: OsuClient, failed: set[int]
) -> int:
    """Rate the maps to search in with every combination of mods."""
    calculator = StarCalculator(osu)
    rated = failures = 0
    for mode, runtime in registry.runtimes.items():
        ruleset = MODES[mode].label
        maps = await run_in_threadpool(runtime.indexed_maps)
        for position, metadata in enumerate(maps.iter_rows(named=True)):
            await asyncio.sleep(0)
            calculator.require()
            if not calculator.usable(ruleset):
                break
            beatmap_id = metadata["id"]
            if beatmap_id in failed or osu.has_all_stars(beatmap_id, ruleset):
                continue
            try:
                content = await osu.background_download(beatmap_id)
                rated += await calculator.rate(metadata, ruleset, content)
                failures = 0
            except BeatmapUnavailableError as exc:
                if await missing_in_osu(osu, [beatmap_id]):
                    await run_in_threadpool(runtime.remove, [beatmap_id])
                else:
                    await run_in_threadpool(
                        runtime.cache.mark_unavailable, beatmap_id, str(exc)
                    )
            except Exception as exc:  # one bad map must not stop the rest
                log.warning("no star ratings for beatmap %d: %r", beatmap_id, exc)
                failed.add(beatmap_id)
                if is_permanent(exc):
                    continue
                failures += 1
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError("too many failures in a row") from exc
            if rated and rated % BACKFILL_LOG_MAPS == 0:
                log.info("star ratings of %s: %d of %d", mode, position + 1, len(maps))
    log.info("star rating backfill done rated=%d", rated)
    return rated


def sync_start(registry: RuntimeRegistry, listing: str) -> datetime | None:
    if listing != "graveyard":
        newest = registry.settled_through(listing)
        return None if newest is None else newest - OVERLAP
    last = registry.last_sync(listing)
    if last is not None:
        return last - GRAVEYARD_AGE - GRAVEYARD_OVERLAP
    return registry.unranked_through()


async def sync_maps(registry: RuntimeRegistry, osu: OsuClient) -> Counter[str]:
    """Add the maps ranked, loved or sent to the graveyard since the index was built,
    and replace the older versions it holds. What is stored already is skipped, so a
    sync that was cut short continues in the next one."""
    counts: Counter[str] = Counter()
    outdated = await osu.drop_outdated_stars()
    if outdated:
        log.info("osu! changed the star ratings of %s", ", ".join(outdated))
    calculator = StarCalculator(osu)
    modes = [MODES[mode].mode_int for mode in registry.runtimes]
    only_mode = modes[0] if len(modes) == 1 else None
    batches = Batches(registry)

    try:
        for listing in LISTINGS:
            started_at = datetime.now(UTC)
            since = await run_in_threadpool(sync_start, registry, listing)
            if since is None:
                continue
            log.info("map sync of %s maps since %s", listing, since.date())
            async for beatmaps in osu.beatmapsets_since(listing, since, only_mode):
                for metadata in beatmaps:
                    mode = metadata_mode(metadata)
                    if mode not in registry.runtimes:
                        continue
                    counts["checked"] += 1
                    entry = await sync_map(
                        registry.get(mode), calculator, metadata, counts
                    )
                    batches.append(mode, entry)
                await batches.flush()
            await run_in_threadpool(registry.mark_synced, listing, started_at)
    finally:
        await batches.flush(final=True)
    return counts


async def sync_map(
    runtime: Runtime,
    calculator: StarCalculator,
    metadata: dict[str, Any],
    counts: Counter[str],
) -> CachedEmbedding | None:
    try:
        return await store_map(runtime, calculator, metadata, counts)
    except Exception as exc:  # noqa: BLE001, one bad map must not stop the rest
        counts["failed"] += 1
        log.warning("map sync skipped beatmap %d: %r", metadata["id"], exc)
        return None


async def store_map(
    runtime: Runtime,
    calculator: StarCalculator,
    metadata: dict[str, Any],
    counts: Counter[str],
) -> CachedEmbedding | None:
    """Store a map and its star ratings, or whichever of them is not up to date."""
    osu = calculator.osu
    beatmap_id = metadata["id"]
    ruleset = MODES[runtime.mode].label
    known = await run_in_threadpool(runtime.known_metadata, beatmap_id)
    current = known is not None and is_current(known, metadata)
    unchanged = known is not None and same_file(known, metadata)
    if not current and not metadata_complete(metadata):
        raise ValueError("incomplete metadata")
    if not unchanged:
        osu.forget_stars(beatmap_id, ruleset)
    rate = calculator.wanted(beatmap_id, ruleset)
    if current and not rate:
        return None
    content = b""
    if rate or not unchanged:
        content = await osu.background_download(beatmap_id)
    entry = None
    if not current:
        if unchanged:
            entry = await run_in_threadpool(runtime.restamp, beatmap_id, metadata)
        else:
            entry = await run_in_threadpool(
                runtime.infer, beatmap_id, content, metadata
            )
        counts["added" if known is None else "updated"] += 1
    if rate:
        try:
            counts["rated"] += await calculator.rate(metadata, ruleset, content)
        except Exception as exc:  # noqa: BLE001, the map itself is stored
            log.warning("no star ratings for beatmap %d: %r", beatmap_id, exc)
    return entry

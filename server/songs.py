"""What osu! says about the song of each mapset, to filter by it: its genre, language
and tags, whether a featured artist licensed it, and whether it is explicit, was taken
down, or is by an artist who does not allow osu! to use their music."""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

GENRES = {
    1: "Unspecified",
    2: "Video Game",
    3: "Anime",
    4: "Rock",
    5: "Pop",
    6: "Other",
    7: "Novelty",
    9: "Hip Hop",
    10: "Electronic",
    11: "Metal",
    12: "Classical",
    13: "Folk",
    14: "Jazz",
}
LANGUAGES = {
    1: "Unspecified",
    2: "English",
    3: "Japanese",
    4: "Chinese",
    5: "Instrumental",
    6: "Korean",
    7: "French",
    8: "German",
    9: "Swedish",
    10: "Spanish",
    11: "Italian",
    12: "Russian",
    13: "Polish",
    14: "Other",
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS songs (
    beatmapset_id INTEGER PRIMARY KEY,
    genre INTEGER NOT NULL,
    language INTEGER NOT NULL,
    featured INTEGER NOT NULL,
    explicit INTEGER NOT NULL,
    unavailable INTEGER NOT NULL,
    artist TEXT NOT NULL,
    source TEXT NOT NULL,
    tags TEXT NOT NULL,
    fetched_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS songs_by_date ON songs (fetched_at);
CREATE TABLE IF NOT EXISTS disallowed_artists (name TEXT PRIMARY KEY);
"""
DISALLOWED_URL = (
    "https://raw.githubusercontent.com/ppy/osu-wiki/master/wiki/Rules/"
    "Content_usage_permissions/en.md"
)
# Used until the list is read from the osu! wiki.
DISALLOWED_ARTISTS = (
    "40mP",
    "a_hisa",
    "DJMax (Neowiz)",
    "Draw the Emotional",
    "Enter Shikari",
    "EZFG",
    "Hatsuki Yura",
    "kamome sano",
    "kozato",
    "NOMA",
)
RELOAD_SECONDS = 10 * 60
TAG_TERM = re.compile(r'(-?)(?:"([^"]*)"|([^\s,"]+))')


def store_songs(conn: sqlite3.Connection, beatmapsets: Iterable[dict]) -> None:
    now = int(time.time())
    rows = {}
    for beatmapset in beatmapsets:
        if "genre_id" not in beatmapset:
            continue
        availability = beatmapset.get("availability") or {}
        artists = (beatmapset.get("artist"), beatmapset.get("artist_unicode"))
        rows[beatmapset["id"]] = (
            beatmapset["id"],
            beatmapset["genre_id"] or 1,
            beatmapset.get("language_id") or 1,
            beatmapset.get("track_id") is not None,
            bool(beatmapset.get("nsfw")),
            bool(
                availability.get("download_disabled")
                or availability.get("more_information")
            ),
            " / ".join(dict.fromkeys(filter(None, artists))),
            beatmapset.get("source") or "",
            beatmapset.get("tags") or "",
            now,
        )
    conn.executemany(
        "INSERT OR REPLACE INTO songs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows.values(),
    )


def stored_sets(conn: sqlite3.Connection, since: float) -> set[int]:
    rows = conn.execute(
        "SELECT beatmapset_id FROM songs WHERE fetched_at >= ?", (since,)
    )
    return {row[0] for row in rows}


def parse_disallowed(page: str) -> list[str]:
    """Names in the table of disallowed artists of the osu! wiki."""
    section = re.search(
        r"^#+ Disallowed\s*$(.*?)(?=^#|\Z)", page, re.MULTILINE | re.DOTALL
    )
    if section is None:
        return []
    cells = re.findall(r"^\|([^|]+)\|", section[1], re.MULTILINE)
    names = [re.sub(r"\\(.)", r"\1", cell).strip() for cell in cells]
    return [name for name in names if name != "Artist" and not name.startswith(":")]


def store_disallowed(conn: sqlite3.Connection, names: Collection[str]) -> None:
    conn.execute("BEGIN")
    conn.execute("DELETE FROM disallowed_artists")
    conn.executemany(
        "INSERT OR IGNORE INTO disallowed_artists VALUES (?)", [(n,) for n in names]
    )
    conn.execute("COMMIT")


def _name_pattern(names: Iterable[str]) -> str:
    names = "|".join(re.escape(name) for name in names)
    return rf"(?i)(?:^|[^\p{{L}}\p{{N}}_])(?:{names})(?:$|[^\p{{L}}\p{{N}}_])"


def disallowed_expr(names: Collection[str]) -> pl.Expr:
    """Songs by those artists. The ones licensed by osu! are always allowed."""
    # "DJMax (Neowiz)" is a game, so it is in the source and not in the artist.
    labels = [name.split(" (")[0] for name in names if " (" in name]
    artists = [name.split(" (")[0] for name in names]
    matches = pl.col("artist").str.contains(_name_pattern(artists))
    if labels:
        matches |= pl.col("source").str.contains(_name_pattern(labels))
    return matches & ~pl.col("featured").cast(pl.Boolean)


def parse_tags(value: str) -> list[tuple[bool, str]]:
    """Terms to look for, and whether each one has to be there: `term`, `"two words"`
    or `-term`."""
    terms = []
    for excluded, phrase, word in TAG_TERM.findall(value.lower()):
        term = " ".join((phrase or word).split())
        if term:
            terms.append((not excluded, term))
    return terms


@dataclass(frozen=True)
class LoadedSongs:
    ids: np.ndarray
    genres: np.ndarray
    languages: np.ndarray
    featured: np.ndarray
    explicit: np.ndarray
    unavailable: np.ndarray
    disallowed: np.ndarray
    tags: pl.Series


class Songs:
    def __init__(self, database: Path):
        self.database = database
        self._loaded: LoadedSongs | None = None
        self._version: tuple | None = None
        self._checked_at = 0.0
        self._lock = threading.Lock()

    def _load(self) -> LoadedSongs:
        with self._lock:
            now = time.monotonic()
            if self._loaded is not None and now - self._checked_at < RELOAD_SECONDS:
                return self._loaded
            conn = sqlite3.connect(self.database)
            try:
                conn.executescript(SCHEMA)
                query = "SELECT name FROM disallowed_artists ORDER BY name"
                names = [row[0] for row in conn.execute(query)] or DISALLOWED_ARTISTS
                query = "SELECT count(fetched_at), max(fetched_at) FROM songs"
                version = (*conn.execute(query).fetchone(), tuple(names))
                if self._loaded is None or version != self._version:
                    self._loaded = self._read(conn, names)
                    self._version = version
            finally:
                conn.close()
            self._checked_at = now
            return self._loaded

    @staticmethod
    def _read(conn: sqlite3.Connection, names: Collection[str]) -> LoadedSongs:
        flags = ("featured", "explicit", "unavailable")
        columns = ("beatmapset_id", "genre", "language", *flags, "artist", "source")
        query = f"SELECT {', '.join(columns)}, tags FROM songs ORDER BY beatmapset_id"
        rows = pl.DataFrame(
            conn.execute(query).fetchall(),
            schema={
                "beatmapset_id": pl.Int64,
                "genre": pl.UInt8,
                "language": pl.UInt8,
                **dict.fromkeys(flags, pl.UInt8),
                **dict.fromkeys(("artist", "source", "tags"), pl.String),
            },
            orient="row",
        )
        rows = rows.select(
            pl.exclude("artist", "source", "tags"),
            disallowed_expr(names).alias("disallowed"),
            # Every tag follows a space, to look for the start of a tag.
            (" " + pl.col("tags").str.to_lowercase()).alias("tags"),
        )
        return LoadedSongs(
            ids=rows["beatmapset_id"].to_numpy(),
            genres=rows["genre"].to_numpy(),
            languages=rows["language"].to_numpy(),
            featured=rows["featured"].to_numpy() > 0,
            explicit=rows["explicit"].to_numpy() > 0,
            unavailable=rows["unavailable"].to_numpy() > 0,
            disallowed=rows["disallowed"].to_numpy(),
            tags=rows["tags"].rechunk(),
        )

    def match(self, filters: Any, groups: list[np.ndarray]) -> list[np.ndarray | None]:
        """Which maps have a song that passes the filters, by the ids of their sets.
        Songs still unknown only pass if nothing in particular is looked for."""
        terms = parse_tags(filters.tags or "")
        sought = bool(
            filters.featured_artist or filters.genres or filters.languages or terms
        )
        if not (
            sought
            or filters.hide_explicit
            or filters.hide_unavailable
            or filters.hide_disallowed
        ):
            return [None] * len(groups)
        songs = self._load()
        wanted = np.ones(len(songs.ids) + 1, dtype=bool)
        wanted[-1] = not sought
        known = wanted[:-1]
        if filters.featured_artist:
            known &= songs.featured
        if filters.hide_explicit:
            known &= ~songs.explicit
        if filters.hide_unavailable:
            known &= ~songs.unavailable
        if filters.hide_disallowed:
            known &= ~songs.disallowed
        if filters.genres:
            known &= np.isin(songs.genres, filters.genres)
        if filters.languages:
            known &= np.isin(songs.languages, filters.languages)
        for included, term in terms:
            found = songs.tags.str.contains(f" {term}", literal=True).to_numpy()
            known &= found if included else ~found
        return [wanted[self._rows(songs.ids, set_ids)] for set_ids in groups]

    @staticmethod
    def _rows(known: np.ndarray, set_ids: np.ndarray) -> np.ndarray:
        """Row of each set, or the last one, after all the known ones."""
        if not len(known):
            return np.full(len(set_ids), 0)
        rows = np.searchsorted(known, set_ids).clip(max=len(known) - 1)
        rows[known[rows] != set_ids] = len(known)
        return rows

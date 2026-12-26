"""What osu! says about the song of each mapset, to filter by it: its title, artist,
source, genre, language and tags, whether a featured artist licensed it, and whether it
is explicit, was taken down, or is by an artist who does not allow osu! to use their
music."""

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
-- Apart from the songs, so that older versions of the server can still write to these.
CREATE TABLE IF NOT EXISTS song_titles (
    beatmapset_id INTEGER PRIMARY KEY,
    title TEXT NOT NULL
);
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
TEXT_TERM = re.compile(r'(-?)(?:"([^"]*)"|([^\s,"]+))')


def store_songs(conn: sqlite3.Connection, beatmapsets: Iterable[dict]) -> None:
    now = int(time.time())
    rows, titles = {}, {}
    for beatmapset in beatmapsets:
        if "genre_id" not in beatmapset:
            continue
        availability = beatmapset.get("availability") or {}
        titles[beatmapset["id"]] = _both_names(beatmapset, "title")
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
            _both_names(beatmapset, "artist"),
            beatmapset.get("source") or "",
            beatmapset.get("tags") or "",
            now,
        )
    conn.executemany(
        "INSERT OR REPLACE INTO songs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows.values(),
    )
    conn.executemany("INSERT OR REPLACE INTO song_titles VALUES (?, ?)", titles.items())


def _both_names(beatmapset: dict, field: str) -> str:
    """The romanised name and the original one, if they differ."""
    names = (beatmapset.get(field), beatmapset.get(f"{field}_unicode"))
    return " / ".join(dict.fromkeys(filter(None, names)))


def stored_sets(conn: sqlite3.Connection, since: float) -> set[int]:
    rows = conn.execute(
        "SELECT beatmapset_id FROM songs JOIN song_titles USING (beatmapset_id) "
        "WHERE fetched_at >= ?",
        (since,),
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


def parse_terms(value: str) -> list[tuple[bool, str]]:
    """Terms to look for, and whether each one has to be there: `term`, `"two words"`
    or `-term`."""
    terms = []
    for excluded, phrase, word in TEXT_TERM.findall(value.lower()):
        term = " ".join((phrase or word).split())
        if term:
            terms.append((not excluded, term))
    return terms


def _contains(names: pl.Series, term: str) -> np.ndarray:
    """Names with a word that starts with the term. Words in scripts written without
    spaces, such as Japanese, are found anywhere."""
    start = r"(?:^|[^a-z0-9])" if term[0].isascii() and term[0].isalnum() else ""
    return names.str.contains(start + re.escape(term)).to_numpy()


@dataclass(frozen=True)
class LoadedSongs:
    ids: np.ndarray
    genres: np.ndarray
    languages: np.ndarray
    featured: np.ndarray
    explicit: np.ndarray
    unavailable: np.ndarray
    disallowed: np.ndarray
    # In lower case.
    titles: pl.Series
    artists: pl.Series
    sources: pl.Series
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
        query = (
            f"SELECT {', '.join(columns)}, tags, coalesce(title, '') FROM songs "
            "LEFT JOIN song_titles USING (beatmapset_id) ORDER BY beatmapset_id"
        )
        rows = pl.DataFrame(
            conn.execute(query).fetchall(),
            schema={
                "beatmapset_id": pl.Int64,
                "genre": pl.UInt8,
                "language": pl.UInt8,
                **dict.fromkeys(flags, pl.UInt8),
                **dict.fromkeys(("artist", "source", "tags", "title"), pl.String),
            },
            orient="row",
        )
        rows = rows.select(
            pl.exclude("artist", "source", "tags", "title"),
            disallowed_expr(names).alias("disallowed"),
            pl.col("artist", "source", "title").str.to_lowercase(),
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
            titles=rows["title"].rechunk(),
            artists=rows["artist"].rechunk(),
            sources=rows["source"].rechunk(),
            tags=rows["tags"].rechunk(),
        )

    def match(self, filters: Any, groups: list[np.ndarray]) -> list[np.ndarray | None]:
        """Which maps have a song that passes the filters, by the ids of their sets.
        Songs still unknown only pass if nothing in particular is looked for."""
        titles = parse_terms(filters.title or "")
        artists = parse_terms(filters.artist or "")
        sources = parse_terms(filters.source or "")
        tags = parse_terms(filters.tags or "")
        sought = bool(
            filters.featured_artist
            or filters.genres
            or filters.languages
            or titles
            or artists
            or sources
            or tags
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
        for names, terms in (
            (songs.titles, titles),
            (songs.artists, artists),
            (songs.sources, sources),
        ):
            for included, term in terms:
                found = _contains(names, term)
                known &= found if included else ~found
        for included, term in tags:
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

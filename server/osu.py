from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from core.osu import is_osu_file
from server.songs import (
    DISALLOWED_URL,
    SCHEMA,
    parse_disallowed,
    store_disallowed,
    store_songs,
    stored_sets,
)

log = logging.getLogger("uvicorn.error")

OSU_API_VERSION = "20241024"
TOKEN_REFRESH_SKEW_SECONDS = 300
REQUEST_INTERVAL_SECONDS = 1.0
MAX_PLAYS = 100
PLAYS_TTL_SECONDS = 24 * 60 * 60
STARS_TTL_SECONDS = 180 * 24 * 60 * 60
STARS_TOLERANCE = 0.01
# The mods that change the star rating, and how many combinations of them there are.
STAR_RULESETS = {
    "osu": ({"EZ", "HR", "HD", "DT", "HT", "FL"}, 36),
    "taiko": ({"EZ", "HR", "DT", "HT"}, 9),
    "fruits": ({"EZ", "HR", "DT", "HT"}, 9),
    "mania": ({"DT", "HT"}, 3),
}
MAX_WAITING_STARS = 40
MAX_BACKOFF_SECONDS = 600.0
# Pace of the downloads nobody waits for, and for a while after osu! limits requests.
DOWNLOAD_SECONDS = 1.0
SLOW_DOWNLOAD_SECONDS = 4.0
SLOW_DOWNLOAD_FOR_SECONDS = 120.0
# osu! answers every request for the file of a few maps with a server error.
DOWNLOAD_ATTEMPTS = 3
METADATA_BATCH_SIZE = 50


class BeatmapUnavailableError(ValueError):
    pass


class UnexpectedResponseError(ValueError):
    pass


class OsuUnavailableError(RuntimeError):
    def __init__(self, retry_after: float, status: int | None = None):
        super().__init__(f"osu! is unavailable, retry in {retry_after:.0f}s")
        self.retry_after = retry_after
        # What osu! answered, or nothing if it was not asked or did not answer.
        self.status = status


class OsuClient:
    def __init__(self, client: httpx.AsyncClient, plays_cache: Path):
        self.client = client
        self.client_id = int(os.environ["OSU_CLIENT_ID"])
        self.client_secret = os.environ["OSU_CLIENT_SECRET"]
        self.redirect_uri = os.environ["OSU_REDIRECT_URI"]
        if not self.client_secret or not self.redirect_uri:
            raise RuntimeError("OSU_CLIENT_SECRET and OSU_REDIRECT_URI are required")
        self._token: str | None = None
        self._expires_at = 0.0
        self._token_lock = asyncio.Lock()
        self._pace_lock = asyncio.Lock()
        self._next_request = 0.0
        self._blocked_until = 0.0
        self._backoff = 0.0
        self._background_download_at = 0.0
        self._metadata: dict[int, dict[str, Any]] = {}
        self._metadata_tasks: dict[int, asyncio.Task[dict[str, Any]]] = {}
        # One star rating request at a time, so they never hold up searches or
        # logins, which share the same request pace.
        self._stars_lock = asyncio.Lock()
        self._waiting_stars = 0
        self._plays = sqlite3.connect(plays_cache, isolation_level=None)
        self._plays.executescript(
            """
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            CREATE TABLE IF NOT EXISTS top_plays (
                user_id INTEGER NOT NULL,
                ruleset TEXT NOT NULL,
                fetched_at INTEGER NOT NULL,
                plays TEXT NOT NULL,
                PRIMARY KEY (user_id, ruleset)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS star_ratings (
                beatmap_id INTEGER NOT NULL,
                ruleset TEXT NOT NULL,
                mods TEXT NOT NULL,
                fetched_at INTEGER NOT NULL,
                stars REAL NOT NULL,
                PRIMARY KEY (beatmap_id, ruleset, mods)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS star_ratings_by_mods
                ON star_ratings (ruleset, mods, stars);
            """
        )
        self._plays.executescript(SCHEMA)

    async def _pace(self) -> None:
        async with self._pace_lock:
            await asyncio.sleep(self._next_request - time.monotonic())
            self._next_request = time.monotonic() + REQUEST_INTERVAL_SECONDS

    def _ensure_available(self) -> None:
        remaining = self._blocked_until - time.monotonic()
        if remaining > 0:
            raise OsuUnavailableError(remaining)

    def _limited_recently(self) -> bool:
        limited_until = time.monotonic() - SLOW_DOWNLOAD_FOR_SECONDS
        return 0 < self._blocked_until > limited_until

    def _back_off(self, retry_after: str | None) -> None:
        now = time.monotonic()
        if now < self._blocked_until:
            return
        self._backoff = min(max(self._backoff * 2, 1.0), MAX_BACKOFF_SECONDS)
        delay = (
            float(retry_after)
            if retry_after and retry_after.isdigit()
            else self._backoff
        )
        self._blocked_until = now + delay
        log.warning("osu! backoff for %.0fs", delay)

    async def _send(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        self._ensure_available()
        await self._pace()
        self._ensure_available()
        try:
            response = await self.client.request(method, url, **kwargs)
        except httpx.TransportError:
            self._back_off(None)
            raise OsuUnavailableError(self._blocked_until - time.monotonic())
        if response.status_code == 429 or response.status_code >= 500:
            self._back_off(response.headers.get("retry-after"))
            raise OsuUnavailableError(
                self._blocked_until - time.monotonic(), response.status_code
            )
        self._backoff = 0.0
        return response

    def authorize_url(self, state: str) -> str:
        query = urlencode(
            {
                "client_id": self.client_id,
                "redirect_uri": self.redirect_uri,
                "response_type": "code",
                "scope": "identify",
                "state": state,
            }
        )
        return f"https://osu.ppy.sh/oauth/authorize?{query}"

    async def identify(self, code: str) -> dict[str, Any]:
        response = await self._send(
            "POST",
            "https://osu.ppy.sh/oauth/token",
            json={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "code": code,
                "grant_type": "authorization_code",
                "redirect_uri": self.redirect_uri,
            },
        )
        response.raise_for_status()
        response = await self._send(
            "GET",
            "https://osu.ppy.sh/api/v2/me",
            headers={
                "Authorization": f"Bearer {response.json()['access_token']}",
                "x-api-version": OSU_API_VERSION,
            },
        )
        response.raise_for_status()
        return parse_player(response.json())

    async def start(self) -> None:
        await self._access_token()

    def close(self) -> None:
        self._plays.close()

    async def _access_token(self, force: bool = False) -> str:
        if (
            not force
            and self._token
            and self._expires_at > time.time() + TOKEN_REFRESH_SKEW_SECONDS
        ):
            return self._token
        async with self._token_lock:
            if (
                not force
                and self._token
                and self._expires_at > time.time() + TOKEN_REFRESH_SKEW_SECONDS
            ):
                return self._token
            response = await self._send(
                "POST",
                "https://osu.ppy.sh/oauth/token",
                json={
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "grant_type": "client_credentials",
                    "scope": "public",
                },
            )
            response.raise_for_status()
            data = response.json()
            self._token = str(data["access_token"])
            self._expires_at = time.time() + int(data.get("expires_in", 0))
            return self._token

    async def metadata(self, beatmap_id: int) -> dict[str, Any]:
        cached = self._metadata.get(beatmap_id)
        if cached is not None:
            return cached
        task = self._metadata_tasks.get(beatmap_id)
        if task is None:
            task = asyncio.create_task(self._fetch_metadata(beatmap_id))
            self._metadata_tasks[beatmap_id] = task
        try:
            metadata = await asyncio.shield(task)
            self._metadata[beatmap_id] = metadata
            if len(self._metadata) > 256:
                self._metadata.pop(next(iter(self._metadata)))
            return metadata
        finally:
            if task.done() and self._metadata_tasks.get(beatmap_id) is task:
                self._metadata_tasks.pop(beatmap_id, None)

    async def _fetch_metadata(self, beatmap_id: int) -> dict[str, Any]:
        data = await self._get("beatmaps", [("ids[]", int(beatmap_id))])
        beatmaps = data.get("beatmaps", []) if isinstance(data, dict) else []
        if not beatmaps:
            raise BeatmapUnavailableError(f"beatmap {beatmap_id} is unavailable")
        metadata = parse_beatmap_metadata(beatmaps[0])
        if metadata.get("deleted_at"):
            raise BeatmapUnavailableError(f"beatmap {beatmap_id} is unavailable")
        return metadata

    async def beatmapsets_since(
        self, listing: str, since: datetime, mode: int | None = None
    ) -> AsyncIterator[list[dict[str, Any]]]:
        """Metadata of the maps of each set ranked or loved, or last updated if in the
        graveyard, since a date, newest first."""
        order = "updated" if listing == "graveyard" else "ranked"
        date = "last_updated" if listing == "graveyard" else "ranked_date"
        cursor = None
        while True:
            params = {"s": listing, "sort": f"{order}_desc", "nsfw": "true"}
            if mode is not None:
                params["m"] = str(mode)
            if cursor:
                params["cursor_string"] = cursor
            page = await self.patiently(self._get, "beatmapsets/search", params)
            store_songs(self._plays, page["beatmapsets"])
            for beatmapset in page["beatmapsets"]:
                if datetime.fromisoformat(beatmapset[date]) < since:
                    return
                yield [
                    parse_beatmap_metadata({**beatmap, "beatmapset": beatmapset})
                    for beatmap in beatmapset["beatmaps"]
                ]
            cursor = page.get("cursor_string")
            if not cursor:
                return

    async def patiently(self, call: Callable[..., Awaitable[Any]], *args: Any) -> Any:
        """Call, waiting for osu! to be available again as often as needed."""
        while True:
            try:
                return await call(*args)
            except OsuUnavailableError as exc:
                await asyncio.sleep(exc.retry_after + 1)

    async def top_plays(
        self, user_id: int, ruleset: str, limit: int
    ) -> list[dict[str, Any]]:
        fresh_after = int(time.time()) - PLAYS_TTL_SECONDS
        row = self._plays.execute(
            "SELECT plays FROM top_plays WHERE user_id = ? AND ruleset = ? AND fetched_at > ?",
            (user_id, ruleset, fresh_after),
        ).fetchone()
        if row is not None:
            return json.loads(row[0])[:limit]
        scores = await self._get(
            f"users/{int(user_id)}/scores/best", {"mode": ruleset, "limit": MAX_PLAYS}
        )
        plays = [parse_play(score) for score in scores]
        self._plays.execute(
            "DELETE FROM top_plays WHERE fetched_at <= ?", (fresh_after,)
        )
        self._plays.execute(
            "INSERT OR REPLACE INTO top_plays VALUES (?, ?, ?, ?)",
            (
                user_id,
                ruleset,
                int(time.time()),
                json.dumps(plays, separators=(",", ":")),
            ),
        )
        return plays[:limit]

    def _cached_stars(self, beatmap_id: int, ruleset: str, mods: str) -> float | None:
        row = self._plays.execute(
            "SELECT stars FROM star_ratings WHERE beatmap_id = ? AND ruleset = ? AND mods = ? AND fetched_at > ?",
            (beatmap_id, ruleset, mods, int(time.time()) - STARS_TTL_SECONDS),
        ).fetchone()
        return None if row is None else row[0]

    async def star_rating(
        self,
        beatmap_id: int,
        ruleset: str,
        mods: list[str],
        abandoned: Callable[[], Awaitable[bool]],
    ) -> float | None:
        """Official star rating with mods, or None if the caller left the queue."""
        mods = [mod for mod in mods if mod in STAR_RULESETS[ruleset][0]]
        key = "".join(mods)
        stars = self._cached_stars(beatmap_id, ruleset, key)
        if stars is not None:
            return stars
        if self._waiting_stars >= MAX_WAITING_STARS:
            raise OsuUnavailableError(5)
        self._waiting_stars += 1
        try:
            async with self._stars_lock:
                stars = self._cached_stars(beatmap_id, ruleset, key)
                if stars is not None or await abandoned():
                    return stars
                stars = await self.official_stars(beatmap_id, ruleset, mods)
                self.store_stars(beatmap_id, ruleset, {key: stars})
                return stars
        finally:
            self._waiting_stars -= 1

    async def official_stars(
        self, beatmap_id: int, ruleset: str, mods: list[str]
    ) -> float:
        data = await self._get(
            f"beatmaps/{int(beatmap_id)}/attributes",
            None,
            json={"ruleset": ruleset, "mods": mods},
        )
        return float(data["attributes"]["star_rating"])

    def store_stars(
        self, beatmap_id: int, ruleset: str, stars: dict[str, float]
    ) -> None:
        now = int(time.time())
        self._plays.executemany(
            "INSERT OR REPLACE INTO star_ratings VALUES (?, ?, ?, ?, ?)",
            [(beatmap_id, ruleset, mods, now, value) for mods, value in stars.items()],
        )

    def has_all_stars(self, beatmap_id: int, ruleset: str) -> bool:
        (count,) = self._plays.execute(
            "SELECT COUNT(*) FROM star_ratings WHERE beatmap_id = ? AND ruleset = ? AND fetched_at > ?",
            (beatmap_id, ruleset, int(time.time()) - STARS_TTL_SECONDS),
        ).fetchone()
        return count >= STAR_RULESETS[ruleset][1]

    def forget_stars(self, beatmap_id: int, ruleset: str) -> None:
        self._plays.execute(
            "DELETE FROM star_ratings WHERE beatmap_id = ? AND ruleset = ?",
            (beatmap_id, ruleset),
        )

    async def drop_outdated_stars(self) -> list[str]:
        """Compare a stored star rating of each ruleset with osu!, and forget those
        of the rulesets whose formula has changed."""
        outdated = []
        for ruleset in STAR_RULESETS:
            row = self._plays.execute(
                "SELECT beatmap_id, stars FROM star_ratings WHERE ruleset = ? AND mods = 'DT' ORDER BY RANDOM() LIMIT 1",
                (ruleset,),
            ).fetchone()
            if row is None:
                continue
            official = await self.patiently(
                self.official_stars, row[0], ruleset, ["DT"]
            )
            if abs(official - row[1]) > STARS_TOLERANCE:
                self._plays.execute(
                    "DELETE FROM star_ratings WHERE ruleset = ?", (ruleset,)
                )
                outdated.append(ruleset)
        return outdated

    async def favourites(
        self, user_id: int, ruleset: str, limit: int
    ) -> list[dict[str, Any]]:
        beatmapsets = await self._get(
            f"users/{int(user_id)}/beatmapsets/favourite", {"limit": limit}
        )
        results = []
        for beatmapset in beatmapsets:
            beatmaps = [
                {
                    "beatmap_id": beatmap["id"],
                    "stars": beatmap.get("difficulty_rating"),
                }
                for beatmap in beatmapset.get("beatmaps") or []
                if beatmap.get("mode") == ruleset
            ]
            if beatmaps:
                results.append(
                    {"beatmapset_id": beatmapset["id"], "beatmaps": beatmaps}
                )
        return results

    async def player(self, username: str) -> dict[str, Any]:
        user = await self._get(f"users/@{username}", {})
        return {**parse_player(user), "playmode": user["playmode"]}

    async def _get(self, path: str, params: Any, json: Any = None) -> Any:
        response = await self._request(path, params, json=json)
        if response.status_code == 401:
            response = await self._request(path, params, force=True, json=json)
        response.raise_for_status()
        return response.json()

    async def _request(
        self, path: str, params: Any, force: bool = False, json: Any = None
    ) -> httpx.Response:
        token = await self._access_token(force)
        return await self._send(
            "GET" if json is None else "POST",
            f"https://osu.ppy.sh/api/v2/{path}",
            params=params,
            json=json,
            headers={
                "Authorization": f"Bearer {token}",
                "x-api-version": OSU_API_VERSION,
            },
        )

    async def metadata_batch(self, beatmap_ids: Sequence[int]) -> list[dict[str, Any]]:
        """Metadata of up to `METADATA_BATCH_SIZE` maps, without the removed ones."""
        await self._let_visitors_pass()
        data = await self._get("beatmaps", [("ids[]", i) for i in beatmap_ids])
        store_songs(self._plays, [b["beatmapset"] for b in data["beatmaps"]])
        found = [parse_beatmap_metadata(beatmap) for beatmap in data["beatmaps"]]
        return [metadata for metadata in found if not metadata.get("deleted_at")]

    def songs_known_since(self, date: float) -> set[int]:
        return stored_sets(self._plays, date)

    async def update_disallowed_artists(self) -> None:
        response = await self.client.get(DISALLOWED_URL)
        response.raise_for_status()
        names = parse_disallowed(response.text)
        if not names:
            raise ValueError("no disallowed artists in the osu! wiki")
        store_disallowed(self._plays, names)

    async def _let_visitors_pass(self) -> None:
        """Leave the whole request rate to the star ratings someone is waiting for."""
        while self._waiting_stars:
            await asyncio.sleep(0.2)

    async def background_download(self, beatmap_id: int) -> bytes:
        """Download at a slow pace, waiting for osu! to be available if needed, but
        not forever for a map that osu! fails to serve."""
        errors = 0
        while True:
            limited = self._limited_recently()
            pace = SLOW_DOWNLOAD_SECONDS if limited else DOWNLOAD_SECONDS
            due = self._background_download_at + pace
            await asyncio.sleep(due - time.monotonic())
            await self._let_visitors_pass()
            self._background_download_at = time.monotonic()
            try:
                return await self.download(beatmap_id)
            except OsuUnavailableError as exc:
                if exc.status is not None and exc.status >= 500:
                    errors += 1
                    if errors >= DOWNLOAD_ATTEMPTS:
                        raise UnexpectedResponseError(
                            f"osu! answered {exc.status} for beatmap {beatmap_id}"
                        ) from exc
                await asyncio.sleep(exc.retry_after + 1)

    async def download(self, beatmap_id: int) -> bytes:
        response = await self._send(
            "GET",
            f"https://osu.ppy.sh/osu/{int(beatmap_id)}",
            headers={
                "User-Agent": "bobert-api/0.1 (+https://osu.ppy.sh)",
                "Accept": "text/plain,*/*;q=0.8",
            },
        )
        # A removed map is an empty file. Anything else, such as a page that blocks
        # downloads, says nothing about the map.
        if response.status_code not in (200, 404) or response.content[:1] == b"<":
            raise UnexpectedResponseError(
                f"osu! answered {response.status_code} for beatmap {beatmap_id}"
            )
        if response.status_code != 200 or not is_osu_file(response.content):
            raise BeatmapUnavailableError(f"beatmap {beatmap_id} is unavailable")
        return response.content


def parse_beatmap_metadata(beatmap: dict[str, Any]) -> dict[str, Any]:
    metadata = {
        key: json_data(value) for key, value in beatmap.items() if key != "beatmapset"
    }
    beatmapset = beatmap.get("beatmapset") or {}
    for key in (
        "artist",
        "artist_unicode",
        "title",
        "title_unicode",
        "creator",
        "source",
        "tags",
        "nsfw",
        "video",
        "storyboard",
        "favourite_count",
        "play_count",
        "ranked_date",
        "submitted_date",
    ):
        metadata[key] = json_data(beatmapset.get(key))
    if isinstance(metadata.get("ranked"), int):
        metadata["status"] = str(metadata["ranked"])
    owners = metadata.get("owners")
    if owners:
        metadata["owners"] = " ".join(str(owner["id"]) for owner in owners)
    return metadata


def parse_player(user: dict[str, Any]) -> dict[str, Any]:
    return {
        "user_id": user["id"],
        "username": user["username"],
        "avatar_url": user.get("avatar_url"),
    }


def parse_play(score: dict[str, Any]) -> dict[str, Any]:
    return {
        "beatmap_id": score["beatmap_id"],
        "pp": score.get("pp"),
        "accuracy": score["accuracy"],
        "rank": score["rank"],
        "stars": (score.get("beatmap") or {}).get("difficulty_rating"),
        "mods": [
            mod["acronym"] for mod in score.get("mods", []) if mod["acronym"] != "CL"
        ],
        "ended_at": score["ended_at"],
    }


def json_data(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: json_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_data(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    return value

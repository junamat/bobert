"""Searching from a .osu file sent by a visitor. It only ever stays in memory, until
the search is answered: neither the file nor anything made from it is stored."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

import httpx

from core.osu import RawBeatmap, is_osu_file, parse_beatmap, section_lines
from server.sync import STARS_URL

MAX_FILE_BYTES = 2 * 1024 * 1024
STARS_TIMEOUT_SECONDS = 15

log = logging.getLogger("uvicorn.error")


def main_bpm(timing: list[tuple[float, float]], end: float) -> float | None:
    """The tempo that lasts longest, like the one osu! shows."""
    lasting: dict[float, float] = defaultdict(float)
    for index, (start, beat_length) in enumerate(timing):
        start = 0 if index == 0 else start
        until = timing[index + 1][0] if index + 1 < len(timing) else end
        lasting[beat_length] += max(0, min(until, end) - start)
    if not lasting:
        return None
    return 60_000 / max(lasting, key=lasting.__getitem__)


def describe(content: bytes) -> dict[str, Any]:
    """Metadata of a file, with the names it has in the catalog."""
    beatmap: RawBeatmap | None = None
    if is_osu_file(content):
        beatmap = parse_beatmap(
            content, 0, max_hitobject_lines=16384, max_curve_points=32768
        )
    if beatmap is None:
        raise ValueError("could not parse a valid beatmap")
    values: dict[str, str] = {}
    timing = []
    for section, line in section_lines(content):
        if section in ("metadata", "difficulty"):
            key, _, value = line.partition(":")
            values[key.strip().lower()] = value.strip()
        elif section == "timingpoints":
            parts = line.split(",")
            if len(parts) > 1 and float(parts[1]) > 0:
                timing.append((float(parts[0]), float(parts[1])))

    def online_id(key: str) -> int | None:
        value = values.get(key, "")
        return int(value) if value.isdecimal() and 0 < int(value) < 2**31 else None

    start, end = min(beatmap.hit_objects.time), max(beatmap.hit_objects.end_time)
    return {
        "id": online_id("beatmapid"),
        "beatmapset_id": online_id("beatmapsetid"),
        "artist": values.get("artist") or None,
        "title": values.get("title") or None,
        "creator": values.get("creator") or None,
        "version": values.get("version") or None,
        # Old files have no approach rate of their own.
        "ar": beatmap.ar if "approachrate" in values else beatmap.od,
        "cs": beatmap.cs,
        "accuracy": beatmap.od,
        "drain": beatmap.hp_drain,
        "bpm": main_bpm(sorted(timing), end),
        "total_length": (end - start) / 1000,
    }


async def file_stars(client: httpx.AsyncClient, content: bytes) -> dict[str, float]:
    """Star ratings by mods, or none without the service that calculates them."""
    if not STARS_URL:
        return {}
    try:
        response = await client.post(
            f"{STARS_URL}/stars", content=content, timeout=STARS_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        return response.json()["stars"]
    except httpx.HTTPError as exc:
        log.warning("no star ratings for an uploaded file: %r", exc)
        return {}

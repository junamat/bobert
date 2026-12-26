"""Stats of whole catalogs with mods, to filter by them.

Everything but the star rating follows from the stats without mods, by the same rules
as `web/src/shared/mods.ts`. Star ratings are the stored official ones, and those not
stored yet are estimated from the maps that have them."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from server.osu import STAR_RULESETS

MODS = ("EZ", "HR", "HD", "DT", "HT", "FL")
EXCLUSIVE_MODS = ({"EZ", "HR"}, {"DT", "HT"})
MAX_LOADED = 6
RELOAD_SECONDS = 10 * 60
MIN_FITTED_MAPS = 100

Stats = dict[str, np.ndarray]


def parse_mods(value: str) -> list[str]:
    wanted = {value[start : start + 2] for start in range(0, len(value), 2)}
    if wanted - set(MODS) or any(pair <= wanted for pair in EXCLUSIVE_MODS):
        raise ValueError(f"unsupported mods {value}")
    return [mod for mod in MODS if mod in wanted]


def scale_stats(stats: Stats, mods: Collection[str], ruleset: str) -> Stats:
    """Stats with mods, but for the star rating."""
    rate = 1.5 if "DT" in mods else 0.75 if "HT" in mods else 1.0

    def scale(values: np.ndarray, hard_rock: float) -> np.ndarray:
        if "HR" in mods:
            return np.minimum(values * hard_rock, 10)
        return values * 0.5 if "EZ" in mods else values

    ar, od = scale(stats["ar"], 1.4), scale(stats["accuracy"], 1.4)
    if rate != 1:
        preempt = np.where(ar < 5, 1200 + 120 * (5 - ar), 1200 - 150 * (ar - 5)) / rate
        ar = np.where(
            preempt > 1200, 5 - (preempt - 1200) / 120, 5 + (1200 - preempt) / 150
        )
        if ruleset in ("osu", "taiko"):
            base, step = (80, 6) if ruleset == "osu" else (50, 3)
            od = (base - (base - step * od) / rate) / step
    return {
        **stats,
        "ar": ar,
        "cs": stats["cs"] if ruleset == "mania" else scale(stats["cs"], 1.3),
        "accuracy": od,
        "drain": scale(stats["drain"], 1.4),
        "bpm": stats["bpm"] * rate,
        "total_length": stats["total_length"] / rate,
    }


def _features(stats: Stats) -> np.ndarray:
    def log(values: np.ndarray, lowest: float) -> np.ndarray:
        return np.log(np.maximum(values, lowest))

    stars, ar = log(stats["difficulty_rating"], 0.1), stats["ar"]
    columns = [np.ones(len(ar)), stars, stars**2, ar, ar**2, stats["cs"]]
    columns += [stats["accuracy"], log(stats["bpm"], 1), log(stats["total_length"], 1)]
    return np.column_stack(columns).astype(np.float64)


def _lookup(ids: np.ndarray, known: np.ndarray, stars: np.ndarray) -> np.ndarray:
    found = np.full(len(ids), np.nan)
    if len(known):
        rows = np.searchsorted(known, ids).clip(max=len(known) - 1)
        matches = known[rows] == ids
        found[matches] = stars[rows[matches]]
    return found


@dataclass
class LoadedStars:
    loaded_at: float
    ids: np.ndarray
    stars: np.ndarray
    # Logarithm of the ratio to the star rating without mods, by `_features`.
    weights: np.ndarray | None = None
    limits: tuple[float, float] = (0.0, 0.0)
    indexed: np.ndarray | None = None

    def fit(self, ids: np.ndarray, stats: Stats) -> None:
        stars, base = _lookup(ids, self.ids, self.stars), stats["difficulty_rating"]
        features = _features(stats)
        usable = (stars > 0) & (base > 0) & np.isfinite(features).all(axis=1)
        if usable.sum() < MIN_FITTED_MAPS:
            return
        ratios = np.log(stars[usable] / base[usable])
        self.weights = np.linalg.lstsq(features[usable], ratios, rcond=None)[0]
        low, high = np.quantile(ratios, (0.01, 0.99))
        self.limits = (float(low), float(high))

    def values(self, ids: np.ndarray, stats: Stats) -> np.ndarray:
        stars = _lookup(ids, self.ids, self.stars)
        if self.weights is not None:
            unknown = np.isnan(stars)
            features = _features({key: value[unknown] for key, value in stats.items()})
            ratios = np.clip(features @ self.weights, *self.limits)
            stars[unknown] = stats["difficulty_rating"][unknown] * np.exp(ratios)
        return stars


class ModStars:
    def __init__(self, database: Path, ruleset: str):
        self.database = database
        self.ruleset = ruleset
        self._loaded: OrderedDict[str, LoadedStars] = OrderedDict()
        self._lock = threading.Lock()

    def _load(
        self, mods: str, indexed: tuple[np.ndarray, Stats], added: tuple | None
    ) -> LoadedStars:
        conn = sqlite3.connect(f"file:{self.database}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT beatmap_id, stars FROM star_ratings WHERE ruleset = ? AND mods = ?",
                (self.ruleset, mods),
            ).fetchall()
        finally:
            conn.close()
        ids = np.array([row[0] for row in rows], dtype=np.int64)
        order = np.argsort(ids)
        stars = np.array([row[1] for row in rows], dtype=np.float64)
        loaded = LoadedStars(time.monotonic(), ids[order], stars[order])
        sources = [source for source in (indexed, added) if source is not None]
        fitted = [np.isin(source_ids, loaded.ids) for source_ids, _ in sources]
        loaded.fit(
            np.concatenate([s[0][rows] for s, rows in zip(sources, fitted)]),
            {
                key: np.concatenate(
                    [s[1][key][rows] for s, rows in zip(sources, fitted)]
                )
                for key in indexed[1]
            },
        )
        loaded.indexed = loaded.values(*indexed)
        return loaded

    def get(
        self,
        mods: Collection[str],
        indexed: tuple[np.ndarray, Stats],
        added: tuple[np.ndarray, Stats] | None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Star ratings of the maps of the index, and of those added to it."""
        relevant = "".join(mod for mod in mods if mod in STAR_RULESETS[self.ruleset][0])
        if not relevant:
            return (
                indexed[1]["difficulty_rating"],
                None if added is None else added[1]["difficulty_rating"],
            )
        with self._lock:
            loaded = self._loaded.get(relevant)
            if loaded is None or time.monotonic() - loaded.loaded_at > RELOAD_SECONDS:
                loaded = self._load(relevant, indexed, added)
                self._loaded[relevant] = loaded
            self._loaded.move_to_end(relevant)
            while len(self._loaded) > MAX_LOADED:
                self._loaded.popitem(last=False)
        return loaded.indexed, None if added is None else loaded.values(*added)

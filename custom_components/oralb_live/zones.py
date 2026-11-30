"""Zone bookkeeping for the brushing zone estimator (pure Python)."""

from __future__ import annotations

import math
from typing import Any

from .zone_model import OUT_OF_MOUTH, ZONES_6, ZONES_16

TARGETS_6: dict[str, float] = {
    **{z: 22.5 for z in ZONES_6 if "front" not in z},
    "upper_front": 15.0,
    "lower_front": 15.0,
}
CAP_16 = 7.5
TARGET_16 = 7.0
TARGETS_16: dict[str, float] = {z: TARGET_16 for z in ZONES_16}
ALL_COVERED_EPSILON = 1e-6

_QUADRANTS = ("upper_right", "upper_left", "lower_right", "lower_left")
NEIGHBOURS_16: dict[str, tuple[str, ...]] = {z: () for z in ZONES_16}
for _q in _QUADRANTS:
    NEIGHBOURS_16[f"{_q}_outer"] = (f"{_q}_chewing",)
    NEIGHBOURS_16[f"{_q}_inner"] = (f"{_q}_chewing",)
    NEIGHBOURS_16[f"{_q}_chewing"] = (f"{_q}_inner", f"{_q}_outer")

WINDOW_HZ = 25.0

# Both-jaw display states: the two zones of a window that covers both jaws.
BOTH_JAW_16: dict[frozenset[str], str] = {
    frozenset((f"upper_{side}_outer", f"lower_{side}_outer")): f"{side}_outer_both"
    for side in ("right", "left", "front")
}
BOTH_JAW_6: dict[frozenset[str], str] = {
    frozenset((f"upper_{side}", f"lower_{side}")): f"{side}_both"
    for side in ("right", "left", "front")
}


def both_jaw_states(layout: str) -> list[str]:
    """Both-jaw display states of a layout."""
    pairs = BOTH_JAW_16 if layout == "16" else BOTH_JAW_6
    return list(pairs.values())


def _layout_info(layout: str) -> tuple[tuple[str, ...], dict[str, float]]:
    if layout == "6":
        return ZONES_6, TARGETS_6
    if layout == "16":
        return ZONES_16, TARGETS_16
    raise ValueError(f"unknown zone layout: {layout!r}")


def zone_coverage_pct(seconds: float, target: float) -> int:
    """Coverage of one zone, 0-100, floored and capped at the target."""
    if target <= 0:
        return 0
    return math.floor(min(max(seconds, 0.0), target) / target * 100 + 1e-9)


def zones_coverage_pct(
    zone_seconds: dict[str, float], targets: dict[str, float]
) -> dict[str, int]:
    return {
        z: zone_coverage_pct(zone_seconds.get(z, 0.0), t)
        for z, t in targets.items()
    }


def total_coverage_pct(
    zone_seconds: dict[str, float], targets: dict[str, float]
) -> int:
    """Mean of the per-zone percentages, floored."""
    if not targets:
        return 0
    pcts = zones_coverage_pct(zone_seconds, targets)
    return int(sum(pcts.values()) // len(pcts))


class ZoneAccumulator:
    """Accumulate brushing seconds per zone."""

    def __init__(self, layout: str) -> None:
        self._zones, self._targets = _layout_info(layout)
        self.layout = layout
        self._seconds: dict[str, float] = dict.fromkeys(self._zones, 0.0)
        self._high: dict[str, float] = dict.fromkeys(self._zones, 0.0)

    @property
    def zone_seconds(self) -> dict[str, float]:
        return dict(self._seconds)

    def reset(self) -> None:
        self._seconds = dict.fromkeys(self._zones, 0.0)
        self._high = dict.fromkeys(self._zones, 0.0)

    def _credit_time(self, zone: str, seconds: float) -> None:
        """Credit seconds to a zone; layout 16 caps it and overflows one level."""
        if zone not in self._seconds or seconds <= 0:
            return
        if self.layout != "16":
            self._seconds[zone] += seconds
            return
        credit = min(max(0.0, CAP_16 - self._seconds[zone]), seconds)
        self._seconds[zone] += credit
        surplus = seconds - credit
        for neighbour in NEIGHBOURS_16.get(zone, ()):
            if surplus <= 0:
                break
            take = min(max(0.0, CAP_16 - self._seconds[neighbour]), surplus)
            self._seconds[neighbour] += take
            surplus -= take

    def _credit(self, zone: str, seconds: float, high_pressure: bool) -> None:
        if zone not in self._seconds or seconds <= 0:
            return
        self._credit_time(zone, seconds)
        if high_pressure:
            self._high[zone] += seconds

    def _all_covered(self) -> bool:
        s = self._seconds
        eps = ALL_COVERED_EPSILON
        if self.layout == "6":
            return all(s[z] >= t - eps for z, t in self._targets.items())
        for q in _QUADRANTS:
            if s[f"{q}_outer"] + s[f"{q}_chewing"] + s[f"{q}_inner"] < 22.5 - eps:
                return False
        for jaw in ("upper", "lower"):
            if s[f"{jaw}_front_outer"] + s[f"{jaw}_front_inner"] < 15.0 - eps:
                return False
        return True

    def apply_window(
        self,
        weights: list[tuple[str, float]],
        seconds: float,
        high_pressure: bool,
    ) -> str:
        """Credit one window and return its raw display label."""
        valid = [(z, w) for z, w in weights if z in self._seconds]
        for zone, weight in valid:
            self._credit(zone, seconds * weight, high_pressure)
        if not valid:
            return OUT_OF_MOUTH
        if len(valid) == 2:
            both = BOTH_JAW_16 if self.layout == "16" else BOTH_JAW_6
            state = both.get(frozenset((valid[0][0], valid[1][0])))
            if state:
                return state
        return valid[0][0]

    def attributes(self) -> dict[str, Any]:
        return {
            "zone_layout": int(self.layout),
            "zone_seconds": {z: round(s, 1) for z, s in self._seconds.items()},
            "zone_coverage_pct": zones_coverage_pct(self._seconds, self._targets),
            "zone_target_seconds": dict(self._targets),
            "zone_high_pressure_seconds": {
                z: round(s, 1) for z, s in self._high.items()
            },
            "coverage_pct": total_coverage_pct(self._seconds, self._targets),
            "zone_all_covered": self._all_covered(),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "layout": self.layout,
            "zone_seconds": dict(self._seconds),
            "zone_high_pressure_seconds": dict(self._high),
        }

    def merge(self, snapshot: dict[str, Any]) -> None:
        """Add a snapshot of the same layout (a different layout is ignored).

        Layout 16 replays each incoming zone through the capped credit, in
        zone order; layout 6 and the high-pressure seconds are added as is.
        """
        if not isinstance(snapshot, dict) or snapshot.get("layout") != self.layout:
            return
        for key, target in (
            ("zone_seconds", self._seconds),
            ("zone_high_pressure_seconds", self._high),
        ):
            data = snapshot.get(key)
            if not isinstance(data, dict):
                continue
            capped = key == "zone_seconds" and self.layout == "16"
            for zone in self._zones:
                value = data.get(zone)
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                    or value < 0
                ):
                    continue
                if capped:
                    self._credit_time(zone, float(value))
                else:
                    target[zone] += float(value)

    @classmethod
    def from_snapshot(cls, snapshot: dict[str, Any]) -> ZoneAccumulator:
        acc = cls(str(snapshot.get("layout")))
        acc.merge(snapshot)
        return acc


class ZoneEstimator:
    """Collect FF0D samples into model windows (synchronous, no threading)."""

    def __init__(
        self,
        window: int,
        layout: str,
    ) -> None:
        _layout_info(layout)
        if window < 1:
            raise ValueError("window must be positive")
        self.window = window
        self.layout = layout
        self._buffer: list[tuple[int, ...]] = []

    @property
    def window_seconds(self) -> float:
        return self.window / WINDOW_HZ

    def clear(self) -> None:
        self._buffer = []

    def add_records(self, records: Any) -> list[tuple[int, ...]] | None:
        if len(records) < 2:
            return None
        r = records[1]
        self._buffer.append(
            (r.gyro_x, r.gyro_y, r.gyro_z, r.motion_x, r.motion_y, r.motion_z)
        )
        if len(self._buffer) < self.window:
            return None
        full, self._buffer = self._buffer, []
        return full

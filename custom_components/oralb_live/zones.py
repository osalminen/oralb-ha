"""Zone bookkeeping for the brushing zone estimator (pure Python)."""

from __future__ import annotations

from collections import deque
from typing import Any

from .zone_model import OUT_OF_MOUTH, ZONES_6, ZONES_16

TARGETS_6: dict[str, float] = {
    **{z: 22.5 for z in ZONES_6 if "front" not in z},
    "upper_front": 15.0,
    "lower_front": 15.0,
}
TARGETS_16: dict[str, float] = {z: 7.5 for z in ZONES_16}

WINDOW_HZ = 25.0
SMOOTHER_HISTORY = 3


def _layout_info(layout: str) -> tuple[tuple[str, ...], dict[str, float]]:
    if layout == "6":
        return ZONES_6, TARGETS_6
    if layout == "16":
        return ZONES_16, TARGETS_16
    raise ValueError(f"unknown zone layout: {layout!r}")


def zone_coverage_pct(seconds: float, target: float) -> int:
    """Coverage of one zone, 0-100, capped at the target."""
    if target <= 0:
        return 0
    return round(min(max(seconds, 0.0), target) / target * 100)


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
    total = sum(targets.values())
    if total <= 0:
        return 0
    got = sum(
        min(max(zone_seconds.get(z, 0.0), 0.0), t) for z, t in targets.items()
    )
    return round(got / total * 100)


class DisplaySmoother:
    """Display-only "2 of 3" smoothing of the shown zone (never used for credit)."""

    def __init__(self) -> None:
        self._history: deque[str] = deque(maxlen=SMOOTHER_HISTORY)
        self._shown: str | None = None

    def reset(self) -> None:
        self._history.clear()
        self._shown = None

    def push(self, label: str) -> str:
        self._history.append(label)
        if self._shown is None:
            self._shown = label
            return label
        counts: dict[str, int] = {}
        last_index: dict[str, int] = {}
        for i, entry in enumerate(self._history):
            if entry == self._shown:
                continue
            counts[entry] = counts.get(entry, 0) + 1
            last_index[entry] = i
        candidates = [e for e, n in counts.items() if n >= 2]
        if candidates:
            self._shown = max(candidates, key=lambda e: (counts[e], last_index[e]))
        return self._shown


class ZoneAccumulator:
    """Accumulate brushing seconds per zone."""

    def __init__(self, layout: str) -> None:
        self._zones, self._targets = _layout_info(layout)
        self.layout = layout
        self._smoother = DisplaySmoother()
        self._seconds: dict[str, float] = dict.fromkeys(self._zones, 0.0)
        self._high: dict[str, float] = dict.fromkeys(self._zones, 0.0)

    @property
    def zone_seconds(self) -> dict[str, float]:
        return dict(self._seconds)

    def reset(self) -> None:
        self._seconds = dict.fromkeys(self._zones, 0.0)
        self._high = dict.fromkeys(self._zones, 0.0)
        self._smoother.reset()

    def _credit(self, zone: str, seconds: float, high_pressure: bool) -> None:
        if zone not in self._seconds or seconds <= 0:
            return
        self._seconds[zone] += seconds
        if high_pressure:
            self._high[zone] += seconds

    def apply_window(
        self,
        weights: list[tuple[str, float]],
        seconds: float,
        high_pressure: bool,
    ) -> str:
        """Credit one window and return the display zone."""
        valid = [(z, w) for z, w in weights if z in self._seconds]
        for zone, weight in valid:
            self._credit(zone, seconds * weight, high_pressure)
        return self._smoother.push(valid[0][0] if valid else OUT_OF_MOUTH)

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
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "layout": self.layout,
            "zone_seconds": dict(self._seconds),
            "zone_high_pressure_seconds": dict(self._high),
        }

    def merge(self, snapshot: dict[str, Any]) -> None:
        if not isinstance(snapshot, dict) or snapshot.get("layout") != self.layout:
            return
        for key, target in (
            ("zone_seconds", self._seconds),
            ("zone_high_pressure_seconds", self._high),
        ):
            data = snapshot.get(key)
            if not isinstance(data, dict):
                continue
            for zone, value in data.items():
                if zone in target and isinstance(value, (int, float)):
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

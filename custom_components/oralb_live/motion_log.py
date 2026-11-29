"""FF0D motion-frame statistics and a local raw-frame JSONL recorder.

Pure Python (no Home Assistant imports) so it can be unit-tested directly.
"""

from __future__ import annotations

import json
import logging
import re
import statistics
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from .protocol import DashboardRecord

_LOGGER = logging.getLogger(__name__)

_MAX_TS_STEPS = 2048
_MAX_BUFFER_LINES = 5000
_FILE_RE = re.compile(r"^motion_\d{8}T\d{6}(_\d+)?\.jsonl$")


def _wrap_diff(a: int, b: int) -> int:
    """Return b - a as a signed uint16 wrap-aware difference."""
    diff = (b - a) & 0xFFFF
    return diff - 0x10000 if diff > 0x7FFF else diff


class MotionStats:
    """Rolling statistics about FF0D motion frames."""

    def __init__(self, now: float) -> None:
        self.reset(now)

    def reset(self, now: float) -> None:
        self._started = now
        self._frames = 0
        self._errors = 0
        self._first: float | None = None
        self._last: float | None = None
        self._max_gap = 0.0
        self._gaps_over = 0
        self._last_ts: int | None = None
        self._steps: deque[int] = deque(maxlen=_MAX_TS_STEPS)
        self._order = {"ascending": 0, "descending": 0, "equal": 0}

    def add(self, now: float, records: Sequence[DashboardRecord]) -> None:
        self._frames += 1
        if self._first is None:
            self._first = now
        if self._last is not None:
            gap = now - self._last
            self._max_gap = max(self._max_gap, gap)
            if gap > 0.1:
                self._gaps_over += 1
        self._last = now
        if not records:
            return
        ts = records[0].timestamp
        if self._last_ts is not None:
            self._steps.append(_wrap_diff(self._last_ts, ts))
        self._last_ts = ts
        if len(records) >= 2:
            diff = _wrap_diff(records[0].timestamp, records[1].timestamp)
            if diff > 0:
                self._order["ascending"] += 1
            elif diff < 0:
                self._order["descending"] += 1
            else:
                self._order["equal"] += 1

    def add_error(self, now: float) -> None:
        self._errors += 1

    def summary(self, now: float) -> dict[str, Any]:
        duration = (now - self._first) if self._first is not None else 0.0
        duration = max(duration, 0.0)
        return {
            "frames": self._frames,
            "errors": self._errors,
            "duration_s": round(duration, 3),
            "frames_per_s": round(self._frames / duration, 2) if duration > 0 else 0.0,
            "max_gap_s": round(self._max_gap, 3),
            "gaps_over_100ms": self._gaps_over,
            "ts_step_median": (
                statistics.median(self._steps) if self._steps else None
            ),
            "record_order": dict(self._order),
        }


class MotionRecorder:
    """Record raw FF0D frames of one brushing session to a JSONL file."""

    def __init__(
        self,
        directory: Path,
        *,
        max_files: int = 50,
        max_total_bytes: int = 50 * 1024 * 1024,
        max_file_bytes: int = 10 * 1024 * 1024,
    ) -> None:
        self._directory = Path(directory)
        self._max_files = max_files
        self._max_total_bytes = max_total_bytes
        self._max_file_bytes = max_file_bytes
        self._path: Path | None = None
        self._file: IO[str] | None = None
        self._pending: list[str] = []
        self._bytes = 0
        self._dropped = 0

    @property
    def active(self) -> bool:
        return self._file is not None

    @property
    def path(self) -> Path | None:
        return self._path

    # Loop side -----------------------------------------------------------

    def add_frame(
        self,
        t: float,
        payload: bytes,
        records: Sequence[DashboardRecord] | None,
    ) -> None:
        if not self.active:
            return
        entry: dict[str, Any] = {
            "type": "frame",
            "t": round(t, 4),
            "raw": bytes(payload).hex(),
        }
        if records is not None:
            entry["rec"] = [
                [
                    r.timestamp,
                    r.gyro_x,
                    r.gyro_y,
                    r.gyro_z,
                    r.motion_x,
                    r.motion_y,
                    r.motion_z,
                ]
                for r in records
            ]
        line = json.dumps(entry, separators=(",", ":"))
        size = len(line) + 1
        if (
            self._bytes + size > self._max_file_bytes
            or len(self._pending) >= _MAX_BUFFER_LINES
        ):
            self._dropped += 1
            return
        self._bytes += size
        self._pending.append(line)

    def take_pending(self) -> list[str]:
        lines, self._pending = self._pending, []
        return lines

    def pending_count(self) -> int:
        return len(self._pending)

    # Executor side -------------------------------------------------------

    def open_session(self, started: datetime, metadata: dict[str, Any]) -> Path:
        if self.active:
            self.close_session(self.take_pending(), {})
        self._directory.mkdir(parents=True, exist_ok=True)
        self._prune(
            None,
            max(self._max_files - 1, 0),
            max(self._max_total_bytes - self._max_file_bytes, 0),
        )
        stem = f"motion_{started.strftime('%Y%m%dT%H%M%S')}"
        handle: IO[str] | None = None
        path = self._directory / f"{stem}.jsonl"
        for counter in range(2, 1002):
            try:
                handle = open(path, "x", encoding="utf-8")  # noqa: SIM115
                break
            except FileExistsError:
                path = self._directory / f"{stem}_{counter}.jsonl"
        if handle is None:
            raise FileExistsError(f"no free motion log name for {stem}")
        meta = {
            "type": "meta",
            "version": 1,
            "started": started.isoformat(),
            **metadata,
        }
        line = json.dumps(meta, separators=(",", ":"))
        try:
            handle.write(line + "\n")
            handle.flush()
        except OSError:
            handle.close()
            raise
        self._path = path
        self._pending = []
        self._bytes = len(line) + 1
        self._dropped = 0
        self._file = handle
        return path

    def write_lines(self, lines: list[str]) -> None:
        if self._file is None:
            return
        try:
            if lines:
                self._file.write("".join(f"{line}\n" for line in lines))
                self._file.flush()
        except (OSError, ValueError) as err:
            _LOGGER.warning("Motion recording write failed: %s", err)
            self._abort()

    def close_session(self, lines: list[str], summary: dict[str, Any]) -> None:
        if self._file is None:
            return
        self.write_lines(lines)
        if self._file is None:  # write failed
            return
        end = {"type": "end", "dropped": self._dropped, **summary}
        try:
            self._file.write(json.dumps(end, separators=(",", ":")) + "\n")
        except (OSError, ValueError) as err:
            _LOGGER.warning("Motion recording write failed: %s", err)
        keep = self._path
        self._abort()
        self._prune(keep, self._max_files, self._max_total_bytes)

    # Internals -----------------------------------------------------------

    def _abort(self) -> None:
        handle, self._file = self._file, None
        self._path = None
        self._pending = []
        self._bytes = 0
        self._dropped = 0
        if handle is not None:
            try:
                handle.close()
            except OSError as err:
                _LOGGER.warning("Motion recording close failed: %s", err)

    def _prune(self, keep: Path | None, max_files: int, max_total: int) -> None:
        try:
            entries: list[tuple[str, Path, int]] = []
            for item in self._directory.iterdir():
                if not _FILE_RE.fullmatch(item.name) or item.is_symlink():
                    continue
                if not item.is_file():
                    continue
                entries.append((item.name, item, item.stat().st_size))
            entries.sort(key=lambda e: e[0])
            total = sum(e[2] for e in entries)
            count = len(entries)
            for _name, item, size in entries:
                if count <= max_files and total <= max_total:
                    break
                if keep is not None and item == keep:
                    continue
                try:
                    item.unlink()
                except OSError as err:
                    _LOGGER.warning("Motion log prune failed for %s: %s", item, err)
                    continue
                _LOGGER.debug("Pruned motion log %s", item)
                count -= 1
                total -= size
        except OSError as err:
            _LOGGER.warning("Motion log prune failed: %s", err)

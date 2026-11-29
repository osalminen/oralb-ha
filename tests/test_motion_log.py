"""Tests for the FF0D motion statistics and the JSONL recorder."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest
from datetime import datetime
from unittest import mock

BASE = pathlib.Path(__file__).parents[1] / "custom_components" / "oralb_live"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, BASE / filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


protocol = _load("oralb_live_protocol_motion_test", "protocol.py")
motion_log = _load("oralb_live_motion_log", "motion_log.py")


def payload(ts0: int, ts1: int) -> bytes:
    rec0 = ts0.to_bytes(2, "little") + bytes([1, 2, 3, 4, 5, 6])
    rec1 = ts1.to_bytes(2, "little") + bytes([1, 2, 3, 4, 5, 6])
    return rec0 + rec1 + b"\x00\x00" + b"\x10\x80"


def recs(ts0: int, ts1: int):
    return protocol.parse_comino_sensor_snapshot(payload(ts0, ts1))


class MotionStatsTests(unittest.TestCase):
    def test_empty(self) -> None:
        stats = motion_log.MotionStats(0.0)
        s = stats.summary(5.0)
        self.assertEqual(s["frames"], 0)
        self.assertEqual(s["duration_s"], 0)
        self.assertEqual(s["frames_per_s"], 0.0)
        self.assertIsNone(s["ts_step_median"])

    def test_rate_gap_order_median(self) -> None:
        stats = motion_log.MotionStats(0.0)
        stats.add(1.0, recs(100, 110))
        stats.add(1.05, recs(120, 130))
        stats.add(1.30, recs(140, 130))
        stats.add(1.35, recs(140, 140))
        stats.add_error(1.4)
        s = stats.summary(3.0)
        self.assertEqual(s["frames"], 4)
        self.assertEqual(s["errors"], 1)
        self.assertEqual(s["duration_s"], 2.0)
        self.assertEqual(s["frames_per_s"], 2.0)
        self.assertEqual(s["max_gap_s"], 0.25)
        self.assertEqual(s["gaps_over_100ms"], 1)
        self.assertEqual(s["ts_step_median"], 20)
        self.assertEqual(
            s["record_order"], {"ascending": 2, "descending": 1, "equal": 1}
        )

    def test_uint16_wrap(self) -> None:
        stats = motion_log.MotionStats(0.0)
        stats.add(1.0, recs(0xFFF0, 0xFFF8))
        stats.add(1.1, recs(0x0010, 0x0008))
        s = stats.summary(2.0)
        self.assertEqual(s["ts_step_median"], 0x20)
        self.assertEqual(
            s["record_order"], {"ascending": 1, "descending": 1, "equal": 0}
        )

    def test_steps_bounded_and_reset(self) -> None:
        stats = motion_log.MotionStats(0.0)
        for i in range(3000):
            stats.add(i * 0.01, recs(i, i + 1))
        self.assertEqual(len(stats._steps), 2048)
        stats.reset(50.0)
        self.assertEqual(stats.summary(51.0)["frames"], 0)


class MotionRecorderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = pathlib.Path(self._tmp.name) / "logs"
        self.started = datetime(2026, 1, 2, 3, 4, 5)

    def lines(self, path):
        return [json.loads(x) for x in path.read_text("utf-8").splitlines()]

    def test_session_roundtrip(self) -> None:
        rec = motion_log.MotionRecorder(self.dir)
        rec.add_frame(0.0, payload(1, 2), recs(1, 2))  # ignored: inactive
        self.assertEqual(rec.pending_count(), 0)
        path = rec.open_session(self.started, {"model": "x"})
        self.assertTrue(rec.active)
        self.assertEqual(path.name, "motion_20260102T030405.jsonl")
        rec.add_frame(1.23456, payload(1, 2), recs(1, 2))
        rec.add_frame(1.3, b"\x00", None)
        self.assertEqual(rec.pending_count(), 2)
        rec.close_session(rec.take_pending(), {"frames": 2})
        self.assertFalse(rec.active)
        self.assertIsNone(rec.path)
        out = self.lines(path)
        self.assertEqual(out[0]["type"], "meta")
        self.assertEqual(out[0]["version"], 1)
        self.assertEqual(out[0]["model"], "x")
        self.assertEqual(out[1]["raw"], payload(1, 2).hex())
        self.assertEqual(out[1]["t"], 1.2346)
        self.assertEqual(out[1]["rec"][0], [1, 1, 2, 3, 4, 5, 6])
        self.assertNotIn("rec", out[2])
        self.assertEqual(out[3], {"type": "end", "dropped": 0, "frames": 2})

    def test_name_collision(self) -> None:
        rec = motion_log.MotionRecorder(self.dir)
        p1 = rec.open_session(self.started, {})
        p2 = rec.open_session(self.started, {})  # closes first
        rec.close_session([], {})
        p3 = rec.open_session(self.started, {})
        self.assertEqual(p1.name, "motion_20260102T030405.jsonl")
        self.assertEqual(p2.name, "motion_20260102T030405_2.jsonl")
        self.assertEqual(p3.name, "motion_20260102T030405_3.jsonl")
        self.assertEqual(self.lines(p1)[-1]["type"], "end")

    def test_file_size_cap(self) -> None:
        rec = motion_log.MotionRecorder(self.dir, max_file_bytes=500)
        path = rec.open_session(self.started, {})
        for i in range(20):
            rec.add_frame(i, payload(i, i), recs(i, i))
        kept = rec.pending_count()
        self.assertTrue(0 < kept < 20)
        rec.close_session(rec.take_pending(), {})
        out = self.lines(path)
        self.assertEqual(out[-1]["dropped"], 20 - kept)
        self.assertLessEqual(path.stat().st_size, 600)

    def test_buffer_cap(self) -> None:
        rec = motion_log.MotionRecorder(self.dir)
        path = rec.open_session(self.started, {})
        for i in range(5003):
            rec.add_frame(0.0, b"\x00", None)
        self.assertEqual(rec.pending_count(), 5000)
        rec.close_session(rec.take_pending(), {})
        self.assertEqual(self.lines(path)[-1]["dropped"], 3)

    def _make(self, name: str, size: int = 10) -> pathlib.Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.dir / name
        p.write_bytes(b"x" * size)
        return p

    def test_prune_by_count(self) -> None:
        names = [f"motion_2025010{i}T000000.jsonl" for i in range(1, 6)]
        for n in names:
            self._make(n)
        notes = self._make("notes.txt")
        rec = motion_log.MotionRecorder(self.dir, max_files=3)
        path = rec.open_session(self.started, {})
        rec.close_session([], {})
        remaining = sorted(p.name for p in self.dir.glob("motion_*"))
        self.assertEqual(len(remaining), 3)
        self.assertIn(path.name, remaining)
        self.assertNotIn(names[0], remaining)
        self.assertTrue(notes.exists())

    def test_prune_by_bytes(self) -> None:
        for i in range(1, 5):
            self._make(f"motion_2025010{i}T000000.jsonl", 100)
        notes = self._make("notes.txt", 10000)
        rec = motion_log.MotionRecorder(self.dir, max_total_bytes=250)
        path = rec.open_session(self.started, {})
        rec.close_session([], {})
        remaining = sorted(p.name for p in self.dir.glob("motion_*"))
        self.assertIn(path.name, remaining)
        self.assertNotIn("motion_20250101T000000.jsonl", remaining)
        self.assertLessEqual(
            sum((self.dir / n).stat().st_size for n in remaining), 250
        )
        self.assertTrue(notes.exists())

    def test_prune_leaves_room_for_new_file(self) -> None:
        for i in range(1, 4):
            self._make(f"motion_2025010{i}T000000.jsonl")
        rec = motion_log.MotionRecorder(self.dir, max_files=3)
        rec.open_session(self.started, {})
        self.assertEqual(len(list(self.dir.glob("motion_*"))), 3)
        rec.close_session([], {})

    def test_existing_name_and_symlink_get_suffix(self) -> None:
        self._make("motion_20260102T030405.jsonl")
        target = self.dir / "elsewhere.txt"
        try:
            (self.dir / "motion_20260102T030405_2.jsonl").symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not permitted")
        rec = motion_log.MotionRecorder(self.dir)
        path = rec.open_session(self.started, {})
        self.assertEqual(path.name, "motion_20260102T030405_3.jsonl")
        self.assertFalse(target.exists())
        rec.close_session([], {})

    def test_write_on_closed_file_deactivates(self) -> None:
        rec = motion_log.MotionRecorder(self.dir)
        rec.open_session(self.started, {})
        rec._file.close()
        rec.write_lines(["x"])
        self.assertFalse(rec.active)
        rec.open_session(self.started, {})
        rec._file.close()
        rec.close_session(["x"], {})
        self.assertFalse(rec.active)

    def test_write_error_deactivates(self) -> None:
        rec = motion_log.MotionRecorder(self.dir)
        rec.open_session(self.started, {})
        rec.add_frame(0.0, b"\x00", None)
        with mock.patch.object(
            rec._file, "write", side_effect=OSError("disk full")
        ):
            rec.write_lines(rec.take_pending())
        self.assertFalse(rec.active)
        rec.close_session([], {})  # no-op, no raise
        rec.write_lines(["x"])


if __name__ == "__main__":
    unittest.main()

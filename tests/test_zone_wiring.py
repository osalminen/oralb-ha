"""Zone estimator wiring in the coordinator (fake model, no npz)."""

from __future__ import annotations

import asyncio
import importlib
import pathlib
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

COMPONENT_PATH = (
    pathlib.Path(__file__).parents[1] / "custom_components" / "oralb_live"
)
_PACKAGE = types.ModuleType("oralb_live")
_PACKAGE.__path__ = [str(COMPONENT_PATH)]
sys.modules.setdefault("oralb_live", _PACKAGE)

const = importlib.import_module("oralb_live.const")
coordinator = importlib.import_module("oralb_live.coordinator")
zone_model = importlib.import_module("oralb_live.zone_model")

ADDRESS = "AA:BB:CC:DD:EE:FF"
RUNNING = const.RUNNING_STATE


class FakeModel:
    window = 2
    layouts = {"6", "16"}

    def __init__(self, results=None, fail=False):
        self.results = list(results or [])
        self.fail = fail
        self.calls = []
        self.new_states = 0

    def new_state(self):
        self.new_states += 1
        return ("state", self.new_states)

    def zone_weights(self, layout, cls):
        return [("upper_right", 1.0)] if cls == 1 else [("lower_left", 1.0)]

    def predict(self, window, state):
        self.calls.append((list(window), state))
        if self.fail:
            raise RuntimeError("boom")
        cls = self.results.pop(0) if self.results else 1
        return cls, ("state", len(self.calls))


def _rec(i=0):
    r = types.SimpleNamespace(
        gyro_x=i, gyro_y=i, gyro_z=i, motion_x=i, motion_y=i, motion_z=i
    )
    return [r, r]


def _make(**kwargs):
    coordinator.async_dispatcher_send = lambda *a, **k: None
    hass = MagicMock()

    async def executor(func, *args):
        return func(*args)

    hass.async_add_executor_job = executor
    hass.async_create_background_task = lambda coro, name: asyncio.ensure_future(coro)
    return coordinator.OralBLiveCoordinator(
        hass, ADDRESS, "test", const.CONNECTION_MODE_LIVE, **kwargs
    )


def _ready(model=None, **kwargs):
    c = _make(zone_model_path="m.npz", **kwargs)
    c._install_zone_model(model or FakeModel())
    return c


async def _drain(c):
    while c._zone_worker is not None and not c._zone_worker.done():
        await asyncio.sleep(0)


def _feed(c, windows=1):
    for i in range(windows * c._zone_model.window):
        c._zone_feed(_rec(i))


def _running(c):
    c._begin_session(confirmed=True)
    c.data["state_raw"] = RUNNING
    c.data["mode_raw"] = 1
    c.data["mode"] = "daily_clean"


class ZoneOffTests(unittest.IsolatedAsyncioTestCase):
    async def test_feature_off(self) -> None:
        c = _make()
        self.assertEqual(c._zone_status, "off")
        self.assertFalse(c._position_tracking)
        c._begin_session()
        c._zone_feed(_rec())
        for key in ("brushing_zone", "zone_live", "zone_status", "last_session_zones"):
            self.assertNotIn(key, c.data)

    async def test_path_enables_subscription(self) -> None:
        self.assertTrue(_make(zone_model_path="m.npz")._position_tracking)


class ZoneLoadTests(unittest.IsolatedAsyncioTestCase):
    async def _load(self, c):
        with self.assertLogs(coordinator._LOGGER, "WARNING") as logs:
            await c._async_load_zone_model()
        return logs.output

    async def test_missing_file_errors_with_one_warning(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            c = _make(zone_model_path="missing.npz")
            c.hass.config.path = lambda name: str(pathlib.Path(d) / name)
            out = await self._load(c)
        self.assertEqual(c._zone_status, "error")
        self.assertEqual(len(out), 1)
        self.assertIn("Zone model not loaded", out[0])
        self.assertEqual(c.data["zone_status"], "error")

    async def test_outside_config_dir_errors(self) -> None:
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as e:
            outside = pathlib.Path(e) / "m.npz"
            outside.write_bytes(b"x")
            c = _make(zone_model_path=str(outside))
            c.hass.config.path = lambda name: str(pathlib.Path(d) / name)
            out = await self._load(c)
        self.assertEqual(c._zone_status, "error")
        self.assertIn("outside", out[0])

    async def test_layout_missing_and_load_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "m.npz").write_bytes(b"x")
            c = _make(zone_model_path="m.npz")
            c.hass.config.path = lambda name: str(pathlib.Path(d) / name)
            model = FakeModel()
            model.layouts = {"16"}
            with patch.object(coordinator, "load_zone_model", return_value=model):
                out = await self._load(c)
            self.assertIn("layout 6", out[0])
            self.assertEqual(c._zone_status, "error")
            c2 = _make(zone_model_path="m.npz")
            c2.hass.config.path = lambda name: str(pathlib.Path(d) / name)
            with patch.object(
                coordinator,
                "load_zone_model",
                side_effect=zone_model.ZoneModelError("bad file"),
            ):
                out = await self._load(c2)
            self.assertIn("bad file", out[0])
            self.assertEqual(c2._zone_status, "error")

    async def test_success_ready(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "m.npz").write_bytes(b"x")
            c = _make(zone_model_path="m.npz")
            c.hass.config.path = lambda name: str(pathlib.Path(d) / name)
            with patch.object(coordinator, "load_zone_model", return_value=FakeModel()):
                await c._async_load_zone_model()
        self.assertEqual(c._zone_status, "ready")
        self.assertEqual(c.data["zone_status"], "ready")
        self.assertIsNone(c.data["brushing_zone"])


class ZoneRobustnessTests(unittest.IsolatedAsyncioTestCase):
    async def test_unexpected_load_exception_sets_error(self) -> None:
        c = _make(zone_model_path="m.npz")
        with patch.object(
            c, "_load_zone_model_blocking", side_effect=RuntimeError("loop")
        ), self.assertLogs(coordinator._LOGGER, "WARNING") as logs:
            await c._async_load_zone_model()
        self.assertEqual(c._zone_status, "error")
        self.assertEqual(len(logs.output), 1)
        self.assertNotIn("Traceback", logs.output[0])

    async def test_stop_cancels_zone_tasks(self) -> None:
        c = _ready()
        load = asyncio.ensure_future(asyncio.sleep(60))
        worker = asyncio.ensure_future(asyncio.sleep(60))
        c._zone_tasks.add(load)
        c._zone_worker = worker
        with patch.object(c, "_async_motion_shutdown", new=MagicMock(
            side_effect=lambda: asyncio.sleep(0)
        )):
            try:
                await c.async_stop()
            except Exception:  # noqa: BLE001 - only the cancels matter here
                pass
        await asyncio.sleep(0)
        self.assertTrue(load.cancelled())
        self.assertTrue(worker.cancelled())

    async def test_feature_off_never_loads(self) -> None:
        c = _make()
        with patch.object(coordinator, "load_zone_model") as loader:
            c._zone_feed(_rec())
            c._begin_session()
        loader.assert_not_called()
        self.assertIsNone(c._zone_model)
        self.assertEqual(c._zone_tasks, set())


class ZoneFeedTests(unittest.IsolatedAsyncioTestCase):
    async def test_credit_when_running(self) -> None:
        c = _ready(FakeModel([1, 2]))
        _running(c)
        with patch.object(c, "_push") as push:
            _feed(c, 2)
            await _drain(c)
        self.assertEqual(c.data["brushing_zone"], "upper_right")  # display lags
        live = c.data["zone_live"]
        self.assertEqual(live["zone_schema"], 1)
        self.assertEqual(live["estimator"], "model")
        self.assertAlmostEqual(live["zone_seconds"]["upper_right"], 0.1)
        self.assertEqual(push.call_count, 2)
        self.assertEqual(len(c._zone_model.calls), 2)

    async def test_no_credit_when_not_running_or_no_session_or_tongue(self) -> None:
        for setup in ("no_session", "paused", "tongue"):
            c = _ready()
            if setup != "no_session":
                _running(c)
            if setup == "paused":
                c.data["state_raw"] = 4
            if setup == "tongue":
                c.data["mode_raw"] = 6
                c.data["mode"] = "tongue_clean"
            _feed(c)
            await _drain(c)
            self.assertIsNone(c.data["brushing_zone"], setup)
            self.assertEqual(
                sum(c.data["zone_live"]["zone_seconds"].values()), 0, setup
            )

    async def test_push_only_on_change(self) -> None:
        c = _ready()
        with patch.object(c, "_push") as push:
            _feed(c, 2)  # no session: nothing changes
            await _drain(c)
        push.assert_not_called()

    async def test_high_pressure_credited(self) -> None:
        c = _ready()
        _running(c)
        c.data["pressure"] = "high"
        _feed(c)
        await _drain(c)
        self.assertGreater(
            c.data["zone_live"]["zone_high_pressure_seconds"]["upper_right"], 0
        )

    async def test_queue_overflow_drops_oldest_and_resets_carry(self) -> None:
        c = _ready()
        c.hass.async_create_background_task = lambda coro, name: (
            coro.close() or MagicMock(done=lambda: False)
        )
        _feed(c, 6)
        self.assertEqual(len(c._zone_queue), 4)
        self.assertTrue(c._zone_reset_carry)
        self.assertEqual(c._zone_queue[0][0][0], 4)  # windows 0 and 1 dropped

    async def test_predict_exception_sets_error(self) -> None:
        c = _ready(FakeModel(fail=True))
        _running(c)
        with self.assertLogs(coordinator._LOGGER, "WARNING") as logs:
            _feed(c, 3)
            await _drain(c)
        self.assertEqual(c._zone_status, "error")
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(c.data["zone_status"], "error")
        c._zone_feed(_rec())  # ignored once in error

    async def test_feed_never_raises(self) -> None:
        c = _ready()
        c._zone_estimator = MagicMock(add_records=MagicMock(side_effect=ValueError))
        c._zone_feed(_rec())


class ZoneLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def _credited(self):
        c = _ready()
        _running(c)
        _feed(c)
        await _drain(c)
        return c

    async def test_begin_session_resets(self) -> None:
        c = await self._credited()
        c._session_active = False
        c._begin_session(confirmed=True)
        self.assertEqual(sum(c.data["zone_live"]["zone_seconds"].values()), 0)
        self.assertIsNone(c.data["brushing_zone"])
        self.assertGreater(c._zone_model.new_states, 1)

    async def test_pending_snapshot_merge_and_finalize(self) -> None:
        c = await self._credited()
        c._session_start = coordinator.dt_util.utcnow()
        c._session_max_time = 30
        pending = coordinator._PendingSession(
            face_generation=0,
            start=c._session_start,
            duration=30,
            mode="daily_clean",
            sectors=set(),
            high_pressure=0,
            low_pressure=0,
            high_pressure_time=0.0,
            low_pressure_time=0.0,
            pressure_samples=0,
            pressure_force_total=0,
            pressure_force_samples=0,
            pressure_force_max=None,
            target_duration=120,
            source=None,
            duration_source="timer",
            zone_snapshot=c._zone_take_snapshot(),
        )
        self.assertEqual(pending.zone_snapshot["zone_seconds"]["upper_right"], 0.08)
        self.assertEqual(c._zone_acc.zone_seconds["upper_right"], 0)
        # resume: no reset, then merge returns the seconds
        c._pending_session = pending
        c._session_active = False
        c._begin_session()
        c._merge_pending_session(31)
        self.assertEqual(c._zone_acc.zone_seconds["upper_right"], 0.08)
        # finalize writes last_session_zones
        c._pending_session = pending
        c._finalize_pending_session()
        last = c.data["last_session_zones"]
        self.assertEqual(last["zone_source"], "model")
        self.assertEqual(last["zone_seconds"]["upper_right"], 0.1)

    async def test_finalize_without_zone_seconds_removes_stale_key(self) -> None:
        c = _ready()
        c.data["last_session_zones"] = {"keep": 1}
        _running(c)
        c._session_start = coordinator.dt_util.utcnow()
        c._pending_session = coordinator._PendingSession(
            face_generation=0,
            start=c._session_start,
            duration=30,
            mode="daily_clean",
            sectors=set(),
            high_pressure=0,
            low_pressure=0,
            high_pressure_time=0.0,
            low_pressure_time=0.0,
            pressure_samples=0,
            pressure_force_total=0,
            pressure_force_samples=0,
            pressure_force_max=None,
            target_duration=120,
            source=None,
            duration_source="timer",
            zone_snapshot=c._zone_take_snapshot(),
        )
        self.assertTrue(c._finalize_pending_session())
        self.assertNotIn("last_session_zones", c.data)

    async def test_resume_finalized_session_merges_snapshot_once(self) -> None:
        c = await self._credited()
        snap = c._zone_take_snapshot()
        recent = coordinator._PendingSession(
            face_generation=0,
            start=coordinator.dt_util.utcnow(),
            duration=30,
            mode="daily_clean",
            sectors=set(),
            high_pressure=0,
            low_pressure=0,
            high_pressure_time=0.0,
            low_pressure_time=0.0,
            pressure_samples=0,
            pressure_force_total=0,
            pressure_force_samples=0,
            pressure_force_max=None,
            target_duration=120,
            source=None,
            duration_source="timer",
            counted=True,
            zone_snapshot=snap,
        )
        c._resume_finalized_session(recent, 31)
        self.assertEqual(c._zone_acc.zone_seconds["upper_right"], 0.08)
        c._resume_finalized_session(recent, 32)
        self.assertEqual(c._zone_acc.zone_seconds["upper_right"], 0.08)

    async def test_stale_prediction_dropped_after_reset(self) -> None:
        c = _ready()
        _running(c)
        gate = asyncio.Event()

        async def executor(func, *args):
            await gate.wait()
            return func(*args)

        c.hass.async_add_executor_job = executor
        _feed(c)
        await asyncio.sleep(0)
        c._zone_reset_session()
        state_before = c._zone_state
        gate.set()
        await _drain(c)
        self.assertEqual(sum(c.data["zone_live"]["zone_seconds"].values()), 0)
        self.assertEqual(c._zone_state, state_before)

    async def test_ff29_leaves_last_session_zones(self) -> None:
        source = (COMPONENT_PATH / "coordinator.py").read_text(encoding="utf-8")
        # The FF29 session-record path never writes last_session_zones; the
        # only writer is _finalize_pending_session.
        start = source.index("def _finalize_pending_session")
        end = source.index("\n    def ", start + 10)
        self.assertEqual(
            source.count("last_session_zones"),
            source[start:end].count("last_session_zones"),
        )


if __name__ == "__main__":
    unittest.main()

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
zone_runtime = importlib.import_module("oralb_live.zone_runtime")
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

    def set_front_weight(self, enabled):
        self.front_weight = enabled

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
    c._zones.install_model(model or FakeModel())
    return c


async def _drain(c):
    while c._zones.worker is not None and not c._zones.worker.done():
        await asyncio.sleep(0)


def _feed(c, windows=1):
    for i in range(windows * c._zones.model.window):
        c._zones.feed(_rec(i))


def _running(c):
    c._begin_session(confirmed=True)
    c.data["state_raw"] = RUNNING
    c.data["mode_raw"] = 1
    c.data["mode"] = "daily_clean"


class ZoneOffTests(unittest.IsolatedAsyncioTestCase):
    async def test_feature_off(self) -> None:
        c = _make()
        self.assertEqual(c._zones.status, "off")
        self.assertFalse(c._position_tracking)
        c._begin_session()
        c._zones.feed(_rec())
        for key in ("brushing_zone", "zone_live", "zone_status", "last_session_zones"):
            self.assertNotIn(key, c.data)

    async def test_path_enables_subscription(self) -> None:
        self.assertTrue(_make(zone_model_path="m.npz")._position_tracking)


class ZoneFrontWeightTests(unittest.IsolatedAsyncioTestCase):
    async def test_default_off_does_not_touch_model(self) -> None:
        c = _make(zone_model_path="m.npz")
        self.assertFalse(c._zones.front_weight)
        model = FakeModel()
        model.set_front_weight = MagicMock()
        c._zones.install_model(model)
        model.set_front_weight.assert_not_called()

    async def test_enabled_reaches_installed_model(self) -> None:
        c = _make(zone_model_path="m.npz", zone_front_weight=True)
        self.assertTrue(c._zones.front_weight)
        model = FakeModel()
        model.set_front_weight = MagicMock()
        c._zones.install_model(model)
        model.set_front_weight.assert_called_once_with(True)

    async def test_enabled_on_loaded_model(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "m.npz").write_bytes(b"x")
            c = _make(zone_model_path="m.npz", zone_front_weight=True)
            c.hass.config.path = lambda name: str(pathlib.Path(d) / name)
            model = FakeModel()
            model.set_front_weight = MagicMock()
            with patch.object(zone_runtime, "load_zone_model", return_value=model):
                await c._zones.async_load_model()
        model.set_front_weight.assert_called_once_with(True)
        self.assertEqual(c._zones.status, "ready")


class ZoneLoadTests(unittest.IsolatedAsyncioTestCase):
    async def _load(self, c):
        with self.assertLogs(coordinator._LOGGER, "WARNING") as logs:
            await c._zones.async_load_model()
        return logs.output

    async def test_missing_file_errors_with_one_warning(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            c = _make(zone_model_path="missing.npz")
            c.hass.config.path = lambda name: str(pathlib.Path(d) / name)
            out = await self._load(c)
        self.assertEqual(c._zones.status, "error")
        self.assertEqual(len(out), 1)
        self.assertIn("Zone model not loaded", out[0])
        self.assertNotIn(d, out[0])
        self.assertNotIn("missing.npz", out[0])
        self.assertEqual(c.data["zone_status"], "error")

    async def test_outside_config_dir_errors(self) -> None:
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as e:
            outside = pathlib.Path(e) / "m.npz"
            outside.write_bytes(b"x")
            c = _make(zone_model_path=str(outside))
            c.hass.config.path = lambda name: str(pathlib.Path(d) / name)
            out = await self._load(c)
        self.assertEqual(c._zones.status, "error")
        self.assertIn("outside", out[0])

    async def test_layout_missing_and_load_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "m.npz").write_bytes(b"x")
            c = _make(zone_model_path="m.npz")
            c.hass.config.path = lambda name: str(pathlib.Path(d) / name)
            model = FakeModel()
            model.layouts = {"16"}
            with patch.object(zone_runtime, "load_zone_model", return_value=model):
                out = await self._load(c)
            self.assertIn("layout 6", out[0])
            self.assertEqual(c._zones.status, "error")
            c2 = _make(zone_model_path="m.npz")
            c2.hass.config.path = lambda name: str(pathlib.Path(d) / name)
            with patch.object(
                zone_runtime,
                "load_zone_model",
                side_effect=zone_model.ZoneModelError("bad file"),
            ):
                out = await self._load(c2)
            self.assertIn("bad file", out[0])
            self.assertEqual(c2._zones.status, "error")

    async def test_success_ready(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "m.npz").write_bytes(b"x")
            c = _make(zone_model_path="m.npz")
            c.hass.config.path = lambda name: str(pathlib.Path(d) / name)
            with patch.object(zone_runtime, "load_zone_model", return_value=FakeModel()):
                await c._zones.async_load_model()
        self.assertEqual(c._zones.status, "ready")
        self.assertEqual(c.data["zone_status"], "ready")
        self.assertIsNone(c.data["brushing_zone"])


class ZoneRobustnessTests(unittest.IsolatedAsyncioTestCase):
    async def test_unexpected_load_exception_sets_error(self) -> None:
        c = _make(zone_model_path="m.npz")
        with patch.object(
            c._zones, "load_model_blocking", side_effect=RuntimeError("loop")
        ), self.assertLogs(coordinator._LOGGER, "WARNING") as logs:
            await c._zones.async_load_model()
        self.assertEqual(c._zones.status, "error")
        self.assertEqual(len(logs.output), 1)
        self.assertNotIn("Traceback", logs.output[0])

    async def test_stop_cancels_zone_tasks(self) -> None:
        c = _ready()
        load = asyncio.ensure_future(asyncio.sleep(60))
        worker = asyncio.ensure_future(asyncio.sleep(60))
        c._zones.tasks.add(load)
        c._zones.worker = worker
        with patch.object(c._motion, "async_shutdown", new=MagicMock(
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
        with patch.object(zone_runtime, "load_zone_model") as loader:
            c._zones.feed(_rec())
            c._begin_session()
        loader.assert_not_called()
        self.assertIsNone(c._zones.model)
        self.assertEqual(c._zones.tasks, set())


class ZoneFeedTests(unittest.IsolatedAsyncioTestCase):
    async def test_credit_when_running(self) -> None:
        c = _ready(FakeModel([1, 2]))
        _running(c)
        nominal = c._zones.estimator.window_seconds
        clock = [10.0]
        with patch.object(c, "_push") as push, patch.object(
            zone_runtime.time, "monotonic", lambda: clock[0]
        ):
            _feed(c)
            clock[0] += nominal
            _feed(c)
            await _drain(c)
        self.assertEqual(c.data["brushing_zone"], "lower_left")  # raw label of the latest window
        live = c.data["zone_live"]
        self.assertEqual(live["zone_schema"], 1)
        self.assertEqual(live["estimator"], "model")
        self.assertAlmostEqual(live["zone_seconds"]["upper_right"], nominal, places=1)
        self.assertEqual(push.call_count, 2)
        self.assertEqual(len(c._zones.model.calls), 2)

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
            expected = zone_model.OUT_OF_MOUTH if setup == "tongue" else None
            self.assertEqual(c.data["brushing_zone"], expected, setup)
            self.assertEqual(
                sum(c.data["zone_live"]["zone_seconds"].values()), 0, setup
            )

    async def test_paused_keeps_last_label_without_credit(self) -> None:
        c = _ready(FakeModel([1, 2]))
        _running(c)
        _feed(c)
        await _drain(c)
        label = c.data["brushing_zone"]
        self.assertIsNotNone(label)
        before = sum(c.data["zone_live"]["zone_seconds"].values())
        c.data["state_raw"] = 4
        _feed(c)
        await _drain(c)
        self.assertEqual(c.data["brushing_zone"], label)
        self.assertEqual(sum(c.data["zone_live"]["zone_seconds"].values()), before)

    async def test_tongue_mode_shows_out_of_mouth_then_session_end_clears(self) -> None:
        c = _ready()
        _running(c)
        c.data["mode"] = "tongue_clean"
        _feed(c)
        await _drain(c)
        self.assertEqual(c.data["brushing_zone"], zone_model.OUT_OF_MOUTH)
        c._zones.reset_session()
        self.assertIsNone(c.data["brushing_zone"])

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
        self.assertEqual(len(c._zones.queue), 4)
        self.assertTrue(c._zones.reset_carry)
        self.assertEqual(c._zones.queue[0][0][0][0], 4)  # windows 0 and 1 dropped

    async def test_predict_exception_sets_error(self) -> None:
        c = _ready(FakeModel(fail=True))
        _running(c)
        with self.assertLogs(coordinator._LOGGER, "WARNING") as logs:
            _feed(c, 3)
            await _drain(c)
        self.assertEqual(c._zones.status, "error")
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(c.data["zone_status"], "error")
        c._zones.feed(_rec())  # ignored once in error

    async def test_predict_error_recovers_on_new_session(self) -> None:
        model = FakeModel(fail=True)
        c = _ready(model)
        _running(c)
        with self.assertLogs(coordinator._LOGGER, "WARNING") as logs:
            _feed(c, 3)
            await _drain(c)
        self.assertEqual(c._zones.status, "error")
        self.assertEqual(len(logs.output), 1)
        model.fail = False
        c._zones.reset_session()
        self.assertEqual(c._zones.status, "ready")
        self.assertEqual(c.data["zone_status"], "ready")
        calls = len(model.calls)
        _feed(c)
        await _drain(c)
        self.assertEqual(len(model.calls), calls + 1)
        self.assertEqual(c._zones.status, "ready")

    async def test_load_error_stays_after_new_session(self) -> None:
        c = _make(zone_model_path="m.npz")
        with self.assertLogs(coordinator._LOGGER, "WARNING") as logs:
            c._zones.fail("bad file")
            c._zones.fail("bad file")
        self.assertEqual(len(logs.output), 1)
        c._zones.acc = coordinator.ZoneAccumulator("6")
        c._zones.model = FakeModel()
        c._zones.reset_session()
        self.assertEqual(c._zones.status, "error")

    async def test_feed_never_raises(self) -> None:
        c = _ready()
        c._zones.estimator = MagicMock(add_records=MagicMock(side_effect=ValueError))
        c._zones.feed(_rec())


class ZoneCreditTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.now = [100.0]
        patcher = patch.object(zone_runtime.time, "monotonic", lambda: self.now[0])
        patcher.start()
        self.addCleanup(patcher.stop)

    def _at(self, c, t):
        self.now[0] = t
        _feed(c)

    @staticmethod
    def _total(c):
        return sum(c.data["zone_live"]["zone_seconds"].values())

    async def _run(self, c, times):
        for t in times:
            self._at(c, t)
            await _drain(c)

    async def test_normal_cadence_credits_interval(self) -> None:
        c = _ready()
        _running(c)
        await self._run(c, [0.0, 1.05, 2.1])
        # first window nominal, then two measured intervals
        self.assertAlmostEqual(self._total(c), c._zones.estimator.window_seconds + 2.1, places=1)

    async def test_first_window_credits_nominal(self) -> None:
        c = _ready()
        _running(c)
        await self._run(c, [50.0])
        self.assertAlmostEqual(self._total(c), c._zones.estimator.window_seconds, places=1)

    async def test_short_gap_credited_long_gap_not(self) -> None:
        c = _ready()
        _running(c)
        await self._run(c, [0.0])
        base = self._total(c)
        await self._run(c, [1.5])
        self.assertAlmostEqual(self._total(c) - base, 1.5, places=2)
        await self._run(c, [7.5])  # 6 s gap
        self.assertAlmostEqual(self._total(c) - base, 1.5, places=2)
        await self._run(c, [8.5])
        self.assertAlmostEqual(self._total(c) - base, 2.5, places=2)

    async def test_pause_resume_credits_nothing_until_second_window(self) -> None:
        c = _ready()
        _running(c)
        await self._run(c, [0.0, 1.0])
        before = self._total(c)
        c.data["state_raw"] = 4
        await self._run(c, [2.0, 3.0])
        self.assertAlmostEqual(self._total(c), before, places=3)
        c.data["state_raw"] = RUNNING
        await self._run(c, [4.0])  # first window after resume
        self.assertAlmostEqual(self._total(c), before, places=3)
        await self._run(c, [5.0])
        self.assertAlmostEqual(self._total(c), before + 1.0, places=3)

    async def test_tongue_mode_credits_nothing(self) -> None:
        c = _ready()
        _running(c)
        c.data["mode"] = "tongue_clean"
        await self._run(c, [0.0, 1.0, 2.0])
        self.assertEqual(self._total(c), 0)

    async def test_executor_latency_does_not_change_credit(self) -> None:
        c = _ready()
        _running(c)
        for t in (0.0, 1.0, 2.0, 3.0):  # fed before any result is applied
            self._at(c, t)
        self.now[0] = 60.0
        await _drain(c)
        self.assertAlmostEqual(self._total(c), c._zones.estimator.window_seconds + 3.0, places=1)

    async def test_stamped_gate_used_for_credit(self) -> None:
        c = _ready()
        _running(c)
        await self._run(c, [0.0])
        before = self._total(c)
        self._at(c, 1.0)
        c.data["state_raw"] = 4  # paused before the result is applied
        await _drain(c)
        self.assertAlmostEqual(self._total(c), before + 1.0, places=3)

    async def test_session_reset_clears_previous_stamp(self) -> None:
        c = _ready()
        _running(c)
        await self._run(c, [0.0])
        self.assertIsNotNone(c._zones.last_stamp)
        c._zones.reset_session()
        self.assertIsNone(c._zones.last_stamp)
        self.assertFalse(c._zones.last_running)
        _running(c)
        await self._run(c, [3.0])
        self.assertAlmostEqual(self._total(c), c._zones.estimator.window_seconds, places=1)

    async def test_overflow_keeps_previous_stamp(self) -> None:
        c = _ready()
        _running(c)
        c.hass.async_create_background_task = lambda coro, name: (
            coro.close() or MagicMock(done=lambda: False)
        )
        for t in range(6):
            self._at(c, float(t))
        self.assertEqual(c._zones.last_stamp, 5.0)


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
        self.assertGreater(c._zones.model.new_states, 1)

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
            zone_snapshot=c._zones.take_snapshot(),
        )
        self.assertEqual(pending.zone_snapshot["zone_seconds"]["upper_right"], 0.08)
        self.assertEqual(c._zones.acc.zone_seconds["upper_right"], 0)
        # resume: no reset, then merge returns the seconds
        c._pending_session = pending
        c._session_active = False
        c._begin_session()
        c._merge_pending_session(31)
        self.assertEqual(c._zones.acc.zone_seconds["upper_right"], 0.08)
        # finalize writes last_session_zones
        c._pending_session = pending
        c._finalize_pending_session()
        last = c.data["last_session_zones"]
        self.assertEqual(last["zone_source"], "model")
        self.assertEqual(last["zone_seconds"]["upper_right"], 0.1)

    async def test_finalize_without_zone_seconds_keeps_zone_keys(self) -> None:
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
            zone_snapshot=c._zones.take_snapshot(),
        )
        self.assertTrue(c._finalize_pending_session())
        last = c.data["last_session_zones"]
        self.assertEqual(last["zone_source"], "model")
        self.assertIn("zone_layout", last)
        self.assertEqual(sum(last["zone_seconds"].values()), 0.0)
        self.assertEqual(last["coverage_pct"], 0)

    async def test_finalize_without_zone_seconds_without_zone_snapshot_removes_stale_key(self) -> None:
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
            zone_snapshot=None,
        )
        self.assertTrue(c._finalize_pending_session())
        self.assertNotIn("last_session_zones", c.data)

    async def test_finalize_with_zones_off_removes_stale_last_session_zones(self) -> None:
        c = _make()
        self.assertIsNone(c._zones.acc)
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
            zone_snapshot=None,
        )
        self.assertTrue(c._finalize_pending_session())
        self.assertNotIn("last_session_zones", c.data)

    async def test_resume_finalized_session_merges_snapshot_once(self) -> None:
        c = await self._credited()
        snap = c._zones.take_snapshot()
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
        self.assertEqual(c._zones.acc.zone_seconds["upper_right"], 0.08)
        c._resume_finalized_session(recent, 32)
        self.assertEqual(c._zones.acc.zone_seconds["upper_right"], 0.08)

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
        c._zones.reset_session()
        state_before = c._zones.state
        gate.set()
        await _drain(c)
        self.assertEqual(sum(c.data["zone_live"]["zone_seconds"].values()), 0)
        self.assertEqual(c._zones.state, state_before)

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

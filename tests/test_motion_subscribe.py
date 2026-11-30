"""FF0D motion subscription, stats and recording hooks in the coordinator."""

from __future__ import annotations

import asyncio
import importlib
import json
import pathlib
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from bleak.exc import BleakError

COMPONENT_PATH = (
    pathlib.Path(__file__).parents[1] / "custom_components" / "oralb_live"
)
_PACKAGE = types.ModuleType("oralb_live")
_PACKAGE.__path__ = [str(COMPONENT_PATH)]
sys.modules.setdefault("oralb_live", _PACKAGE)

const = importlib.import_module("oralb_live.const")
coordinator = importlib.import_module("oralb_live.coordinator")

ADDRESS = "AA:BB:CC:DD:EE:FF"
VALID = bytes(18) + b"\x10\x80"


class _Client:
    def __init__(self, fail_motion: Exception | None = None) -> None:
        self.subscriptions: dict[str, object] = {}
        self.fail_motion = fail_motion
        self.is_connected = True

    async def start_notify(self, uuid, callback):
        if uuid == const.CHAR_SENSOR_DATA and self.fail_motion is not None:
            raise self.fail_motion
        self.subscriptions[uuid] = callback


def _make(**kwargs):
    coordinator.async_dispatcher_send = lambda *a, **k: None
    hass = MagicMock()
    return coordinator.OralBLiveCoordinator(
        hass, ADDRESS, "test", const.CONNECTION_MODE_LIVE, **kwargs
    )


async def _subscribe(c, client):
    c._client = client
    await c._async_subscribe(client)


class MotionSubscribeTests(unittest.IsolatedAsyncioTestCase):
    async def test_flag_off_never_subscribes_ff0d(self) -> None:
        c = _make()
        client = _Client()
        await _subscribe(c, client)
        self.assertNotIn(const.CHAR_SENSOR_DATA, client.subscriptions)
        for uuid in const.NOTIFY_CHARS:
            self.assertIn(uuid, client.subscriptions)

    async def test_flag_on_counts_frames_and_errors_without_touching_watchdog(self) -> None:
        c = _make(position_tracking=True)
        client = _Client()
        await _subscribe(c, client)
        notify = client.subscriptions[const.CHAR_SENSOR_DATA]
        c._last_activity = 123.0
        with patch.object(c, "_mark_direct_sample") as mark:
            notify(types.SimpleNamespace(uuid=const.CHAR_SENSOR_DATA), bytearray(VALID))
            notify(types.SimpleNamespace(uuid=const.CHAR_SENSOR_DATA), bytearray(b"\x01"))
        mark.assert_not_called()
        self.assertEqual(c._last_activity, 123.0)
        summary = c._motion.stats.summary(1e9)
        self.assertEqual(summary["errors"], 1)
        self.assertGreaterEqual(summary["frames"], 1)

    async def test_stale_client_frames_ignored(self) -> None:
        c = _make(position_tracking=True)
        client = _Client()
        await _subscribe(c, client)
        notify = client.subscriptions[const.CHAR_SENSOR_DATA]
        c._client = None
        notify(types.SimpleNamespace(uuid=const.CHAR_SENSOR_DATA), bytearray(VALID))
        self.assertEqual(c._motion.stats.summary(1e9)["frames"], 0)

    async def test_ff0d_failure_keeps_other_subscriptions(self) -> None:
        for err in (BleakError("no"), TimeoutError()):
            c = _make(position_tracking=True)
            client = _Client(fail_motion=err)
            await _subscribe(c, client)
            self.assertNotIn(const.CHAR_SENSOR_DATA, client.subscriptions)
            for uuid in const.NOTIFY_CHARS:
                self.assertIn(uuid, client.subscriptions)


class MotionRecordingTests(unittest.IsolatedAsyncioTestCase):
    def _recording_coordinator(self, directory: str):
        c = _make(motion_recording=True)
        c.data["model_id"] = 53
        c.hass.config.path = lambda name: str(pathlib.Path(directory) / name)

        async def executor(func, *args):
            await asyncio.sleep(0)
            result = func(*args)
            await asyncio.sleep(0)
            return result

        c.hass.async_add_executor_job = executor
        c.hass.async_create_background_task = lambda coro, name: asyncio.ensure_future(coro)
        return c

    async def test_session_hooks_schedule_start_and_stop(self) -> None:
        c = _make(motion_recording=True)
        with patch.object(c._motion, "schedule_recording_start") as start:
            c._begin_session()
            start.assert_not_called()  # no FF0D subscription yet
            c._motion.subscribed = True
            c._begin_session()
        start.assert_called_once()

    async def test_recording_file_has_meta_frames_end_and_no_address(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c = self._recording_coordinator(tmp)
            client = _Client()
            await _subscribe(c, client)
            notify = client.subscriptions[const.CHAR_SENSOR_DATA]
            c._motion.schedule_recording_start()
            await self._settle(c)
            for _ in range(3):
                notify(types.SimpleNamespace(uuid=const.CHAR_SENSOR_DATA), bytearray(VALID))
            c._motion.schedule_recording_stop()
            await self._settle(c)
            files = list((pathlib.Path(tmp) / const.MOTION_LOG_DIR).glob("*.jsonl"))
            self.assertEqual(len(files), 1)
            text = files[0].read_text(encoding="utf-8")
            kinds = [json.loads(line)["type"] for line in text.splitlines()]
            self.assertEqual(kinds[0], "meta")
            self.assertEqual(kinds.count("frame"), 3)
            self.assertEqual(kinds[-1], "end")
            self.assertNotIn(ADDRESS, text)
            self.assertNotIn("test", json.loads(text.splitlines()[0]).values())

    async def _settle(self, c) -> None:
        while c._motion.tasks:
            await asyncio.gather(*list(c._motion.tasks))
            await asyncio.sleep(0)

    def _files(self, tmp: str):
        return sorted((pathlib.Path(tmp) / const.MOTION_LOG_DIR).glob("*.jsonl"))

    @staticmethod
    def _kinds(path) -> list[str]:
        return [json.loads(x)["type"] for x in path.read_text(encoding="utf-8").splitlines()]

    async def test_stop_then_immediate_begin_creates_second_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c = self._recording_coordinator(tmp)
            c._motion.schedule_recording_start()
            await self._settle(c)
            c._motion.schedule_recording_stop()
            c._motion.schedule_recording_start()  # while the close is pending
            await self._settle(c)
            self.assertEqual(c._motion.rec_state, "recording")
            c._motion.schedule_recording_stop()
            await self._settle(c)
            files = self._files(tmp)
            self.assertEqual(len(files), 2)
            for f in files:
                self.assertEqual(self._kinds(f).count("end"), 1)
            self.assertFalse(c._motion.recorder.active)

    async def test_async_stop_with_pending_stop_single_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c = self._recording_coordinator(tmp)
            c._motion.schedule_recording_start()
            await self._settle(c)
            c._motion.schedule_recording_stop()
            await c.async_stop()
            files = self._files(tmp)
            self.assertEqual(len(files), 1)
            self.assertEqual(self._kinds(files[0]).count("end"), 1)

    async def test_fifteen_minute_cap_closes_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c = self._recording_coordinator(tmp)
            client = _Client()
            await _subscribe(c, client)
            notify = client.subscriptions[const.CHAR_SENSOR_DATA]
            c._motion.schedule_recording_start()
            await self._settle(c)
            base = c._motion.recording_opened
            frame = types.SimpleNamespace(uuid=const.CHAR_SENSOR_DATA)
            with patch.object(coordinator.time, "monotonic", return_value=base + 901.0):
                notify(frame, bytearray(VALID))
                notify(frame, bytearray(VALID))
                self.assertEqual(c._motion.rec_state, "closing")
                await self._settle(c)
            files = self._files(tmp)
            self.assertEqual(len(files), 1)
            kinds = self._kinds(files[0])
            self.assertEqual(kinds.count("end"), 1)
            self.assertEqual(kinds[-1], "end")

    async def test_flush_in_flight_during_close_keeps_end_last(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c = self._recording_coordinator(tmp)
            client = _Client()
            await _subscribe(c, client)
            notify = client.subscriptions[const.CHAR_SENSOR_DATA]
            c._motion.schedule_recording_start()
            await self._settle(c)
            frame = types.SimpleNamespace(uuid=const.CHAR_SENSOR_DATA)
            base = c._motion.recording_opened
            notify(frame, bytearray(VALID))
            with patch.object(coordinator.time, "monotonic", return_value=base + 5.0):
                notify(frame, bytearray(VALID))  # starts a flush
            self.assertIsNotNone(c._motion.flush_task)
            c._motion.schedule_recording_stop()
            notify(frame, bytearray(VALID))  # after stop: must not be recorded
            await self._settle(c)
            kinds = self._kinds(self._files(tmp)[0])
            self.assertEqual(kinds[-1], "end")
            self.assertEqual(kinds.count("end"), 1)
            self.assertEqual(kinds.count("frame"), 2)

    async def test_stop_during_start_leaves_no_open_handle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c = self._recording_coordinator(tmp)
            c._motion.schedule_recording_start()
            await asyncio.sleep(0)  # open_session is now in flight
            await asyncio.sleep(0)
            c._stopping = True
            await c.async_stop()
            self.assertFalse(c._motion.recorder.active)
            self.assertEqual(c._motion.rec_state, "idle")

    async def test_no_recording_without_ff0d_subscription(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c = self._recording_coordinator(tmp)
            c._begin_session()
            await self._settle(c)
            self.assertEqual(self._files(tmp), [])

    async def test_begin_stop_begin_queued_back_to_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c = self._recording_coordinator(tmp)
            c._motion.schedule_recording_start()
            await asyncio.sleep(0)  # first open_session is in flight
            await asyncio.sleep(0)
            c._motion.schedule_recording_stop()
            c._motion.schedule_recording_start()
            await self._settle(c)
            self.assertEqual(c._motion.rec_state, "recording")
            self.assertTrue(c._motion.recorder.active)
            files = self._files(tmp)
            self.assertEqual(len(files), 2)
            self.assertEqual(self._kinds(files[0]).count("end"), 1)
            self.assertNotIn("end", self._kinds(files[1]))
            c._motion.schedule_recording_stop()
            await self._settle(c)

    async def test_cancelled_start_returns_to_idle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c = self._recording_coordinator(tmp)
            c._motion.schedule_recording_start()
            task = next(iter(c._motion.tasks))
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self.assertEqual(c._motion.rec_state, "idle")

    async def test_subscribe_during_active_session_starts_recording(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c = self._recording_coordinator(tmp)
            c._session_active = True
            client = _Client()
            await _subscribe(c, client)
            await self._settle(c)
            self.assertEqual(c._motion.rec_state, "recording")
            self.assertEqual(len(self._files(tmp)), 1)
            c._motion.schedule_recording_stop()
            await self._settle(c)

    async def test_subscribe_without_session_does_not_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c = self._recording_coordinator(tmp)
            await _subscribe(c, _Client())
            await self._settle(c)
            self.assertEqual(c._motion.rec_state, "idle")
            self.assertEqual(self._files(tmp), [])

    async def test_reconnect_keeps_same_recording(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c = self._recording_coordinator(tmp)
            c._session_active = True
            await _subscribe(c, _Client())
            await self._settle(c)
            c._detach_direct_client()
            self.assertFalse(c._motion.subscribed)
            client2 = _Client()
            await _subscribe(c, client2)
            await self._settle(c)
            self.assertEqual(len(self._files(tmp)), 1)
            frame = types.SimpleNamespace(uuid=const.CHAR_SENSOR_DATA)
            client2.subscriptions[const.CHAR_SENSOR_DATA](frame, bytearray(VALID))
            c._motion.schedule_recording_stop()
            await self._settle(c)
            kinds = self._kinds(self._files(tmp)[0])
            self.assertEqual(kinds.count("frame"), 1)
            self.assertEqual(kinds.count("end"), 1)


if __name__ == "__main__":
    unittest.main()

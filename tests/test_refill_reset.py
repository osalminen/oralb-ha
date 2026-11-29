"""Brush-head reminder reset: payload builders, queueing, persistence, apply."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import pathlib
import sys
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from bleak.exc import BleakError
from homeassistant.exceptions import HomeAssistantError

COMPONENT_PATH = pathlib.Path(__file__).parents[1] / "custom_components" / "oralb_live"
_PACKAGE = types.ModuleType("oralb_live")
_PACKAGE.__path__ = [str(COMPONENT_PATH)]
sys.modules.setdefault("oralb_live", _PACKAGE)
const = importlib.import_module("oralb_live.const")
protocol = importlib.import_module("oralb_live.protocol")
coordinator = importlib.import_module("oralb_live.coordinator")

ADDRESS = "AA:BB:CC:DD:EE:FF"
V007_READ = bytes([0, 90, 0, 0x60, 0x54, 0, 0, 0, 0])  # 90 days
LEGACY_READ = bytes([0, 30, 0, 0x20, 0x1C])  # 30 days


def _refill_bytes(days: int, state: int = 0, v007: bool = True) -> bytes:
    raw = bytes([state]) + days.to_bytes(2, "little") + (days * 240).to_bytes(2, "little")
    return raw + bytes(4) if v007 else raw


class FakeStore:
    def __init__(self, data=None) -> None:
        self.data = data
        self.saved: list[dict] = []

    async def async_load(self):
        return self.data

    async def async_save(self, data) -> None:
        self.data = data
        self.saved.append(data)


class FakeClient:
    """Brush stand-in: FF2D reads pop from a queue, writes are recorded."""

    def __init__(self, reads, write_error=None) -> None:
        self.is_connected = True
        self.reads = list(reads)
        self.writes: list[tuple[str, bytes, bool]] = []
        self.write_error = write_error

    async def read_gatt_char(self, uuid):
        value = self.reads.pop(0)
        if isinstance(value, Exception):
            raise value
        return bytearray(value)

    async def write_gatt_char(self, uuid, data, response=True):
        if self.write_error:
            raise self.write_error
        self.writes.append((uuid, bytes(data), response))


class BuilderTests(unittest.TestCase):
    def test_constants_mirror_const(self) -> None:
        self.assertEqual(protocol._REFILL_SELECTOR, const.REFILL_CONFIGURE_SELECTOR)
        self.assertEqual(protocol._REFILL_LEGACY_PREFIX, const.REFILL_CONFIGURE_LEGACY_PREFIX)
        self.assertEqual(protocol._REFILL_SECONDS_PER_DAY, const.REFILL_SECONDS_PER_DAY)
        self.assertEqual(protocol._REFILL_MIN_DAYS, const.REFILL_MIN_DAYS)
        self.assertEqual(protocol._REFILL_MAX_DAYS, const.REFILL_MAX_DAYS)
        self.assertEqual(protocol._REFILL_V007_LENGTH, const.REFILL_V007_PAYLOAD_LENGTH)

    def test_configure(self) -> None:
        self.assertEqual(protocol.build_refill_configure(True), bytes([49]))
        self.assertEqual(protocol.build_refill_configure(False), bytes([55, 49]))

    def test_reset_payloads(self) -> None:
        self.assertEqual(
            protocol.build_refill_reset(90, True),
            bytes([0, 90, 0, 0x60, 0x54, 0, 0, 0, 0]),
        )
        self.assertEqual(
            protocol.build_refill_reset(90, False), bytes([0, 90, 0, 0x60, 0x54])
        )
        self.assertEqual(90 * 240, 0x5460)

    def test_range(self) -> None:
        for days in (6, 271, 0, -1):
            with self.assertRaises(ValueError):
                protocol.build_refill_reset(days, True)
        self.assertEqual(len(protocol.build_refill_reset(7, False)), 5)
        self.assertEqual(
            int.from_bytes(protocol.build_refill_reset(270, False)[3:5], "little"), 64800
        )


class RefillResetTests(unittest.IsolatedAsyncioTestCase):
    def _coordinator(self, store_data=None, refill_read=V007_READ):
        coordinator.async_dispatcher_send = lambda *a, **k: None
        c = coordinator.OralBLiveCoordinator(
            MagicMock(), ADDRESS, "test", const.CONNECTION_MODE_LIVE
        )
        c._store = FakeStore(store_data)
        if refill_read is not None:
            c._apply_refill(refill_read)
        return c

    def _connect(self, c, client) -> None:
        c._client = client

    async def test_request_while_disconnected_queues_and_persists(self) -> None:
        c = self._coordinator()
        await c.async_request_refill_reset(90)

        self.assertTrue(c.data["refill_reset_pending"])
        self.assertEqual(c.data["refill_reset_pending_days"], 90)
        self.assertIsNotNone(c.data["refill_reset_requested_at"])
        stored = c._store.saved[-1][const.REFILL_RESET_STORE_KEY]
        self.assertEqual(stored["days"], 90)
        self.assertEqual(stored["requested_at"], c.data["refill_reset_requested_at"])
        self.assertIn("last_session_ts", c._store.saved[-1])

    async def test_request_validation(self) -> None:
        c = self._coordinator()
        with self.assertRaises(ValueError):
            await c.async_request_refill_reset(5)
        with self.assertRaises(ValueError):
            await c.async_request_refill_reset(300)
        self.assertFalse(c.data["refill_reset_pending"])

    async def test_request_after_restart_before_any_read_queues(self) -> None:
        c = self._coordinator(refill_read=None)
        await c.async_request_refill_reset(90)
        self.assertTrue(c.data["refill_reset_pending"])

    async def test_request_refused_when_brush_reported_no_refill(self) -> None:
        c = self._coordinator(refill_read=None)
        c._apply_refill(bytes([0xFF, 0xFF, 0xFF, 0xFF, 0xFF]))
        with self.assertRaises(HomeAssistantError):
            await c.async_request_refill_reset(90)
        self.assertFalse(c.data["refill_reset_pending"])

    async def test_apply_with_absent_preread_is_rejected(self) -> None:
        c = self._coordinator(refill_read=None)
        await c.async_request_refill_reset(90)
        client = FakeClient([bytes([0xFF, 0xFF, 0xFF, 0xFF, 0xFF])])
        self._connect(c, client)
        with self.assertLogs(coordinator._LOGGER, "WARNING"):
            await c._async_apply_pending_refill_reset(client)
        self.assertEqual(client.writes, [])
        self.assertFalse(c.data["refill_reset_pending"])
        self.assertEqual(c.data["refill_reset_last_result"], "rejected")

    async def test_save_before_load_keeps_persisted_pending(self) -> None:
        stored = {
            const.REFILL_RESET_STORE_KEY: {
                "days": 60,
                "requested_at": "2026-11-29T10:00:00+00:00",
            },
        }
        c = self._coordinator(stored)
        await c._async_save_session_records()
        self.assertEqual(c._store.saved[-1][const.REFILL_RESET_STORE_KEY]["days"], 60)

    async def test_defaults_exist_from_setup(self) -> None:
        c = self._coordinator()
        self.assertIs(c.data["refill_reset_pending"], False)
        for key in (
            "refill_reset_pending_days",
            "refill_reset_requested_at",
            "refill_reset_last_result",
            "refill_reset_last_at",
        ):
            self.assertIn(key, c.data)
            self.assertIsNone(c.data[key])

    async def test_restart_restores_pending(self) -> None:
        stored = {
            "last_session_ts": 5,
            const.REFILL_RESET_STORE_KEY: {
                "days": 60,
                "requested_at": "2026-11-29T10:00:00+00:00",
            },
        }
        c = self._coordinator(stored)
        await c._async_load_refill_reset()
        self.assertTrue(c.data["refill_reset_pending"])
        self.assertEqual(c.data["refill_reset_pending_days"], 60)
        self.assertEqual(c.data["refill_reset_requested_at"], "2026-11-29T10:00:00+00:00")
        # Saving session records afterwards keeps the queue.
        await c._async_save_session_records()
        self.assertEqual(c._store.saved[-1][const.REFILL_RESET_STORE_KEY]["days"], 60)

    async def test_old_store_without_key_loads(self) -> None:
        c = self._coordinator({"last_session_ts": 7, "session_records": []})
        await c._async_load_refill_reset()
        await c._async_load_session_records()
        self.assertFalse(c.data["refill_reset_pending"])
        self.assertEqual(c._last_synced_session_ts, 7)

    async def test_invalid_stored_value_ignored(self) -> None:
        c = self._coordinator({const.REFILL_RESET_STORE_KEY: {"days": 5000}})
        await c._async_load_refill_reset()
        self.assertFalse(c.data["refill_reset_pending"])

    async def test_apply_success_v007(self) -> None:
        c = self._coordinator()
        client = FakeClient([V007_READ, _refill_bytes(120)])
        self._connect(c, client)
        await c.async_request_refill_reset(120)

        self.assertEqual(
            client.writes,
            [
                (const.CHAR_REFILL_CONFIGURE, bytes([49]), False),
                (const.CHAR_REFILL_REMAINDER, protocol.build_refill_reset(120, True), False),
            ],
        )
        self.assertFalse(c.data["refill_reset_pending"])
        self.assertEqual(c.data["refill_reset_last_result"], "ok")
        self.assertIsNotNone(c.data["refill_reset_last_at"])
        self.assertEqual(c.data["refill_days"], 120)
        self.assertEqual(c.data["refill_state"], "on")
        self.assertIsNone(c._store.saved[-1][const.REFILL_RESET_STORE_KEY])

    async def test_format_follows_raw_length_legacy(self) -> None:
        c = self._coordinator(refill_read=LEGACY_READ)
        client = FakeClient([LEGACY_READ, _refill_bytes(45, v007=False)])
        self._connect(c, client)
        await c.async_request_refill_reset(45)

        self.assertEqual(client.writes[0][1], bytes([55, 49]))
        self.assertEqual(len(client.writes[1][1]), 5)
        self.assertEqual(c.data["refill_reset_last_result"], "ok")

    async def test_mismatch_is_rejected_and_cleared(self) -> None:
        c = self._coordinator()
        client = FakeClient([V007_READ, _refill_bytes(90)])
        self._connect(c, client)
        with self.assertLogs(coordinator._LOGGER, "WARNING"):
            await c.async_request_refill_reset(120)

        self.assertFalse(c.data["refill_reset_pending"])
        self.assertEqual(c.data["refill_reset_last_result"], "rejected")
        self.assertIsNone(c._store.saved[-1][const.REFILL_RESET_STORE_KEY])

    async def test_transport_errors_keep_pending(self) -> None:
        for client in (
            FakeClient([V007_READ], write_error=BleakError("gone")),
            FakeClient([V007_READ], write_error=TimeoutError()),
            FakeClient([V007_READ, BleakError("gone")]),
            FakeClient([BleakError("gone")]),
        ):
            c = self._coordinator()
            self._connect(c, client)
            await c.async_request_refill_reset(100)
            self.assertTrue(c.data["refill_reset_pending"])
            self.assertIsNone(c.data["refill_reset_last_result"])
            self.assertEqual(c._store.saved[-1][const.REFILL_RESET_STORE_KEY]["days"], 100)

    async def test_not_applied_when_disconnected_then_on_connection(self) -> None:
        c = self._coordinator()
        client = FakeClient([V007_READ, _refill_bytes(80)])
        client.is_connected = False
        self._connect(c, client)
        await c.async_request_refill_reset(80)
        self.assertEqual(client.writes, [])
        self.assertTrue(c.data["refill_reset_pending"])

        client.is_connected = True
        await c._async_apply_pending_refill_reset(client)
        self.assertEqual(c.data["refill_reset_last_result"], "ok")

    async def test_no_concurrent_attempts(self) -> None:
        c = self._coordinator()
        gate = asyncio.Event()

        class SlowClient(FakeClient):
            async def read_gatt_char(self, uuid):
                await gate.wait()
                return await super().read_gatt_char(uuid)

        client = SlowClient([V007_READ, _refill_bytes(100)])
        self._connect(c, client)
        c.data.update(
            refill_reset_pending=True,
            refill_reset_pending_days=100,
            refill_reset_requested_at="2026-11-29T10:00:00+00:00",
        )
        first = asyncio.ensure_future(c._async_apply_pending_refill_reset(client))
        await asyncio.sleep(0)
        self.assertIsNone(await c._async_apply_pending_refill_reset(client))
        gate.set()
        await first
        self.assertEqual(len(client.writes), 2)

    async def test_brief_sync_hook_applies(self) -> None:
        c = self._coordinator()
        c._sync_window_blocker = lambda: None
        c.data.update(
            refill_reset_pending=True,
            refill_reset_pending_days=100,
            refill_reset_requested_at="2026-11-29T10:00:00+00:00",
        )
        client = FakeClient([V007_READ, _refill_bytes(100)])
        readback = await c._async_apply_pending_refill_reset(client, brief=True)
        self.assertEqual(bytes(readback), _refill_bytes(100))
        self.assertEqual(c.data["refill_reset_last_result"], "ok")

        c.data.update(refill_reset_pending=True, refill_reset_pending_days=100)
        c._sync_window_blocker = lambda: "busy"
        client2 = FakeClient([])
        self.assertIsNone(await c._async_apply_pending_refill_reset(client2, brief=True))
        self.assertEqual(client2.writes, [])
        self.assertTrue(c.data["refill_reset_pending"])

    def _pend(self, c, days: int = 100, at: str = "2026-11-29T10:00:00+00:00") -> None:
        c.data.update(
            refill_reset_pending=True,
            refill_reset_pending_days=days,
            refill_reset_requested_at=at,
        )

    async def test_no_write_while_brushing(self) -> None:
        c = self._coordinator()
        client = FakeClient([V007_READ, _refill_bytes(100)])
        self._connect(c, client)
        c._session_active = True
        await c.async_request_refill_reset(100)
        self.assertTrue(c.data["refill_reset_pending"])
        self.assertEqual(client.writes, [])
        c._session_active = False
        c.data["state_raw"] = const.RUNNING_STATE
        self.assertIsNone(await c._async_apply_pending_refill_reset(client))
        self.assertEqual(client.writes, [])

    async def test_session_end_applies_pending_on_live_connection(self) -> None:
        c = self._coordinator()
        client = FakeClient([V007_READ, _refill_bytes(100)])
        self._connect(c, client)
        c._session_active = True
        await c.async_request_refill_reset(100)
        tasks = []
        c.hass.async_create_task = lambda coro: tasks.append(asyncio.ensure_future(coro))
        c._session_active = True
        c._session_confirmed = False
        c._end_session()
        self.assertEqual(len(tasks), 1)
        await asyncio.gather(*tasks)
        self.assertEqual(c.data["refill_reset_last_result"], "ok")
        self.assertFalse(c.data["refill_reset_pending"])

    async def test_newer_request_during_attempt_stays_pending(self) -> None:
        c = self._coordinator()
        self._pend(c, 100, "first")
        gate = asyncio.Event()

        class SlowClient(FakeClient):
            async def read_gatt_char(self, uuid):
                await gate.wait()
                return await super().read_gatt_char(uuid)

        client = SlowClient([V007_READ, _refill_bytes(100)])
        self._connect(c, client)
        first = asyncio.ensure_future(c._async_apply_pending_refill_reset(client))
        await asyncio.sleep(0)
        self._pend(c, 150, "second")
        gate.set()
        await first
        self.assertTrue(c.data["refill_reset_pending"])
        self.assertEqual(c.data["refill_reset_pending_days"], 150)
        self.assertEqual(c.data["refill_reset_requested_at"], "second")
        self.assertEqual(c.data["refill_reset_last_result"], "ok")

    async def test_already_applied_preread_skips_write(self) -> None:
        for days_read in (100, 99):
            c = self._coordinator()
            self._pend(c, 100)
            c._refill_reset_attempted = c.data["refill_reset_requested_at"]
            client = FakeClient([_refill_bytes(days_read)])
            self._connect(c, client)
            await c._async_apply_pending_refill_reset(client)
            self.assertEqual(client.writes, [])
            self.assertFalse(c.data["refill_reset_pending"])
            self.assertEqual(c.data["refill_reset_last_result"], "ok")

    async def test_matching_preread_without_attempt_still_writes(self) -> None:
        c = self._coordinator()
        self._pend(c, 100)
        client = FakeClient([_refill_bytes(100), _refill_bytes(100)])
        self._connect(c, client)
        await c._async_apply_pending_refill_reset(client)
        self.assertEqual(len(client.writes), 2)
        self.assertTrue(c._store.saved[0][const.REFILL_RESET_STORE_KEY]["attempted"])

    async def test_load_failure_does_not_fail_setup_or_save(self) -> None:
        c = self._coordinator({const.REFILL_RESET_STORE_KEY: {"days": 60, "requested_at": "x"}})
        c._store.async_load = AsyncMock(side_effect=ValueError("corrupt"))
        with self.assertLogs(coordinator._LOGGER, "WARNING"):
            await c.async_load_refill_reset()
        self.assertFalse(c.data["refill_reset_pending"])
        with self.assertRaises(ValueError):
            await c._async_save_session_records()
        self.assertEqual(c._store.saved, [])

    async def test_brushing_starts_during_persist_blocks_write(self) -> None:
        c = self._coordinator()
        self._pend(c, 100)
        client = FakeClient([V007_READ])
        self._connect(c, client)
        real_save = c._store.async_save

        async def save(data):
            await real_save(data)
            c._session_active = True  # brushing starts while the store writes

        c._store.async_save = save
        self.assertIsNone(await c._async_apply_pending_refill_reset(client))
        self.assertEqual(client.writes, [])
        self.assertTrue(c.data["refill_reset_pending"])

    async def test_store_error_does_not_break_initial_reads(self) -> None:
        c = self._coordinator(refill_read=None)
        self._pend(c)
        client = FakeClient([])
        self._connect(c, client)
        ff2d = [V007_READ, V007_READ, _refill_bytes(100)]

        async def sync_read(_client, uuid, label):
            if uuid == const.CHAR_REFILL_REMAINDER:
                return bytearray(ff2d.pop(0))
            return None

        c._async_sync_read = sync_read
        c._store.async_save = AsyncMock(side_effect=OSError("disk"))
        await c._async_initial_reads(client)  # must not raise
        self.assertEqual(client.writes, [])
        self.assertTrue(c.data["refill_reset_pending"])
        self.assertIsNone(c._refill_reset_attempted)

    async def test_session_finalize_blocks_and_then_retries(self) -> None:
        c = self._coordinator()
        self._pend(c, 100)
        client = FakeClient([V007_READ, _refill_bytes(100)])
        self._connect(c, client)
        c._session_pause_grace_seconds = 0
        tasks = []

        def create_task(coro):
            tasks.append(asyncio.ensure_future(coro))
            return tasks[-1]

        c.hass.async_create_task = create_task
        c._pending_session = coordinator._PendingSession(
            face_generation=3,
            start=coordinator.dt_util.utcnow(),
            duration=60,
            mode=None,
            sectors=set(),
            high_pressure=0,
            low_pressure=0,
            high_pressure_time=0.0,
            low_pressure_time=0.0,
            pressure_samples=0,
            pressure_force_total=0,
            pressure_force_samples=0,
            pressure_force_max=None,
            target_duration=None,
            source=None,
            duration_source="brush timer",
        )
        c._session_finalize_task = asyncio.ensure_future(
            c._async_finalize_pending_session(3)
        )
        self.assertTrue(c._refill_reset_blocked())
        self.assertIsNone(await c._async_apply_pending_refill_reset(client))
        self.assertEqual(client.writes, [])
        await c._session_finalize_task  # real finalize clears the field itself
        self.assertIsNone(c._pending_session)
        self.assertEqual(len(tasks), 1)
        await asyncio.gather(*tasks)
        self.assertEqual(c.data["refill_reset_last_result"], "ok")

    async def test_invalid_stored_timestamp_dropped(self) -> None:
        c = self._coordinator(
            {const.REFILL_RESET_STORE_KEY: {"days": 60, "requested_at": "garbage"}}
        )
        await c._async_load_refill_reset()
        self.assertFalse(c.data["refill_reset_pending"])

    async def test_absent_preread_refuses_later_presses(self) -> None:
        c = self._coordinator(refill_read=None)
        self._pend(c)
        client = FakeClient([bytes([0xFF, 0xFF, 0xFF, 0xFF, 0xFF])])
        self._connect(c, client)
        with self.assertLogs(coordinator._LOGGER, "WARNING"):
            await c._async_apply_pending_refill_reset(client)
        with self.assertRaises(HomeAssistantError):
            await c.async_request_refill_reset(100)

    async def test_initial_reads_hook(self) -> None:
        c = self._coordinator(refill_read=None)
        self._pend(c)
        client = FakeClient([])
        self._connect(c, client)
        ff2d = [V007_READ, V007_READ, _refill_bytes(100)]  # initial, pre-read, read-back

        async def sync_read(_client, uuid, label):
            if uuid == const.CHAR_REFILL_REMAINDER:
                return bytearray(ff2d.pop(0))
            return None

        c._async_sync_read = sync_read
        await c._async_initial_reads(client)
        self.assertEqual(len(client.writes), 2)
        self.assertEqual(c.data["refill_days"], 100)
        self.assertEqual(c.data["refill_reset_last_result"], "ok")

    async def test_sync_once_hook(self) -> None:
        c = self._coordinator(refill_read=None)
        c.mode = const.CONNECTION_MODE_CHARGER
        self._pend(c)
        client = FakeClient([])
        ff2d = [V007_READ, V007_READ, _refill_bytes(100)]

        async def quiet_read(_client, uuid, label):
            if uuid == const.CHAR_REFILL_REMAINDER:
                return bytearray(ff2d.pop(0))
            return None

        async def sync_read(_client, uuid, label):
            return await quiet_read(_client, uuid, label)

        c._sync_window_blocker = lambda: None
        c._async_quiet_read = quiet_read
        c._async_sync_read = sync_read
        c._async_quiet_display_face = AsyncMock(return_value=False)
        c._async_establish_brush_connection = AsyncMock(return_value=client)
        c._async_close_brief_client = AsyncMock()
        c._owns_brief_sync = lambda association: True
        with patch.object(
            coordinator.bluetooth, "async_ble_device_from_address", return_value=object()
        ):
            await c._async_sync_once()
        self.assertEqual(len(client.writes), 2)
        self.assertEqual(c.data["refill_days"], 100)
        self.assertEqual(c.data["refill_reset_last_result"], "ok")


class SetupOrderTests(unittest.IsolatedAsyncioTestCase):
    async def test_setup_loads_queue_before_start(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "oralb_live._init_real", COMPONENT_PATH / "__init__.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        order: list[str] = []
        fake = MagicMock()
        fake.async_start.side_effect = lambda: order.append("start")

        async def load():
            order.append("load")

        fake.async_load_refill_reset = load
        hass = MagicMock()
        hass.data = {}
        hass.config_entries.async_forward_entry_setups = AsyncMock()
        entry = MagicMock()
        entry.data = {module.CONF_ADDRESS: ADDRESS}
        entry.options = {}
        with patch.object(module, "OralBLiveCoordinator", return_value=fake):
            await module.async_setup_entry(hass, entry)
        self.assertEqual(order, ["load", "start"])


if __name__ == "__main__":
    unittest.main()

"""Options flow and coordinator option plumbing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from custom_components.oralb_live import config_flow, const, coordinator


def _flow(
    options: dict | None = None, config_dir: str = "."
) -> config_flow.OralBLiveOptionsFlow:
    flow = config_flow.OralBLiveOptionsFlow()
    flow.hass = MagicMock()
    flow.hass.config.config_dir = config_dir

    async def _run(func, *args):
        return func(*args)

    flow.hass.async_add_executor_job = _run
    entry = MagicMock()
    entry.options = options or {}
    flow.config_entry = entry
    flow.handler = "test"
    return flow


class OptionsFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_form_has_six_fields_with_false_defaults(self) -> None:
        result = await _flow().async_step_init(None)
        self.assertEqual(result["type"], "form")
        self.assertEqual(result["step_id"], "init")
        schema = {str(k): k for k in result["data_schema"].schema}
        self.assertEqual(
            set(schema),
            {
                const.CONF_CONNECTION_MODE,
                const.CONF_POSITION_TRACKING,
                const.CONF_MOTION_RECORDING,
                const.CONF_ZONE_MODEL_PATH,
                const.CONF_ZONE_LAYOUT,
                const.CONF_ZONE_FRONT_WEIGHT,
            },
        )
        self.assertIs(schema[const.CONF_ZONE_FRONT_WEIGHT].default(), False)
        self.assertIs(schema[const.CONF_POSITION_TRACKING].default(), False)
        self.assertIs(schema[const.CONF_MOTION_RECORDING].default(), False)
        self.assertEqual(schema[const.CONF_ZONE_MODEL_PATH].default(), "")
        self.assertEqual(schema[const.CONF_ZONE_LAYOUT].default(), "6")

    async def test_form_uses_current_options(self) -> None:
        result = await _flow(
            {const.CONF_POSITION_TRACKING: True, const.CONF_ZONE_FRONT_WEIGHT: True}
        ).async_step_init(None)
        schema = {str(k): k for k in result["data_schema"].schema}
        self.assertIs(schema[const.CONF_POSITION_TRACKING].default(), True)
        self.assertIs(schema[const.CONF_ZONE_FRONT_WEIGHT].default(), True)
        self.assertIs(schema[const.CONF_MOTION_RECORDING].default(), False)

    async def test_submit_creates_entry_with_data(self) -> None:
        data = {
            const.CONF_CONNECTION_MODE: const.CONNECTION_MODE_LIVE,
            const.CONF_POSITION_TRACKING: True,
            const.CONF_MOTION_RECORDING: False,
            const.CONF_ZONE_FRONT_WEIGHT: True,
        }
        result = await _flow().async_step_init(data)
        self.assertEqual(result["type"], "create_entry")
        self.assertEqual(result["data"], data)


class ZoneOptionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.config = root / "config"
        self.config.mkdir()
        (self.config / "model.npz").write_bytes(b"x")
        (self.config / "model.txt").write_bytes(b"x")
        self.outside = root / "outside.npz"
        self.outside.write_bytes(b"x")

    async def _submit(self, path: str, layout: str = "6"):
        return await _flow(config_dir=str(self.config)).async_step_init(
            {
                const.CONF_CONNECTION_MODE: const.CONNECTION_MODE_LIVE,
                const.CONF_ZONE_MODEL_PATH: path,
                const.CONF_ZONE_LAYOUT: layout,
            }
        )

    def _assert_rejected(self, result) -> None:
        self.assertEqual(result["type"], "form")
        self.assertEqual(
            result["errors"], {const.CONF_ZONE_MODEL_PATH: "invalid_zone_model_path"}
        )

    async def test_relative_path_accepted_and_stripped(self) -> None:
        result = await self._submit("  model.npz  ")
        self.assertEqual(result["type"], "create_entry")
        self.assertEqual(result["data"][const.CONF_ZONE_MODEL_PATH], "model.npz")

    async def test_absolute_path_inside_accepted(self) -> None:
        result = await self._submit(str(self.config / "model.npz"))
        self.assertEqual(result["type"], "create_entry")

    async def test_empty_accepted(self) -> None:
        result = await self._submit("   ")
        self.assertEqual(result["type"], "create_entry")
        self.assertEqual(result["data"][const.CONF_ZONE_MODEL_PATH], "")

    async def test_absolute_outside_rejected(self) -> None:
        self._assert_rejected(await self._submit(str(self.outside)))

    async def test_dotdot_escape_rejected(self) -> None:
        self._assert_rejected(await self._submit("../outside.npz"))

    async def test_missing_rejected(self) -> None:
        self._assert_rejected(await self._submit("nope.npz"))

    async def test_wrong_suffix_rejected(self) -> None:
        self._assert_rejected(await self._submit("model.txt"))

    async def test_directory_rejected(self) -> None:
        (self.config / "dir.npz").mkdir()
        self._assert_rejected(await self._submit("dir.npz"))

    async def test_layout_stored(self) -> None:
        result = await self._submit("", layout="16")
        self.assertEqual(result["data"][const.CONF_ZONE_LAYOUT], "16")

    async def test_form_uses_current_zone_options(self) -> None:
        result = await _flow(
            {const.CONF_ZONE_MODEL_PATH: "m.npz", const.CONF_ZONE_LAYOUT: "16"}
        ).async_step_init(None)
        schema = {str(k): k for k in result["data_schema"].schema}
        self.assertEqual(schema[const.CONF_ZONE_MODEL_PATH].default(), "m.npz")
        self.assertEqual(schema[const.CONF_ZONE_LAYOUT].default(), "16")


class CoordinatorOptionTests(unittest.TestCase):
    def _make(self, **kwargs):
        coordinator.async_dispatcher_send = lambda *a, **k: None
        return coordinator.OralBLiveCoordinator(
            MagicMock(),
            "AA:BB:CC:DD:EE:FF",
            "test",
            const.CONNECTION_MODE_LIVE,
            **kwargs,
        )

    def test_defaults_off(self) -> None:
        c = self._make()
        self.assertEqual(c._zones.model_path, "")
        self.assertEqual(c._zones.layout, "6")
        self.assertFalse(c.zone_enabled)
        self.assertEqual(c.zone_layout, "6")
        self.assertFalse(c._position_tracking)
        self.assertFalse(c._motion.enabled)

    def test_recording_implies_tracking(self) -> None:
        c = self._make(motion_recording=True)
        self.assertTrue(c._position_tracking)
        self.assertTrue(c._motion.enabled)

    def test_tracking_alone(self) -> None:
        c = self._make(position_tracking=True)
        self.assertTrue(c._position_tracking)
        self.assertFalse(c._motion.enabled)

    def test_check_position_model_first_call_then_noop(self) -> None:
        c = self._make(position_tracking=True)
        c.data = {"model_id": 53}
        self.assertFalse(c._position_model_noted)
        c._check_position_model()
        self.assertTrue(c._position_model_noted)
        c._check_position_model()
        self.assertTrue(c._position_model_noted)


class UserStepTests(unittest.IsolatedAsyncioTestCase):
    async def test_user_form_renders_without_option_fields(self) -> None:
        from unittest.mock import patch

        from homeassistant.const import CONF_ADDRESS

        info = MagicMock()
        info.address = "AA:BB:CC:DD:EE:FF"
        info.name = "test"
        flow = config_flow.OralBLiveConfigFlow()
        flow.hass = MagicMock()
        flow._discovered = {info.address: info}
        with patch.object(
            config_flow, "async_discovered_service_info", return_value=[]
        ):
            result = await flow.async_step_user(None)
        self.assertEqual(result["type"], "form")
        keys = {str(k) for k in result["data_schema"].schema}
        self.assertEqual(keys, {CONF_ADDRESS})

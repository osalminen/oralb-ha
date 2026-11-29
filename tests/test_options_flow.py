"""Options flow and coordinator option plumbing."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from custom_components.oralb_live import config_flow, const, coordinator


def _flow(options: dict | None = None) -> config_flow.OralBLiveOptionsFlow:
    flow = config_flow.OralBLiveOptionsFlow()
    entry = MagicMock()
    entry.options = options or {}
    flow.config_entry = entry
    flow.handler = "test"
    return flow


class OptionsFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_form_has_three_fields_with_false_defaults(self) -> None:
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
            },
        )
        self.assertIs(schema[const.CONF_POSITION_TRACKING].default(), False)
        self.assertIs(schema[const.CONF_MOTION_RECORDING].default(), False)

    async def test_form_uses_current_options(self) -> None:
        result = await _flow(
            {const.CONF_POSITION_TRACKING: True}
        ).async_step_init(None)
        schema = {str(k): k for k in result["data_schema"].schema}
        self.assertIs(schema[const.CONF_POSITION_TRACKING].default(), True)
        self.assertIs(schema[const.CONF_MOTION_RECORDING].default(), False)

    async def test_submit_creates_entry_with_data(self) -> None:
        data = {
            const.CONF_CONNECTION_MODE: const.CONNECTION_MODE_LIVE,
            const.CONF_POSITION_TRACKING: True,
            const.CONF_MOTION_RECORDING: False,
        }
        result = await _flow().async_step_init(data)
        self.assertEqual(result["type"], "create_entry")
        self.assertEqual(result["data"], data)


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
        self.assertFalse(c._position_tracking)
        self.assertFalse(c._motion_recording)

    def test_recording_implies_tracking(self) -> None:
        c = self._make(motion_recording=True)
        self.assertTrue(c._position_tracking)
        self.assertTrue(c._motion_recording)

    def test_tracking_alone(self) -> None:
        c = self._make(position_tracking=True)
        self.assertTrue(c._position_tracking)
        self.assertFalse(c._motion_recording)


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

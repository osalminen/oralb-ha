"""Brush head reset button and replacement period number."""

from __future__ import annotations

import asyncio
import importlib
import pathlib
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from homeassistant.components.number import NumberMode, RestoreNumber
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity import EntityCategory

COMPONENT_PATH = pathlib.Path(__file__).parents[1] / "custom_components" / "oralb_live"
_PACKAGE = types.ModuleType("oralb_live")
_PACKAGE.__path__ = [str(COMPONENT_PATH)]
sys.modules.setdefault("oralb_live", _PACKAGE)
button = importlib.import_module("oralb_live.button")
number = importlib.import_module("oralb_live.number")

ADDRESS = "AA:BB:CC:DD:EE:FF"


def _coordinator(data: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        address=ADDRESS,
        data=data if data is not None else {},
        async_request_refill_reset=AsyncMock(),
    )


def _number(coordinator: SimpleNamespace):
    entity = number.OralBLiveRefillPeriodNumber(coordinator)
    entity.async_write_ha_state = MagicMock()
    return entity


class HeadEntityTests(unittest.TestCase):
    def test_unique_ids_and_defaults(self) -> None:
        coordinator = _coordinator()
        btn = button.OralBLiveRefillResetButton(coordinator)
        num = _number(coordinator)
        self.assertEqual(btn.unique_id, f"{ADDRESS}-refill_reset")
        self.assertEqual(num.unique_id, f"{ADDRESS}-refill_period")
        for entity in (btn, num):
            self.assertFalse(entity.entity_registry_enabled_default)
            self.assertEqual(entity.entity_category, EntityCategory.CONFIG)
            self.assertTrue(entity.has_entity_name)
            self.assertEqual(
                entity.device_info["identifiers"], {("oralb_live", ADDRESS)}
            )
        self.assertEqual(btn.translation_key, "refill_reset")
        self.assertEqual(num.translation_key, "refill_period")

    def test_number_defaults_and_limits(self) -> None:
        num = _number(_coordinator())
        self.assertEqual(num.native_value, 90)
        self.assertEqual(num.native_min_value, 7)
        self.assertEqual(num.native_max_value, 270)
        self.assertEqual(num.native_step, 1)
        self.assertEqual(num.native_unit_of_measurement, "d")
        self.assertEqual(num.mode, NumberMode.BOX)
        self.assertIsInstance(num, RestoreNumber)

    def test_number_set_value_is_stored_and_shared(self) -> None:
        coordinator = _coordinator()
        num = _number(coordinator)
        asyncio.run(num.async_set_native_value(120.0))
        self.assertEqual(num.native_value, 120)
        self.assertEqual(coordinator.refill_period_days, 120)
        num.async_write_ha_state.assert_called_once()
        coordinator.async_request_refill_reset.assert_not_called()

    def _restore(self, last) -> tuple:
        coordinator = _coordinator()
        num = _number(coordinator)
        num.async_get_last_number_data = AsyncMock(return_value=last)
        with patch.object(RestoreNumber, "async_added_to_hass", AsyncMock()):
            asyncio.run(num.async_added_to_hass())
        return num, coordinator

    def test_number_restores_last_state(self) -> None:
        num, coordinator = self._restore(SimpleNamespace(native_value=45.0))
        self.assertEqual(num.native_value, 45)
        self.assertEqual(coordinator.refill_period_days, 45)

    def test_number_ignores_missing_or_out_of_range_restore(self) -> None:
        for last in (None, SimpleNamespace(native_value=None), SimpleNamespace(native_value=3)):
            num, coordinator = self._restore(last)
            self.assertEqual(num.native_value, 90)
            self.assertEqual(coordinator.refill_period_days, 90)

    def test_press_uses_number_value(self) -> None:
        coordinator = _coordinator()
        num = _number(coordinator)
        asyncio.run(num.async_set_native_value(30))
        btn = button.OralBLiveRefillResetButton(coordinator)
        asyncio.run(btn.async_press())
        coordinator.async_request_refill_reset.assert_awaited_once_with(30)

    def test_press_without_number_uses_90(self) -> None:
        coordinator = _coordinator()
        btn = button.OralBLiveRefillResetButton(coordinator)
        asyncio.run(btn.async_press())
        coordinator.async_request_refill_reset.assert_awaited_once_with(90)

    def test_press_errors_surface_as_home_assistant_error(self) -> None:
        for err in (ValueError("bad"), HomeAssistantError("nope")):
            coordinator = _coordinator()
            coordinator.async_request_refill_reset.side_effect = err
            btn = button.OralBLiveRefillResetButton(coordinator)
            with self.assertRaises(HomeAssistantError) as ctx:
                asyncio.run(btn.async_press())
            self.assertIn(str(err), str(ctx.exception))

    def test_button_attributes_follow_data(self) -> None:
        data: dict = {}
        coordinator = _coordinator(data)
        btn = button.OralBLiveRefillResetButton(coordinator)
        self.assertEqual(
            btn.extra_state_attributes,
            {
                "reset_pending": None,
                "pending_days": None,
                "requested_at": None,
                "last_result": None,
                "last_reset_at": None,
            },
        )
        btn.async_write_ha_state = MagicMock()
        btn._handle_update(
            {
                "refill_reset_pending": True,
                "refill_reset_pending_days": 60,
                "refill_reset_requested_at": "2026-11-29T10:00:00+00:00",
                "refill_reset_last_result": "ok",
                "refill_reset_last_at": "2026-11-28T10:00:00+00:00",
            }
        )
        attrs = btn.extra_state_attributes
        self.assertTrue(attrs["reset_pending"])
        self.assertEqual(attrs["pending_days"], 60)
        self.assertEqual(attrs["last_result"], "ok")
        self.assertEqual(attrs["requested_at"], "2026-11-29T10:00:00+00:00")
        self.assertEqual(attrs["last_reset_at"], "2026-11-28T10:00:00+00:00")
        btn.async_write_ha_state.assert_called_once()


if __name__ == "__main__":
    unittest.main()

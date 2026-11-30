"""Tests for the brushing-zone sensor and the Last session zone attributes."""

from __future__ import annotations

import importlib
import json
import pathlib
import sys
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

COMPONENT_PATH = pathlib.Path(__file__).parents[1] / "custom_components" / "oralb_live"

_PACKAGE = types.ModuleType("oralb_live")
_PACKAGE.__path__ = [str(COMPONENT_PATH)]
sys.modules.setdefault("oralb_live", _PACKAGE)

const = importlib.import_module("oralb_live.const")
sensor = importlib.import_module("oralb_live.sensor")
zone_model = importlib.import_module("oralb_live.zone_model")

ZONE_LIVE = {
    "zone_schema": 1,
    "zone_layout": 6,
    "estimator": "model",
    "zone_seconds": {"upper_right": 12},
    "zone_coverage_pct": {"upper_right": 40},
    "zone_target_seconds": {"upper_right": 30},
    "zone_high_pressure_seconds": {"upper_right": 1},
    "coverage_pct": 17,
}
LAST_ZONES = {
    "zone_layout": 6,
    "zone_source": "model",
    "zone_seconds": {"upper_right": 20},
    "zone_coverage_pct": {"upper_right": 66},
    "zone_target_seconds": {"upper_right": 30},
    "zone_high_pressure_seconds": {"upper_right": 2},
    "coverage_pct": 55,
    "zone_all_covered": True,
}


def _coordinator(path: str = "model.npz", layout: str = "6", **data):
    c = MagicMock()
    c.address = "AA:BB:CC:DD:EE:FF"
    c.available = True
    c.zone_enabled = bool(path)
    c.zone_layout = layout
    c.data = dict(data)
    return c


def _description(key: str):
    return next(item for item in sensor.SENSORS if item.key == key)


async def _setup(c) -> list:
    added: list = []
    hass = MagicMock()
    hass.data = {const.DOMAIN: {"entry": c}}
    entry = MagicMock()
    entry.entry_id = "entry"
    registry = MagicMock()
    registry.async_get_entity_id.return_value = None
    with (
        patch.object(sensor.er, "async_get", return_value=registry),
        patch.object(sensor.dr, "async_get", return_value=MagicMock()),
        patch.object(sensor, "async_dispatcher_connect", return_value=lambda: None),
    ):
        await sensor.async_setup_entry(
            hass, entry, lambda entities: added.extend(list(entities))
        )
    return added


class BrushingZoneSetupTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_entity_when_feature_off(self) -> None:
        entities = await _setup(_coordinator(path=""))
        keys = [getattr(e, "entity_description", None) for e in entities]
        self.assertNotIn(
            "brushing_zone", [getattr(k, "key", None) for k in keys]
        )
        with_zone = await _setup(_coordinator(layout="6"))
        self.assertEqual(len(with_zone), len(entities) + 1)

    async def test_entity_with_six_zone_options(self) -> None:
        entities = await _setup(_coordinator(layout="6"))
        zone = [e for e in entities if e.entity_description.key == "brushing_zone"]
        self.assertEqual(len(zone), 1)
        self.assertEqual(
            zone[0].entity_description.options,
            [
                *zone_model.ZONES_6,
                "right_both",
                "left_both",
                "front_both",
                zone_model.OUT_OF_MOUTH,
            ],
        )
        self.assertEqual(len(zone[0].entity_description.options), 10)

    async def test_entity_with_sixteen_zone_options(self) -> None:
        entities = await _setup(_coordinator(layout="16"))
        zone = next(e for e in entities if e.entity_description.key == "brushing_zone")
        self.assertEqual(
            zone.entity_description.options,
            [
                *zone_model.ZONES_16,
                "right_outer_both",
                "left_outer_both",
                "front_outer_both",
                zone_model.OUT_OF_MOUTH,
            ],
        )
        self.assertEqual(len(zone.entity_description.options), 20)


class BrushingZoneEntityTests(unittest.IsolatedAsyncioTestCase):
    async def _entity(self, **data):
        c = _coordinator(**data)
        entities = await _setup(c)
        entity = next(
            e for e in entities if e.entity_description.key == "brushing_zone"
        )
        return c, entity

    async def test_state_and_attributes_mapping(self) -> None:
        c, entity = await self._entity(
            brushing_zone="upper_right", zone_live=ZONE_LIVE, zone_status="ready"
        )
        with patch.object(entity, "async_write_ha_state"):
            entity._handle_update(c.data)
        self.assertEqual(entity.native_value, "upper_right")
        self.assertEqual(entity.extra_state_attributes, ZONE_LIVE)

    async def test_out_of_mouth_state(self) -> None:
        c, entity = await self._entity(
            brushing_zone="out_of_mouth", zone_live=ZONE_LIVE, zone_status="ready"
        )
        with patch.object(entity, "async_write_ha_state"):
            entity._handle_update(c.data)
        self.assertEqual(entity.native_value, "out_of_mouth")

    async def test_none_is_unknown_and_attributes_empty(self) -> None:
        c, entity = await self._entity(brushing_zone=None, zone_status="ready")
        with patch.object(entity, "async_write_ha_state"):
            entity._handle_update(c.data)
        self.assertIsNone(entity.native_value)
        self.assertEqual(entity.extra_state_attributes, {})

    async def test_availability_follows_zone_status(self) -> None:
        c, entity = await self._entity(brushing_zone="upper_left")
        for status, expected in (
            ("off", False),
            ("loading", False),
            ("error", False),
            (None, False),
            ("ready", True),
        ):
            c.data["zone_status"] = status
            self.assertIs(entity.available, expected, status)
        c.data["zone_status"] = "ready"
        c.available = False
        entity._attr_native_value = None
        self.assertFalse(entity.available)

    async def test_live_zone_maps_are_unrecorded(self) -> None:
        _, entity = await self._entity(zone_status="ready")
        self.assertEqual(
            entity._unrecorded_attributes,
            frozenset(
                {
                    "zone_seconds",
                    "zone_coverage_pct",
                    "zone_target_seconds",
                    "zone_high_pressure_seconds",
                }
            ),
        )

    async def test_last_session_zone_attributes_stay_recorded(self) -> None:
        self.assertFalse(
            {"zone_seconds", "zone_coverage_pct"}
            & sensor.OralBLiveSensor._unrecorded_attributes
        )

    async def test_brushing_zone_is_not_restored(self) -> None:
        _, entity = await self._entity(zone_status="ready")
        self.assertFalse(entity.entity_description.restore)


class LastSessionZoneTests(unittest.IsolatedAsyncioTestCase):
    def _entity(self, **extra):
        c = _coordinator(last_session_start=sensor.dt_util.utcnow(), **extra)
        return c, sensor.OralBLiveSensor(c, _description("last_session"))

    def test_zone_attributes_merged(self) -> None:
        c, entity = self._entity(last_session_zones=dict(LAST_ZONES))
        with patch.object(entity, "async_write_ha_state"):
            entity._handle_update(c.data)
        for key, value in LAST_ZONES.items():
            self.assertEqual(entity.extra_state_attributes[key], value)

    def test_absent_zones_add_no_attributes(self) -> None:
        c, entity = self._entity()
        with patch.object(entity, "async_write_ha_state"):
            entity._handle_update(c.data)
        for key in sensor.LAST_SESSION_ZONE_KEYS:
            self.assertNotIn(key, entity.extra_state_attributes)

    async def test_restore_round_trip(self) -> None:
        c, entity = self._entity()
        entity.hass = MagicMock()
        attrs = {"duration_seconds": 100, **LAST_ZONES}
        entity.async_get_last_state = AsyncMock(
            return_value=types.SimpleNamespace(
                state=c.data["last_session_start"].isoformat(), attributes=attrs
            )
        )
        with (
            patch.object(sensor, "async_dispatcher_connect", return_value=lambda: None),
            patch.object(entity, "async_write_ha_state"),
        ):
            await entity.async_added_to_hass()
        self.assertEqual(c.data["last_session_zones"], LAST_ZONES)
        with patch.object(entity, "async_write_ha_state"):
            entity._handle_update(c.data)
        for key, value in LAST_ZONES.items():
            self.assertEqual(entity.extra_state_attributes[key], value)

    async def test_restore_without_zone_attributes_leaves_data_alone(self) -> None:
        c, entity = self._entity()
        entity.hass = MagicMock()
        entity.async_get_last_state = AsyncMock(
            return_value=types.SimpleNamespace(
                state=c.data["last_session_start"].isoformat(),
                attributes={"duration_seconds": 100},
            )
        )
        with (
            patch.object(sensor, "async_dispatcher_connect", return_value=lambda: None),
            patch.object(entity, "async_write_ha_state"),
        ):
            await entity.async_added_to_hass()
        self.assertNotIn("last_session_zones", c.data)


class ZoneTranslationTests(unittest.TestCase):
    def test_every_option_has_a_state_translation(self) -> None:
        options = [
            *zone_model.ZONES_6,
            *zone_model.ZONES_16,
            zone_model.OUT_OF_MOUTH,
        ]
        for name in ("strings.json", "translations/en.json"):
            data = json.loads((COMPONENT_PATH / name).read_text(encoding="utf-8"))
            entity = data["entity"]["sensor"]["brushing_zone"]
            self.assertEqual(entity["name"], "Brushing zone")
            for option in options:
                self.assertTrue(entity["state"].get(option), (name, option))


if __name__ == "__main__":
    unittest.main()

"""Number entity: brush head replacement period (stored locally only)."""

from __future__ import annotations

from homeassistant.components.number import (
    NumberEntityDescription,
    NumberMode,
    RestoreNumber,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import UnitOfTime
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity import EntityCategory
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from ._head_common import (
    DEFAULT_REFILL_PERIOD_DAYS,
    MAX_REFILL_PERIOD_DAYS,
    MIN_REFILL_PERIOD_DAYS,
    brush_device_info,
)
from .const import DOMAIN
from .coordinator import OralBLiveCoordinator

REFILL_PERIOD_DESCRIPTION = NumberEntityDescription(
    key="refill_period",
    translation_key="refill_period",
    name="Brush head replacement period",
    entity_category=EntityCategory.CONFIG,
    entity_registry_enabled_default=False,
    native_min_value=MIN_REFILL_PERIOD_DAYS,
    native_max_value=MAX_REFILL_PERIOD_DAYS,
    native_step=1,
    native_unit_of_measurement=UnitOfTime.DAYS,
    mode=NumberMode.BOX,
)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the period number for the toothbrush device."""
    coordinator: OralBLiveCoordinator = hass.data[DOMAIN][entry.entry_id]
    async_add_entities([OralBLiveRefillPeriodNumber(coordinator)])


class OralBLiveRefillPeriodNumber(RestoreNumber):
    """Days between brush head replacements; shared via the coordinator."""

    _attr_has_entity_name = True

    def __init__(self, coordinator: OralBLiveCoordinator) -> None:
        self.coordinator = coordinator
        self.entity_description = REFILL_PERIOD_DESCRIPTION
        self._attr_unique_id = f"{coordinator.address}-{REFILL_PERIOD_DESCRIPTION.key}"
        self._attr_native_value = float(DEFAULT_REFILL_PERIOD_DAYS)
        self._attr_device_info = brush_device_info(
            coordinator.address, coordinator.data
        )
        self._share()

    def _share(self) -> None:
        # The button reads this attribute from the coordinator.
        self.coordinator.refill_period_days = int(self._attr_native_value)

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        last = await self.async_get_last_number_data()
        if last is not None and last.native_value is not None:
            value = float(last.native_value)
            if MIN_REFILL_PERIOD_DAYS <= value <= MAX_REFILL_PERIOD_DAYS:
                self._attr_native_value = float(round(value))
        self._share()

    async def async_set_native_value(self, value: float) -> None:
        self._attr_native_value = float(round(value))
        self._share()
        self.async_write_ha_state()

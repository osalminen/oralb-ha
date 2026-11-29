"""Button entity: reset the brush head (refill) countdown."""

from __future__ import annotations

from typing import Any

from homeassistant.components.button import ButtonEntity, ButtonEntityDescription
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.entity import EntityCategory
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from ._head_common import DEFAULT_REFILL_PERIOD_DAYS, brush_device_info
from .const import DOMAIN, SIGNAL_UPDATE
from .coordinator import OralBLiveCoordinator

REFILL_RESET_DESCRIPTION = ButtonEntityDescription(
    key="refill_reset",
    translation_key="refill_reset",
    name="Reset brush head",
    entity_category=EntityCategory.CONFIG,
    entity_registry_enabled_default=False,
)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the reset button for the toothbrush device."""
    coordinator: OralBLiveCoordinator = hass.data[DOMAIN][entry.entry_id]
    async_add_entities([OralBLiveRefillResetButton(coordinator)])


class OralBLiveRefillResetButton(ButtonEntity):
    """Reset the brush head countdown using the configured period."""

    _attr_has_entity_name = True

    def __init__(self, coordinator: OralBLiveCoordinator) -> None:
        self.coordinator = coordinator
        self.entity_description = REFILL_RESET_DESCRIPTION
        self._attr_unique_id = f"{coordinator.address}-{REFILL_RESET_DESCRIPTION.key}"
        self._attr_device_info = brush_device_info(
            coordinator.address, coordinator.data
        )
        self._attr_extra_state_attributes = self._attributes(coordinator.data)

    @staticmethod
    def _attributes(data: dict[str, Any]) -> dict[str, Any]:
        return {
            "reset_pending": data.get("refill_reset_pending"),
            "pending_days": data.get("refill_reset_pending_days"),
            "requested_at": data.get("refill_reset_requested_at"),
            "last_result": data.get("refill_reset_last_result"),
            "last_reset_at": data.get("refill_reset_last_at"),
        }

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        self.async_on_remove(
            async_dispatcher_connect(
                self.hass,
                f"{SIGNAL_UPDATE}_{self.coordinator.address}",
                self._handle_update,
            )
        )
        self._handle_update(self.coordinator.data)

    @callback
    def _handle_update(self, data: dict[str, Any]) -> None:
        self._attr_extra_state_attributes = self._attributes(data)
        self.async_write_ha_state()

    async def async_press(self) -> None:
        days = getattr(self.coordinator, "refill_period_days", None)
        if not isinstance(days, int) or isinstance(days, bool):
            days = DEFAULT_REFILL_PERIOD_DAYS
        try:
            await self.coordinator.async_request_refill_reset(days)
        except ValueError as err:
            raise HomeAssistantError(str(err)) from err

"""Config flow for Oral-B Live."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import voluptuous as vol
from homeassistant.components.bluetooth import (
    BluetoothServiceInfoBleak,
    async_discovered_service_info,
)
from homeassistant.config_entries import (
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    OptionsFlow,
)
from homeassistant.const import CONF_ADDRESS
from homeassistant.core import callback
from homeassistant.helpers.selector import (
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TextSelector,
)

from .const import (
    ADV_IDX_MODEL,
    CONF_CONNECTION_MODE,
    CONF_MOTION_RECORDING,
    CONF_POSITION_TRACKING,
    CONF_ZONE_LAYOUT,
    CONF_ZONE_MODEL_PATH,
    CONNECTION_MODE_CHARGER,
    CONNECTION_MODE_LIVE,
    DEFAULT_CONNECTION_MODE,
    DEFAULT_MOTION_RECORDING,
    DEFAULT_POSITION_TRACKING,
    DEFAULT_ZONE_LAYOUT,
    DEFAULT_ZONE_MODEL_PATH,
    DOMAIN,
    MODEL_NAMES,
    ORALB_MANUFACTURER_ID,
    ZONE_LAYOUT_6,
    ZONE_LAYOUT_16,
    brush_device_name,
)


def _is_toothbrush(service_info: BluetoothServiceInfoBleak) -> bool:
    payload = service_info.manufacturer_data.get(ORALB_MANUFACTURER_ID)
    # Toothbrush state adverts carry an 11-byte payload; the iO Sense
    # charger advertises with the same vendor id but a different payload.
    return payload is not None and len(payload) == 11


def _discovery_name(service_info: BluetoothServiceInfoBleak) -> str:
    """Build a useful default name from the advertised brush model and MAC."""
    payload = service_info.manufacturer_data.get(ORALB_MANUFACTURER_ID)
    model_name = (
        MODEL_NAMES.get(payload[ADV_IDX_MODEL])
        if payload is not None and len(payload) == 11
        else None
    )
    return brush_device_name(service_info.address, model_name)


class OralBLiveConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for Oral-B Live."""

    VERSION = 1

    def __init__(self) -> None:
        self._discovery_info: BluetoothServiceInfoBleak | None = None
        self._discovered: dict[str, BluetoothServiceInfoBleak] = {}

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: ConfigEntry,
    ) -> OralBLiveOptionsFlow:
        """Return the options flow."""
        return OralBLiveOptionsFlow()

    async def async_step_bluetooth(
        self, discovery_info: BluetoothServiceInfoBleak
    ) -> ConfigFlowResult:
        """Handle bluetooth discovery."""
        if not _is_toothbrush(discovery_info):
            return self.async_abort(reason="not_supported")
        await self.async_set_unique_id(discovery_info.address)
        self._abort_if_unique_id_configured()
        self._discovery_info = discovery_info
        self.context["title_placeholders"] = {
            "name": _discovery_name(discovery_info)
        }
        return await self.async_step_bluetooth_confirm()

    async def async_step_bluetooth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Confirm a discovered device."""
        assert self._discovery_info is not None
        if user_input is not None:
            return self.async_create_entry(
                title=_discovery_name(self._discovery_info),
                data={CONF_ADDRESS: self._discovery_info.address},
            )
        self._set_confirm_only()
        return self.async_show_form(
            step_id="bluetooth_confirm",
            description_placeholders={
                "name": _discovery_name(self._discovery_info)
            },
        )

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle manual setup: pick from currently visible brushes."""
        if user_input is not None:
            address = user_input[CONF_ADDRESS]
            await self.async_set_unique_id(address, raise_on_progress=False)
            self._abort_if_unique_id_configured()
            service_info = self._discovered[address]
            return self.async_create_entry(
                title=_discovery_name(service_info),
                data={CONF_ADDRESS: address},
            )

        current = self._async_current_ids(include_ignore=False)
        for service_info in async_discovered_service_info(self.hass, connectable=False):
            if service_info.address not in current and _is_toothbrush(service_info):
                self._discovered[service_info.address] = service_info

        if not self._discovered:
            return self.async_abort(reason="no_devices_found")

        return self.async_show_form(
            step_id="user",
            data_schema=vol.Schema(
                {
                    vol.Required(CONF_ADDRESS): vol.In(
                        {
                            address: _discovery_name(info)
                            for address, info in self._discovered.items()
                        }
                    )
                }
            ),
        )


def _zone_model_path_ok(config_dir: str, raw: str) -> bool:
    """Blocking check: raw is an existing .npz file inside config_dir."""
    try:
        base = Path(config_dir).resolve(strict=True)
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = base / candidate
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return False
    return (
        resolved.is_relative_to(base)
        and resolved.is_file()
        and resolved.suffix.lower() == ".npz"
    )


class OralBLiveOptionsFlow(OptionsFlow):
    """Options: pick who wins the brush's single connection slot."""

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Manage the options."""
        errors: dict[str, str] = {}
        if user_input is not None:
            user_input = dict(user_input)
            path = str(user_input.get(CONF_ZONE_MODEL_PATH, "")).strip()
            if CONF_ZONE_MODEL_PATH in user_input:
                user_input[CONF_ZONE_MODEL_PATH] = path
            if not path or await self.hass.async_add_executor_job(
                _zone_model_path_ok, self.hass.config.config_dir, path
            ):
                return self.async_create_entry(title="", data=user_input)
            errors[CONF_ZONE_MODEL_PATH] = "invalid_zone_model_path"
        options = self.config_entry.options
        current = options.get(CONF_CONNECTION_MODE, DEFAULT_CONNECTION_MODE)
        return self.async_show_form(
            step_id="init",
            data_schema=vol.Schema(
                {
                    vol.Required(CONF_CONNECTION_MODE, default=current): SelectSelector(
                        SelectSelectorConfig(
                            options=[
                                CONNECTION_MODE_CHARGER,
                                CONNECTION_MODE_LIVE,
                            ],
                            translation_key="connection_mode",
                            mode=SelectSelectorMode.LIST,
                        )
                    ),
                    vol.Required(
                        CONF_POSITION_TRACKING,
                        default=options.get(
                            CONF_POSITION_TRACKING, DEFAULT_POSITION_TRACKING
                        ),
                    ): bool,
                    vol.Required(
                        CONF_MOTION_RECORDING,
                        default=options.get(
                            CONF_MOTION_RECORDING, DEFAULT_MOTION_RECORDING
                        ),
                    ): bool,
                    vol.Optional(
                        CONF_ZONE_MODEL_PATH,
                        default=options.get(
                            CONF_ZONE_MODEL_PATH, DEFAULT_ZONE_MODEL_PATH
                        ),
                    ): TextSelector(),
                    vol.Required(
                        CONF_ZONE_LAYOUT,
                        default=options.get(CONF_ZONE_LAYOUT, DEFAULT_ZONE_LAYOUT),
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=[ZONE_LAYOUT_6, ZONE_LAYOUT_16],
                            translation_key="zone_layout",
                            mode=SelectSelectorMode.LIST,
                        )
                    ),
                }
            ),
            errors=errors,
        )

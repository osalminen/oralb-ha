"""Shared helpers for the brush head reset button and period number."""

from __future__ import annotations

from typing import Any

from homeassistant.helpers.device_registry import CONNECTION_BLUETOOTH, DeviceInfo

from .const import (
    DOMAIN,
    REFILL_DEFAULT_DAYS as DEFAULT_REFILL_PERIOD_DAYS,
    REFILL_MAX_DAYS as MAX_REFILL_PERIOD_DAYS,
    REFILL_MIN_DAYS as MIN_REFILL_PERIOD_DAYS,
    brush_device_name,
)


def brush_device_info(address: str, data: dict[str, Any]) -> DeviceInfo:
    """Build the toothbrush device info, identical to the brush sensors."""
    return DeviceInfo(
        identifiers={(DOMAIN, address)},
        connections={(CONNECTION_BLUETOOTH, address)},
        name=brush_device_name(address, data.get("model_name")),
        manufacturer="Oral-B",
        model=data.get("model_name"),
        sw_version=data.get("firmware_version"),
        hw_version=(
            f"BLE protocol {data['protocol_version']}"
            if data.get("protocol_version") is not None
            else None
        ),
    )

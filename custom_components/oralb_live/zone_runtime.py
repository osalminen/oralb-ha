"""Live brushing-zone runtime: model loading, windowing and accumulation."""

from __future__ import annotations

import asyncio
from collections import deque
import logging
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

from .const import RUNNING_STATE
from .zone_model import (
    OUT_OF_MOUTH,
    ZoneModel,
    ZoneModelError,
    load_zone_model,
    resolve_zone_model_path,
)
from .zones import ZoneAccumulator, ZoneEstimator

if TYPE_CHECKING:
    from .coordinator import OralBLiveCoordinator

# Same logger name as the coordinator, so existing log filters keep working.
_LOGGER = logging.getLogger(__name__.rsplit(".", 1)[0] + ".coordinator")
# Longest wall-clock gap between two zone windows still credited as brushing.
ZONE_MAX_INTERVAL = 5.0


class ZoneRuntime:
    """Owns the live zone model, estimator and accumulator for one brush."""

    def __init__(
        self,
        coordinator: OralBLiveCoordinator,
        model_path: str = "",
        layout: str = "6",
        front_weight: bool = False,
    ) -> None:
        self._coordinator = coordinator
        self.front_weight = front_weight
        self.model_path = model_path
        self.layout = layout
        self.status = "loading" if model_path else "off"
        self.model: ZoneModel | None = None
        self.error_kind: str | None = None  # "load" | "predict"
        self.acc: ZoneAccumulator | None = None
        self.estimator: ZoneEstimator | None = None
        self.state: Any = None
        self.queue: deque[tuple[list[tuple[int, ...]], float, str]] = deque(maxlen=4)
        self.last_stamp: float | None = None
        self.last_running = False
        self.reset_carry = False
        self.generation = 0
        self.worker: asyncio.Task | None = None
        self.tasks: set[asyncio.Task] = set()

    @property
    def enabled(self) -> bool:
        """True when a zone model path is configured."""
        return bool(self.model_path)

    def start(self) -> None:
        """Start loading the model in the background when one is configured."""
        if self.model_path:
            load_task = self._coordinator.hass.async_create_background_task(
                self.async_load_model(), "oralb_live_zone_model_load"
            )
            self.tasks.add(load_task)
            load_task.add_done_callback(self.tasks.discard)

    def stop(self) -> None:
        self.queue.clear()
        for task in (*self.tasks, self.worker):
            if task:
                task.cancel()

    def resolve_model_path(self) -> Path:
        resolved = resolve_zone_model_path(
            self._coordinator.hass.config.path(""), self.model_path
        )
        if resolved is None:
            raise ZoneModelError(
                "model file is missing or outside the configuration directory"
            )
        return resolved

    def load_model_blocking(self) -> Any:
        model = load_zone_model(self.resolve_model_path())
        if self.layout not in model.layouts:
            raise ZoneModelError(
                f"layout {self.layout} is not in the model file"
            )
        return model

    async def async_load_model(self) -> None:
        self.status = "loading"
        try:
            model = await self._coordinator.hass.async_add_executor_job(
                self.load_model_blocking
            )
        except asyncio.CancelledError:
            raise
        except Exception as err:  # noqa: BLE001 - never leave the status "loading"
            _LOGGER.debug("%s: zone model load failed", self._coordinator.name, exc_info=True)
            if isinstance(err, OSError):
                reason = f"zone model file not readable ({type(err).__name__})"
            else:
                reason = str(err) or type(err).__name__
            self.fail(reason)
            self._coordinator._push()
            return
        self.install_model(model)
        self._coordinator._push()

    def install_model(self, model: Any) -> None:
        layout = self.layout
        if self.front_weight:
            model.set_front_weight(True)
        self.model = model
        self.acc = ZoneAccumulator(layout)
        self.estimator = ZoneEstimator(model.window, layout)
        self.state = model.new_state()
        self.queue.clear()
        self.reset_carry = False
        self.last_stamp = None
        self.last_running = False
        self.status = "ready"
        self.error_kind = None
        self.publish_live(None)

    def fail(self, reason: str, kind: str = "load") -> None:
        if self.status != "error":
            if kind == "predict":
                _LOGGER.warning("Zone prediction stopped: %s", reason)
            else:
                _LOGGER.warning("Zone model not loaded: %s", reason)
        self.status = "error"
        self.error_kind = kind
        self._coordinator.data["zone_status"] = "error"
        self.queue.clear()

    def publish_live(self, zone: str | None) -> bool:
        """Store zone data; return True when brushing_zone or zone_live changed."""
        attrs = self.acc.attributes() if self.acc else {}
        live = {**attrs, "zone_schema": 1, "estimator": "model"}
        changed = (
            self._coordinator.data.get("brushing_zone") != zone
            or self._coordinator.data.get("zone_live") != live
        )
        self._coordinator.data["brushing_zone"] = zone
        self._coordinator.data["zone_live"] = live
        self._coordinator.data["zone_status"] = self.status
        return changed

    def feed(self, records: Any) -> None:
        if self.status != "ready" or self.estimator is None:
            return
        try:
            window = self.estimator.add_records(records)
            if window is None:
                return
            # A window dropped on overflow loses its own credited seconds by
            # design; later intervals stay correct.
            if len(self.queue) == self.queue.maxlen:
                self.reset_carry = True
                self.generation += 1
            self.queue.append((window, *self.window_credit()))
            worker = self.worker
            if worker is None or worker.done():
                self.worker = self._coordinator.hass.async_create_background_task(
                    self.async_worker(), "oralb_live_zone_worker"
                )
        except Exception:  # noqa: BLE001 - must never break notifications
            _LOGGER.debug("%s: zone feed failed", self._coordinator.name, exc_info=True)

    def window_credit(self) -> tuple[float, str]:
        """Seconds to credit for the window just completed, and its gate.

        The gate is "idle" (no session), "tongue", "paused" or "running".

        Based on the time between window completions, so executor latency
        never changes it.
        """
        now = time.monotonic()
        running = bool(
            self._coordinator._session_active
            and self._coordinator.data.get("state_raw") == RUNNING_STATE
            and self._coordinator.data.get("mode") != "tongue_clean"
        )
        last, was_running = self.last_stamp, self.last_running
        self.last_stamp, self.last_running = now, running
        if not running:
            if not self._coordinator._session_active:
                return 0.0, "idle"
            if self._coordinator.data.get("mode") == "tongue_clean":
                return 0.0, "tongue"
            return 0.0, "paused"
        if last is None:
            estimator = self.estimator
            return (estimator.window_seconds if estimator else 0.0), "running"
        if not was_running:
            return 0.0, "running"
        interval = now - last
        return (interval if interval <= ZONE_MAX_INTERVAL else 0.0), "running"

    async def async_worker(self) -> None:
        model = self.model
        while self.queue and self.status == "ready" and not self._coordinator._stopping:
            window, seconds, gate = self.queue.popleft()
            if self.reset_carry:
                self.reset_carry = False
                self.state = model.new_state()
            generation = self.generation
            try:
                cls, state = await self._coordinator.hass.async_add_executor_job(
                    model.predict, window, self.state
                )
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001 - guard every predict failure
                self.fail(f"prediction failed: {err}", "predict")
                self._coordinator._push()
                return
            if self.model is not model or self.status != "ready":
                return
            if generation != self.generation:
                continue  # stale: the session was reset while predicting
            self.state = state
            self.apply_result(cls, seconds, gate)

    def apply_result(self, cls: int, seconds: float, gate: str) -> None:
        acc, model = self.acc, self.model
        if acc is None or self.estimator is None or model is None:
            return
        zone: str | None
        if gate == "running":
            zone = acc.apply_window(
                model.zone_weights(self.layout, cls),
                seconds,
                self._coordinator.data.get("pressure") == "high",
            )
        elif gate == "tongue":
            zone = OUT_OF_MOUTH
        elif gate == "paused":
            zone = self._coordinator.data.get("brushing_zone")
        else:
            zone = None
        if self.publish_live(zone):
            self._coordinator._push()

    def take_snapshot(self) -> dict[str, Any] | None:
        """Move the session's zone seconds into a pending-session snapshot."""
        if self.acc is None:
            return None
        snapshot = self.acc.snapshot()
        self.generation += 1
        self.acc.reset()
        self.queue.clear()
        self.last_stamp = None
        self.last_running = False
        if self.estimator is not None:
            self.estimator.clear()
        return snapshot

    def reset_session(self) -> None:
        if self.acc is None:
            return
        self.generation += 1
        self.acc.reset()
        if self.estimator is not None:
            self.estimator.clear()
        if self.model is not None:
            self.state = self.model.new_state()
            if self.status == "error" and self.error_kind == "predict":
                self.status = "ready"
                self.error_kind = None
        self.queue.clear()
        self.reset_carry = False
        self.last_stamp = None
        self.last_running = False
        self.publish_live(None)

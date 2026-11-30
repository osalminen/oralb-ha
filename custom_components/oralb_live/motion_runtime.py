"""FF0D motion stream runtime: frame statistics and opt-in recording."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

from homeassistant.util import dt as dt_util

from .const import MOTION_LOG_DIR
from .motion_log import MotionRecorder, MotionStats
from .protocol import parse_comino_sensor_snapshot

if TYPE_CHECKING:
    from .coordinator import OralBLiveCoordinator

# Same logger name as the coordinator, so existing log filters keep working.
_LOGGER = logging.getLogger(__name__.rsplit(".", 1)[0] + ".coordinator")


class MotionRuntime:
    """Owns the FF0D frame statistics and the optional motion recording."""

    def __init__(self, coordinator: OralBLiveCoordinator, enabled: bool = False) -> None:
        self._coordinator = coordinator
        self.enabled = enabled
        self.stats = MotionStats(time.monotonic())
        self.recorder: MotionRecorder | None = None
        self.frames_logged = 0
        self.errors_logged = 0
        self.last_summary = 0.0
        self.recording_t0 = 0.0
        self.recording_opened = 0.0
        self.rec_state = "idle"
        self.rec_gen = 0
        self.io_lock = asyncio.Lock()
        self.tasks: set[asyncio.Task] = set()
        self.subscribed = False
        self.flush_task: asyncio.Task | None = None
        self.last_flush = 0.0

    def on_subscribed(self, now: float) -> None:
        """Reset the frame counters after FF0D notifications were subscribed."""
        self.stats = MotionStats(now)
        self.frames_logged = 0
        self.errors_logged = 0
        self.last_summary = now
        self.subscribed = True
        if (
            self.enabled
            and self._coordinator._session_active
            and self.rec_state == "idle"
        ):
            # The session began (from an advertisement) before this subscription.
            self.schedule_recording_start()

    def on_session_start(self) -> None:
        """Start recording when a session begins on a subscribed stream."""
        if self.enabled and self.subscribed:
            self.schedule_recording_start()

    def on_notify(self, payload: bytearray) -> None:
        """Handle one FF0D frame. Cheap, and never raises."""
        name = self._coordinator.name
        try:
            now = time.monotonic()
            raw = bytes(payload)
            try:
                records = parse_comino_sensor_snapshot(raw)
            except ValueError:
                records = None
                self.stats.add_error(now)
                self.errors_logged += 1
                if self.errors_logged <= 5 and _LOGGER.isEnabledFor(logging.DEBUG):
                    _LOGGER.debug("%s: bad FF0D frame: %s", name, raw.hex())
            else:
                self.stats.add(now, records)
                self._coordinator._zones.feed(records)
                self.frames_logged += 1
                if self.frames_logged <= 10 and _LOGGER.isEnabledFor(logging.DEBUG):
                    _LOGGER.debug("%s: FF0D frame: %s", name, raw.hex())
            recorder = self.recorder
            if recorder is not None and self.rec_state == "recording":
                recorder.add_frame(now - self.recording_t0, raw, records)
                self._maybe_flush(now)
            if now - self.last_summary >= 10.0:
                self.last_summary = now
                if _LOGGER.isEnabledFor(logging.DEBUG):
                    _LOGGER.debug("FF0D motion: %s", self.stats.summary(now))
        except Exception:  # noqa: BLE001 - diagnostics must never break notifications
            _LOGGER.debug("%s: FF0D frame handling failed", name, exc_info=True)

    def _track_task(self, coro: Any, name: str) -> asyncio.Task:
        task = self._coordinator.hass.async_create_background_task(coro, name)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    def _maybe_flush(self, now: float) -> None:
        if self.rec_state != "recording":
            return
        recorder = self.recorder
        if recorder is None:
            return
        if now - self.recording_opened > 900.0:
            # Safety cap: a recording never stays open for more than 15 minutes.
            self.schedule_recording_stop()
            return
        task = self.flush_task
        if (
            (task is not None and not task.done())
            or now - self.last_flush < 2.0
            or recorder.pending_count() == 0
        ):
            return
        self.last_flush = now
        self.flush_task = self._track_task(
            self._async_flush(recorder), "oralb_live_motion_flush"
        )

    async def _async_flush(self, recorder: MotionRecorder) -> None:
        async with self.io_lock:
            lines = recorder.take_pending()
            if lines and recorder.active:
                await self._coordinator.hass.async_add_executor_job(
                    recorder.write_lines, lines
                )

    def schedule_recording_start(self) -> None:
        if (
            not self.enabled
            or self._coordinator._stopping
            or self.rec_state not in ("idle", "closing")
        ):
            return
        self.rec_state = "starting"
        self.rec_gen += 1
        gen = self.rec_gen
        task = self._track_task(
            self._async_recording_start(gen), "oralb_live_motion_start"
        )
        # A task cancelled before its first step never runs its own cleanup.
        task.add_done_callback(lambda _t: self._start_ended(gen))

    def _start_ended(self, gen: int) -> None:
        if self.rec_gen == gen and self.rec_state == "starting":
            self.rec_state = "idle"

    async def _async_recording_start(self, gen: int) -> None:
        coordinator = self._coordinator
        hass = coordinator.hass
        # Waits for a pending close of the previous recording via the lock.
        recording = False
        try:
            async with self.io_lock:
                if self.rec_gen != gen or coordinator._stopping:
                    return
                try:
                    if self.recorder is None:
                        self.recorder = MotionRecorder(
                            Path(hass.config.path(MOTION_LOG_DIR))
                        )
                    recorder = self.recorder
                    metadata = {
                        "model_id": coordinator.data.get("model_id"),
                        "protocol_version": coordinator.data.get("protocol_version"),
                        "firmware": coordinator.data.get("firmware_version"),
                        "mode": coordinator.mode,
                    }
                    await hass.async_add_executor_job(
                        recorder.open_session, dt_util.utcnow(), metadata
                    )
                except OSError as err:
                    _LOGGER.warning(
                        "Motion recording could not start: %s (errno %s)",
                        type(err).__name__,
                        err.errno,
                    )
                    return
                if self.rec_gen != gen or coordinator._stopping:
                    # Superseded or shutting down while opening: close it again.
                    await hass.async_add_executor_job(
                        recorder.close_session, recorder.take_pending(), {}
                    )
                    return
                now = time.monotonic()
                self.stats = MotionStats(now)
                self.recording_t0 = now
                self.recording_opened = now
                self.last_flush = now
                self.rec_state = "recording"
                recording = True
        finally:
            if (
                not recording
                and self.rec_gen == gen
                and self.rec_state == "starting"
            ):
                self.rec_state = "idle"

    def schedule_recording_stop(self) -> None:
        if self.rec_state not in ("starting", "recording"):
            return
        # Synchronous, so no frame, flush or cap check can schedule a second stop.
        self.rec_state = "closing"
        self.rec_gen += 1
        self._track_task(
            self._async_recording_stop(self.rec_gen),
            "oralb_live_motion_stop",
        )

    async def _async_recording_stop(self, gen: int) -> None:
        try:
            async with self.io_lock:
                recorder = self.recorder
                if recorder is None or not recorder.active:
                    return
                summary = self.stats.summary(time.monotonic())
                _LOGGER.debug(
                    "%s: FF0D motion final: %s", self._coordinator.name, summary
                )
                await self._coordinator.hass.async_add_executor_job(
                    recorder.close_session, recorder.take_pending(), summary
                )
        finally:
            if self.rec_state == "closing" and self.rec_gen == gen:
                self.rec_state = "idle"

    async def async_shutdown(self) -> None:
        self.schedule_recording_stop()
        tasks = set(self.tasks)
        if not tasks:
            return
        _done, pending = await asyncio.wait(tasks, timeout=10.0)
        if pending:
            _LOGGER.debug(
                "%s: %d motion recording task(s) still pending at shutdown",
                self._coordinator.name,
                len(pending),
            )

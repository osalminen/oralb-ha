"""Runner for a stacked bidirectional GRU classifier file (numpy, float32).

The file is a ``.npz`` archive holding a JSON ``meta`` member plus the weight
arrays of one or more models. This module validates the file strictly and
runs the models on windows of six-channel integer samples. It has no Home
Assistant imports, and numpy is only imported when a model is loaded.
"""

from __future__ import annotations

import json
import logging
import math
import re
import zipfile
from pathlib import Path
from typing import Any

OUT_OF_MOUTH = "out_of_mouth"

ZONES_6: tuple[str, ...] = (
    "upper_right",
    "upper_left",
    "lower_right",
    "lower_left",
    "upper_front",
    "lower_front",
)
ZONES_16: tuple[str, ...] = tuple(
    f"{jaw}_{side}_{surface}"
    for jaw in ("upper", "lower")
    for side in ("right", "left")
    for surface in ("outer", "chewing", "inner")
) + tuple(
    f"{jaw}_front_{surface}"
    for jaw in ("upper", "lower")
    for surface in ("outer", "inner")
)

FRONT_ZONES_6: frozenset[str] = frozenset({"upper_front", "lower_front"})
FRONT_ZONES_16: frozenset[str] = frozenset(z for z in ZONES_16 if "_front_" in z)
# Factor applied to front classes when front down-weighting is enabled.
FRONT_CLASS_WEIGHT = 0.5

_LOGGER = logging.getLogger(__name__)

MAX_FILE_BYTES = 32 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 128 * 1024 * 1024
MAX_MEMBERS = 256
# Total weight count cap: the uncompressed size limit at 4 bytes per weight.
MAX_WEIGHTS = MAX_UNCOMPRESSED_BYTES // 4

FORMAT_NAME = "oralb_live.zone_model"
FORMAT_VERSION = 1
INPUTS = 6
_MEMBER_RE = re.compile(r"[A-Za-z0-9_]+\.npy")
_WEIGHT_SUM_TOLERANCE = 1e-6
CARRY_MODES = ("none", "forward", "all")
CLASSIFIER_INPUTS = ("last", "sum_layers")
_LAYOUT_ZONES = {"6": ZONES_6, "16": ZONES_16}


class ZoneModelError(Exception):
    """A model file could not be loaded; the message is a short reason."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _int_in(meta: dict, key: str, low: int, high: int) -> int:
    value = meta.get(key)
    if not _is_int(value) or not low <= value <= high:
        raise ZoneModelError(f"meta {key} invalid")
    return value


def _float_list(meta: dict, key: str, positive: bool = False) -> list[float]:
    value = meta.get(key)
    if (
        not isinstance(value, list)
        or len(value) != INPUTS
        or not all(_is_number(v) for v in value)
    ):
        raise ZoneModelError(f"meta {key} invalid")
    if positive and not all(v > 0 for v in value):
        raise ZoneModelError(f"meta {key} invalid")
    return [float(v) for v in value]


def _check_archive(path: Path) -> None:
    try:
        if not path.is_file():
            raise ZoneModelError("not a regular file")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ZoneModelError("file too large")
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            if len(infos) > MAX_MEMBERS:
                raise ZoneModelError("too many members")
            total = 0
            for info in infos:
                if not _MEMBER_RE.fullmatch(info.filename):
                    raise ZoneModelError("bad member name")
                total += info.file_size
            if total > MAX_UNCOMPRESSED_BYTES:
                raise ZoneModelError("content too large")
    except ZoneModelError:
        raise
    except (OSError, zipfile.BadZipFile, zipfile.LargeZipFile, ValueError):
        raise ZoneModelError("not a valid model archive") from None


def _parse_meta(raw: Any) -> dict:
    if (
        getattr(raw, "dtype", None) is None
        or raw.dtype.str != "|u1"
        or raw.ndim != 1
        or raw.size == 0
        or raw.size > 1024 * 1024
    ):
        raise ZoneModelError("meta invalid")
    try:
        meta = json.loads(bytes(raw.tobytes()).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise ZoneModelError("meta is not valid JSON") from None
    if not isinstance(meta, dict):
        raise ZoneModelError("meta is not an object")
    if meta.get("format") != FORMAT_NAME:
        raise ZoneModelError("wrong format")
    if not _is_int(meta.get("version")) or meta["version"] != FORMAT_VERSION:
        raise ZoneModelError("unsupported version")
    return meta


def _parse_zone_maps(meta: dict, classes: int, oom: int) -> dict:
    maps = meta.get("zone_maps")
    if not isinstance(maps, dict) or not maps:
        raise ZoneModelError("zone_maps invalid")
    expected = {c for c in range(classes) if c != oom}
    result: dict[str, dict[int, list[tuple[str, float]]]] = {}
    for layout, table in maps.items():
        if layout not in _LAYOUT_ZONES or not isinstance(table, dict):
            raise ZoneModelError("zone_maps layout invalid")
        valid = set(_LAYOUT_ZONES[layout])
        parsed: dict[int, list[tuple[str, float]]] = {}
        for key, entries in table.items():
            try:
                class_id = int(key)
            except (TypeError, ValueError):
                raise ZoneModelError("zone_maps class invalid") from None
            if str(class_id) != key or class_id not in expected:
                raise ZoneModelError("zone_maps class invalid")
            if not isinstance(entries, list) or not entries:
                raise ZoneModelError("zone_maps entry invalid")
            zones: list[tuple[str, float]] = []
            for entry in entries:
                if (
                    not isinstance(entry, list)
                    or len(entry) != 2
                    or not isinstance(entry[0], str)
                    or entry[0] not in valid
                    or not _is_number(entry[1])
                    or entry[1] <= 0
                ):
                    raise ZoneModelError("zone_maps entry invalid")
                zones.append((entry[0], float(entry[1])))
            if abs(sum(w for _, w in zones) - 1.0) > _WEIGHT_SUM_TOLERANCE:
                raise ZoneModelError("zone_maps weights must sum to 1")
            parsed[class_id] = zones
        if set(parsed) != expected:
            raise ZoneModelError("zone_maps classes incomplete")
        result[layout] = parsed
    return result


def resolve_zone_model_path(config_dir: str | Path, raw: str) -> Path | None:
    """Return the resolved path of an existing .npz file inside config_dir.

    Relative paths are taken relative to config_dir. Returns None for anything
    else (empty, missing, outside, not a file, wrong suffix); never raises.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        base = Path(config_dir).resolve(strict=True)
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = base / candidate
        resolved = candidate.resolve(strict=True)
        if (
            resolved.is_relative_to(base)
            and resolved.is_file()
            and resolved.suffix.lower() == ".npz"
        ):
            return resolved
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def _weight_count(hidden: int, layers: int, classes: int, models: int) -> int:
    per_model = classes * hidden + classes
    for layer in range(layers):
        size_in = INPUTS if layer == 0 else hidden
        per_model += 2 * (3 * hidden * (size_in + hidden) + 6 * hidden + hidden)
    return per_model * models


def _expected_shapes(
    hidden: int, layers: int, classes: int, models: int
) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {}
    for m in range(models):
        for layer in range(layers):
            size_in = INPUTS if layer == 0 else hidden
            for d in ("fw", "bw"):
                p = f"m{m}_l{layer}_{d}"
                shapes[f"{p}_wi"] = (3 * hidden, size_in)
                shapes[f"{p}_wh"] = (3 * hidden, hidden)
                shapes[f"{p}_bi"] = (3 * hidden,)
                shapes[f"{p}_bh"] = (3 * hidden,)
                shapes[f"{p}_h0"] = (hidden,)
        shapes[f"m{m}_fc_w"] = (classes, hidden)
        shapes[f"m{m}_fc_b"] = (classes,)
    return shapes


def load_zone_model(path: Path) -> ZoneModel:
    """Load and validate a model file. Raises ZoneModelError on any problem."""
    try:
        import numpy as np
    except ImportError:
        raise ZoneModelError("numpy not available") from None

    path = Path(path)
    _check_archive(path)
    try:
        with np.load(path, allow_pickle=False) as npz:
            names = set(npz.files)
            if "meta" not in names:
                raise ZoneModelError("meta missing")
            meta = _parse_meta(npz["meta"])
            window = _int_in(meta, "window", 1, 64)
            if not _is_int(meta.get("inputs")) or meta["inputs"] != INPUTS:
                raise ZoneModelError("meta inputs invalid")
            hidden = _int_in(meta, "hidden", 1, 1024)
            layers = _int_in(meta, "layers", 1, 4)
            classes = _int_in(meta, "classes", 2, 64)
            models = _int_in(meta, "models", 1, 8)
            if _weight_count(hidden, layers, classes, models) > MAX_WEIGHTS:
                raise ZoneModelError("model too large")
            oom = _int_in(meta, "out_of_mouth_class", 0, classes - 1)
            index = meta.get("input_index")
            if (
                not isinstance(index, list)
                or not all(_is_int(i) for i in index)
                or sorted(index) != list(range(INPUTS))
            ):
                raise ZoneModelError("meta input_index invalid")
            scale = _float_list(meta, "input_scale")
            mean = _float_list(meta, "input_mean")
            std = _float_list(meta, "input_std", positive=True)
            carry = meta.get("carry")
            if not isinstance(carry, str) or carry not in CARRY_MODES:
                raise ZoneModelError("meta carry invalid")
            cls_input = meta.get("classifier_input")
            if (
                not isinstance(cls_input, str)
                or cls_input not in CLASSIFIER_INPUTS
            ):
                raise ZoneModelError("meta classifier_input invalid")
            zone_maps = _parse_zone_maps(meta, classes, oom)

            shapes = _expected_shapes(hidden, layers, classes, models)
            if names != set(shapes) | {"meta"}:
                raise ZoneModelError("array names do not match")
            arrays: dict[str, Any] = {}
            for name, shape in shapes.items():
                arr = npz[name]
                if arr.dtype not in (np.float32, np.float16):
                    raise ZoneModelError(f"{name} has wrong dtype")
                if arr.shape != shape:
                    raise ZoneModelError(f"{name} has wrong shape")
                arr = arr.astype(np.float32)
                if not np.all(np.isfinite(arr)):
                    raise ZoneModelError(f"{name} is not finite")
                arrays[name] = arr
    except ZoneModelError:
        raise
    except Exception:  # noqa: BLE001 - any numpy/zip failure means a bad file
        raise ZoneModelError("model file could not be read") from None

    return ZoneModel(
        arrays=arrays,
        window=window,
        hidden=hidden,
        layers=layers,
        classes=classes,
        models=models,
        input_index=list(index),
        input_scale=scale,
        input_mean=mean,
        input_std=std,
        carry=carry,
        classifier_input=cls_input,
        out_of_mouth_class=oom,
        zone_maps=zone_maps,
    )


def _sigmoid(np, x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


class ZoneModel:
    """A validated ensemble of stacked bidirectional GRU classifiers."""

    def __init__(
        self,
        *,
        arrays,
        window,
        hidden,
        layers,
        classes,
        models,
        input_index,
        input_scale,
        input_mean,
        input_std,
        carry,
        classifier_input,
        out_of_mouth_class,
        zone_maps,
    ) -> None:
        import numpy as np

        self._np = np
        self._arrays = arrays
        self.window = window
        self.hidden = hidden
        self.layers = layers
        self.classes = classes
        self.models = models
        self.carry = carry
        self.classifier_input = classifier_input
        self.out_of_mouth_class = out_of_mouth_class
        self._zone_maps = zone_maps
        self._index = list(input_index)
        self._scale = np.array(input_scale, dtype=np.float32)
        self._mean = np.array(input_mean, dtype=np.float32)
        self._std = np.array(input_std, dtype=np.float32)
        self._class_weights = None
        self._front_classes_cache: frozenset[int] | None = None

    @property
    def front_classes(self) -> frozenset[int]:
        """Classes that map only to front zones (cached).

        Taken from the 16-zone map, or the 6-zone map when there is none.
        """
        if self._front_classes_cache is None:
            found: frozenset[int] = frozenset()
            for layout, front in (("16", FRONT_ZONES_16), ("6", FRONT_ZONES_6)):
                table = self._zone_maps.get(layout)
                if table is None:
                    continue
                found = frozenset(
                    class_id
                    for class_id, entries in table.items()
                    if entries and all(zone in front for zone, _ in entries)
                )
                break
            self._front_classes_cache = found
        return self._front_classes_cache

    def set_front_weight(self, enabled: bool) -> None:
        """Down-weight front classes in predict, or restore the default."""
        if not enabled:
            self._class_weights = None
            return
        front = self.front_classes
        if not front:
            _LOGGER.debug("Front weighting has no effect: model has no front classes")
            self._class_weights = None
            return
        weights = self._np.ones(self.classes, dtype=self._np.float32)
        for class_id in front:
            weights[class_id] = FRONT_CLASS_WEIGHT
        self._class_weights = weights

    @property
    def layouts(self) -> set[str]:
        return set(self._zone_maps)

    def zone_weights(self, layout: str, class_id: int) -> list[tuple[str, float]]:
        """Zones and weights for a class; empty for out of mouth or unknown."""
        return list(self._zone_maps.get(layout, {}).get(class_id, []))

    def new_state(self):
        """Initial hidden state: [model][layer][direction] arrays."""
        a = self._arrays
        return [
            [
                [a[f"m{m}_l{layer}_{d}_h0"].copy() for d in ("fw", "bw")]
                for layer in range(self.layers)
            ]
            for m in range(self.models)
        ]

    def _run_direction(self, seq, prefix: str, h, reverse: bool):
        """Run one GRU direction over seq [T, in]; return (outputs [T, H], final h)."""
        np = self._np
        a = self._arrays
        wi, wh = a[f"{prefix}_wi"], a[f"{prefix}_wh"]
        bi, bh = a[f"{prefix}_bi"], a[f"{prefix}_bh"]
        hid = self.hidden
        if reverse:
            seq = seq[::-1]
        gi_all = seq @ wi.T + bi
        out = np.empty((len(seq), hid), dtype=np.float32)
        for t in range(len(seq)):
            gi = gi_all[t]
            gh = wh @ h + bh
            z = _sigmoid(np, gi[:hid] + gh[:hid])
            r = _sigmoid(np, gi[hid : 2 * hid] + gh[hid : 2 * hid])
            n = np.tanh(gi[2 * hid :] + r * gh[2 * hid :])
            h = ((1.0 - z) * n + z * h).astype(np.float32)
            out[t] = h
        if reverse:
            out = out[::-1]
        return out, h

    def _run_model(self, m: int, x, state_m):
        """Return (probabilities [T, classes], final state for model m)."""
        np = self._np
        a = self._arrays
        seq = x
        final = []
        layer_sum = None
        for layer in range(self.layers):
            prefix = f"m{m}_l{layer}"
            fw, h_fw = self._run_direction(seq, f"{prefix}_fw", state_m[layer][0], False)
            bw, h_bw = self._run_direction(seq, f"{prefix}_bw", state_m[layer][1], True)
            seq = fw + bw
            final.append([h_fw, h_bw])
            layer_sum = seq if layer_sum is None else layer_sum + seq
        if self.classifier_input == "sum_layers":
            seq = layer_sum
        logits = seq @ a[f"m{m}_fc_w"].T + a[f"m{m}_fc_b"]
        logits = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True), final

    def predict(self, window_int8, state):
        """Classify a window of 6-tuples; return (class_id, next_state)."""
        np = self._np
        if not window_int8:
            raise ZoneModelError("empty window")
        raw = np.array(window_int8, dtype=np.float32)
        if raw.ndim != 2 or raw.shape[1] != INPUTS:
            raise ZoneModelError("window samples must have 6 values")
        x = (raw[:, self._index] * self._scale - self._mean) / self._std
        x = x.astype(np.float32)

        total = np.zeros((len(x), self.classes), dtype=np.float32)
        finals = []
        for m in range(self.models):
            probs, final = self._run_model(m, x, state[m])
            total += probs
            finals.append(final)

        if self._class_weights is not None:
            total = total * self._class_weights
        steps = np.argmax(total, axis=1)  # lowest index wins ties
        counts = np.bincount(steps, minlength=self.classes)
        class_id = int(np.argmax(counts))  # lowest id wins ties
        return class_id, self._next_state(finals)

    def _next_state(self, finals):
        """State for the next window according to the carry mode."""
        initial = self.new_state()
        if self.carry == "all":
            return finals
        if self.carry == "none":
            return initial
        for m in range(self.models):
            for layer in range(self.layers):
                initial[m][layer][0] = finals[m][layer][0]
        return initial

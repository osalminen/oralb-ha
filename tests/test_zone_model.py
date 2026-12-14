"""Zone model file loading, validation and the numpy GRU runner."""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import numpy as np

_PATH = (
    pathlib.Path(__file__).parents[1]
    / "custom_components"
    / "oralb_live"
    / "zone_model.py"
)
_SPEC = importlib.util.spec_from_file_location("zone_model_under_test", _PATH)
zm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(zm)

HIDDEN = 3
CLASSES = 4
WINDOW = 5


def _meta(**over) -> dict:
    meta = {
        "format": "oralb_live.zone_model",
        "version": 1,
        "window": WINDOW,
        "inputs": 6,
        "hidden": HIDDEN,
        "layers": 2,
        "classes": CLASSES,
        "models": 2,
        "input_index": [3, 4, 5, 0, 1, 2],
        "input_scale": [1.0, 2.0, 0.5, 1.0, 1.0, 1.0],
        "input_mean": [0.0, 0.1, 0.0, -0.1, 0.0, 0.0],
        "input_std": [1.0, 2.0, 1.5, 1.0, 3.0, 1.0],
        "carry": "all",
        "classifier_input": "last",
        "out_of_mouth_class": 3,
        "zone_maps": {
            "6": {
                "0": [["upper_right", 1.0]],
                "1": [["upper_left", 0.5], ["lower_left", 0.5]],
                "2": [["upper_front", 1.0]],
            },
            "16": {
                "0": [["upper_right_outer", 1.0]],
                "1": [["lower_left_inner", 1.0]],
                "2": [["upper_front_outer", 1.0]],
            },
        },
    }
    meta.update(over)
    return meta


def _arrays(meta: dict, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    h, layers = meta["hidden"], meta["layers"]
    out = {}
    for m in range(meta["models"]):
        for layer in range(layers):
            size_in = 6 if layer == 0 else h
            for d in ("fw", "bw"):
                p = f"m{m}_l{layer}_{d}"
                out[f"{p}_wi"] = rng.normal(0, 0.8, (3 * h, size_in))
                out[f"{p}_wh"] = rng.normal(0, 0.8, (3 * h, h))
                out[f"{p}_bi"] = rng.normal(0, 0.3, 3 * h)
                out[f"{p}_bh"] = rng.normal(0, 0.3, 3 * h)
                out[f"{p}_h0"] = rng.normal(0, 0.3, h)
        out[f"m{m}_fc_w"] = rng.normal(0, 1.0, (meta["classes"], h))
        out[f"m{m}_fc_b"] = rng.normal(0, 0.3, meta["classes"])
    return {k: v.astype(np.float32) for k, v in out.items()}


def _meta_array(meta) -> "np.ndarray":
    raw = meta if isinstance(meta, bytes) else json.dumps(meta).encode()
    return np.frombuffer(raw, dtype=np.uint8)


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)

    def write(self, meta=None, arrays=None, name="model.npz", **meta_over):
        meta = _meta(**meta_over) if meta is None else meta
        arrays = _arrays(meta) if arrays is None else arrays
        path = self.dir / name
        np.savez(path, meta=_meta_array(meta), **arrays)
        return path

    def assertRejected(self, path, fragment=None) -> None:
        with self.assertRaises(zm.ZoneModelError) as ctx:
            zm.load_zone_model(path)
        if fragment:
            self.assertIn(fragment, str(ctx.exception))


class LoadTests(_Base):
    def test_valid_load(self) -> None:
        model = zm.load_zone_model(self.write())
        self.assertEqual(model.window, WINDOW)
        self.assertEqual(model.layouts, {"6", "16"})
        self.assertEqual(model.zone_weights("6", 0), [("upper_right", 1.0)])
        self.assertEqual(
            model.zone_weights("6", 1), [("upper_left", 0.5), ("lower_left", 0.5)]
        )
        self.assertEqual(model.zone_weights("6", 3), [])
        self.assertEqual(model.zone_weights("16", 3), [])
        self.assertEqual(model.zone_weights("9", 0), [])

    def test_oversized_weight_count_rejected(self) -> None:
        meta = _meta(hidden=1024, layers=4, classes=64, models=8)
        self.assertRejected(self.write(meta, arrays={}), "too large")

    def test_single_layout_and_float16(self) -> None:
        meta = _meta()
        del meta["zone_maps"]["16"]
        arrays = {k: v.astype(np.float16) for k, v in _arrays(meta).items()}
        model = zm.load_zone_model(self.write(meta, arrays))
        self.assertEqual(model.layouts, {"6"})
        cls, _ = model.predict([(1, 2, 3, 4, 5, 6)] * WINDOW, model.new_state())
        self.assertIn(cls, range(CLASSES))

    def test_constants(self) -> None:
        self.assertEqual(len(zm.ZONES_6), 6)
        self.assertEqual(len(zm.ZONES_16), 16)
        self.assertEqual(len(set(zm.ZONES_16)), 16)
        self.assertEqual(zm.OUT_OF_MOUTH, "out_of_mouth")

    def test_zone_map_validation(self) -> None:
        good = _meta()["zone_maps"]

        def with_map(layout, table):
            maps = json.loads(json.dumps(good))
            maps[layout] = table
            return maps

        bad_maps = {
            "unknown zone": with_map("6", {**good["6"], "0": [["nope", 1.0]]}),
            "16 key in 6": with_map("6", {**good["6"], "0": [["upper_right_outer", 1.0]]}),
            "weights not 1": with_map("6", {**good["6"], "0": [["upper_right", 0.9]]}),
            "zero weight": with_map(
                "6", {**good["6"], "1": [["upper_left", 1.0], ["lower_left", 0.0]]}
            ),
            "missing class": with_map("6", {"0": good["6"]["0"], "1": good["6"]["1"]}),
            "oom class mapped": with_map("6", {**good["6"], "3": [["upper_right", 1.0]]}),
            "class out of range": with_map("6", {**good["6"], "9": [["upper_right", 1.0]]}),
            "class not int": with_map("6", {**good["6"], "x": [["upper_right", 1.0]]}),
            "empty entries": with_map("6", {**good["6"], "0": []}),
            "entry shape": with_map("6", {**good["6"], "0": [["upper_right"]]}),
            "bad layout key": {"7": good["6"]},
            "empty maps": {},
            "not a dict": [],
        }
        for label, maps in bad_maps.items():
            with self.subTest(label):
                self.assertRejected(self.write(zone_maps=maps))

    def test_meta_field_validation(self) -> None:
        cases = {
            "window 0": {"window": 0},
            "window 65": {"window": 65},
            "window bool": {"window": True},
            "inputs": {"inputs": 5},
            "hidden mismatch type": {"hidden": "3"},
            "layers 5": {"layers": 5},
            "classes 1": {"classes": 1},
            "models 9": {"models": 9},
            "input_index dup": {"input_index": [0, 0, 1, 2, 3, 4]},
            "input_index short": {"input_index": [0, 1, 2]},
            "std zero": {"input_std": [1, 1, 1, 0, 1, 1]},
            "scale text": {"input_scale": ["a"] * 6},
            "carry bool": {"carry": True},
            "carry unknown": {"carry": "backward"},
            "carry int": {"carry": 1},
            "cls input unknown": {"classifier_input": "mean"},
            "cls input type": {"classifier_input": None},
            "oom out of range": {"out_of_mouth_class": 4},
        }
        for label, over in cases.items():
            with self.subTest(label):
                path = self.write(meta=_meta(**over), arrays=_arrays(_meta()))
                self.assertRejected(path)

    def test_wrong_format_and_version(self) -> None:
        self.assertRejected(self.write(format="other"), "format")
        self.assertRejected(self.write(version=2), "version")
        self.assertRejected(self.write(version=True), "version")

    def test_bad_meta_json(self) -> None:
        arrays = _arrays(_meta())
        for raw in (b"{not json", b"\xff\xfe", b"[1, 2]", b""):
            with self.subTest(raw=raw):
                path = self.dir / "m.npz"
                np.savez(path, meta=_meta_array(raw), **arrays)
                self.assertRejected(path)

    def test_meta_wrong_dtype(self) -> None:
        path = self.dir / "m.npz"
        np.savez(path, meta=np.zeros(4, dtype=np.float32), **_arrays(_meta()))
        self.assertRejected(path)

    def test_missing_meta(self) -> None:
        path = self.dir / "m.npz"
        np.savez(path, **_arrays(_meta()))
        self.assertRejected(path, "meta")

    def test_missing_and_extra_array(self) -> None:
        arrays = _arrays(_meta())
        missing = dict(arrays)
        del missing["m1_fc_b"]
        self.assertRejected(self.write(arrays=missing, name="a.npz"))
        extra = dict(arrays, extra_thing=np.zeros(2, dtype=np.float32))
        self.assertRejected(self.write(arrays=extra, name="b.npz"))

    def test_wrong_shape(self) -> None:
        arrays = _arrays(_meta())
        arrays["m0_l1_bw_wh"] = np.zeros((3 * HIDDEN, HIDDEN + 1), dtype=np.float32)
        self.assertRejected(self.write(arrays=arrays), "shape")

    def test_wrong_dtype(self) -> None:
        for dtype in (np.float64, np.int32):
            with self.subTest(dtype=dtype):
                arrays = _arrays(_meta())
                arrays["m0_fc_b"] = arrays["m0_fc_b"].astype(dtype)
                self.assertRejected(self.write(arrays=arrays), "dtype")

    def test_non_finite(self) -> None:
        for bad in (np.nan, np.inf, -np.inf):
            with self.subTest(bad=bad):
                arrays = _arrays(_meta())
                arrays["m0_l0_fw_wi"][0, 0] = bad
                self.assertRejected(self.write(arrays=arrays), "finite")

    def test_file_too_big(self) -> None:
        path = self.write()
        with patch.object(zm, "MAX_FILE_BYTES", 10):
            self.assertRejected(path, "large")

    def test_uncompressed_too_big_and_too_many_members(self) -> None:
        path = self.write()
        with patch.object(zm, "MAX_UNCOMPRESSED_BYTES", 10):
            self.assertRejected(path, "large")
        with patch.object(zm, "MAX_MEMBERS", 3):
            self.assertRejected(path, "members")

    def test_garbage_and_non_npz(self) -> None:
        garbage = self.dir / "garbage.npz"
        garbage.write_bytes(b"this is not a zip file" * 10)
        self.assertRejected(garbage)
        npy = self.dir / "plain.npy"
        np.save(npy, np.zeros(3))
        self.assertRejected(npy)
        self.assertRejected(self.dir / "does_not_exist.npz")
        self.assertRejected(self.dir)

    def test_member_name_with_path_chars(self) -> None:
        for name in ("sub/x.npy", "../x.npy", "x.txt", "a b.npy", "x.npy.npy.exe"):
            with self.subTest(name=name):
                path = self.dir / "z.npz"
                with zipfile.ZipFile(path, "w") as zf:
                    zf.writestr(name, b"data")
                self.assertRejected(path, "member name")

    def test_pickled_object_array_rejected(self) -> None:
        arrays = _arrays(_meta())
        path = self.dir / "p.npz"
        np.savez(
            path,
            meta=_meta_array(_meta()),
            **{**arrays, "m0_fc_b": np.array([{"a": 1}] * CLASSES, dtype=object)},
        )
        self.assertRejected(path)

    def test_numpy_missing(self) -> None:
        import builtins

        real_import = builtins.__import__

        def fake(name, *a, **k):
            if name == "numpy":
                raise ImportError("no numpy")
            return real_import(name, *a, **k)

        with patch("builtins.__import__", fake):
            self.assertRejected(self.write(), "numpy not available")


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _ref_gru(xs, wi, wh, bi, bh, h0, reverse):
    """Straightforward per-element GRU (z, r, n; reset after) in float64."""
    hid = len(h0)
    h = [float(v) for v in h0]
    order = range(len(xs) - 1, -1, -1) if reverse else range(len(xs))
    outs = {}
    for t in order:
        x = [float(v) for v in xs[t]]
        gi = [sum(wi[i][j] * x[j] for j in range(len(x))) + bi[i] for i in range(3 * hid)]
        gh = [sum(wh[i][j] * h[j] for j in range(hid)) + bh[i] for i in range(3 * hid)]
        new = []
        for k in range(hid):
            z = _sig(gi[k] + gh[k])
            r = _sig(gi[hid + k] + gh[hid + k])
            n = math.tanh(gi[2 * hid + k] + r * gh[2 * hid + k])
            new.append((1 - z) * n + z * h[k])
        h = new
        outs[t] = list(h)
    return [outs[t] for t in range(len(xs))], h


class ResolvePathTests(_Base):
    def test_valid_relative_and_absolute(self) -> None:
        path = self.write()
        expected = path.resolve()
        self.assertEqual(zm.resolve_zone_model_path(self.dir, "model.npz"), expected)
        self.assertEqual(zm.resolve_zone_model_path(self.dir, str(path)), expected)

    def test_rejects_bad_input(self) -> None:
        self.write()
        (self.dir / "sub").mkdir()
        (self.dir / "notes.txt").write_bytes(b"x")
        with tempfile.TemporaryDirectory() as other:
            outside = pathlib.Path(other) / "m.npz"
            outside.write_bytes(b"x")
            cases = [
                str(outside),
                "../" + outside.name,
                "notes.txt",
                "sub",
                "missing.npz",
                "",
                "   ",
            ]
            for raw in cases:
                with self.subTest(raw=raw):
                    self.assertIsNone(zm.resolve_zone_model_path(self.dir, raw))

    def test_missing_config_dir(self) -> None:
        self.assertIsNone(
            zm.resolve_zone_model_path(self.dir / "nope", "model.npz")
        )


class GruTests(_Base):
    def _model(self, **over):
        return zm.load_zone_model(self.write(**over))

    def test_single_step_matches_reference(self) -> None:
        model = self._model(layers=1, models=1)
        a = model._arrays
        x = np.array([[0.5, -1.0, 0.25, 2.0, -0.5, 1.5]], dtype=np.float32)
        for d, rev in (("fw", False), ("bw", True)):
            p = f"m0_l0_{d}"
            out, h = model._run_direction(x, p, a[f"{p}_h0"], rev)
            ref, ref_h = _ref_gru(
                x.tolist(),
                a[f"{p}_wi"].tolist(),
                a[f"{p}_wh"].tolist(),
                a[f"{p}_bi"].tolist(),
                a[f"{p}_bh"].tolist(),
                a[f"{p}_h0"].tolist(),
                rev,
            )
            np.testing.assert_allclose(out, ref, atol=1e-5)
            np.testing.assert_allclose(h, ref_h, atol=1e-5)

    def test_hand_computed_zero_weights(self) -> None:
        # All weights zero: z = r = 0.5, n = tanh(0) = 0, h' = 0.5 * h.
        meta = _meta(layers=1, models=1)
        arrays = {k: np.zeros_like(v) for k, v in _arrays(meta).items()}
        for d in ("fw", "bw"):
            arrays[f"m0_l0_{d}_h0"] = np.array([1.0, -2.0, 4.0], dtype=np.float32)
        model = zm.load_zone_model(self.write(meta, arrays))
        x = np.zeros((2, 6), dtype=np.float32)
        out, h = model._run_direction(x, "m0_l0_fw", arrays["m0_l0_fw_h0"], False)
        np.testing.assert_allclose(out[0], [0.5, -1.0, 2.0])
        np.testing.assert_allclose(out[1], [0.25, -0.5, 1.0])
        np.testing.assert_allclose(h, [0.25, -0.5, 1.0])

    def test_full_network_matches_reference(self) -> None:
        meta = _meta(models=1)
        model = zm.load_zone_model(self.write(meta))
        a = model._arrays
        rng = np.random.default_rng(7)
        window = [tuple(int(v) for v in row) for row in rng.integers(-100, 100, (WINDOW, 6))]

        # Reference input conditioning, per the meta.
        xs = []
        for row in window:
            vals = []
            for i in meta["input_index"]:
                vals.append((row[i] * meta["input_scale"][len(vals)] - meta["input_mean"][len(vals)]) / meta["input_std"][len(vals)])
            xs.append(vals)
        seq = xs
        for layer in range(2):
            fw, _ = _ref_gru(seq, *(a[f"m0_l{layer}_fw_{s}"].tolist() for s in ("wi", "wh", "bi", "bh", "h0")), False)
            bw, _ = _ref_gru(seq, *(a[f"m0_l{layer}_bw_{s}"].tolist() for s in ("wi", "wh", "bi", "bh", "h0")), True)
            seq = [[f + b for f, b in zip(fr, br)] for fr, br in zip(fw, bw)]
        probs = []
        for row in seq:
            logits = [
                sum(a["m0_fc_w"][c][j] * row[j] for j in range(HIDDEN)) + a["m0_fc_b"][c]
                for c in range(CLASSES)
            ]
            m = max(logits)
            e = [math.exp(v - m) for v in logits]
            probs.append([v / sum(e) for v in e])

        x = (
            np.array(window, dtype=np.float32)[:, meta["input_index"]]
            * np.array(meta["input_scale"], dtype=np.float32)
            - np.array(meta["input_mean"], dtype=np.float32)
        ) / np.array(meta["input_std"], dtype=np.float32)
        got, _ = model._run_model(0, x.astype(np.float32), model.new_state()[0])
        np.testing.assert_allclose(got, probs, atol=1e-4)

    def test_state_shape_and_carry(self) -> None:
        window = [(10, -20, 30, 40, -50, 60)] * WINDOW
        carry = self._model(carry="all")
        init = carry.new_state()
        self.assertEqual(len(init), 2)
        self.assertEqual(len(init[0]), 2)
        self.assertEqual(len(init[0][0]), 2)
        _, nxt = carry.predict(window, init)
        changed = any(
            not np.allclose(nxt[m][layer][d], init[m][layer][d])
            for m in range(2)
            for layer in range(2)
            for d in range(2)
        )
        self.assertTrue(changed)

        fresh = self._model(carry="none", name="b.npz")
        init = fresh.new_state()
        _, nxt = fresh.predict(window, init)
        for m in range(2):
            for layer in range(2):
                for d in range(2):
                    np.testing.assert_array_equal(nxt[m][layer][d], init[m][layer][d])

    def test_carry_forward_only(self) -> None:
        model = self._model(carry="forward")
        window = [(100, -100, 90, -80, 70, -60)] * WINDOW
        init = model.new_state()
        _, nxt = model.predict(window, init)
        for m in range(2):
            for layer in range(2):
                self.assertFalse(np.allclose(nxt[m][layer][0], init[m][layer][0]))
                np.testing.assert_array_equal(nxt[m][layer][1], init[m][layer][1])

    def test_carry_all_carries_backward(self) -> None:
        model = self._model(carry="all")
        init = model.new_state()
        _, nxt = model.predict([(100, -100, 90, -80, 70, -60)] * WINDOW, init)
        self.assertFalse(np.allclose(nxt[0][0][1], init[0][0][1]))

    def test_classifier_input_matches_reference(self) -> None:
        for mode in ("last", "sum_layers"):
            with self.subTest(mode):
                meta = _meta(models=1, classifier_input=mode)
                model = zm.load_zone_model(self.write(meta, name=mode + ".npz"))
                a = model._arrays
                x = np.random.default_rng(3).normal(0, 1, (WINDOW, 6))
                seq, outs = x.tolist(), []
                for layer in range(2):
                    fw, _ = _ref_gru(seq, *(a[f"m0_l{layer}_fw_{s}"].tolist() for s in ("wi", "wh", "bi", "bh", "h0")), False)
                    bw, _ = _ref_gru(seq, *(a[f"m0_l{layer}_bw_{s}"].tolist() for s in ("wi", "wh", "bi", "bh", "h0")), True)
                    arr = np.array(fw) + np.array(bw)
                    seq = arr.tolist()
                    outs.append(arr)
                feats = outs[-1] if mode == "last" else outs[0] + outs[1]
                logits = feats @ a["m0_fc_w"].astype(np.float64).T + a["m0_fc_b"]
                e = np.exp(logits - logits.max(axis=1, keepdims=True))
                want = e / e.sum(axis=1, keepdims=True)
                got, _ = model._run_model(0, x.astype(np.float32), model.new_state()[0])
                np.testing.assert_allclose(got, want, atol=1e-4)

    def test_carry_state_changes_next_window(self) -> None:
        model = self._model(carry="all")
        window = [(100, -100, 90, -80, 70, -60)] * WINDOW
        init = model.new_state()
        _, state = model.predict(window, init)
        probs_a, _ = model._run_model(0, np.ones((WINDOW, 6), np.float32), init[0])
        probs_b, _ = model._run_model(0, np.ones((WINDOW, 6), np.float32), state[0])
        self.assertFalse(np.allclose(probs_a, probs_b))

    def test_predict_input_errors(self) -> None:
        model = self._model()
        with self.assertRaises(zm.ZoneModelError):
            model.predict([], model.new_state())
        with self.assertRaises(zm.ZoneModelError):
            model.predict([(1, 2, 3)], model.new_state())

    def _patched_predict(self, model, per_model_probs):
        calls = iter(per_model_probs)

        def fake(m, x, state_m):
            return np.array(next(calls), dtype=np.float32), []

        with patch.object(model, "_run_model", fake):
            cls, _ = model.predict([(0,) * 6] * WINDOW, model.new_state())
        return cls

    def test_argmax_tie_picks_lowest_index(self) -> None:
        model = self._model(models=1)
        probs = [[0.1, 0.4, 0.4, 0.1]] * WINDOW
        self.assertEqual(self._patched_predict(model, [probs]), 1)

    def test_vote_most_frequent_step_class(self) -> None:
        model = self._model(models=1)
        a, b = [0.1, 0.1, 0.7, 0.1], [0.7, 0.1, 0.1, 0.1]
        self.assertEqual(self._patched_predict(model, [[a, b, a, a, b]]), 2)

    def test_vote_tie_picks_lowest_class(self) -> None:
        model = self._model(models=1, window=4)
        a, b = [0.1, 0.1, 0.7, 0.1], [0.1, 0.7, 0.1, 0.1]
        with patch.object(
            model, "_run_model", lambda m, x, s: (np.array([a, b, a, b], np.float32), [])
        ):
            cls, _ = model.predict([(0,) * 6] * 4, model.new_state())
        self.assertEqual(cls, 1)

    def test_ensemble_sums_probabilities(self) -> None:
        model = self._model(models=2)
        # Model 0 prefers class 0 mildly, model 1 prefers class 1 strongly.
        # Majority-by-argmax would tie; summing probabilities picks class 1.
        m0 = [[0.5, 0.4, 0.05, 0.05]] * WINDOW
        m1 = [[0.0, 0.9, 0.05, 0.05]] * WINDOW
        self.assertEqual(self._patched_predict(model, [m0, m1]), 1)
        m1 = [[0.0, 0.2, 0.4, 0.4]] * WINDOW
        self.assertEqual(self._patched_predict(model, [m0, m1]), 1)

    def test_ensemble_uses_both_models_for_real(self) -> None:
        model = self._model(models=2)
        window = [(5, -7, 9, 11, -13, 15)] * WINDOW
        x = np.ones((WINDOW, 6), np.float32)
        st = model.new_state()
        p0, _ = model._run_model(0, x, st[0])
        p1, _ = model._run_model(1, x, st[1])
        expected_steps = np.argmax(p0 + p1, axis=1)
        expected = int(np.argmax(np.bincount(expected_steps, minlength=CLASSES)))
        with patch.object(
            model,
            "_run_model",
            lambda m, xx, s: (p0 if m == 0 else p1, []),
        ):
            cls, _ = model.predict(window, st)
        self.assertEqual(cls, expected)

    # Front down-weighting. Fixture classes: 0 right side, 1 left side,
    # 2 front, 3 out of mouth.
    def _weighted(self, probs, enabled=True, **over):
        model = self._model(models=1, **over)
        model.set_front_weight(enabled)
        return self._patched_predict(model, [[probs] * WINDOW])

    def test_front_weight_off_is_unchanged(self) -> None:
        model = self._model(models=1)
        self.assertIsNone(model._class_weights)
        self.assertEqual(self._patched_predict(model, [[[0.1, 0.1, 0.6, 0.2]] * WINDOW]), 2)
        model.set_front_weight(False)
        self.assertIsNone(model._class_weights)
        self.assertEqual(self._patched_predict(model, [[[0.1, 0.1, 0.6, 0.2]] * WINDOW]), 2)

    def test_front_weight_on_flips_close_front_win(self) -> None:
        probs = [0.1, 0.4, 0.45, 0.05]
        self.assertEqual(self._weighted(probs, enabled=False), 2)
        self.assertEqual(self._weighted(probs, enabled=True), 1)

    def test_front_weight_on_keeps_clear_front_win(self) -> None:
        self.assertEqual(self._weighted([0.1, 0.25, 0.6, 0.05]), 2)

    def test_front_weight_applies_to_ensemble_sum(self) -> None:
        model = self._model(models=2)
        model.set_front_weight(True)
        m0 = [[0.0, 0.4, 0.5, 0.1]] * WINDOW
        m1 = [[0.0, 0.4, 0.5, 0.1]] * WINDOW
        self.assertEqual(self._patched_predict(model, [m0, m1]), 1)

    def test_front_weight_tie_still_lowest_index(self) -> None:
        # Front class 2 scaled to 0.4 ties side class 0 at 0.4; lowest wins.
        self.assertEqual(self._weighted([0.4, 0.0, 0.8, 0.0]), 0)

    def test_front_weight_out_of_mouth_unaffected(self) -> None:
        self.assertEqual(self._weighted([0.0, 0.0, 0.1, 0.9]), 3)
        model = self._model(models=1)
        model.set_front_weight(True)
        self.assertEqual(float(model._class_weights[3]), 1.0)

    def test_front_classes_derived_from_zone_maps(self) -> None:
        self.assertEqual(self._model().front_classes, frozenset({2}))
        maps = {
            "6": {
                "0": [["upper_front", 1.0]],
                "1": [["upper_front", 0.5], ["upper_left", 0.5]],
                "2": [["lower_right", 1.0]],
            },
            "16": {
                "0": [["upper_right_outer", 1.0]],
                "1": [["upper_front_inner", 0.5], ["lower_front_inner", 0.5]],
                "2": [["lower_front_outer", 0.5], ["upper_left_inner", 0.5]],
            },
        }
        model = self._model(zone_maps=maps)
        self.assertEqual(model.front_classes, frozenset({1}))

    def test_front_weight_both_jaw_front_class_counts(self) -> None:
        maps = {
            "16": {
                "0": [["upper_right_outer", 1.0]],
                "1": [["upper_front_outer", 0.5], ["lower_front_outer", 0.5]],
                "2": [["lower_left_inner", 1.0]],
            },
        }
        self.assertEqual(self._weighted([0.1, 0.5, 0.4, 0.0], zone_maps=maps), 2)

    def test_front_weight_six_zone_fallback(self) -> None:
        maps = {
            "6": {
                "0": [["upper_right", 1.0]],
                "1": [["lower_front", 1.0]],
                "2": [["lower_left", 1.0]],
            },
        }
        model = self._model(zone_maps=maps)
        self.assertEqual(model.front_classes, frozenset({1}))
        self.assertEqual(self._weighted([0.1, 0.5, 0.4, 0.0], zone_maps=maps), 2)

    def test_front_weight_no_front_classes_no_effect(self) -> None:
        maps = {
            "6": {
                "0": [["upper_right", 1.0]],
                "1": [["lower_left", 1.0]],
                "2": [["lower_right", 1.0]],
            },
        }
        model = self._model(models=1, zone_maps=maps)
        self.assertEqual(model.front_classes, frozenset())
        model.set_front_weight(True)
        self.assertIsNone(model._class_weights)
        probs = [0.1, 0.2, 0.6, 0.1]
        self.assertEqual(self._patched_predict(model, [[probs] * WINDOW]), 2)


if __name__ == "__main__":
    unittest.main()

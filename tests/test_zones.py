import importlib
import json
import pathlib
import sys
import types
import unittest

COMPONENT_PATH = (
    pathlib.Path(__file__).parents[1] / "custom_components" / "oralb_live"
)
_PACKAGE = types.ModuleType("oralb_live")
_PACKAGE.__path__ = [str(COMPONENT_PATH)]
sys.modules.setdefault("oralb_live", _PACKAGE)
z = importlib.import_module("oralb_live.zones")


def rec(i):
    return types.SimpleNamespace(
        gyro_x=i,
        gyro_y=i + 1,
        gyro_z=i + 2,
        motion_x=i + 3,
        motion_y=i + 4,
        motion_z=i + 5,
    )


class CoverageTests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(len(z.ZONES_6), 6)
        self.assertEqual(len(z.ZONES_16), 16)
        self.assertEqual(z.ZONES_16[0], "upper_right_outer")
        self.assertEqual(z.ZONES_16[12], "upper_front_outer")
        self.assertAlmostEqual(sum(z.TARGETS_6.values()), 120.0)
        self.assertAlmostEqual(sum(z.TARGETS_16.values()), 120.0)

    def test_zone_cap_and_round(self):
        self.assertEqual(z.zone_coverage_pct(30, 22.5), 100)
        self.assertEqual(z.zone_coverage_pct(11.25, 22.5), 50)
        self.assertEqual(z.zone_coverage_pct(-1, 22.5), 0)

    def test_total(self):
        secs = {"upper_right": 100.0, "upper_left": 11.25}
        self.assertEqual(
            z.total_coverage_pct(secs, z.TARGETS_6), round(33.75 / 120 * 100)
        )
        full = {k: 99.0 for k in z.TARGETS_16}
        self.assertEqual(z.total_coverage_pct(full, z.TARGETS_16), 100)


class SmootherTests(unittest.TestCase):
    def test_first_label_immediate(self):
        self.assertEqual(z.DisplaySmoother().push("a"), "a")

    def test_single_blips_ignored(self):
        s = z.DisplaySmoother()
        s.push("a")
        self.assertEqual(s.push("b"), "a")
        self.assertEqual(s.push("a"), "a")
        self.assertEqual(s.push("c"), "a")

    def test_two_of_three_switches(self):
        s = z.DisplaySmoother()
        s.push("a")
        s.push("b")
        self.assertEqual(s.push("b"), "b")

    def test_out_of_mouth_is_a_label(self):
        s = z.DisplaySmoother()
        s.push("a")
        s.push(z.OUT_OF_MOUTH)
        self.assertEqual(s.push(z.OUT_OF_MOUTH), z.OUT_OF_MOUTH)
        s.push("a")
        self.assertEqual(s.push("a"), "a")

    def test_reset(self):
        s = z.DisplaySmoother()
        s.push("a")
        s.push("a")
        s.reset()
        self.assertEqual(s.push("b"), "b")


class AccumulatorTests(unittest.TestCase):
    def test_bad_layout(self):
        with self.assertRaises(ValueError):
            z.ZoneAccumulator("8")

    def test_six_single(self):
        a = z.ZoneAccumulator("6")
        d = a.apply_window([("upper_front", 1.0)], 1.0, False)
        self.assertEqual(d, "upper_front")
        self.assertEqual(a.zone_seconds["upper_front"], 1.0)

    def test_empty(self):
        a = z.ZoneAccumulator("6")
        self.assertEqual(a.apply_window([], 1.0, True), z.OUT_OF_MOUTH)
        self.assertEqual(sum(a.zone_seconds.values()), 0.0)

    def test_display_lags_credit_is_raw(self):
        for layout, first, other in (
            ("16", "upper_right_outer", "upper_right_inner"),
            ("6", "upper_right", "lower_left"),
        ):
            a = z.ZoneAccumulator(layout)
            a.apply_window([(first, 1.0)], 1.0, False)
            a.apply_window([(first, 1.0)], 1.0, False)
            self.assertEqual(a.apply_window([(other, 1.0)], 1.0, False), first)
            self.assertEqual(a.zone_seconds[first], 2.0)
            self.assertEqual(a.zone_seconds[other], 1.0)
            self.assertEqual(a.apply_window([(other, 1.0)], 1.0, False), other)

    def test_accumulator_reset_clears_display_history(self):
        a = z.ZoneAccumulator("6")
        a.apply_window([("upper_right", 1.0)], 1.0, False)
        a.reset()
        self.assertEqual(a.apply_window([("lower_left", 1.0)], 1.0, False), "lower_left")

    def test_split_and_high_pressure(self):
        a = z.ZoneAccumulator("6")
        d = a.apply_window([("upper_left", 0.25), ("lower_left", 0.75)], 2.0, True)
        self.assertEqual(d, "upper_left")
        self.assertAlmostEqual(a.zone_seconds["upper_left"], 0.5)
        self.assertAlmostEqual(a.zone_seconds["lower_left"], 1.5)
        attrs = a.attributes()
        self.assertEqual(attrs["zone_high_pressure_seconds"]["lower_left"], 1.5)

    def test_split_16_credits_raw(self):
        a = z.ZoneAccumulator("16")
        a.apply_window([("upper_right_outer", 1.0)], 1.0, False)
        a.apply_window([("upper_right_outer", 1.0)], 1.0, False)
        d = a.apply_window(
            [("upper_right_inner", 0.5), ("upper_right_chewing", 0.5)], 1.0, False
        )
        self.assertEqual(d, "upper_right_outer")  # display lags
        self.assertEqual(a.zone_seconds["upper_right_inner"], 0.5)

    def test_attributes(self):
        a = z.ZoneAccumulator("6")
        a.apply_window([("upper_right", 1.0)], 1.0 / 3, False)
        attrs = a.attributes()
        self.assertEqual(attrs["zone_layout"], 6)
        self.assertEqual(attrs["zone_seconds"]["upper_right"], 0.3)
        self.assertEqual(a.zone_seconds["upper_right"], 1.0 / 3)
        self.assertEqual(attrs["zone_coverage_pct"]["upper_right"], 1)
        self.assertEqual(attrs["zone_target_seconds"]["upper_front"], 15.0)
        self.assertIsInstance(attrs["coverage_pct"], int)

    def test_reset(self):
        a = z.ZoneAccumulator("16")
        a.apply_window([("upper_right_outer", 1.0)], 1.0, True)
        a.reset()
        self.assertEqual(sum(a.zone_seconds.values()), 0.0)
        self.assertEqual(
            sum(a.snapshot()["zone_high_pressure_seconds"].values()), 0.0
        )
        self.assertEqual(
            a.apply_window([("upper_right_inner", 1.0)], 1.0, False),
            "upper_right_inner",
        )

    def test_snapshot_merge_roundtrip(self):
        a = z.ZoneAccumulator("6")
        a.apply_window([("upper_right", 1.0)], 2.0, True)
        snap = json.loads(json.dumps(a.snapshot()))
        b = z.ZoneAccumulator.from_snapshot(snap)
        self.assertEqual(b.zone_seconds, a.zone_seconds)
        b.merge(snap)
        self.assertEqual(b.zone_seconds["upper_right"], 4.0)
        self.assertEqual(
            b.snapshot()["zone_high_pressure_seconds"]["upper_right"], 4.0
        )

    def test_merge_other_layout_ignored(self):
        a = z.ZoneAccumulator("6")
        b = z.ZoneAccumulator("16")
        b.apply_window([("upper_right_outer", 1.0)], 1.0, False)
        a.merge(b.snapshot())
        self.assertEqual(sum(a.zone_seconds.values()), 0.0)


class EstimatorTests(unittest.TestCase):
    def test_windowing_uses_second_record(self):
        e = z.ZoneEstimator(3, "6")
        self.assertAlmostEqual(e.window_seconds, 3 / 25.0)
        self.assertIsNone(e.add_records([rec(100), rec(0)]))
        self.assertIsNone(e.add_records([rec(100), rec(10)]))
        out = e.add_records([rec(100), rec(20)])
        self.assertEqual(
            out,
            [(0, 1, 2, 3, 4, 5), (10, 11, 12, 13, 14, 15), (20, 21, 22, 23, 24, 25)],
        )
        self.assertIsNone(e.add_records([rec(1), rec(1)]))

    def test_clear_and_short_records(self):
        e = z.ZoneEstimator(2, "16")
        e.add_records([rec(1), rec(1)])
        e.clear()
        self.assertIsNone(e.add_records([rec(2), rec(2)]))
        self.assertIsNone(e.add_records([rec(2)]))
        self.assertEqual(len(e.add_records([rec(3), rec(3)])), 2)


if __name__ == "__main__":
    unittest.main()

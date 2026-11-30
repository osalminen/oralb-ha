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
        self.assertAlmostEqual(sum(z.TARGETS_16.values()), 112.0)
        self.assertEqual(z.CAP_16, 7.5)
        self.assertEqual(z.TARGET_16, 7.0)
        self.assertEqual(z.TARGETS_6["upper_right"], 22.5)
        self.assertEqual(z.TARGETS_6["lower_front"], 15.0)
        self.assertEqual(set(z.TARGETS_16.values()), {7.0})

    def test_zone_cap_and_round(self):
        self.assertEqual(z.zone_coverage_pct(30, 22.5), 100)
        self.assertEqual(z.zone_coverage_pct(11.25, 22.5), 50)
        self.assertEqual(z.zone_coverage_pct(-1, 22.5), 0)
        self.assertEqual(z.zone_coverage_pct(6.99, 7.0), 99)
        self.assertEqual(z.zone_coverage_pct(7.0, 7.0), 100)

    def test_total(self):
        secs = {"upper_right": 100.0, "upper_left": 11.25}
        # mean of per-zone percentages (100, 50, 0, 0, 0, 0), floored
        self.assertEqual(z.total_coverage_pct(secs, z.TARGETS_6), 25)
        # the weighted form would give 28
        self.assertNotEqual(
            z.total_coverage_pct(secs, z.TARGETS_6), round(33.75 / 120 * 100)
        )
        full = {k: 99.0 for k in z.TARGETS_16}
        self.assertEqual(z.total_coverage_pct(full, z.TARGETS_16), 100)


class LabelTests(unittest.TestCase):
    def test_raw_label_changes_at_once(self):
        a = z.ZoneAccumulator("6")
        self.assertEqual(a.apply_window([("upper_right", 1.0)], 1.0, False), "upper_right")
        self.assertEqual(a.apply_window([("lower_left", 1.0)], 1.0, False), "lower_left")
        self.assertEqual(a.apply_window([("upper_right", 1.0)], 1.0, False), "upper_right")

    def test_both_jaw_pairs(self):
        for layout, pairs in (("16", z.BOTH_JAW_16), ("6", z.BOTH_JAW_6)):
            self.assertEqual(len(pairs), 3)
            for pair, state in pairs.items():
                a = z.ZoneAccumulator(layout)
                first, second = sorted(pair)
                d = a.apply_window([(first, 0.5), (second, 0.5)], 2.0, False)
                self.assertEqual(d, state)
                self.assertAlmostEqual(a.zone_seconds[first], 1.0)
                self.assertAlmostEqual(a.zone_seconds[second], 1.0)

    def test_both_jaw_state_names(self):
        self.assertEqual(
            sorted(z.both_jaw_states("16")),
            ["front_outer_both", "left_outer_both", "right_outer_both"],
        )
        self.assertEqual(
            sorted(z.both_jaw_states("6")),
            ["front_both", "left_both", "right_both"],
        )

    def test_non_pair_split_returns_first_zone(self):
        a = z.ZoneAccumulator("16")
        d = a.apply_window(
            [("upper_right_inner", 0.5), ("upper_right_chewing", 0.5)], 1.0, False
        )
        self.assertEqual(d, "upper_right_inner")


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

    def test_split_and_high_pressure(self):
        a = z.ZoneAccumulator("6")
        d = a.apply_window([("upper_left", 0.25), ("lower_left", 0.75)], 2.0, True)
        self.assertEqual(d, "left_both")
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
        self.assertEqual(d, "upper_right_inner")
        self.assertEqual(a.zone_seconds["upper_right_inner"], 0.5)

    def _acc16(self, **secs):
        a = z.ZoneAccumulator("16")
        for zone, sec in secs.items():
            a.apply_window([(zone, 1.0)], sec, False)
        return a

    def test_cap_16(self):
        a = self._acc16(upper_front_outer=9.0)
        self.assertEqual(a.zone_seconds["upper_front_outer"], 7.5)

    def test_outer_surplus_into_chewing(self):
        a = self._acc16(upper_right_outer=8.0)
        self.assertEqual(a.zone_seconds["upper_right_outer"], 7.5)
        self.assertAlmostEqual(a.zone_seconds["upper_right_chewing"], 0.5)
        self.assertEqual(a.zone_seconds["upper_right_inner"], 0.0)

    def test_inner_surplus_into_chewing(self):
        a = self._acc16(lower_left_inner=8.0)
        self.assertAlmostEqual(a.zone_seconds["lower_left_chewing"], 0.5)

    def test_chewing_surplus_inner_then_outer(self):
        a = self._acc16(upper_left_chewing=8.0)
        self.assertAlmostEqual(a.zone_seconds["upper_left_inner"], 0.5)
        self.assertEqual(a.zone_seconds["upper_left_outer"], 0.0)
        a = self._acc16(upper_left_inner=7.0, upper_left_chewing=15.0)
        self.assertEqual(a.zone_seconds["upper_left_chewing"], 7.5)
        self.assertEqual(a.zone_seconds["upper_left_inner"], 7.5)
        self.assertAlmostEqual(a.zone_seconds["upper_left_outer"], 7.0)

    def test_front_surplus_dropped(self):
        a = self._acc16(upper_front_inner=10.0)
        self.assertEqual(sum(a.zone_seconds.values()), 7.5)

    def test_both_jaw_halves_capped_separately(self):
        a = z.ZoneAccumulator("16")
        a.apply_window(
            [("upper_right_outer", 0.5), ("lower_right_outer", 0.5)], 20.0, False
        )
        s = a.zone_seconds
        self.assertEqual(s["upper_right_outer"], 7.5)
        self.assertEqual(s["lower_right_outer"], 7.5)
        self.assertEqual(s["upper_right_chewing"], 2.5)
        self.assertEqual(s["lower_right_chewing"], 2.5)

    def test_overflow_one_level_only(self):
        a = self._acc16(upper_right_chewing=7.5, upper_right_outer=9.0)
        s = a.zone_seconds
        self.assertEqual(s["upper_right_outer"], 7.5)
        self.assertEqual(s["upper_right_chewing"], 7.5)
        self.assertEqual(s["upper_right_inner"], 0.0)

    def test_high_pressure_uncapped(self):
        a = z.ZoneAccumulator("16")
        a.apply_window([("upper_front_outer", 1.0)], 10.0, True)
        self.assertEqual(a.zone_seconds["upper_front_outer"], 7.5)
        self.assertEqual(
            a.attributes()["zone_high_pressure_seconds"]["upper_front_outer"], 10.0
        )

    def test_all_covered_16(self):
        a = z.ZoneAccumulator("16")
        for zone in z.ZONES_16:
            a.apply_window([(zone, 1.0)], 7.0, False)
        attrs = a.attributes()
        self.assertIs(attrs["zone_all_covered"], False)
        self.assertEqual(attrs["coverage_pct"], 100)
        self.assertEqual(attrs["zone_target_seconds"]["upper_right_outer"], 7.0)
        for zone in z.ZONES_16:
            a.apply_window([(zone, 1.0)], 0.5, False)
        self.assertIs(a.attributes()["zone_all_covered"], True)

    def test_all_covered_6(self):
        a = z.ZoneAccumulator("6")
        self.assertIs(a.attributes()["zone_all_covered"], False)
        for zone, t in z.TARGETS_6.items():
            a.apply_window([(zone, 1.0)], t, False)
        self.assertIs(a.attributes()["zone_all_covered"], True)

    def test_merge_16_stays_capped_and_overflows(self):
        a = self._acc16(upper_right_outer=6.0)
        b = self._acc16(upper_right_outer=6.0)
        a.merge(b.snapshot())
        s = a.zone_seconds
        self.assertEqual(s["upper_right_outer"], 7.5)
        self.assertAlmostEqual(s["upper_right_chewing"], 4.5)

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

    def test_merge_skips_invalid_values(self):
        for layout, zone in (("6", "upper_right"), ("16", "upper_right_outer")):
            a = z.ZoneAccumulator(layout)
            snap = a.snapshot()
            for bad in (float("nan"), float("inf"), -3.0, True):
                snap["zone_seconds"][zone] = bad
                snap["zone_high_pressure_seconds"][zone] = bad
                a.merge(snap)
            self.assertEqual(sum(a.zone_seconds.values()), 0.0)
            self.assertEqual(sum(a.snapshot()["zone_high_pressure_seconds"].values()), 0.0)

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

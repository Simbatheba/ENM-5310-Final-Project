"""Hand-computable checks for the expanded study's paired comparisons."""

from math import inf, nan, sqrt
import unittest

from viscoelastic.expanded_stats import BASELINES, INITIALIZATIONS, SCENARIOS, SEEDS, SMOKE_SEEDS, summarize
from viscoelastic.protocols import expanded_protocols


def example(seeds=SMOKE_SEEDS):
    tests = [p for p in expanded_protocols() if p.split == "test"]
    fits = [(m, "") for m in BASELINES] + [("neural", i) for i in INITIALIZATIONS]
    for scale, seed in enumerate(seeds, 1):
        for scenario in SCENARIOS:
            for model, init in fits:
                for j, p in enumerate(tests):
                    # The two neural starts err on disjoint sets of flows.
                    reference = 10. if j == 0 else 1.
                    pct = {701: 100. * scale if j == 0 else 0.,
                           702: 0. if j == 0 else 100. * scale,
                           "": 25. * scale - 15.}[init]
                    if model == "ucm":
                        pct = 24. if j == 0 else 0.
                    yield dict(seed=seed, scenario=scenario, model=model, initialization=init,
                               protocol=p.name, kind=p.kind, reference_rms=reference,
                               relative_pct=pct, frobenius_rmse=reference * pct / 100)


def select(rows, group, model=None):
    return next(r for r in rows if r["scenario"] == "full" and r["group"] == group
                and r.get("model") == model)


class ExpandedStatsTests(unittest.TestCase):
    def test_average_starts_before_seed_statistics_and_paired_differences(self):
        summary, paired = summarize(reversed(list(example())))
        self.assertEqual((len(summary), len(paired)), (120, 30))
        score = select(summary, "equal", "neural")
        self.assertEqual((score["seed_3101"], score["seed_3102"]), (50., 100.))
        self.assertEqual(score["mean_pct"], 75.)
        self.assertAlmostEqual(score["sample_sd_pct"], 50. / sqrt(2))
        self.assertAlmostEqual(score["mean_init_gap_pp"], 1.5 * 2200 / 24)
        diff = select(paired, "equal")
        self.assertEqual((diff["seed_3101"], diff["seed_3102"]), (40., 65.))
        self.assertEqual(diff["mean_pp"], 52.5)
        self.assertAlmostEqual(diff["sample_sd_pp"], 25. / sqrt(2))

    def test_pool_each_start_separately_and_average_within_family(self):
        summary, _ = summarize(example(SEEDS))
        neural = select(summary, "pooled", "neural")
        expected = 50. * (10 + sqrt(23)) / sqrt(100 + 23)
        self.assertAlmostEqual(neural["seed_3101"], expected)
        self.assertAlmostEqual(neural["seed_3105"], 5 * expected)
        self.assertEqual(select(summary, "equal", "ucm")["mean_pct"], 1.)
        self.assertEqual(select(summary, "startup", "ucm")["mean_pct"], 8.)
        self.assertEqual(select(summary, "extension", "ucm")["mean_pct"], 0.)
        self.assertEqual(select(summary, "extension", "ucm")["mean_init_gap_pp"], "")

    def test_one_failed_start_invalidates_only_affected_scores(self):
        rows = list(example())
        bad = next(r for r in rows if r["model"] == "neural")
        bad.update(relative_pct=nan, frobenius_rmse=inf)
        summary, paired = summarize(rows)
        for group in ("equal", "pooled", bad["kind"]):
            score = select(summary, group, "neural")
            self.assertEqual(score["failed_seeds"], 1)
            self.assertEqual(score["seed_3101"], "")
            self.assertNotEqual(score["seed_3102"], "")
            self.assertEqual((score["mean_pct"], score["sample_sd_pct"], score["mean_init_gap_pp"]),
                             ("", "", ""))
            self.assertEqual(select(paired, group)["mean_pp"], "")
        self.assertEqual(select(paired, "extension")["failed_seeds"], 0)

    def test_incomplete_or_mismatched_inputs_rejected(self):
        rows = list(example())
        for invalid in (rows[1:], rows + rows[:1], [r for r in rows if r["seed"] == 3101],
                        [r for r in rows if r["initialization"] != 702],
                        [r for r in rows if r["scenario"] != "reduced"],
                        [r for r in rows if r["protocol"] != rows[0]["protocol"]]):
            with self.assertRaises(ValueError):
                summarize(invalid)
        for change in (dict(kind="wrong"), dict(reference_rms=2.), dict(initialization=700)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize([dict(rows[0], **change), *rows[1:]])


if __name__ == "__main__":
    unittest.main()

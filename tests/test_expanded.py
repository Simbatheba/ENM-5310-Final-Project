"""Check the expanded design and the boundary between validation and testing."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from viscoelastic.expanded import candidates, choose_width, commit_once, locked_selection, make_study


class ExpandedTests(unittest.TestCase):
    def test_design(self):
        cfg = make_study()
        self.assertEqual(Counter(p["split"] for p in cfg["protocols"]),
                         {"train": 9, "val": 8, "test": 24})
        self.assertEqual(len(set(cfg["seeds"])), 5)
        self.assertEqual((cfg["particles"], cfg["steps"]), (16384, 1536))
        self.assertEqual(len(list(candidates(cfg))), 9)
        self.assertEqual(len(list(candidates(cfg, [16]))), 5)
        self.assertEqual(make_study(True)["protocols"], cfg["protocols"])

    def test_bad_controls(self):
        for option in (dict(patience=0), dict(min_epochs=-1), dict(max_epochs=0),
                       dict(check_every=0), dict(min_delta=-.5), dict(min_delta=float("nan"))):
            with self.subTest(option=option), self.assertRaises(ValueError):
                make_study(**option)

    def test_selection_averages_full_validation_only(self):
        rows = [dict(model="neural", width=w, scenario="full", best_val_pct=v)
                for w, values in ((32, [4, 4]), (16, [3, 5]), (8, [1, 9])) for v in values]
        rows.extend([dict(model="neural", width=8, scenario=s, best_val_pct=.1)
                     for s in ("reduced", "noisy")])
        self.assertEqual(choose_width(rows), (16, {8: 5., 16: 4., 32: 4.}))
        with self.assertRaises(ValueError):
            choose_width([])

    def test_lock_required_and_configuration_protected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = make_study(smoke=True)
            with self.assertRaisesRegex(ValueError, "before testing"):
                locked_selection(root, cfg)
            commit_once(root / "study.json", cfg)
            commit_once(root / "study.json", cfg)
            with self.assertRaisesRegex(ValueError, "fresh run directory"):
                commit_once(root / "study.json", make_study(smoke=True, patience=4))


if __name__ == "__main__":
    unittest.main()

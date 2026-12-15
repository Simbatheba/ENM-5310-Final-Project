"""Small deterministic checks for validation stopping and fixed-budget fitting."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from viscoelastic import fitting
from viscoelastic.models import init_params, predict


class StoppingTests(unittest.TestCase):
    def setUp(self):
        self.g = np.zeros((1, 2, 1, 3, 3, 3))
        self.g[..., 0, 1] = 1.
        self.y = np.zeros((1, 3, 3, 3))
        self.y[0, 1:, 0, 1] = self.y[0, 1:, 1, 0] = [.16, .32]
        self.dt = .1
        self.options = dict(seed=3, width=3)

    def early(self, **kwargs):
        options = dict(self.options, max_epochs=10, min_epochs=0, check_every=1, patience=2)
        options.update(kwargs)
        return fitting.fit_early(self.g, self.dt, self.y, self.g, self.y, **options)

    def test_restores_exact_validation_checkpoint(self):
        # Construct a validation target attained exactly at update two, while
        # the training loss keeps falling through the remaining updates.
        expected, _ = fitting.fit_model("neural", self.g, self.dt, self.y, epochs=2, **self.options)
        target = predict("neural", expected, self.g, self.dt)
        restored, log = fitting.fit_early(self.g, self.dt, self.y, self.g, target, **self.options,
                                          max_epochs=8, min_epochs=0, check_every=1, patience=2, min_delta=0)
        self.assertEqual((log["best_epoch"], log["best_val_pct"]), (2, 0.))
        self.assertEqual((log["stopped_epoch"], log["stop_reason"]), (4, "patience"))
        self.assertLess(log["objective"][-1], log["objective"][2])
        for key in expected:
            np.testing.assert_array_equal(restored[key], expected[key])

    def test_cap_and_equal_flow_score_including_initial_sample(self):
        gradients = np.repeat(self.g, 2, axis=0)
        targets = np.concatenate([self.y, self.y * 100])
        targets[0, 0, 0, 0] = 1.
        _, log = fitting.fit_early(self.g, self.dt, self.y, gradients, targets, **self.options,
                                   max_epochs=5, min_epochs=0, check_every=2, patience=10)
        self.assertEqual([row["epoch"] for row in log["validation"]], [0, 2, 4, 5])
        self.assertEqual((log["stopped_epoch"], log["stop_reason"]), (5, "max_epochs"))
        self.assertEqual(len(log["objective"]), 6)
        initial = init_params("neural", **self.options)
        prediction = np.asarray(predict("neural", initial, gradients, self.dt))
        expected = 100 * np.mean([np.linalg.norm(a - b) / np.linalg.norm(b)
                                  for a, b in zip(prediction, targets)])
        self.assertAlmostEqual(log["validation"][0]["val_pct"], expected)

    def test_small_gains_accumulate_but_exact_minimum_is_kept(self):
        scores = [10., 9.996, 9.992, 9.989, 9.987, 9.986, 9.987]
        with patch.object(fitting, "_validation_pct", side_effect=scores):
            _, log = self.early(patience=3, min_delta=.01)
        self.assertEqual([row["stale_checks"] for row in log["validation"]], [0, 1, 2, 0, 1, 2, 3])
        self.assertEqual((log["best_epoch"], log["best_val_pct"]), (5, 9.986))

    def test_ties_do_not_reset_patience_and_warmup_does_not_count(self):
        with patch.object(fitting, "_validation_pct", return_value=4.):
            _, log = self.early(min_epochs=3, min_delta=0)
        self.assertEqual((log["best_epoch"], log["stopped_epoch"]), (0, 5))

    def test_nonfinite_scores_never_win(self):
        with patch.object(fitting, "_validation_pct", side_effect=[np.inf, 4., np.nan, np.inf]):
            _, log = self.early()
        self.assertEqual((log["best_epoch"], log["nonfinite_checks"]), (1, 3))
        self.assertEqual([row["val_pct"] for row in log["validation"]], [None, 4., None, None])
        json.dumps(log, allow_nan=False)
        with patch.object(fitting, "_validation_pct", return_value=np.inf):
            with self.assertRaisesRegex(FloatingPointError, "No finite validation"):
                self.early()

    def test_invalid_settings_and_reference(self):
        for key, value in (("max_epochs", 0), ("min_epochs", -1), ("patience", 0),
                           ("check_every", 1.5), ("min_delta", np.nan)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.early(**{key: value})
        with self.assertRaisesRegex(ValueError, "nonzero"):
            fitting.fit_early(self.g, self.dt, self.y, self.g, 0 * self.y, **self.options)

    def test_fixed_budget_regression(self):
        # Values from the original fixed-budget implementation on this batch.
        _, history = fitting.fit_model("neural", self.g, self.dt, self.y, epochs=4, **self.options)
        np.testing.assert_allclose(history, [.024115391, .024067942, .024019368, .023969257, .023917520],
                                   rtol=2e-5)
        _, adam = fitting.fit_model("ucm", self.g, self.dt, self.y, epochs=4, polish=False)
        _, polished = fitting.fit_model("ucm", self.g, self.dt, self.y, epochs=4)
        self.assertEqual(len(adam), 5)
        self.assertEqual(polished[:-1], adam)
        self.assertLess(polished[-1], min(adam))


if __name__ == "__main__":
    unittest.main()

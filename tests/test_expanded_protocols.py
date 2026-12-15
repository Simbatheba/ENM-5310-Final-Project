"""Regression checks for the expanded flow set and its integration grids."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import expm

from viscoelastic.protocols import (Protocol, default_protocols, expanded_protocols, gradient,
                        protocol_description, stage_gradients, switch_times)
from viscoelastic.reference import generate_reference, save_reference


class ExpandedProtocolTests(unittest.TestCase):
    def setUp(self):
        self.flows = expanded_protocols()
        self.validation = {p.kind: p for p in self.flows if p.split == "val"}

    def test_splits_and_distinct_histories(self):
        original = default_protocols(8.)
        self.assertEqual(self.flows[:9], original[:9])
        self.assertEqual(len({p.name for p in self.flows}), 41)
        self.assertEqual([p.split for p in self.flows], ["train"]*9 + ["val"]*8 + ["test"]*24)
        families = ("startup", "oscillatory", "extension", "cessation",
                    "double_reversal", "ramp", "shear_extension", "random")
        for split, count in (("val", 1), ("test", 3)):
            self.assertEqual(Counter(p.kind for p in self.flows if p.split == split),
                             {kind: count for kind in families})
        earlier = original[9:] + [Protocol("startup2", "test", "startup", 2., duration=8.),
                                  Protocol("osc", "test", "oscillatory", 2., 1.25, 8.),
                                  Protocol("ext", "test", "extension", .7, duration=8.)]
        times = np.linspace(0., 8., 49)
        paths = [gradient(p, times) for p in self.flows + earlier]
        for i, path in enumerate(paths):
            assert_allclose(np.trace(path, axis1=-2, axis2=-1), 0.)
            self.assertFalse(any(np.allclose(path, q) for q in paths[:i]))
        self.assertEqual(len({protocol_description(p) for p in self.flows}), 41)
        # The plan is printed even in a Windows shell with a legacy code page.
        for p in self.flows:
            protocol_description(p).encode("cp1252")

    def test_piecewise_rates_on_both_grids(self):
        for p in self.flows:
            if not switch_times(p):
                continue
            with self.subTest(name=p.name):
                for count in (25, 49):
                    t = np.linspace(0., p.duration, count)
                    # Two substeps for RK4, four or thirty-two for Brownian dynamics.
                    for substeps in (2, 4 if count == 25 else 32):
                        stages = stage_gradients(p, t, substeps)
                        correct = gradient(p, (t[1:] + t[:-1])/2)
                        expected = np.broadcast_to(correct[:, None, None], stages.shape)
                        assert_array_equal(stages, expected)
                    for switch in switch_times(p):
                        i = list(t).index(switch)
                        assert_array_equal(stages[i, 0, 0], gradient(p, switch))
                        self.assertFalse(np.array_equal(stages[i-1, -1, -1], stages[i, 0, 0]))
                with self.assertRaises(ValueError):
                    stage_gradients(p, [0., p.duration])
                assert_array_equal(gradient(p, 3*p.duration), gradient(p, p.duration))

    def test_waveforms_and_random_reproducibility(self):
        mixed = self.validation["shear_extension"]
        assert_allclose(gradient(mixed, 3.9), [[0., 1.6, 0.], [0.]*3, [0.]*3])
        assert_allclose(gradient(mixed, 4.), np.diag([.32, -.32, 0.]))
        assert_allclose(gradient(self.validation["cessation"], 4.), 0.)
        double = self.validation["double_reversal"]
        assert_allclose(gradient(double, [0., 2., 6.])[:, 0, 1], [-1.8, 1.8, -1.8])
        ramp = self.validation["ramp"]
        assert_allclose(gradient(ramp, [0., 4., 8., 24.])[:, 0, 1], [0., .925, 1.85, 1.85])
        random = self.validation["random"]
        times = np.arange(8)
        assert_array_equal(gradient(random, times), gradient(Protocol(**asdict(random)), times))
        assert_allclose(gradient(random, 0.)[0, :2], [.06, 1.09])

    def test_reference_roundtrip(self):
        with TemporaryDirectory() as tmp:
            for p in self.flows:
                fields = asdict(p)
                self.assertEqual(set(fields), {"name", "split", "kind", "amplitude", "frequency", "duration"})
                path = Path(tmp) / (p.name + ".npz")
                options = dict(steps=24, observations=25, particles=8)
                save_reference(path, p, **options)
                with np.load(path, allow_pickle=False) as data:
                    restored = Protocol(**{k: data[k].item() for k in fields})
                    self.assertEqual(restored, p)
                    t = data["t"]
                    assert_array_equal(data["K"], gradient(restored, t))
                    assert_array_equal(data["K_mid"], gradient(restored, (t[:-1] + t[1:])/2))
                    self.assertTrue(np.isfinite(data["stress"]).all())
                self.assertEqual(save_reference(path, restored, **options), path)

    def test_adaptive_reference_for_ramp_and_switches(self):
        # At epsilon=0 the PTT equation is linear. The ramp has a closed-form
        # shear solution. Each piecewise-constant interval has an exact matrix
        # exponential solution for the nine stresses and one constant source.
        for p in self.validation.values():
            if not switch_times(p) and p.kind != "ramp":
                continue
            data = generate_reference(p, source="ptt", epsilon=0., observations=9, steps=8)
            t = data["t"]
            if p.kind == "ramp":
                exact = p.amplitude/p.duration * (t - 1 + np.exp(-t))
                assert_allclose(data["stress"][:, 0, 1], exact, atol=1e-9)
                continue
            state = np.r_[np.zeros(9), 1.]
            for i, k in enumerate(gradient(p, t[:-1])):
                matrix = np.zeros((10, 10))
                matrix[:9, :9] = np.kron(k, np.eye(3)) + np.kron(np.eye(3), k) - np.eye(9)
                matrix[:9, 9] = (k + k.T).ravel()
                state = expm(matrix * (t[i+1] - t[i])) @ state
                assert_allclose(data["stress"][i+1], state[:9].reshape(3, 3), atol=1e-9)

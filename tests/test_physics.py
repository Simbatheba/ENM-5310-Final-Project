"""Fast physical and numerical regressions. Run with python -m unittest viscoelastic.test_physics."""

import unittest

import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from viscoelastic.evaluation import stability_metrics, trajectory_metrics
from viscoelastic.models import _rhs, init_params, neural_correction, predict
from viscoelastic.protocols import Protocol, stage_gradients
from viscoelastic.reference import equilibrium_sample, implicit_spring, kramers_stress


class ConstitutiveTests(unittest.TestCase):
    def test_startup_ucm_exact_solution(self):
        rate, modulus, relaxation = 1.7, 1.4, .8
        t = np.linspace(0., 2., 17)
        stages = stage_gradients(Protocol("shear", "train", "startup", rate), t, substeps=4)
        params = {"log_modulus": jnp.log(modulus), "log_relaxation": jnp.log(relaxation)}
        stress = np.asarray(predict("ucm", params, stages[None], (t[1]-t[0])/4))[0]
        expected = np.zeros_like(stress)
        shear = modulus*rate*relaxation*(1 - np.exp(-t/relaxation))
        normal = 2*modulus*(rate*relaxation)**2*(1 - (1 + t/relaxation)*np.exp(-t/relaxation))
        expected[:, 0, 1] = expected[:, 1, 0] = shear
        expected[:, 0, 0] = normal
        assert_allclose(stress, expected, atol=2e-6, rtol=2e-6)

    def test_objective_nonzero_neural_correction(self):
        generator = np.random.default_rng(17)
        params = init_params("neural", width=6)
        # The usual initial network is identically zero and cannot test the tensor basis.
        params["w2"] = jnp.asarray(generator.normal(size=params["w2"].shape), dtype=jnp.float32)
        params["b2"] = jnp.linspace(.07, .15, 5)
        s = jnp.asarray([[.8, .1, .2], [.1, -.2, .3], [.2, .3, .5]])
        k = jnp.asarray([[.4, .9, -.2], [.1, -.6, .3], [.3, -.4, .2]])
        d = (k + k.T) / 2
        corr = neural_correction(params, s, d)
        self.assertGreater(float(jnp.linalg.norm(corr)), .01)
        assert_allclose(corr, corr.T, atol=2e-6)
        zero = jnp.zeros_like(s)
        assert_allclose(neural_correction(params, zero, zero), zero, atol=1e-7)

        q, _ = np.linalg.qr(generator.normal(size=(3, 3)))
        q[:, -1] *= np.linalg.det(q)
        q = jnp.asarray(q, dtype=s.dtype)
        omega = jnp.asarray([[0., -.4, .1], [.4, 0., -.2], [-.1, .2, 0.]])
        rotated = q @ s @ q.T
        rate = _rhs("neural", params, {}, s, k)
        rotated_rate = _rhs("neural", params, {}, rotated, q @ k @ q.T + omega)
        assert_allclose(rotated_rate, q @ rate @ q.T + omega @ rotated - rotated @ omega,
                        rtol=3e-5, atol=3e-5)

    def test_reversal_uses_one_sided_gradients(self):
        p = Protocol("rev", "test", "reversal", -1.5, duration=2.)
        stages = stage_gradients(p, [0., 1., 2., 3.], substeps=2)
        assert_allclose(stages[0, :, :, 0, 1], -1.5)
        assert_allclose(stages[1:, :, :, 0, 1], 1.5)
        with self.assertRaises(ValueError):
            stage_gradients(p, [0., 1.4, 2.])


class ParticleTests(unittest.TestCase):
    def test_same_stress_different_initial_shear_slopes(self):
        """Check the two artificial populations in the report by affine perturbation."""
        b, rate, h = 30., 1.5, 1.e-5
        radius = np.sqrt(3*b/(b+3))
        axes = np.vstack((np.eye(3), -np.eye(3)))
        diagonals = (2*np.indices((2, 2, 2)).reshape(3, -1).T - 1)/np.sqrt(3)
        for directions, slope in ((axes, rate), (diagonals, rate*(1+2/b))):
            q = radius*directions
            assert_allclose(kramers_stress(q, b)[0], np.zeros((3, 3)), atol=1e-14)
            # At this instant the spring and diffusion terms cancel by sign symmetry.
            delta = np.zeros_like(q)
            delta[:, 0] = h*rate*q[:, 1]
            plus = kramers_stress(q+delta, b)[0]
            minus = kramers_stress(q-delta, b)[0]
            self.assertAlmostEqual((plus[0, 1]-minus[0, 1])/(2*h), slope, places=8)

    def test_equilibrium_sample_and_kramers_stress(self):
        b = 30.
        q = equilibrium_sample(np.random.default_rng(42), 16384, b)
        norms2 = np.sum(q*q, axis=1)
        self.assertLess(norms2.max(), b)
        # The exact squared radius divided by b has a Beta(3/2, 1+b/2) law.
        expected_r2 = 3*b/(b+5)
        self.assertLess(abs(norms2.mean()-expected_r2), 6*norms2.std(ddof=1)/np.sqrt(len(q)))
        stress, se = kramers_stress(q, b)
        self.assertTrue(np.all(np.abs(stress) < 6*se))
        assert_allclose(stress, stress.T, atol=1e-14)

    def test_singular_spring_satisfies_implicit_equation(self):
        trial = np.array([[0., 0., 0.], [.8, -1., .2], [5., -1., 2.], [9., 1., -3.]])
        dt, b = .013, 30.
        updated = implicit_spring(trial, dt, b)
        gap = 1 - np.sum(updated**2, axis=1, keepdims=True)/b
        self.assertTrue(np.all(gap > 0))
        assert_allclose(updated + (dt/2)*updated/gap, trial, rtol=3e-11, atol=3e-11)


class DiagnosticTests(unittest.TestCase):
    def test_error_normalization_and_missing_trajectory(self):
        reference = np.stack([v*np.diag([2., 1., 0.]) for v in (0., 1., 2.)])
        estimate = 1.25*reference
        scores = trajectory_metrics(reference, estimate)
        self.assertAlmostEqual(scores["relative_frobenius_rmse"], .25)
        self.assertAlmostEqual(scores["rmse_N2"], .25*np.sqrt(5/3))
        estimate[-1, 0, 0] = np.nan
        self.assertEqual(trajectory_metrics(reference, estimate)["frobenius_rmse"], np.inf)

    def test_stability_reports_threshold_and_nonfinite_times(self):
        reference = np.zeros((3, 3, 3))
        prediction = reference.copy()
        report = lambda: stability_metrics([0., 1., 2.], prediction, reference)
        self.assertEqual(report()["status"], "finite_below_threshold")
        prediction[1, 0, 0] = 101.
        self.assertEqual(report()["status"], "excursion")
        self.assertEqual(report()["first_excursion_time"], 1.)
        prediction[2, 0, 0] = np.nan
        self.assertEqual(report()["status"], "nonfinite")
        self.assertEqual(report()["first_nonfinite_time"], 2.)


if __name__ == "__main__":
    unittest.main()

"""Paired time-step refinement of one FENE reference trajectory."""

import numpy as np

from .protocols import stage_gradients
from .reference import _settings, equilibrium_sample, fene_step, protocol_rng, spring_factor


_ROWS, _COLS = np.triu_indices(3)
_NAMES = ("xx", "xy", "xz", "yy", "yz", "zz", "N1", "N2")


def _particle_stresses(q, b):
    tensor = q[:, _ROWS] * q[:, _COLS] * spring_factor(q, b)[:, None]
    tensor[:, _ROWS == _COLS] -= 1
    return np.column_stack((tensor, tensor[:, 0] - tensor[:, 3], tensor[:, 3] - tensor[:, 5]))


def check_refinement(protocol, *, particles, steps, observations, seed, b):
    """Compare dt and dt/2 with identical initial configurations and Brownian paths.

    Each entry's standard error is estimated across independent *particles*,
    including for differences of normal stresses. RMS values summarize the
    noninitial observation times; they are descriptive scales, not confidence
    intervals for a time average.
    """
    _settings(protocol, particles=particles, steps=steps, observations=observations, seed=seed, b=b)
    t = np.linspace(0, protocol.duration, observations)
    substeps = steps // (observations - 1)
    coarse_k = stage_gradients(protocol, t, substeps)[:, :, 1]
    fine_k = stage_gradients(protocol, t, 2 * substeps)[:, :, 1]
    rng = protocol_rng(protocol, seed)
    bridge_rng = protocol_rng(protocol, seed, 0xF1CE)
    coarse = equilibrium_sample(rng, particles, b)
    fine = coarse.copy()
    coarse_means, fine_means = (np.empty((len(t)-1, len(_NAMES))) for _ in range(2))
    paired_se, coarse_se, fine_se = (np.empty_like(coarse_means) for _ in range(3))
    sqrt_count = np.sqrt(particles)

    for i, width in enumerate(np.diff(t)):
        dt = width / substeps
        sigma = np.sqrt(dt)
        for j in range(substeps):
            whole = sigma * rng.standard_normal(coarse.shape)
            # Conditional Brownian bridge: each half has variance dt/2 and
            # the two half increments add to the coarse-grid increment.
            first = (whole + sigma * bridge_rng.standard_normal(coarse.shape)) / 2
            coarse = fene_step(coarse, coarse_k[i, j], dt, whole, b)
            fine = fene_step(fine, fine_k[i, 2*j], dt/2, first, b)
            fine = fene_step(fine, fine_k[i, 2*j+1], dt/2, whole-first, b)
        a = _particle_stresses(coarse, b)
        z = _particle_stresses(fine, b)
        coarse_means[i], fine_means[i] = a.mean(axis=0), z.mean(axis=0)
        paired_se[i] = (z - a).std(axis=0, ddof=1) / sqrt_count
        coarse_se[i] = a.std(axis=0, ddof=1) / sqrt_count
        fine_se[i] = z.std(axis=0, ddof=1) / sqrt_count

    change = fine_means - coarse_means
    scales = {"shift": change, "paired_difference_se": paired_se,
              "coarse_mc_se": coarse_se, "fine_mc_se": fine_se,
              "independent_difference_se": np.hypot(coarse_se, fine_se)}
    # Expand the upper triangle's off-diagonal multiplicities for Frobenius norms.
    weights = np.where(_ROWS == _COLS, 1, 2)
    global_rms = {name: float(np.sqrt(np.mean((values[:, :6] ** 2) @ weights)))
                  for name, values in scales.items()}
    components = {}
    for j, name in enumerate(_NAMES):
        components[name] = {
            "coarse_final": float(coarse_means[-1, j]), "fine_final": float(fine_means[-1, j]),
            "final_shift_fine_minus_coarse": float(change[-1, j]), "final_paired_se": float(paired_se[-1, j]),
            **{f"rms_{key}": float(np.sqrt(np.mean(values[:, j] ** 2))) for key, values in scales.items()},
        }
    return {"protocol": protocol.name, "particles": int(particles), "b": float(b), "seed": int(seed),
            "observations": int(observations), "coarse_steps": int(steps), "fine_steps": int(2*steps),
            "coarse_dt": float(t[-1] / steps), "fine_dt": float(t[-1] / (2*steps)),
            "frobenius_rms": global_rms, "components": components}

"""Microscopic FENE data and independently integrated, noise-free PTT data."""

from dataclasses import asdict
from hashlib import sha256
import json
import os
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.integrate import solve_ivp

from .protocols import gradient, stage_gradients, switch_times


def equilibrium_sample(rng, particles, b):
    """Draw from (1 - |q|²/b)^(b/2) on the 3-D extensibility ball."""
    directions = rng.standard_normal((particles, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    squared_fraction = rng.beta(1.5, 1 + b / 2, particles)
    return directions * np.sqrt(b * squared_fraction)[:, None]


def implicit_spring(trial, dt, b):
    """Solve q + (dt/2) F(q) = trial, using the interior radial cubic root.

    For x=|q|/sqrt(b), y=|trial|/sqrt(b), h=dt/2, the cubic is
    x³ - y x² - (1+h)x + y = 0. For y>0 its middle root lies in (0,1).
    """
    y = np.sqrt(np.einsum("ij,ij->i", trial, trial) / b)
    h = dt / 2
    offset = y / 3
    scale = np.sqrt(offset**2 + (1 + h) / 3)
    depressed_constant = (2 - h) * offset - 2 * offset**3
    argument = depressed_constant / (2 * scale**3)
    # Clip roundoff before taking the inverse sine.
    x = offset + 2 * scale * np.sin(np.arcsin(np.clip(argument, -1, 1)) / 3)
    # One Newton step improves the stress accuracy near full extension.
    gap = (1 - x) * (1 + x)
    residual = (x - y) * gap + h * x
    x -= residual / (gap + h - 2 * x * (x - y))
    if np.any((x < 0) | (x >= 1) | ~np.isfinite(x)):
        raise FloatingPointError("Implicit FENE radius unresolved. Reduce the integration step or flow rate.")
    shrink = np.divide(x, y, out=np.ones_like(y), where=y != 0)
    return trial * shrink[:, None]


def spring_factor(q, b):
    gap = 1 - np.einsum("ij,ij->i", q, q) / b
    if np.any(gap <= 0):
        raise FloatingPointError("FENE spring reached its singularity in floating point.")
    return 1 / gap


def kramers_stress(q, b):
    """Mean spring stress and its sampling error for each tensor component."""
    # For example, xy averages q_x * q_y / (1 - |q|²/b) over all springs.
    factor = spring_factor(q, b)
    sqrt_count = np.sqrt(len(q))
    stress = np.empty((3, 3))
    standard_error = np.empty((3, 3))
    for i in range(3):
        for j in range(i, 3):
            samples = q[:, i] * q[:, j] * factor
            stress[i, j] = stress[j, i] = samples.mean()
            standard_error[i, j] = standard_error[j, i] = samples.std(ddof=1) / sqrt_count
    return stress - np.eye(3), standard_error


def protocol_rng(protocol, seed, *stream):
    """Deterministic generator keyed by name, with optional independent substreams."""
    words = np.frombuffer(sha256(protocol.name.encode("utf-8")).digest(), dtype="<u4")
    return np.random.default_rng(np.random.SeedSequence([seed, *words, *stream]))


def fene_step(q, k, dt, increment, b):
    """Advance by one semi-implicit step given a prescribed Brownian increment."""
    # The flow and Brownian motion move the beads. The spring pulls them back.
    trial = q + dt * (q @ k.T) + increment
    return implicit_spring(trial, dt, b)


def _fene(protocol, t, substeps, b, particles, seed):
    rng = protocol_rng(protocol, seed)
    q = equilibrium_sample(rng, particles, b)
    stress = np.empty((len(t), 3, 3))
    se = np.empty_like(stress)
    stress[0], se[0] = kramers_stress(q, b)
    flows = stage_gradients(protocol, t, substeps)[:, :, 1]
    for i, width in enumerate(np.diff(t)):
        dt = width / substeps
        sigma = np.sqrt(dt)
        for k in flows[i]:
            q = fene_step(q, k, dt, sigma * rng.standard_normal(q.shape), b)
        stress[i + 1], se[i + 1] = kramers_stress(q, b)
    return stress, se


def _ptt(protocol, t, epsilon):
    """Integrate exponential PTT with SciPy's adaptive DOP853 reference solver."""
    stress = np.zeros((len(t), 3, 3))
    # Restart the solver at each discontinuity.
    boundaries = [0]
    for switch in switch_times(protocol):
        index = int(np.argmin(abs(t - switch)))
        if not np.isclose(t[index], switch, rtol=1e-13, atol=0.):
            raise ValueError(f"{protocol.name} needs a PTT observation at t={switch:g}.")
        boundaries.append(index)
    boundaries.append(len(t) - 1)
    max_step = np.pi / (2 * protocol.frequency) if protocol.kind == "oscillatory" else np.inf
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        constant_k = gradient(protocol, (t[start] + t[stop]) / 2)

        def rhs(time, state):
            k = gradient(protocol, time) if protocol.kind in ("oscillatory", "ramp") else constant_k
            s = state.reshape(3, 3)
            return (k @ s + s @ k.T + k + k.T - np.exp(epsilon * np.trace(s)) * s).ravel()

        sol = solve_ivp(rhs, (t[start], t[stop]), stress[start].ravel(),
                        t_eval=t[start:stop + 1], method="DOP853",
                        rtol=1e-10, atol=1e-12, max_step=max_step)
        if not sol.success:
            raise RuntimeError(f"PTT reference integration for {protocol.name}: {sol.message}")
        stress[start:stop + 1] = sol.y.T.reshape(-1, 3, 3)
    return stress, np.zeros_like(stress)


def _settings(protocol, *, source="fene", b=30., epsilon=.1, particles=4096,
              steps=640, observations=81, seed=2026):
    if source not in ("fene", "ptt"):
        raise ValueError("source must be fene or ptt.")
    if not (0 < b < np.inf and 0 <= epsilon < np.inf):
        raise ValueError("Require finite b > 0 and epsilon >= 0.")
    if particles < 2:
        raise ValueError("At least two springs are needed to estimate sampling error.")
    if observations < 3 or observations % 2 == 0:
        raise ValueError("Use an odd sample count so the grid includes the midpoint.")
    if steps < observations - 1 or steps % (observations - 1):
        raise ValueError("There must be an equal number of steps between samples.")
    return dict(**asdict(protocol), source=source, b=float(b), epsilon=float(epsilon),
                particles=index(particles), steps=index(steps), observations=index(observations),
                seed=index(seed), reference_version=1)


def _generate(protocol, settings):
    t = np.linspace(0, protocol.duration, settings["observations"])
    if settings["source"] == "fene":
        substeps = settings["steps"] // (len(t) - 1)
        stress, se = _fene(protocol, t, substeps, settings["b"], settings["particles"], settings["seed"])
    else:
        stress, se = _ptt(protocol, t, settings["epsilon"])
    mid = (t[:-1] + t[1:]) / 2
    return dict(**settings, settings_json=json.dumps(settings, sort_keys=True),
                t=t, K=gradient(protocol, t), K_mid=gradient(protocol, mid),
                stress=stress, stress_se=se)


def generate_reference(protocol, **kwargs):
    """Return the prescribed flow, reference stress and sampling error at each time."""
    return _generate(protocol, _settings(protocol, **kwargs))


def _validate_existing(path, settings):
    with np.load(path, allow_pickle=False) as data:
        if json.loads(data["settings_json"].item()) != settings:
            raise ValueError(f"Reference settings differ for {path}. Choose a separate output directory.")
        n = settings["observations"]
        for name, shape in (("t", (n,)), ("stress", (n, 3, 3)), ("stress_se", (n, 3, 3)),
                            ("K", (n, 3, 3)), ("K_mid", (n - 1, 3, 3))):
            values = data[name]
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid {name} array in {path}.")


def save_reference(path, protocol, **kwargs):
    """Reuse a saved trajectory when the flow and simulation settings match."""
    path = Path(path)
    settings = _settings(protocol, **kwargs)
    if path.exists():
        _validate_existing(path, settings)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    result = _generate(protocol, settings)
    # A job interrupted during the write should leave no partial data file.
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / "reference.npz"
        np.savez_compressed(temp, **result)
        try:
            if os.name == "nt":
                temp.rename(path)
            else:
                os.link(temp, path)
        except FileExistsError:
            _validate_existing(path, settings)
    return path

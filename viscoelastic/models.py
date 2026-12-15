"""Objective homogeneous constitutive equations and a differentiable RK4 rollout."""

from functools import partial
import os
from pathlib import Path
import tempfile

import jax
import jax.numpy as jnp
import numpy as np


MODELS = ("ucm", "ptt", "fene_p", "neural")


def ptt_params(modulus=1.0, relaxation=1.0, epsilon=0.1):
    """Encode positive physical PTT coefficients in the fitting parameterization."""
    values = {"modulus": modulus, "relaxation": relaxation, "epsilon": epsilon}
    if any(not np.isfinite(v) or v <= 0 for v in values.values()):
        raise ValueError("PTT coefficients must be positive and finite")
    return {f"log_{key}": jnp.asarray(np.log(v), dtype=jnp.float32) for key, v in values.items()}


def init_params(model, *, seed=0, width=16):
    """Start the neural closure at UCM. Store positive baseline parameters in log space."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}. Choose from {MODELS}.")
    if model == "neural":
        if width < 1:
            raise ValueError("width must be a positive integer")
        rng = np.random.default_rng(seed)
        params = {}
        for i, (n_in, n_out) in enumerate(((5, width), (width, width), (width, 5))):
            weights = rng.normal(size=(n_in, n_out)) / np.sqrt(n_in)
            params[f"w{i}"] = jnp.asarray(weights if i < 2 else np.zeros_like(weights), dtype=jnp.float32)
            params[f"b{i}"] = jnp.zeros(n_out, dtype=jnp.float32)
        return params
    if model == "ptt":
        return ptt_params(epsilon=0.08)
    params = {"log_modulus": 0.0, "log_relaxation": 0.0}
    if model == "fene_p":
        params["log_l2_excess"] = np.log(30.0)
    return {key: jnp.asarray(value, dtype=jnp.float32) for key, value in params.items()}


def _physical_parameters(model, params):
    if model == "neural":
        return {}
    coefficients = {"modulus": jnp.exp(params["log_modulus"]),
                    "relaxation": jnp.exp(params["log_relaxation"])}
    if model == "ptt":
        coefficients["epsilon"] = jnp.exp(params["log_epsilon"])
    if model == "fene_p":
        coefficients["extensibility2"] = 3 + jnp.exp(params["log_l2_excess"])
    return coefficients


def physical_parameters(model, params):
    """Return conventional fitted physical parameters for reporting."""
    return {key: float(value) for key, value in _physical_parameters(model, params).items()}


def _mlp(params, inputs):
    hidden = jnp.tanh(inputs @ params["w0"] + params["b0"])
    hidden = jnp.tanh(hidden @ params["w1"] + params["b1"])
    return hidden @ params["w2"] + params["b2"]


def neural_correction(params, stress, D):
    """Evaluate Eq. (4) on one symmetric stress and one symmetric rate-of-strain tensor."""
    stress_sq = stress @ stress
    product = stress @ D
    norm_s2 = jnp.sum(stress * stress)
    norm_d2 = jnp.sum(D * D)
    invariants = jnp.stack((jnp.trace(stress), norm_s2, jnp.sum(stress_sq * stress),
                            norm_d2, jnp.trace(product)))
    values = _mlp(params, jnp.arcsinh(invariants))
    rest = _mlp(params, jnp.zeros_like(invariants))
    # Quadratic at the origin, bounded at large stress. Center the coefficients
    # of the linear basis tensors to preserve the UCM small-amplitude limit.
    size2 = norm_s2 + norm_d2
    a0 = values[0] * (size2 / (1 + size2))
    return (a0 * jnp.eye(3, dtype=stress.dtype) + (values[1] - rest[1]) * stress
            + values[2] * stress_sq + (values[3] - rest[3]) * D
            + values[4] * (product + product.T))


def _peterlin_stress(conformation, coefficients):
    # The equilibrium-normalized conformation is I. NaN marks an inadmissible
    # RK stage, so fitting can back off and evaluation can record a failed rollout.
    limit = coefficients["extensibility2"]
    trace = jnp.trace(conformation)
    gap = limit - trace
    minor2 = conformation[0, 0] * conformation[1, 1] - conformation[0, 1] ** 2
    determinant = jnp.dot(conformation[0], jnp.cross(conformation[1], conformation[2]))
    admissible = (gap > 0) & (conformation[0, 0] > 0) & (minor2 > 0) & (determinant > 0)
    # f*C-I = (C-I) + (f-1)*C; this form gives exactly zero at C=I.
    factor_minus_one = (trace - 3) / jnp.where(admissible, gap, jnp.nan)
    identity = jnp.eye(3, dtype=conformation.dtype)
    return coefficients["modulus"] * ((conformation - identity) + factor_minus_one * conformation)


def _rhs(model, params, coefficients, state, K):
    transport = K @ state
    transport = transport + transport.T
    D = (K + K.T) / 2
    if model == "neural":
        return transport + 2 * D - state + neural_correction(params, state, D)
    G = coefficients["modulus"]
    relaxation = coefficients["relaxation"]
    if model == "fene_p":
        return transport - _peterlin_stress(state, coefficients) / (G * relaxation)
    relax_factor = jnp.exp(coefficients["epsilon"] * jnp.trace(state) / G) if model == "ptt" else 1
    return transport + 2 * G * D - (relax_factor / relaxation) * state


@partial(jax.jit, static_argnames=("model",))
def predict(model, params, gradients, dt):
    """Return stresses (protocol, observation incl. t=0, 3, 3) from equilibrium.

    gradients has shape (M, N, nsub, 3, 3, 3). Its fourth axis holds K at
    the left, midpoint and right of one RK substep. Values at jumps approach
    from inside the current interval. dt is the duration of ONE substep.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}")
    if gradients.ndim != 6 or gradients.shape[3:] != (3, 3, 3) or min(gradients.shape[:3]) < 1:
        raise ValueError("gradients must have shape (M, N, nsub, 3, 3, 3)")
    coefficients = _physical_parameters(model, params)
    gradients = jnp.asarray(gradients, dtype=jnp.result_type(gradients.dtype, jnp.float32))
    identity = jnp.eye(3, dtype=gradients.dtype)
    initial = identity if model == "fene_p" else jnp.zeros_like(identity)

    def rk4(state, stages):
        k1 = _rhs(model, params, coefficients, state, stages[0])
        k2 = _rhs(model, params, coefficients, state + dt * k1 / 2, stages[1])
        k3 = _rhs(model, params, coefficients, state + dt * k2 / 2, stages[1])
        k4 = _rhs(model, params, coefficients, state + dt * k3, stages[2])
        new_state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return (new_state + new_state.T) / 2, None

    # Recompute RK stages during reverse-mode autodiff to conserve accelerator memory.
    step = jax.checkpoint(rk4)

    def interval(state, stages):
        state, _ = jax.lax.scan(step, state, stages)
        stress = _peterlin_stress(state, coefficients) if model == "fene_p" else state
        return state, stress

    def one_protocol(stages):
        _, stress = jax.lax.scan(interval, initial, stages)
        return jnp.concatenate((jnp.zeros_like(initial)[None], stress), axis=0)

    return jax.vmap(one_protocol)(gradients)


def save_model(path, model, params):
    """Atomically save a portable, pickle-free NumPy checkpoint."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        tmp_name = tmp.name
    try:
        np.savez(tmp_name, model=np.asarray(model), **{key: np.asarray(v) for key, v in params.items()})
        os.replace(tmp_name, path)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def load_model(path):
    with np.load(path, allow_pickle=False) as data:
        model = str(data["model"].item())
        if model not in MODELS:
            raise ValueError(f"Unknown model in checkpoint: {model!r}")
        return model, {key: jnp.asarray(data[key]) for key in data.files if key != "model"}

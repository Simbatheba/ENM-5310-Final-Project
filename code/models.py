"""Predict the stress history for a prescribed flow using UCM, PTT, FENE-P or a neural ODE."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np


MODELS = ("ucm", "ptt", "fene_p", "neural")


def ptt_params(modulus=1.0, relaxation=1.0, epsilon=0.1):
    """Fit logarithms so that the PTT coefficients stay positive."""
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
            if i == 2:
                # Start all five correction coefficients at zero.
                weights.fill(0)
            params[f"w{i}"] = jnp.asarray(weights, dtype=jnp.float32)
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
    """Convert the fitted log parameters back to model coefficients."""
    return {key: float(value) for key, value in _physical_parameters(model, params).items()}


def _mlp(params, inputs):
    hidden = jnp.tanh(inputs @ params["w0"] + params["b0"])
    hidden = jnp.tanh(hidden @ params["w1"] + params["b1"])
    return hidden @ params["w2"] + params["b2"]


def neural_correction(params, stress, D):
    """Compute the extra stress rate from stress and the deformation rate D."""
    stress_sq = stress @ stress
    product = stress @ D
    norm_s2 = jnp.sum(stress * stress)
    norm_d2 = jnp.sum(D * D)
    # These five traces have the same values in every rotated frame.
    invariants = jnp.stack((
        jnp.trace(stress), norm_s2, jnp.sum(stress_sq * stress), norm_d2, jnp.trace(product)
    ))
    # The five network outputs weight I, stress, stress², D and stress @ D + D @ stress.
    values = _mlp(params, jnp.arcsinh(invariants))
    rest = _mlp(params, jnp.zeros_like(invariants))
    # Keep the correction quadratic near rest so UCM supplies the linear response.
    size2 = norm_s2 + norm_d2
    a0 = values[0] * (size2 / (1 + size2))
    a1 = values[1] - rest[1]
    a3 = values[3] - rest[3]
    identity = jnp.eye(3, dtype=stress.dtype)
    return (a0 * identity + a1 * stress + values[2] * stress_sq
            + a3 * D + values[4] * (product + product.T))


def _peterlin_stress(conformation, coefficients):
    limit = coefficients["extensibility2"]
    trace = jnp.trace(conformation)
    gap = limit - trace
    # The trace must stay below the extension limit. Positive leading minors
    # ensure the conformation is positive definite at this integration stage.
    minor2 = conformation[0, 0] * conformation[1, 1] - conformation[0, 1] ** 2
    determinant = jnp.dot(conformation[0], jnp.cross(conformation[1], conformation[2]))
    admissible = (gap > 0) & (conformation[0, 0] > 0) & (minor2 > 0) & (determinant > 0)
    # Writing f*C-I as (C-I) + (f-1)*C gives exactly zero stress at C=I.
    factor_minus_one = (trace - 3) / jnp.where(admissible, gap, jnp.nan)
    identity = jnp.eye(3, dtype=conformation.dtype)
    return coefficients["modulus"] * ((conformation - identity) + factor_minus_one * conformation)


def _rhs(model, params, coefficients, state, K):
    """Rate of change at the current step. K is the imposed velocity gradient."""
    # All four models include stretching and rotation by the flow.
    transport = K @ state
    transport = transport + transport.T
    D = (K + K.T) / 2
    if model == "neural":
        return transport + 2 * D - state + neural_correction(params, state, D)
    G = coefficients["modulus"]
    relaxation = coefficients["relaxation"]
    if model == "fene_p":
        # FENE-P evolves conformation. The other three models evolve stress.
        return transport - _peterlin_stress(state, coefficients) / (G * relaxation)
    relax_factor = 1
    if model == "ptt":
        relax_factor = jnp.exp(coefficients["epsilon"] * jnp.trace(state) / G)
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
    # At equilibrium the conformation tensor is I and the polymer stress is zero.
    initial = identity if model == "fene_p" else jnp.zeros_like(identity)
    rhs = partial(_rhs, model, params, coefficients)

    def rk4(state, stages):
        k1 = rhs(state, stages[0])
        k2 = rhs(state + dt * k1 / 2, stages[1])
        k3 = rhs(state + dt * k2 / 2, stages[1])
        k4 = rhs(state + dt * k3, stages[2])
        new_state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return (new_state + new_state.T) / 2, None

    # During training, recompute the four RK stages to save memory.
    step = jax.checkpoint(rk4)

    def interval(state, stages):
        # Integrate all substeps between observations, then record one stress.
        state, _ = jax.lax.scan(step, state, stages)
        stress = _peterlin_stress(state, coefficients) if model == "fene_p" else state
        return state, stress

    def one_protocol(stages):
        _, stress = jax.lax.scan(interval, initial, stages)
        return jnp.concatenate((jnp.zeros_like(initial)[None], stress), axis=0)

    return jax.vmap(one_protocol)(gradients)


def save_model(path, model, params):
    """Save a complete checkpoint before another job reads it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / "weights.npz"
        np.savez(temp, model=model, **params)
        temp.replace(path)


def load_model(path):
    with np.load(path, allow_pickle=False) as data:
        model = str(data["model"].item())
        return model, {key: jnp.asarray(data[key]) for key in data.files if key != "model"}

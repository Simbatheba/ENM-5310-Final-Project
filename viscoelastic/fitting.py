"""Full-trajectory least squares for the JAX constitutive models."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from .experiment import validate_stopping
from .models import init_params, predict


def _squared_norm(tensors):
    return sum(jnp.sum(x * x) for x in tensors.values())


def _loss(params, model, gradients, dt, targets, l2):
    predicted = predict(model, params, gradients, dt)
    # All rollouts start at equilibrium. Fit the subsequent observations.
    residual = predicted[:, 1:] - targets[:, 1:]
    # Sum squared errors over tensor entries and average over flows and times.
    trajectory_loss = jnp.mean(jnp.sum(residual * residual, axis=(-2, -1)))
    if model == "neural":
        return trajectory_loss + l2 * _squared_norm(params)
    return trajectory_loss


@partial(jax.jit, static_argnames=("model",))
def _evaluate(params, model, gradients, dt, targets, l2):
    loss, gradient = jax.value_and_grad(_loss)(params, model, gradients, dt, targets, l2)
    gradient_norm = jnp.sqrt(_squared_norm(gradient))
    # Check the derivatives as well as the forward path before accepting a trial.
    valid = jnp.isfinite(loss) & jnp.isfinite(gradient_norm)
    return loss, gradient, valid


@jax.jit
def _adam_direction(gradient, m, v, iteration):
    directions = {}
    first = {}
    second = {}
    # Clip the full gradient before updating Adam's first and second moments.
    gradient_norm = jnp.sqrt(_squared_norm(gradient))
    scale = jnp.maximum(1, gradient_norm / 10)
    for key, raw_grad in gradient.items():
        grad = raw_grad / scale
        first[key] = 0.9 * m[key] + 0.1 * grad
        second[key] = 0.999 * v[key] + 0.001 * grad * grad
        m_hat = first[key] / (1 - 0.9 ** iteration)
        v_hat = second[key] / (1 - 0.999 ** iteration)
        directions[key] = m_hat / (jnp.sqrt(v_hat) + 1e-8)
    return directions, first, second


@jax.jit
def _propose(params, direction, step_size):
    return {key: value - step_size * direction[key] for key, value in params.items()}


def _polish_baseline(best_params, best_loss, args):
    """Line-search refinement of the two or three log coefficients after Adam."""
    keys = sorted(best_params)
    x0 = np.asarray([float(best_params[key]) for key in keys], dtype=np.float64)

    def objective(x):
        nonlocal best_params, best_loss
        # SciPy varies a vector. The model expects log coefficients by name.
        trial = {key: jnp.asarray(value, dtype=best_params[key].dtype) for key, value in zip(keys, x)}
        value, gradient, valid = _evaluate(trial, *args)
        if not bool(valid):
            return np.inf, np.zeros_like(x)
        score = float(value)
        if score < best_loss:
            best_params, best_loss = trial, score
        return score, np.asarray([float(gradient[key]) for key in keys], dtype=np.float64)

    minimize(objective, x0, jac=True, method="L-BFGS-B",
             options={"maxiter": 80, "maxls": 20, "ftol": 1e-13, "gtol": 1e-7})
    return best_params, best_loss


def _batch(gradients, targets, split):
    gradients = np.asarray(gradients)
    targets = np.asarray(targets)
    # predict checks the RK stage axes. Here we match targets to flows and time intervals.
    if (targets.ndim != 4 or targets.shape[2:] != (3, 3)
            or gradients.shape[:2] != (targets.shape[0], targets.shape[1] - 1)):
        raise ValueError("targets must have shape (M, N+1, 3, 3) matching gradients")
    if not (np.isfinite(targets).all() and np.isfinite(gradients).all()):
        raise ValueError(f"{split} targets and gradients must be finite")
    return gradients, targets


def _training_args(model, gradients, dt, targets, l2):
    if not np.isfinite(l2) or l2 < 0:
        raise ValueError("l2 must be finite and nonnegative")
    gradients, targets = _batch(gradients, targets, "training")
    return model, jnp.asarray(gradients), dt, jnp.asarray(targets), l2


def _adam(args, epochs, learning_rate, seed, width):
    """Yield the initial state and each accepted update with its training loss."""
    model, _, dt, _, _ = args
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("dt and learning_rate must be finite and positive")
    params = init_params(model, seed=seed, width=width)
    m = {key: jnp.zeros_like(value) for key, value in params.items()}
    v = {key: jnp.zeros_like(value) for key, value in params.items()}
    loss, gradient, valid = _evaluate(params, *args)
    if not bool(valid):
        raise FloatingPointError(f"{model}: initial rollout or gradient is nonfinite. "
                                 "Use finer RK substeps and check the rate and duration.")
    yield params, float(loss)
    step_size = learning_rate
    for iteration in range(1, int(epochs) + 1):
        direction, next_m, next_v = _adam_direction(gradient, m, v, iteration)
        # Retry a failed rollout at a smaller step before advancing Adam's moments.
        for _ in range(16):
            trial = _propose(params, direction, step_size)
            loss, next_gradient, valid = _evaluate(trial, *args)
            if bool(valid):
                break
            step_size *= 0.5
        else:
            raise FloatingPointError(f"{model}: Adam step {iteration} repeatedly produced a "
                                     "nonfinite trajectory or gradient. Increase RK substeps "
                                     "or reduce the learning rate.")
        m, v = next_m, next_v
        params, gradient = trial, next_gradient
        yield params, float(loss)


def fit_model(model, gradients, dt, targets, *, epochs=200, learning_rate=0.003,
              l2=1e-6, seed=0, width=16, polish=True):
    """Fit only on the supplied protocols. Return best parameters and training history.

    targets includes the initial sample and has shape (M,N+1,3,3). All paths
    start from known equilibrium, so t=0 supplies no fitting information.
    The L2 penalty applies to the neural network parameters. Adam minimizes the
    same unweighted trajectory error alone for each conventional model. A final
    L-BFGS line search refines its physical coefficients, starting at the best
    Adam iterate. History contains the initial loss, one loss per Adam epoch,
    and the best refined loss when conventional parameter polishing is enabled.
    """
    if epochs < 1 or int(epochs) != epochs:
        raise ValueError("epochs must be a positive integer")
    args = _training_args(model, gradients, dt, targets, l2)
    history = []
    best_loss = np.inf
    for params, score in _adam(args, epochs, learning_rate, seed, width):
        history.append(score)
        if score < best_loss:
            best_params, best_loss = params, score
    if polish and model != "neural":
        best_params, best_loss = _polish_baseline(best_params, best_loss, args)
        history.append(best_loss)
    return best_params, history


def _flow_norms(stress):
    """One Frobenius norm per flow, over all times and tensor components."""
    return np.hypot.reduce(stress.reshape(len(stress), -1), axis=1)


def _validation_pct(params, gradients, dt, targets, norms):
    """Average the full stress percentage error of each flow, including t=0."""
    prediction = np.asarray(predict("neural", params, gradients, dt), dtype=float)
    if not np.isfinite(prediction).all():
        return np.inf
    with np.errstate(over="ignore", invalid="ignore"):
        return float(100 * np.mean(_flow_norms(prediction - targets) / norms))


def fit_early(train_gradients, dt, targets, val_gradients, val_targets, *,
              seed, width, max_epochs=2000, min_epochs=200, check_every=10,
              patience=20, min_delta=0.01, learning_rate=0.003, l2=1e-6):
    """Fit a neural closure and return its best validation weights and history.

    The training and validation batches use the same RK substep duration dt.
    Epoch zero and the cap are always checked if reached. Each finite record
    low is kept. A gain of at least min_delta percentage points since the last
    meaningful gain resets patience. Count stale checks only after min_epochs.
    Nonfinite predictions count as stale and appear as null scores in JSON.
    """
    validate_stopping(max_epochs, min_epochs, check_every, patience, min_delta)
    args = _training_args("neural", train_gradients, dt, targets, l2)
    val_gradients, val_targets = _batch(val_gradients, val_targets, "validation")
    val_gradients = jnp.asarray(val_gradients)
    val_targets = val_targets.astype(float, copy=False)
    norms = _flow_norms(val_targets)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Each validation flow needs a nonzero finite reference stress norm")

    history, validation = [], []
    best_score = patience_anchor = np.inf
    best_params = None
    stale = 0
    updates = _adam(args, max_epochs, learning_rate, seed, width)
    for epoch, (params, loss) in enumerate(updates):
        history.append(loss)
        if epoch % check_every and epoch != max_epochs:
            continue
        score = _validation_pct(params, val_gradients, dt, val_targets, norms)
        finite = bool(np.isfinite(score))
        if finite and score < best_score:
            best_params, best_epoch, best_score = params, epoch, score

        # Keep every new minimum, but reset patience only after enough improvement.
        meaningful = bool(finite and score < patience_anchor and score <= patience_anchor - min_delta)
        if meaningful:
            patience_anchor = score
            stale = 0
        elif epoch > min_epochs:
            stale += 1
        validation.append({
            "epoch": epoch, "val_pct": score if finite else None,
            "finite": finite, "meaningful": meaningful, "stale_checks": stale,
        })
        if stale >= patience:
            break
    if best_params is None:
        raise FloatingPointError("No finite validation checkpoint. Check the flows and RK substeps.")
    return best_params, {
        "best_epoch": best_epoch,
        "best_val_pct": best_score,
        "stopped_epoch": epoch,
        "stop_reason": "max_epochs" if epoch == max_epochs else "patience",
        "validation": validation,
        "objective": history,
        "nonfinite_checks": sum(not row["finite"] for row in validation),
    }

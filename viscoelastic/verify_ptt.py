"""Check the stress solver and neural correction against a known exponential PTT law."""

import argparse
from pathlib import Path

import jax
import numpy as np

from .experiment import stage_batch, write_json
from .fitting import fit_model
from .models import neural_correction, physical_parameters, predict, ptt_params
from .protocols import default_protocols
from .reference import generate_reference


def relative_error(predicted, reference):
    """Frobenius error over all times and tensor components in the selected flows."""
    error = np.linalg.norm(predicted - reference) / max(np.linalg.norm(reference), 1e-15)
    return float(error) if np.isfinite(error) else None


def verify_ptt(run):
    epsilon = 0.1
    flows = default_protocols(duration=8.)
    # SciPy independently solves the known PTT equation to provide target stresses.
    records = [generate_reference(flow, source="ptt", epsilon=epsilon, observations=49,
                                  steps=768, seed=2026) for flow in flows]
    stress = np.stack([r["stress"] for r in records])
    stages, dt = stage_batch(flows, records[0]["t"], substeps=2)
    train = np.array([flow.split == "train" for flow in flows])

    # First run our RK4 solver with the exact PTT coefficients. Then fit both models.
    known = np.asarray(predict("ptt", ptt_params(epsilon=epsilon), stages, dt))
    fitted, predictions = {}, {}
    for model in ("ptt", "neural"):
        fitted[model], _ = fit_model(model, stages[train], dt, stress[train], epochs=60,
                                     learning_rate=.003, l2=1e-6, seed=2026, width=8)
        predictions[model] = np.asarray(predict(model, fitted[model], stages, dt))

    # Evaluate the learned correction at the reference stresses, so a trajectory
    # error cannot be mistaken for an error in the learned stress rate.
    k = np.stack([r["K"] for r in records])
    strain_rate = (k + k.swapaxes(-1, -2)) / 2
    trace = np.trace(stress, axis1=-2, axis2=-1)
    exact_correction = -np.expm1(epsilon * trace)[..., None, None] * stress
    across_times = jax.vmap(neural_correction, in_axes=(None, 0, 0))
    across_flows = jax.vmap(across_times, in_axes=(None, 0, 0))
    correction = np.asarray(across_flows(fitted["neural"], stress, strain_rate))

    flow_errors = [relative_error(pred, ref) for pred, ref in zip(known, stress)]
    worst = max(flow_errors) if None not in flow_errors else None
    report = {"epsilon_true": epsilon, "ptt_fit": physical_parameters("ptt", fitted["ptt"]),
              "max_known_law_relative_error": worst}
    for split in ("train", "test"):
        keep = [flow.split == split for flow in flows]
        errors = {model: relative_error(pred[keep], stress[keep]) for model, pred in predictions.items()}
        errors["neural_correction"] = relative_error(correction[keep], exact_correction[keep])
        report[f"{split}_relative_errors"] = errors
    report["known_law_pass"] = worst is not None and worst < 0.005

    destination = run / "ptt/full/verification.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, report)
    if not report["known_law_pass"]:
        raise RuntimeError(f"Known PTT solver disagrees with the SciPy reference. See {destination}")
    print("PTT results in", destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/ptt-check"))
    verify_ptt(parser.parse_args().run)


if __name__ == "__main__":
    main()

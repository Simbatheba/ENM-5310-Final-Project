"""Prepare the training stresses and the flow gradients used by the ODE solver."""

import json

import numpy as np

from .protocols import stage_gradients


def training_data(protocols, records, scenario, seed, noise_fraction):
    """Choose whole training flows and, if requested, add symmetric stress noise."""
    train = [p for p in protocols if p.split == "train"]
    if scenario == "reduced":
        # Retain every other member within each deformation family.
        keep = set()
        for kind in {p.kind for p in train}:
            family = [p.name for p in train if p.kind == kind]
            keep.update(family[::2])
        train = [p for p in train if p.name in keep]
    targets = np.stack([records[p.name]["stress"] for p in train])
    sigma = 0.0
    if scenario == "noisy":
        rows, cols = np.triu_indices(3)
        sigma = float(noise_fraction * np.sqrt(np.mean(targets[:, 1:, rows, cols] ** 2)))
        rng = np.random.default_rng(np.random.SeedSequence([seed, 3901]))
        perturbation = rng.normal(0, sigma, size=targets.shape[:2] + (len(rows),))
        # A shear stress and its transpose receive the same observation error.
        noise = np.empty(targets.shape, dtype=perturbation.dtype)
        noise[..., rows, cols] = perturbation
        noise[..., cols, rows] = perturbation
        targets += noise
    return train, targets, sigma


def stage_batch(protocols, t, substeps):
    """Evaluate each flow at the left, middle and right of every RK4 substep."""
    intervals = np.diff(t)
    if not np.allclose(intervals, intervals[0], rtol=1e-8, atol=1e-12):
        raise ValueError("Batched fitting requires equally spaced observation times")
    return np.stack([stage_gradients(p, t, substeps) for p in protocols]), float(intervals[0] / substeps)


def validate_stopping(max_epochs, min_epochs, check_every, patience, min_delta):
    for name, value, lower in (("max_epochs", max_epochs, 1), ("min_epochs", min_epochs, 0),
                               ("check_every", check_every, 1), ("patience", patience, 1)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < lower:
            raise ValueError(f"{name} must be an integer >= {lower}")
    if not np.isfinite(min_delta) or min_delta < 0:
        raise ValueError("min_delta must be finite and nonnegative")


def write_json(path, payload):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")

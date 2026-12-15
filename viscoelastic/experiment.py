"""Generate reference data, fit on whole training protocols, and evaluate rollouts."""

import hashlib
import json
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .protocols import default_protocols, stage_gradients
from .reference import save_reference


SCENARIOS = ("full", "reduced", "noisy")


def write_json(path, payload):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def generate(args, source):
    folder = args.run / source / "reference"
    folder.mkdir(parents=True, exist_ok=True)
    protocols = default_protocols(duration=args.duration)
    if args.index is not None:
        if not 0 <= args.index < len(protocols):
            raise ValueError(f"Protocol index must be between 0 and {len(protocols)-1}")
        protocols = [protocols[args.index]]
    for protocol in protocols:
        start = time.perf_counter()
        path = folder / f"{protocol.name}.npz"
        save_reference(path, protocol, source=source, b=args.b, epsilon=args.epsilon,
                       particles=args.particles, steps=args.steps, observations=args.observations,
                       seed=args.seed)
        print(f"{source} {protocol.name}: {path} ({time.perf_counter()-start:.2f} s)", flush=True)


def read_references(root, source):
    """Require a complete, consistent suite including independent test protocols."""
    from .protocols import Protocol

    protocols, records = [], {}
    reference_settings = None
    for expected in default_protocols():
        path = root / source / "reference" / f"{expected.name}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Complete reference generation before fitting.")
        with np.load(path, allow_pickle=False) as archive:
            fields = {key: archive[key].item() for key in asdict(expected)}
            protocol = Protocol(**fields)
            record = {key: archive[key] for key in ("t", "K", "K_mid", "stress", "stress_se")}
            metadata = {key: archive[key].item() for key in
                        ("source", "seed", "b", "epsilon", "steps", "particles", "observations")}
        if protocol != replace(expected, duration=protocol.duration):
            raise ValueError(f"Protocol definition in {path} differs from this suite.")
        settings = {**metadata, "duration": protocol.duration}
        if metadata["source"] != source or (reference_settings is not None and settings != reference_settings):
            raise ValueError(f"Inconsistent reference settings in {path}. Use one run directory per dataset.")
        reference_settings = settings
        if protocols and not np.array_equal(record["t"], records[protocols[0].name]["t"]):
            raise ValueError(f"Inconsistent observation grid in {path}")
        records[protocol.name] = {**record, "split": protocol.split, "source": source, "kind": protocol.kind}
        protocols.append(protocol)
    return protocols, records, reference_settings


def training_data(protocols, records, scenario, seed, noise_fraction):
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
        targets[:, :, rows, cols] += perturbation
        off = rows != cols
        targets[:, :, cols[off], rows[off]] += perturbation[:, :, off]
    return train, targets, sigma


def stage_batch(protocols, t, substeps):
    intervals = np.diff(t)
    if not np.allclose(intervals, intervals[0], rtol=1e-8, atol=1e-12):
        raise ValueError("Batched fitting requires equally spaced observation times")
    return np.stack([stage_gradients(p, t, substeps) for p in protocols]), float(intervals[0] / substeps)


def compare_fits(root):
    """Only attribute differences to data conditions when the other settings agree."""
    from .evaluation import compare_scenarios

    folder = root / "fene"
    paths = {scenario: folder / scenario for scenario in SCENARIOS}
    shared = ("reference", "epochs", "learning_rate", "l2", "seed", "width", "substeps", "long_factor")
    full = None
    for scenario, path in paths.items():
        with (path / "settings.json").open(encoding="utf-8") as stream:
            config = json.load(stream)
        current = {key: config[key] for key in shared}
        if full is None:
            full = current
        if current != full or config["scenario"] != scenario:
            raise ValueError(f"Incompatible {scenario} results. Fit all scenarios with common training settings.")
    compare_scenarios(folder, paths)


def fit_scenario(args, source, scenario):
    import jax
    from .evaluation import evaluate_run
    from .fitting import fit_model
    from .models import MODELS, load_model, physical_parameters, predict, save_model

    protocols, records, settings = read_references(args.run, source)
    train, targets, sigma = training_data(protocols, records, scenario, args.seed, args.noise)
    names = [p.name for p in train]
    t = records[names[0]]["t"]
    gradients, dt = stage_batch(protocols, t, args.substeps)
    indices = [protocols.index(p) for p in train]
    train_gradients = gradients[indices]
    test = [p for p in protocols if p.split == "test"]
    long_t = np.linspace(0, t[-1] * args.long_factor, (len(t)-1) * args.long_factor + 1)
    long_gradients, long_dt = stage_batch(test, long_t, args.substeps)
    out = args.run / source / scenario
    out.mkdir(parents=True, exist_ok=True)
    for p in protocols:
        if p.split == "train" and p.name not in names:
            records[p.name]["split"] = "unused_train"
    config = dict(reference=settings, scenario=scenario, training_protocols=names,
                  epochs=args.epochs, learning_rate=args.learning_rate, l2=args.l2, seed=args.seed,
                  width=args.width, substeps=args.substeps, long_factor=args.long_factor,
                  noise_fraction=args.noise if scenario == "noisy" else 0.0, noise_std=sigma,
                  jax_version=jax.__version__, devices=[str(device) for device in jax.devices()])

    # Reuse completed fits when resuming a staged run. The key includes actual
    # training inputs, settings, and the fitting/constitutive implementation.
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for array in (train_gradients, targets):
        key.update(np.ascontiguousarray(array).tobytes())
    for filename in ("models.py", "fitting.py"):
        key.update(Path(__file__).with_name(filename).read_bytes())
    cache = out / "fits" / key.hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    config["fit_directory"] = cache.relative_to(out).as_posix()
    predictions, long_runs, fitted = {}, {}, {}
    model_names = ("ptt", "neural") if source == "ptt" else MODELS
    for model in model_names:
        checkpoint, log = cache / f"{model}.npz", cache / f"{model}.json"
        start = time.perf_counter()
        if checkpoint.is_file() and log.is_file():
            saved_name, params = load_model(checkpoint)
            if saved_name != model:
                raise ValueError(f"Invalid checkpoint {checkpoint}")
            print(f"Reusing {model} fit from {cache}", flush=True)
        else:
            print(f"Fitting {model} on {len(train)} {source} protocols ({scenario})", flush=True)
            params, history = fit_model(model, train_gradients, dt, targets,
                                        epochs=args.epochs, learning_rate=args.learning_rate,
                                        l2=args.l2, seed=args.seed, width=args.width)
            # A completed checkpoint/log pair is the unit of reuse.
            temp = cache / f".{model}-{os.getpid()}.npz"
            save_model(temp, model, params)
            temp.replace(checkpoint)
            temp_log = temp.with_suffix(".json")
            losses = [float(value) if np.isfinite(value) else None for value in history]
            write_json(temp_log, dict(objective=losses, fit_seconds=time.perf_counter()-start,
                                      parameters=physical_parameters(model, params)))
            temp_log.replace(log)
        fitted[model] = params
        rolled = np.asarray(predict(model, params, gradients, dt))
        predictions[model] = {p.name: value for p, value in zip(protocols, rolled)}
        extended = np.asarray(predict(model, params, long_gradients, long_dt))
        long_runs[model] = {p.name: (long_t, value) for p, value in zip(test, extended)}

    evaluate_run(out, records, predictions, long_runs, scenario=scenario)
    write_json(out / "settings.json", config)
    if source == "ptt":
        verify_ptt(out, protocols, records, gradients, dt, predictions, fitted, settings["epsilon"])
    print(f"Results in {out}", flush=True)


def relative_error(actual, expected):
    return float(np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-15))


def verify_ptt(out, protocols, records, gradients, dt, predictions, fitted, epsilon):
    """Separate discretization error, calibrated recovery, and neural field error."""
    import jax
    from .models import neural_correction, physical_parameters, predict, ptt_params

    truth = np.stack([records[p.name]["stress"] for p in protocols])
    known = np.asarray(predict("ptt", ptt_params(epsilon=epsilon), gradients, dt))
    k = np.stack([records[p.name]["K"] for p in protocols])
    d = 0.5 * (k + k.swapaxes(-1, -2))
    exact_r = -np.expm1(epsilon * np.trace(truth, axis1=-2, axis2=-1))[..., None, None] * truth
    neural_r = np.asarray(jax.vmap(jax.vmap(neural_correction, in_axes=(None, 0, 0)),
                                    in_axes=(None, 0, 0))(fitted["neural"], truth, d))
    # A divergence from a learned model is a reportable experimental result.
    # Keep JSON standards-compliant and reserve a hard failure for the known law.
    def finite_error(actual, expected):
        error = relative_error(actual, expected)
        return error if np.isfinite(error) else None

    check = {"epsilon_true": epsilon, "ptt_fit": physical_parameters("ptt", fitted["ptt"]),
             "max_known_law_relative_error": max(relative_error(a, b) for a, b in zip(known, truth))}
    for split in ("train", "test"):
        ix = [i for i, p in enumerate(protocols) if p.split == split]
        result = {name: finite_error(np.stack([curves[protocols[i].name] for i in ix]), truth[ix])
                  for name, curves in predictions.items()}
        result["neural_correction"] = finite_error(neural_r[ix], exact_r[ix])
        check[split + "_relative_errors"] = result
    known_error = check["max_known_law_relative_error"]
    check["known_law_pass"] = bool(np.isfinite(known).all() and known_error < 0.005)
    if not np.isfinite(known_error):
        check["max_known_law_relative_error"] = None
    write_json(out / "verification.json", check)
    if not check["known_law_pass"]:
        raise RuntimeError(f"Known PTT solver disagrees with the independent reference. "
                           f"Increase --substeps and inspect {out / 'verification.json'}.")

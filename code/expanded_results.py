"""Predict the test stresses, compare with the springs and save the results."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .convergence import check_refinement
from .evaluation import (_write_csv, matched_history_pairs, PAIR_FIELDS,
                         stability_metrics, trajectory_metrics)
from .experiment import stage_batch
from .expanded import (candidates, commit_once, digest, fit_files, paths, read_json,
                       ref_file, references)
from .expanded_stats import summarize


def _long_time(cfg):
    n = (cfg["observations"] - 1) * cfg["long_factor"] + 1
    return np.linspace(0., cfg["duration"] * cfg["long_factor"], n)


def _manifest(root, folder, cfg, width):
    return dict(selection=digest(root / "selection.json"), selected_width=width,
                trajectories=digest(folder / "predictions.npz"),
                references={p.name: digest(ref_file(folder, p)) for p in paths(cfg, "test")})


def test_seed(root, cfg, seed, width):
    """Use the same width for the full, noisy and reduced training sets."""
    from .models import load_model, predict

    folder = root / f"seed-{seed}"
    tests = paths(cfg, "test")
    references(folder, cfg, seed, tests, generate=True)
    if seed == cfg["seeds"][0]:
        strong = max((p for p in tests if p.kind == "extension"), key=lambda p: p.amplitude)
        path = folder / "refinement.json"
        if not path.exists():
            print("Checking the strongest extension at half the microscopic step.", flush=True)
            commit_once(path, check_refinement(strong, seed=seed,
                        **{k: cfg[k] for k in ("particles", "observations", "steps", "b")}))
    done = folder / "test.json"
    if done.exists():
        if read_json(done) != _manifest(root, folder, cfg, width):
            raise ValueError(f"Archived predictions or references changed in {folder}")
        print("Reusing verified test predictions", seed)
        return
    t = _long_time(cfg)
    gradients, dt = stage_batch(tests, t, cfg["substeps"])
    # A single trajectory includes the observed interval followed by a stability-only tail.
    arrays = dict(t=t, names=np.asarray([p.name for p in tests]))
    for scenario in cfg["scenarios"]:
        for key, model, _, _ in candidates(cfg, [width]):
            _, path = fit_files(folder, scenario, key)
            saved_model, params = load_model(path)
            if saved_model != model:
                raise ValueError(f"Expected {model} weights in {path}")
            arrays[f"{scenario}__{key}"] = np.asarray(predict(model, params, gradients, dt))
    with TemporaryDirectory(dir=folder) as scratch:
        temp = Path(scratch) / "predictions.npz"
        np.savez_compressed(temp, **arrays)
        temp.replace(folder / temp.name)
    commit_once(done, _manifest(root, folder, cfg, width))
    print(f"Tested {len(tests)} new flows, seed {seed}, width {width}")


def _score_seed(folder, cfg, width, seed, records):
    tests = paths(cfg, "test")
    n = cfg["observations"]
    with np.load(folder / "predictions.npz", allow_pickle=False) as a:
        t = a["t"]
        if not np.array_equal(t, _long_time(cfg)) or a["names"].tolist() != [p.name for p in tests]:
            raise ValueError(f"Unexpected test grid or protocols in {folder}")
        for p in tests:
            if not np.allclose(t[:n], records[p.name]["t"], rtol=0, atol=1.e-12):
                raise ValueError(f"Test and reference times differ for {p.name}")

        for scenario in cfg["scenarios"]:
            for key, model, units, init in candidates(cfg, [width]):
                pred = a[f"{scenario}__{key}"]
                for p, stress in zip(tests, pred, strict=True):
                    ref = records[p.name]
                    truth = ref["stress"]
                    meta = dict(seed=seed, scenario=scenario, model=model, width=units,
                                initialization=init, protocol=p.name, kind=p.kind)
                    metrics = trajectory_metrics(truth, stress[:n])
                    rel = 100 * metrics.pop("relative_frobenius_rmse")
                    se = 100 * np.linalg.norm(ref["stress_se"]) / np.linalg.norm(truth)
                    yield (dict(**meta, relative_pct=rel, sampling_se_scale_pct=se, **metrics),
                           dict(**meta, **stability_metrics(t, stress, truth)))


def collect(root, cfg, width):
    """Write the error tables and package the files used to reproduce the figures."""
    errors, diagnostics, pairs, checks = [], [], [], []
    sources = [root / key for key in ("study.json", "selection.json", "stopping.csv", "protocols.csv")]
    flows = paths(cfg, "train") + paths(cfg, "val") + paths(cfg, "test")
    for seed in cfg["seeds"]:
        folder = root / f"seed-{seed}"
        if read_json(folder / "test.json") != _manifest(root, folder, cfg, width):
            raise ValueError(f"Stale or incomplete predictions for seed {seed}")
        records = references(folder, cfg, seed, flows, generate=False)
        for metrics, status in _score_seed(folder, cfg, width, seed, records):
            errors.append(metrics)
            diagnostics.append(status)
        pairs.extend(dict(seed=seed, **p) for p in matched_history_pairs(records))
        sources.extend(folder / name for name in ("inputs.json", "predictions.npz", "test.json"))
        sources.extend(ref_file(folder, p) for p in flows)
        if seed == cfg["seeds"][0]:
            sources.append(folder / "refinement.json")
        for scenario in cfg["scenarios"]:
            for key, model, units, init in candidates(cfg):
                log, weights = fit_files(folder, scenario, key)
                sources.extend([log, weights])
                if model == "neural":
                    for row in read_json(log)["validation"]:
                        checks.append(dict(seed=seed, scenario=scenario, width=units, initialization=init,
                                           **row))
    summary, contrasts = summarize(errors)
    tables = {
        "errors.csv": errors,
        "diagnostics.csv": diagnostics,
        "summary.csv": summary,
        "paired_differences.csv": contrasts,
        "validation.csv": checks,
        "closure_pairs.csv": pairs,
    }
    target = root / "expanded_results.zip"
    with TemporaryDirectory(dir=root) as scratch:
        stage = Path(scratch)
        with ZipFile(stage / target.name, "w", compression=ZIP_DEFLATED) as z:
            for name, rows in tables.items():
                fields = list(rows[0]) if rows else ["seed", *PAIR_FIELDS]
                _write_csv(stage / name, fields, rows)
                z.write(stage / name, name)
            for path in sources:
                z.write(path, path.relative_to(root).as_posix())
        for name in tables:
            (stage / name).replace(root / name)
        (stage / target.name).replace(target)
    bad = sum(not r["finite"] for r in errors)
    flagged = sum(r["status"] != "finite_below_threshold" for r in diagnostics)
    print(f"{bad} nonfinite tests and {flagged} stability flags. Results in {target}")


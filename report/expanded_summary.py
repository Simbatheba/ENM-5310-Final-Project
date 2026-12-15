"""Compute the error of each predicted stress history from the saved arrays."""

import csv
from io import BytesIO, StringIO
import json

import numpy as np


STRONG = "test_extension_3"
MODELS = ("ucm", "ptt", "fene_p", "neural")


def table(z, name):
    return list(csv.DictReader(StringIO(z.read(name + ".csv").decode("utf-8"))))


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load(z):
    """Return arrays ordered by dataset, start, flow, time, tensor row and column."""
    cfg = json.loads(z.read("study.json"))
    if cfg["mode"] != "expanded" or z.testzip() is not None:
        raise ValueError("Expected the intact full study archive")
    width = json.loads(z.read("selection.json"))["selected_width"]
    tests = [p for p in cfg["protocols"] if p["split"] == "test"]
    names = [p["name"] for p in tests]
    n = cfg["observations"]
    t = np.linspace(0, cfg["duration"], n)
    keys = {m: [m] for m in MODELS[:-1]}
    keys["neural"] = [f"neural_w{width}_i{i}" for i in cfg["initializations"]]
    predictions = {(case, m): [] for case in cfg["scenarios"] for m in MODELS}
    truth = []
    for seed in cfg["seeds"]:
        root = f"seed-{seed}/"
        with np.load(BytesIO(z.read(root + "predictions.npz"))) as data:
            if list(data["names"]) != names:
                raise ValueError("Unexpected protocol order")
            np.testing.assert_allclose(data["t"][:n], t)
            for (case, m), values in predictions.items():
                values.append(np.stack([data[f"{case}__{key}"][:, :n] for key in keys[m]]))
        refs = []
        for name in names:
            with np.load(BytesIO(z.read(root + f"reference/{name}.npz"))) as ref:
                np.testing.assert_allclose(t, ref["t"])
                refs.append(ref["stress"])
        truth.append(refs)
    truth = np.asarray(truth, dtype=float)[:, None]
    predictions = {k: np.asarray(v, dtype=float) for k, v in predictions.items()}

    # A separate percentage for each rollout, before averaging over initial weights.
    def norm(a):
        return np.sqrt(np.sum(a**2, axis=(-3, -2, -1)))

    errors = {k: 100 * norm(v - truth) / norm(truth) for k, v in predictions.items()}
    if any(not np.isfinite(v).all() for v in errors.values()):
        raise ValueError("Nonfinite prediction. Inspect diagnostics.csv before summarizing.")
    raw = table(z, "errors")
    index = {(r["scenario"], r["model"], int(r["seed"]), r["initialization"], r["protocol"]):
             [float(r[k]) for k in ("relative_pct", "frobenius_rmse", "reference_rms")] for r in raw}
    if len(index) != len(raw) or len(index) != sum(a.size for a in errors.values()):
        raise ValueError("Duplicate or missing errors")
    for (case, m), a in errors.items():
        starts = [str(i) for i in cfg["initializations"]] if m == "neural" else [""]
        expected = [[[index[case, m, seed, i, p] for p in names]
                     for i in starts] for seed in cfg["seeds"]]
        # The pooled error uses the last two columns instead of the percentages.
        rmse = norm(predictions[case, m] - truth) / np.sqrt(n)
        reference = np.broadcast_to(norm(truth) / np.sqrt(n), a.shape)
        np.testing.assert_allclose(np.stack([a, rmse, reference], axis=-1), expected, rtol=1e-7)
    return cfg, tests, t, truth, predictions, errors


def summaries(dst, tests, errors):
    per_flow, exclusions = [], []
    for (case, model), values in errors.items():
        scores = values.mean(axis=1)
        for j, test in enumerate(tests):
            per_flow.append(dict(scenario=case, model=model, protocol=test["name"],
                                 description=test["description"], mean_pct=scores[:, j].mean(),
                                 sd_pct=scores[:, j].std(ddof=1)))
        # Repeat the average after leaving out one flow at a time.
        for omitted in [None] + [p["name"] for p in tests]:
            keep = [p["name"] != omitted for p in tests]
            avg = scores[:, keep].mean(axis=-1)
            exclusions.append(dict(scenario=case, model=model, omitted=omitted or "none",
                                   flows=sum(keep), mean_pct=avg.mean(), sd_pct=avg.std(ddof=1)))
    write_table(dst / "by_flow.csv", per_flow)
    write_table(dst / "leave_one_out.csv", exclusions)

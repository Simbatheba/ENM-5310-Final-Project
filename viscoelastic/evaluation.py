"""Compare constitutive models on complete protocols in dimensionless units."""

import csv
from itertools import combinations
from pathlib import Path

import numpy as np


COMPONENTS = ("xy", "xx", "yy", "zz", "N1", "N2")
MODEL_LABELS = {"neural": "Neural closure", "ucm": "UCM", "ptt": "PTT", "fene_p": "FENE-P",
                "fenep": "FENE-P"}
METRIC_FIELDS = ("scenario", "model", "protocol", "split", "samples", "finite",
                 "frobenius_rmse", "reference_rms", "relative_frobenius_rmse",
                 *(f"rmse_{name}" for name in COMPONENTS))
SUMMARY_FIELDS = ("scenario", "model", "split", "protocols", "failed_protocols",
                  "frobenius_rmse", "relative_frobenius_rmse",
                  *(f"rmse_{name}" for name in COMPONENTS))
STABILITY_FIELDS = ("scenario", "model", "protocol", "end_time", "status",
                    "reference_peak_norm", "excursion_threshold", "first_excursion_time",
                    "first_nonfinite_time", "peak_finite_norm", "final_norm")
PAIR_FIELDS = ("protocol_a", "protocol_b", "time_a", "time_b", "shared_future_duration",
               "relative_initial_stress_gap", "initial_stress_gap", "stress_increment_gap",
               "initial_gap_se_scale", "increment_gap_se_bound")


def _write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _components(stress):
    return {"xy": stress[:, 0, 1], "xx": stress[:, 0, 0], "yy": stress[:, 1, 1],
            "zz": stress[:, 2, 2], "N1": stress[:, 0, 0] - stress[:, 1, 1],
            "N2": stress[:, 1, 1] - stress[:, 2, 2]}


def _norm(stresses):
    return np.hypot.reduce(stresses.reshape(len(stresses), -1), axis=1)


def _rms(values):
    return float(np.hypot.reduce(np.ravel(values) / np.sqrt(len(values))))


def _time_array(time):
    time = np.asarray(time, dtype=float)
    if time.ndim != 1 or not len(time) or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("Expected a finite, strictly increasing, nonempty time vector")
    return time


def _trajectory(stress, time):
    stress = np.asarray(stress, dtype=float)
    if stress.shape != (len(time), 3, 3):
        raise ValueError(f"Expected a ({len(time)}, 3, 3) stress history, received {stress.shape}")
    return stress


def trajectory_metrics(reference, predicted):
    """RMS over sample times of the full Frobenius error and each observable."""
    reference = np.asarray(reference, dtype=float)
    if (reference.ndim != 3 or reference.shape[1:] != (3, 3) or not len(reference)
            or not np.isfinite(reference).all()):
        raise ValueError("Expected a nonempty finite reference with shape (T,3,3)")
    predicted = _trajectory(predicted, reference)
    finite = bool(np.isfinite(predicted).all())
    ref_rms = _rms(reference)
    if finite:
        error = predicted - reference
        rmse = _rms(error)
        components = {f"rmse_{k}": _rms(x) for k, x in _components(error).items()}
    else:
        rmse = np.inf
        components = {f"rmse_{k}": np.inf for k in COMPONENTS}
    return {"samples": len(reference), "finite": finite, "frobenius_rmse": rmse,
            "reference_rms": ref_rms, "relative_frobenius_rmse": rmse / ref_rms if ref_rms else np.nan,
            **components}


def _aggregate(metrics, scenario, model, split):
    rows = [r for r in metrics if r["model"] == model and r["split"] == split]
    # Give each protocol equal weight irrespective of its number of snapshots.
    rms = {key: _rms([r[key] for r in rows]) for key in
           ("frobenius_rmse", "reference_rms", *(f"rmse_{name}" for name in COMPONENTS))}
    denominator = rms.pop("reference_rms")
    return {"scenario": scenario, "model": model, "split": split, "protocols": len(rows),
            "failed_protocols": sum(not r["finite"] for r in rows), **rms,
            "relative_frobenius_rmse": rms["frobenius_rmse"] / denominator if denominator else np.nan}


def stability_metrics(time, stress, reference, *, excursion_factor=100.):
    """Describe the observed rollout over its finite evaluation horizon.

    An excursion is a finite stress norm above excursion_factor times the
    larger of one and the peak short-reference norm. A nonfinite state takes
    precedence. A trajectory below threshold can still be physically inaccurate.
    A finite excursion can also reflect genuine growth of the constitutive law.
    """
    time = _time_array(time)
    stress = _trajectory(stress, time)
    reference = np.asarray(reference, dtype=float)
    if reference.ndim != 3 or not len(reference) or reference.shape[1:] != (3, 3) or not np.isfinite(reference).all():
        raise ValueError("Stability check requires a finite reference with shape (T,3,3)")
    if not np.isfinite(excursion_factor) or excursion_factor <= 0:
        raise ValueError("excursion_factor must be positive")
    peak = np.max(_norm(reference))
    limit = excursion_factor * max(1., peak)
    norms = _norm(stress)
    valid = np.isfinite(norms)
    failed = np.flatnonzero(~valid)
    exceeded = np.flatnonzero(valid & (norms > limit))
    return {"end_time": time[-1], "reference_peak_norm": peak, "excursion_threshold": limit,
            "status": "nonfinite" if failed.size else ("excursion" if exceeded.size else "finite_below_threshold"),
            "first_excursion_time": time[exceeded[0]] if exceeded.size else "",
            "first_nonfinite_time": time[failed[0]] if failed.size else "",
            "peak_finite_norm": norms[valid].max() if valid.any() else np.nan,
            "final_norm": norms[-1]}


def _constant_segments(record, horizon):
    """Candidate pairs have matching constant sampled gradients throughout the continuation."""
    t = np.asarray(record["t"])
    if "K" not in record or "K_mid" not in record or str(record.get("kind", "")) == "oscillatory":
        return []
    nodes, mids = np.asarray(record["K"]), np.asarray(record["K_mid"])
    if nodes.shape != (len(t), 3, 3) or mids.shape != (len(t)-1, 3, 3):
        raise ValueError("Closure diagnostic expects gradients on the observation nodes and interval midpoints")
    segments = []
    for i in range(1, len(t)-1):
        j = np.searchsorted(t, t[i] + horizon - 1.e-10)
        if j >= len(t) or j <= i:
            continue
        K = nodes[i]
        if np.max(np.abs(nodes[i:j+1] - K)) < 1.e-10 and np.max(np.abs(mids[i:j] - K)) < 1.e-10:
            segments.append((i, j, tuple(K.round(9).flat), round(float(t[j]-t[i]), 8)))
    return segments


def matched_history_pairs(records, *, horizon=.5, relative_tolerance=.1):
    """Exploratory closest cross-history pair for each protocol pair with matched forcing.

    Relative gap uses max(1, ||Sa||, ||Sb||). The incremental SE scale uses a
    conservative bound for time covariance within each independent particle ensemble.
    It measures sampling uncertainty only and is not a test of constitutive closure.
    """
    segments = {key: _constant_segments(r, horizon) if str(r.get("source", "fene")) == "fene" else []
                for key, r in records.items()}
    pairs = []
    for a, b in combinations(records, 2):
        if not segments[a] or not segments[b]:
            continue
        ra, rb = records[a], records[b]
        sa, sb = np.asarray(ra["stress"]), np.asarray(rb["stress"])
        # Index by gradient and elapsed future time to exclude differing continuations.
        by_flow = {}
        for k, l, K, dt in segments[b]:
            by_flow.setdefault((K, dt), []).append((k, l))
        by_flow = {flow: np.asarray(indices) for flow, indices in by_flow.items()}
        best = None
        for i, j, K, dt in segments[a]:
            candidates = by_flow.get((K, dt))
            if candidates is None:
                continue
            starts, ends = candidates.T
            gaps = _norm(sb[starts] - sa[i])
            scales = np.maximum(np.maximum(1., np.linalg.norm(sa[i])), _norm(sb[starts]))
            relative = gaps / scales
            pos = np.argmin(relative)
            if relative[pos] <= relative_tolerance and (best is None or relative[pos] < best[0]):
                best = (relative[pos], gaps[pos], i, j, starts[pos], ends[pos], dt)
        if best is None:
            continue
        relative, gap, i, j, k, l, dt = best
        se0, se_inc = np.nan, np.nan
        if "stress_se" in ra and "stress_se" in rb:
            ea, eb = np.asarray(ra["stress_se"]), np.asarray(rb["stress_se"])
            se0 = np.linalg.norm(np.hypot(ea[i], eb[k]))
            se_inc = np.linalg.norm(np.hypot(ea[i]+ea[j], eb[k]+eb[l]))
        pairs.append({"protocol_a": a, "protocol_b": b, "time_a": ra["t"][i],
                      "time_b": rb["t"][k], "shared_future_duration": dt,
                      "relative_initial_stress_gap": relative, "initial_stress_gap": gap,
                      "stress_increment_gap": np.linalg.norm((sa[j]-sa[i]) - (sb[l]-sb[k])),
                      "initial_gap_se_scale": se0, "increment_gap_se_bound": se_inc})
    return pairs


def _figure(width, height):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width, height), constrained_layout=True)
    FigureCanvasAgg(fig)
    return fig


def _plot_heldout(path, names, records, predictions):
    fig = _figure(10.8, 2.45 * len(names) + .6)
    axes = fig.subplots(len(names), 3, squeeze=False)
    for name, row in zip(names, axes):
        record = records[name]
        t = np.asarray(record["t"])
        ref = _components(np.asarray(record["stress"]))
        for ax, channel, title in zip(row, ("xy", "N1", "N2"),
                                     (r"$S_{xy}$", r"$N_1=S_{xx}-S_{yy}$", r"$N_2=S_{yy}-S_{zz}$")):
            ax.plot(t, ref[channel], "k-", lw=1.6, label="Reference")
            if channel == "xy" and "stress_se" in record and np.any(record["stress_se"]):
                band = 2*np.asarray(record["stress_se"])[:, 0, 1]
                ax.fill_between(t, ref[channel]-band, ref[channel]+band, color="k", alpha=.1)
            span = max(.1, np.ptp(ref[channel]), np.max(np.abs(ref[channel])))
            low, high = ref[channel].min()-3*span, ref[channel].max()+3*span
            outliers = False
            for model, histories in predictions.items():
                y = _components(np.asarray(histories[name]))[channel]
                outliers |= bool(np.any(np.isfinite(y) & ((y < low) | (y > high))))
                ax.plot(t, np.ma.masked_invalid(y), "--", lw=1.2, label=MODEL_LABELS.get(model, model))
            if outliers:
                ax.set_ylim(low, high)
                ax.text(.03, .96, "prediction exceeds axis range", transform=ax.transAxes,
                        va="top", fontsize=7, color=".35")
            ax.set_title(title)
            ax.set_xlabel(r"$t / \lambda$")
            ax.grid(alpha=.2)
        row[0].set_ylabel(name.replace("_", " "), fontsize=9)
    axes[0, -1].legend(fontsize=7, loc="best")
    fig.savefig(path, dpi=155)


def _plot_stability(path, records, long_runs):
    names = sorted({name for histories in long_runs.values() for name in histories})
    if not names:
        return
    fig = _figure(7.4, 2.25*len(names)+.6)
    for name, ax in zip(names, fig.subplots(len(names), 1, squeeze=False).flat):
        ref = records[name]
        ax.plot(ref["t"], _norm(np.asarray(ref["stress"])), color="k", lw=1.8, label="Reference")
        for model, histories in long_runs.items():
            if name in histories:
                t, rolled = histories[name]
                ax.plot(t, np.ma.masked_invalid(_norm(np.asarray(rolled))), lw=1.3,
                        label=MODEL_LABELS.get(model, model))
        ax.axvline(ref["t"][-1], ls=":", lw=1, color=".4", label="Reference ends")
        ax.set(yscale="symlog", xlabel=r"$t / \lambda$", ylabel=r"$\|S\|_F$",
               title=name.replace("_", " "))
        ax.grid(alpha=.2)
    fig.axes[0].legend(fontsize=7, ncol=3)
    fig.savefig(path, dpi=155)


def evaluate_run(output_dir, records, predictions, long_runs, *, scenario="full"):
    """Write CSV metrics, model trajectories and plots. See README for column definitions."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not predictions or not records:
        raise ValueError("Evaluation needs at least one protocol and one model")
    for model, histories in predictions.items():
        if set(histories) != set(records):
            raise ValueError(f"Missing or unexpected protocol predictions for {model}")
    metrics, stability, archive = [], [], {}
    for name, record in records.items():
        t = _time_array(record["t"])
        reference = _trajectory(record["stress"], t)
        archive[f"t__{name}"] = t
        archive[f"reference__{name}"] = reference
        for model, histories in predictions.items():
            archive[f"{model}__{name}"] = histories[name]
            metrics.append({"scenario": scenario, "model": model, "protocol": name,
                            "split": str(record["split"]), **trajectory_metrics(reference, histories[name])})
    for model, histories in long_runs.items():
        for name, (t, stress) in histories.items():
            archive[f"{model}__{name}__long_t"] = t
            archive[f"{model}__{name}__long"] = stress
            stability.append({"scenario": scenario, "model": model, "protocol": name,
                              **stability_metrics(t, stress, records[name]["stress"])})
    splits = sorted({r["split"] for r in metrics})
    summary = [_aggregate(metrics, scenario, model, split) for model in predictions for split in splits]
    _write_csv(output/"metrics.csv", METRIC_FIELDS, metrics)
    _write_csv(output/"summary.csv", SUMMARY_FIELDS, summary)
    _write_csv(output/"stability.csv", STABILITY_FIELDS, stability)
    _write_csv(output/"closure_pairs.csv", PAIR_FIELDS, matched_history_pairs(records))
    np.savez_compressed(output/"trajectories.npz", **archive)
    heldout = [name for name, r in records.items() if str(r["split"]) == "test"]
    if heldout:
        _plot_heldout(output/"heldout_stresses.png", heldout, records, predictions)
    _plot_stability(output/"long_rollouts.png", records, long_runs)
    return summary


def compare_scenarios(output_dir, scenario_dirs):
    """Tabulate test errors across training-data conditions on a common held-out set."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for scenario, path in scenario_dirs.items():
        with (Path(path)/"summary.csv").open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                if row["split"] == "test":
                    rows.append({**row, "scenario": scenario})
    _write_csv(output/"sensitivity.csv", SUMMARY_FIELDS, rows)
    if not rows:
        return rows
    models = list(dict.fromkeys(row["model"] for row in rows))
    scenarios = list(scenario_dirs)
    fig = _figure(6.8, 3.8)
    ax = fig.subplots()
    for model in models:
        errors = {row["scenario"]: float(row["relative_frobenius_rmse"])
                  for row in rows if row["model"] == model}
        values = np.array([errors.get(s, np.nan) for s in scenarios])
        ax.plot(np.arange(len(scenarios)), np.ma.masked_invalid(values), "o-",
                label=MODEL_LABELS.get(model, model))
    ax.set_xticks(np.arange(len(scenarios)), scenarios)
    ax.set_ylabel("Held-out relative Frobenius RMS error")
    ax.set_xlabel("Training observations")
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    fig.savefig(output/"sensitivity.png", dpi=155)
    return rows

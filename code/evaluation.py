"""Compare constitutive models on complete protocols in dimensionless units."""

import csv
from itertools import combinations

import numpy as np


COMPONENTS = ("xy", "xx", "yy", "zz", "N1", "N2")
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
    """One Frobenius norm per stress tensor. hypot avoids squaring large stresses."""
    return np.hypot.reduce(stresses.reshape(len(stresses), -1), axis=1)


def _rms(values):
    return float(np.hypot.reduce(np.ravel(values) / np.sqrt(len(values))))


def trajectory_metrics(reference, predicted):
    """RMS over sample times of the full Frobenius error and each observable."""
    reference = np.asarray(reference, dtype=float)
    if (reference.ndim != 3 or reference.shape[1:] != (3, 3) or not len(reference)
            or not np.isfinite(reference).all()):
        raise ValueError("Expected a nonempty finite reference with shape (T,3,3)")
    predicted = np.asarray(predicted, dtype=float)
    if predicted.shape != reference.shape:
        raise ValueError("Predicted and reference stresses must have the same (time, 3, 3) shape")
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


def stability_metrics(time, stress, reference, *, excursion_factor=100.):
    """Flag a nonfinite stress or a stress much larger than the observed reference."""
    time = np.asarray(time, dtype=float)
    stress = np.asarray(stress, dtype=float)
    if stress.shape != (len(time), 3, 3):
        raise ValueError("Expected one stress tensor per observation time")
    reference = np.asarray(reference, dtype=float)
    peak = np.max(_norm(reference))
    limit = excursion_factor * max(1., peak)
    norms = _norm(stress)
    valid = np.isfinite(norms)
    failed = np.flatnonzero(~valid)
    exceeded = np.flatnonzero(valid & (norms > limit))
    status = "finite_below_threshold"
    if failed.size:
        status = "nonfinite"
    elif exceeded.size:
        status = "excursion"
    return {"end_time": time[-1], "reference_peak_norm": peak, "excursion_threshold": limit,
            "status": status,
            "first_excursion_time": time[exceeded[0]] if exceeded.size else "",
            "first_nonfinite_time": time[failed[0]] if failed.size else "",
            "peak_finite_norm": norms[valid].max() if valid.any() else np.nan,
            "final_norm": norms[-1]}


def _constant_segments(record, horizon):
    """Find time windows over which the imposed velocity gradient stays constant."""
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
    """Compare stress increments after two flows reach similar stresses and have the same future loading."""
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
            # The two ensembles are independent. Within each ensemble, add the
            # two endpoint errors to bound the uncertainty of the stress change.
            se_inc = np.linalg.norm(np.hypot(ea[i]+ea[j], eb[k]+eb[l]))
        pairs.append({"protocol_a": a, "protocol_b": b, "time_a": ra["t"][i],
                      "time_b": rb["t"][k], "shared_future_duration": dt,
                      "relative_initial_stress_gap": relative, "initial_stress_gap": gap,
                      "stress_increment_gap": np.linalg.norm((sa[j]-sa[i]) - (sb[l]-sb[k])),
                      "initial_gap_se_scale": se0, "increment_gap_se_bound": se_inc})
    return pairs

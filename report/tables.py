"""Rebuild the five numerical tables and supporting facts in the report."""

from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np

from viscoelastic.expanded_stats import summarize
from .expanded_summary import STRONG, table, write_table


def _check_tables(coefficients, flows, overall, families, training):
    """Compare the numbers in reading order, using the precision given in main.tex."""
    tex = Path(__file__).with_name("main.tex").read_text(encoding="utf-8")
    blocks = re.findall(r"\\midrule(.*?)\\bottomrule", tex, flags=re.S)

    def mean_sd(rows):
        return [r[key] for r in rows for key in ("mean_pct", "sample_sd_pct")]

    values = [
        [r[k] for r in coefficients for k in ("G", "tau", "epsilon", "L_squared") if r[k] != ""],
        [float(v) for r in flows for k in ("validation", "test_1", "test_2", "test_3")
         for v in str(r[k]).strip("()").split(",")],
        mean_sd(overall),
        [r["mean_pct"] for r in families],
        mean_sd(training),
    ]
    for number, (block, computed) in enumerate(zip(blocks, values, strict=True), 1):
        printed = re.findall(r"-?\d+\.\d+", block)
        for label, x in zip(printed, computed, strict=True):
            places = len(label.split(".")[1])
            if f"{x:.{places}f}" != label:
                raise ValueError(f"Table {number} gives {label}, calculated {x}")


def _flows(z):
    """Keep the order of families and amplitudes in the experiment."""
    groups = {}
    for row in table(z, "protocols"):
        if row["split"] == "train":
            continue
        kind = row["kind"]
        amplitude, omega = float(row["amplitude"]), float(row["frequency"])
        group = groups.setdefault(kind, {"family": kind})
        key = "validation" if row["split"] == "val" else "test_" + row["name"].split("_")[-1]
        group[key] = f"({amplitude:g}, {omega:g})" if omega else amplitude
    return list(groups.values())


def _trajectories(z, seeds, width, starts, add):
    """Average stresses for the text. The error tables use individual rollouts."""
    records = []
    for seed in seeds:
        prefix = f"seed-{seed}/"

        def arrays(name):
            with np.load(BytesIO(z.read(prefix + name + ".npz")), allow_pickle=False) as a:
                return dict(a)

        y = arrays("reference/test_extension_3")["stress"]
        stop = arrays("reference/test_cessation_3")["stress"]
        rev = arrays("reference/test_double_reversal_3")["stress"]
        pred = arrays("predictions")
        ix = pred["names"].tolist().index("test_extension_3")
        fp = pred["full__fene_p"][ix, :, 0, 0]
        ucm = pred["full__ucm"][ix, :, 0, 0]
        nn = np.mean([pred[f"full__neural_w{width}_i{i}"][ix, :, 0, 0] for i in starts],
                     axis=0, dtype=float)
        # The reference grid has six intervals per time unit.
        records.append([y[48, 0, 0], fp[48], nn[48], y[48, 0, 0] - y[36, 0, 0], fp[48] - fp[36],
                        ucm[48], ucm[-1], stop[24, 0, 1], stop[30, 0, 1],
                        rev[12, 0, 1], rev[14, 0, 1], rev[15, 0, 1]])
        if seed == seeds[0]:
            # Refinement statistics exclude t=0, unlike the test scores.
            rms = np.linalg.norm(y[1:]) / np.sqrt(len(y) - 1)
            refine = json.loads(z.read(prefix + "refinement.json"))["frobenius_rms"]
            add("refinement_shift", 100 * refine["shift"] / rms, "%", .16)
            add("reference_sampling_error", 100 * refine["coarse_mc_se"] / rms, "%", .98)

    labels = ["extension_reference_xx_t8", "extension_fene_p_xx_t8", "extension_neural_xx_t8",
              "extension_reference_xx_change_t6_to_t8", "extension_fene_p_xx_change_t6_to_t8",
              "extension_ucm_xx_t8", "extension_ucm_xx_t24", "cessation_xy_t4", "cessation_xy_t5",
              "double_reversal_xy_t2", "double_reversal_xy_t7_over_3", "double_reversal_xy_t2_5"]
    expected = [12.98, 9.45, 13.25, 1.18, .05, 15.91, 51.14, 1.82, .34, -1.90, -.26, .18]
    for name, value, target in zip(labels, np.mean(records, axis=0), expected):
        add(name, value, "dimensionless stress", target)


def write_tables(z, dst, ptt, check=False):
    """Write report CSVs to an existing directory. Check the bundled data at printed precision."""
    cfg = json.loads(z.read("study.json"))
    seeds = cfg["seeds"]
    width = json.loads(z.read("selection.json"))["selected_width"]
    findings = []

    def add(quantity, value, unit, printed=None, digits=2):
        if check and printed is not None:
            np.testing.assert_allclose(value, printed, rtol=0, atol=.5 * 10**-digits, err_msg=quantity)
        findings.append(dict(quantity=quantity, value=value, unit=unit))

    coefficients = []
    for model in ("ucm", "ptt", "fene_p"):
        params = [json.loads(z.read(f"seed-{s}/fits/full/{model}.json"))["parameters"] for s in seeds]
        avg = {k: np.mean([p[k] for p in params]) for k in params[0]}
        coefficients.append(dict(model=model, G=avg["modulus"], tau=avg["relaxation"],
                                 epsilon=avg.get("epsilon", ""), L_squared=avg.get("extensibility2", "")))
        if model == "ucm":
            add("ucm_fits_with_2e_tau_above_one", sum(2 * .825 * p["relaxation"] > 1 for p in params),
                "fits", 4)

    errors = table(z, "errors")
    for row in errors:
        row["seed"] = int(row["seed"])
        if row["initialization"]:
            row["initialization"] = int(row["initialization"])
    summary, paired = summarize(errors)
    if any(r["failed_seeds"] for r in summary):
        raise ValueError("Incomplete scores. Inspect errors.csv before building the report.")
    flows = _flows(z)

    def scores(case, group):
        return [r for r in summary if r["scenario"] == case and r["group"] == group]

    overall = scores("full", "equal") + scores("full", "pooled")
    families = [r for flow in flows for r in scores("full", flow["family"])]
    training = [r for case in ("full", "noisy", "reduced") for r in scores(case, "equal")]
    if check:
        _check_tables(coefficients, flows, overall, families, training)

    primary = next(r for r in paired if r["scenario"] == "full" and r["group"] == "equal")
    add("neural_minus_fene_p_mean", primary["mean_pp"], "percentage points", -.33)
    add("neural_minus_fene_p_sample_sd", primary["sample_sd_pp"], "percentage points", .20)
    names = [p["name"] for p in cfg["protocols"] if p["split"] == "test"]

    def flow_scores(model, case):
        return np.array([np.mean([float(r["relative_pct"]) for r in errors
                                  if (r["model"], r["scenario"], r["protocol"]) == (model, case, name)])
                         for name in names])

    nn, fp = (flow_scores(m, "full") for m in ("neural", "fene_p"))
    j = names.index(STRONG)
    add("flows_favoring_neural", np.sum(nn < fp), "flows", 11)
    gaps = nn - fp
    add("omissions_changing_leader", np.sum((gaps.sum() - gaps) * gaps.sum() < 0), "flows", 1)
    for model, values, left, full, reduced, reversal in (
            ("neural", nn, 3.50, 7.62, 37.11, 2.18), ("fene_p", fp, 3.36, 18.87, 23.54, 3.82)):
        add(model + "_without_strong_extension", np.delete(values, j).mean(), "%", left)
        add(model + "_strong_extension", values[j], "%", full)
        add(model + "_reduced_strong_extension", flow_scores(model, "reduced")[j], "%", reduced)
        add(model + "_double_reversal", values[names.index("test_double_reversal_3")], "%", reversal)

    for field, label, expected in (("reference_rms", "reference", 31), ("frobenius_rmse", "fene_p_error", 94)):
        shares = []
        for seed in seeds:
            squares = {r["protocol"]: float(r[field])**2 for r in errors
                       if r["seed"] == seed and r["scenario"] == "full" and r["model"] == "fene_p"}
            shares.append(squares[STRONG] / sum(squares.values()))
        add("strong_extension_share_of_squared_" + label, 100 * np.mean(shares), "%", expected, 0)

    add("selected_width", width, "units", 32)
    for w, optimum, early in ((8, 3.00, 4.86), (16, 2.92, 3.07), (32, 2.87, 3.02)):
        runs = [json.loads(z.read(f"seed-{s}/fits/full/neural_w{w}_i{i}.json"))
                for s in seeds for i in cfg["initializations"]]
        add(f"width_{w}_best_validation", np.mean([r["best_val_pct"] for r in runs]), "%", optimum)
        first = [min(v["val_pct"] for v in r["validation"] if v["epoch"] <= 200 and v["finite"]) for r in runs]
        add(f"width_{w}_best_through_200", np.mean(first), "%", early)
        if w == width:
            add("last_validation", np.mean([r["validation"][-1]["val_pct"] for r in runs]), "%", 3.38)
            add("earliest_best_epoch", min(r["best_epoch"] for r in runs), "epoch", 60)
            add("latest_best_epoch", max(r["best_epoch"] for r in runs), "epoch", 460)
    stopping = table(z, "stopping")
    add("stopped_for_patience", sum(r["stop_reason"] == "patience" for r in stopping), "fits", 90)
    add("earliest_stop", min(int(r["stopped_epoch"]) for r in stopping), "epoch", 400)
    add("latest_stop", max(int(r["stopped_epoch"]) for r in stopping), "epoch", 1590)
    add("finite_long_runs", sum(r["status"] != "nonfinite" for r in table(z, "diagnostics")), "runs", 1800)

    _trajectories(z, seeds, width, cfg["initializations"], add)
    pairs = table(z, "closure_pairs")
    add("matched_pairs", len(pairs), "pairs", 35)
    add("cessation_pairs", sum("cessation" in r["protocol_a"] and "cessation" in r["protocol_b"]
                               for r in pairs), "pairs", 30)
    add("increments_below_se_bound", sum(float(r["stress_increment_gap"]) < float(r["increment_gap_se_bound"])
                                         for r in pairs), "pairs", 35)
    add("ptt_max_integration_error", ptt["max_known_law_relative_error"], "fraction", 4.4e-6, 7)
    add("ptt_fitted_epsilon", ptt["ptt_fit"]["epsilon"], "dimensionless", .0999996, 7)
    add("ptt_neural_trajectory_error", 100 * ptt["test_relative_errors"]["neural"], "%", 7.76)
    add("ptt_neural_correction_error", 100 * ptt["test_relative_errors"]["neural_correction"], "%", 14.24)

    write_table(dst / "table_1_coefficients.csv", coefficients)
    write_table(dst / "table_2_flows.csv", flows)
    write_table(dst / "table_3_test_errors.csv", overall)
    write_table(dst / "table_4_families.csv", families)
    write_table(dst / "table_5_training.csv", training)
    write_table(dst / "findings.csv", findings)

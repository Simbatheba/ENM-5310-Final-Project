"""Score only after validation selection and bundle the audit trail for the expanded study."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .convergence import check_refinement
from .evaluation import (_write_csv, matched_history_pairs, PAIR_FIELDS,
                         stability_metrics, trajectory_metrics)
from .experiment import stage_batch
from .expanded import (candidates, commit_once, digest, fit_files, paths, read_json,
                       ref_file, references, select)
from .expanded_stats import summarize


def _long_time(cfg):
    n = (cfg["observations"]-1)*cfg["long_factor"]+1
    return np.linspace(0., cfg["duration"]*cfg["long_factor"], n)


def _manifest(root, folder, cfg, width):
    return dict(selection=digest(root/"selection.json"), selected_width=width,
                trajectories=digest(folder/"predictions.npz"),
                references={p.name: digest(ref_file(folder,p)) for p in paths(cfg,"test")})


def test_seed(root, cfg, seed, width):
    """The caller verifies the locked study and all checkpoints before this stage."""
    from .models import load_model, predict

    folder = root/f"seed-{seed}"
    tests = paths(cfg,"test")
    references(folder, cfg, seed, tests, generate=True)
    if seed == cfg["seeds"][0]:
        strong = max((p for p in tests if p.kind == "extension"), key=lambda p:p.amplitude)
        path = folder/"refinement.json"
        if not path.exists():
            print("Checking the strongest extension at half the microscopic step.", flush=True)
            commit_once(path, check_refinement(strong, seed=seed,
                        **{k:cfg[k] for k in ("particles","observations","steps","b")}))
    done = folder/"test.json"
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
            name, params = load_model(path)
            if name != model:
                raise ValueError(f"Mismatch at {path}")
            arrays[f"{scenario}__{key}"] = np.asarray(predict(model, params, gradients, dt))
    with TemporaryDirectory(dir=folder) as scratch:
        temp = Path(scratch)/"predictions.npz"
        np.savez_compressed(temp, **arrays)
        temp.replace(folder/temp.name)
    commit_once(done, _manifest(root, folder, cfg, width))
    print(f"Tested {len(tests)} new flows, seed {seed}, width {width}")


def _score_seed(folder, cfg, width, seed, records):
    tests = paths(cfg, "test")
    n = cfg["observations"]
    with np.load(folder/"predictions.npz", allow_pickle=False) as a:
        t = a["t"]
        if not np.array_equal(t, _long_time(cfg)) or a["names"].tolist() != [p.name for p in tests]:
            raise ValueError(f"Unexpected test grid or protocols in {folder}")
        for scenario in cfg["scenarios"]:
            for key, model, units, init in candidates(cfg, [width]):
                pred = a[f"{scenario}__{key}"]
                if pred.shape != (len(tests),len(t),3,3):
                    raise ValueError(f"Truncated predictions for {key}")
                for p, stress in zip(tests, pred):
                    ref = records[p.name]
                    if not np.allclose(t[:n], ref["t"], rtol=0, atol=1.e-12):
                        raise ValueError("Test and reference times differ")
                    truth = ref["stress"]
                    meta = dict(seed=seed, scenario=scenario, model=model, width=units,
                                initialization=init, protocol=p.name, kind=p.kind)
                    metrics = trajectory_metrics(truth, stress[:n])
                    rel = 100 * metrics.pop("relative_frobenius_rmse")
                    se = 100 * np.linalg.norm(ref["stress_se"])/np.linalg.norm(truth)
                    yield (dict(**meta, relative_pct=rel, sampling_se_scale_pct=se, **metrics),
                           dict(**meta, **stability_metrics(t, stress, truth)))


def _validation_plot(destination, cfg, width, checks):
    """Each trace ends when fitting stopped. The dot marks the saved checkpoint."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import ScalarFormatter

    fig = Figure(figsize=(11, 4.3))
    axes = fig.subplots(1, len(cfg["widths"]), sharey=True, sharex=True)
    colors = ("#00796B", "#A83E11", "#3359AF", "#784FB4", "#825215")
    for ax, w in zip(axes, cfg["widths"]):
        for color, seed in zip(colors, cfg["seeds"]):
            for init, style in zip(cfg["initializations"], ("-", "--")):
                trace = [c for c in checks if c["scenario"] == "full" and c["width"] == w
                         and c["seed"] == seed and c["initialization"] == init]
                x = [row["epoch"] for row in trace]
                y = [row["val_pct"] if row["finite"] else np.nan for row in trace]
                ax.plot(x, y, color=color, ls=style, lw=1.15, alpha=.86)
                ix = int(np.nanargmin(y))
                ax.scatter(x[ix], y[ix], color=color, s=23, edgecolors="white", linewidths=.5, zorder=3)
        ax.set_title(f"Width {w}" + ("  (selected)" if w == width else ""), fontsize=11)
        ax.grid(True, axis="y", alpha=.22, which="both")
        ax.set_xlabel("Training epoch")
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Mean validation error (%)")
    vals = [row["val_pct"] for row in checks if row["scenario"] == "full" and row["finite"]]
    if min(vals)>0 and max(vals)>5*min(vals):
        axes[0].set_yscale("log")
        axes[0].yaxis.set_major_formatter(ScalarFormatter())
    fig.subplots_adjust(top=.78, bottom=.22, left=.08, right=.98, wspace=.12)
    label = "Smoke check" if cfg["mode"] == "smoke" else "Full training set"
    fig.suptitle(label + "    |    Validation history by network width", fontsize=14, weight="bold", y=.98)
    handles = [Line2D([], [], color=c, label=str(seed)) for c,seed in zip(colors,cfg["seeds"])]
    handles.extend([Line2D([], [], color="#253545", ls=ls, label=f"Start {i}")
                    for i,ls in zip(cfg["initializations"], ("-", "--"))])
    handles.append(Line2D([], [], color="#253545", marker="o", ls="none", label="Saved weights"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9, frameon=False)
    fig.savefig(destination, dpi=155)


def collect(root, cfg, width):
    """Validate every seed, never discard a divergent prediction, then publish the ZIP."""
    select(root, cfg)  # Regenerate stopping and protocol tables from the locked inputs.
    errors, diagnostics, pairs, checks = [], [], [], []
    sources = [root/key for key in ("study.json","selection.json","stopping.csv","protocols.csv")]
    flows = paths(cfg,"train")+paths(cfg,"val")+paths(cfg,"test")
    for seed in cfg["seeds"]:
        folder = root/f"seed-{seed}"
        if read_json(folder/"test.json") != _manifest(root, folder, cfg, width):
            raise ValueError(f"Stale or incomplete predictions for seed {seed}")
        records = references(folder, cfg, seed, flows, generate=False)
        for metrics, status in _score_seed(folder, cfg, width, seed, records):
            errors.append(metrics)
            diagnostics.append(status)
        pairs.extend(dict(seed=seed, **p) for p in matched_history_pairs(records))
        sources.extend(folder/name for name in ("inputs.json","predictions.npz","test.json"))
        sources.extend(ref_file(folder, p) for p in flows)
        if seed == cfg["seeds"][0]:
            check_path = folder/"refinement.json"
            check = read_json(check_path)
            if (check["seed"] != seed or check["particles"] != cfg["particles"]
                    or check["coarse_steps"] != cfg["steps"] or check["fine_steps"] != 2*cfg["steps"]
                    or not np.isfinite(check["frobenius_rms"]["shift"])):
                raise ValueError(f"Incomplete refinement at {check_path}")
            sources.append(check_path)
        for scenario in cfg["scenarios"]:
            for key, model, units, init in candidates(cfg):
                log, weights = fit_files(folder, scenario, key)
                sources.extend([log, weights])
                if model == "neural":
                    for row in read_json(log)["validation"]:
                        checks.append(dict(seed=seed, scenario=scenario, width=units, initialization=init,
                                           **row))
    if {row["seed"] for row in errors} != set(cfg["seeds"]):
        raise ValueError("Missing data seeds")
    summary, contrasts = summarize(errors)
    tables = {"errors.csv":errors, "diagnostics.csv":diagnostics, "summary.csv":summary,
              "paired_differences.csv":contrasts, "validation.csv":checks, "closure_pairs.csv":pairs}
    target = root/"expanded_results.zip"
    with TemporaryDirectory(dir=root) as scratch:
        stage = Path(scratch)
        _validation_plot(stage/'validation.png', cfg, width, checks)
        with ZipFile(stage/target.name, "w", compression=ZIP_DEFLATED) as z:
            z.write(stage/'validation.png', 'validation.png')
            for name, rows in tables.items():
                fields = list(rows[0]) if rows else ["seed", *PAIR_FIELDS]
                _write_csv(stage/name, fields, rows)
                z.write(stage/name, name)
            for path in sources:
                z.write(path, path.relative_to(root).as_posix())
        with ZipFile(stage/target.name) as z:
            if z.testzip() is not None:
                raise ValueError("ZIP validation failed")
        for name in [*tables, 'validation.png']:
            (stage/name).replace(root/name)
        (stage/target.name).replace(target)
    bad = sum(not r["finite"] for r in errors)
    flagged = sum(r["status"]!="finite_below_threshold" for r in diagnostics)
    print(f"{bad} nonfinite tests and {flagged} stability flags. Results in {target}")


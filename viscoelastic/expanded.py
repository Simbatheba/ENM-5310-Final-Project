"""Expanded FENE study. Run from the parent with python -m viscoelastic.expanded."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from .evaluation import _write_csv
from .experiment import SCENARIOS, stage_batch, training_data, write_json
from .expanded_stats import BASELINES, INITIALIZATIONS, SEEDS, SMOKE_SEEDS
from .protocols import expanded_protocols, protocol_description
from .reference import save_reference


STOP = dict(max_epochs=2000, min_epochs=200, check_every=10, patience=20, min_delta=.01)
QUICK = dict(max_epochs=4, min_epochs=1, check_every=1, patience=2, min_delta=.01)


def make_study(smoke=False, **overrides):
    stop = dict(QUICK if smoke else STOP)
    stop.update({k: v for k, v in overrides.items() if v is not None})
    for key in ("min_epochs", "max_epochs", "check_every", "patience"):
        if not isinstance(stop[key], int) or stop[key] < (0 if key == "min_epochs" else 1):
            raise ValueError(f"Invalid stopping setting {key}")
    if not np.isfinite(stop["min_delta"]) or stop["min_delta"] < 0:
        raise ValueError("min_delta must be a nonnegative number of percentage points")
    # A shorter cap is allowed for debugging. It cannot silently change the protocol splits.
    files = ("expanded", "expanded_stats", "expanded_results", "fitting", "models",
             "experiment", "protocols", "reference", "evaluation", "convergence")
    hashes = {name: sha256(Path(__file__).with_name(name+".py").read_text(
        encoding="utf-8").encode()).hexdigest() for name in files}
    return dict(mode="smoke" if smoke else "expanded", version=1,
                seeds=list(SMOKE_SEEDS if smoke else SEEDS),
                initializations=list(INITIALIZATIONS), widths=[8, 16, 32], scenarios=list(SCENARIOS),
                particles=64 if smoke else 16384, steps=96 if smoke else 1536,
                observations=25 if smoke else 49, b=30., duration=8., substeps=2,
                long_factor=3, noise=.05, baseline_epochs=3 if smoke else 60,
                learning_rate=.003, l2=1.e-6, stopping=stop, code=hashes,
                protocols=[dict(**asdict(p), description=protocol_description(p))
                           for p in expanded_protocols(8.)])


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def commit_once(path, obj):
    """Publish whole files only, including when array workers start simultaneously."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with TemporaryDirectory(dir=path.parent) as scratch:
            partial = Path(scratch)/path.name
            write_json(partial, obj)
            try:
                if os.name == "nt":
                    os.rename(partial, path)
                else:
                    os.link(partial, path)
            except FileExistsError:
                pass
    if read_json(path) != obj:
        raise ValueError(f"Different study or locked selection at {path}. Use a fresh run directory.")


def check_config(root, cfg):
    if read_json(root/"study.json") != cfg:
        raise ValueError("Study settings or source changed. Use the original settings or a new --run.")


def paths(cfg, split):
    return [p for p in expanded_protocols(cfg["duration"]) if p.split == split]


def ref_file(folder, p):
    return folder/"reference"/(p.name+".npz")


def references(folder, cfg, seed, flows, *, generate):
    records = {}
    t = np.linspace(0., cfg["duration"], cfg["observations"])
    for p in flows:
        path = ref_file(folder, p)
        options = dict(seed=seed, **{k: cfg[k] for k in ("steps", "observations", "particles", "b")})
        if generate:
            if not path.exists():
                print(f"Seed {seed} | {p.split} | {p.name}", flush=True)
            save_reference(path, p, **options)
        with np.load(path, allow_pickle=False) as z:
            if any(z[k].item() != v for k, v in dict(**asdict(p), **options, source="fene").items()):
                raise ValueError(f"Incompatible reference metadata in {path}")
            rec = {k: z[k] for k in ("t", "stress", "stress_se", "K", "K_mid")}
            if (not np.array_equal(rec["t"], t) or rec["stress"].shape != (len(t),3,3)
                    or rec["stress_se"].shape != rec["stress"].shape
                    or not all(np.isfinite(v).all() for v in rec.values())):
                raise ValueError(f"Invalid reference arrays in {path}")
            records[p.name] = dict(**rec, source="fene", split=p.split, kind=p.kind)
    return records


def candidates(cfg, widths=None):
    for model in BASELINES:
        yield model, model, 0, ""
    for w in cfg["widths"] if widths is None else widths:
        for init in cfg["initializations"]:
            yield f"neural_w{w}_i{init}", "neural", w, init


def fit_files(folder, scenario, key):
    prefix = folder/"fits"/scenario/key
    return prefix.with_suffix(".json"), prefix.with_suffix(".npz")


def validation_score(pred, obs):
    if not np.isfinite(pred).all():
        return None
    def norms(x):
        return np.linalg.norm(x.reshape(len(x), -1), axis=1)
    return float(100*np.mean(norms(pred-obs)/norms(obs)))


def check_fit(folder, scenario, candidate, seed):
    key, model, width, init = candidate
    log, weights = fit_files(folder, scenario, key)
    info = read_json(log)
    if (info["checkpoint_sha256"] != digest(weights) or
            (info["scenario"], info["model"], info["width"], info["initialization"], info["seed"])
            != (scenario, model, width, init, seed)):
        raise ValueError(f"Inconsistent fit at {log}")
    if model == "neural":
        finite = [(row["val_pct"], row["epoch"]) for row in info["validation"] if row["finite"]]
        if (not finite or min(finite) != (info["best_val_pct"], info["best_epoch"])
                or len(info["objective"]) != info["stopped_epoch"]+1):
            raise ValueError(f"Invalid validation checkpoint at {log}")
    return info


def train_seed(root, cfg, seed):
    """This stage generates and reads only training and validation references."""
    import jax
    from .fitting import fit_early, fit_model
    from .models import load_model, physical_parameters, predict, save_model

    commit_once(root/"study.json", cfg)
    folder = root/f"seed-{seed}"
    train, val = paths(cfg, "train"), paths(cfg, "val")
    records = references(folder, cfg, seed, train+val, generate=True)
    t = records[val[0].name]["t"]
    val_k, dt = stage_batch(val, t, cfg["substeps"])
    observed = np.stack([records[p.name]["stress"] for p in val])
    commit_once(folder/"inputs.json", {p.name: digest(ref_file(folder,p)) for p in train+val})
    for scenario in cfg["scenarios"]:
        selected, target, noise = training_data(train, records, scenario, seed, cfg["noise"])
        train_k, train_dt = stage_batch(selected, t, cfg["substeps"])
        if train_dt != dt:
            raise ValueError("Incompatible training and validation grids")
        for candidate in candidates(cfg):
            key, model, width, init = candidate
            log, weights = fit_files(folder, scenario, key)
            if log.exists():
                info = check_fit(folder, scenario, candidate, seed)
                saved_model, params = load_model(weights)
            else:
                start = time.perf_counter()
                if model == "neural":
                    params, info = fit_early(train_k, dt, target, val_k, observed,
                                             seed=init, width=width, **cfg["stopping"],
                                             learning_rate=cfg["learning_rate"], l2=cfg["l2"])
                else:
                    params, history = fit_model(model, train_k, dt, target, epochs=cfg["baseline_epochs"],
                                                learning_rate=cfg["learning_rate"])
                    info = dict(objective=history, parameters=physical_parameters(model, params))
                info.update(seed=seed, scenario=scenario, model=model, width=width, initialization=init,
                            train_names=[p.name for p in selected], noise_std=noise,
                            jax_version=jax.__version__, fit_seconds=time.perf_counter()-start)
                weights.parent.mkdir(parents=True, exist_ok=True)
                save_model(weights, model, params)
                info["checkpoint_sha256"] = digest(weights)
                saved_model, params = load_model(weights)
            if saved_model != model:
                raise ValueError(f"Wrong model in {weights}")
            # Check the actual serialized winner on the validation data, including after a restart.
            pred = np.asarray(predict(model, params, val_k, dt))
            score = validation_score(pred, observed)
            if model == "neural" and (score is None or
                    not np.isclose(score, info["best_val_pct"], rtol=1.e-5, atol=1.e-5)):
                raise ValueError(f"Failed validation replay for {weights}")
            if not log.exists():
                info["validation_pct"] = score
                commit_once(log, info)
            print(f"{seed} {scenario} {key} validation % {score}, "
                  f"best {info.get('best_epoch','-')}, {info.get('stop_reason','baseline')}", flush=True)


def choose_width(rows):
    """Average errors, not weights or stress histories. Break exact ties by smaller width."""
    by_width = {}
    for row in rows:
        if row["scenario"] == "full" and row["model"] == "neural":
            by_width.setdefault(row["width"], []).append(row["best_val_pct"])
    if not by_width or not all(np.isfinite(v).all() for v in by_width.values()):
        raise ValueError("Missing or nonfinite validation scores")
    means = {w: float(np.mean(values)) for w,values in by_width.items()}
    return min(means, key=lambda w: (means[w], w)), means


def selection_data(root, cfg):
    """Reconstruct the selection exclusively from the saved development fits."""
    check_config(root, cfg)
    rows, hashes = [], {}
    for seed in cfg["seeds"]:
        folder = root/f"seed-{seed}"
        inputs = folder/"inputs.json"
        if read_json(inputs) != {p.name:digest(ref_file(folder,p))
                                 for p in paths(cfg,"train")+paths(cfg,"val")}:
            raise ValueError(f"Training or validation input changed in {folder}")
        hashes[inputs.relative_to(root).as_posix()] = digest(inputs)
        for scenario in cfg["scenarios"]:
            for candidate in candidates(cfg):
                log, _ = fit_files(folder, scenario, candidate[0])
                info = check_fit(folder, scenario, candidate, seed)
                hashes[log.relative_to(root).as_posix()] = digest(log)
                if info["model"] == "neural":
                    rows.append({k:info[k] for k in ("seed","scenario","model","width","initialization",
                                "best_epoch","best_val_pct","stopped_epoch","stop_reason","nonfinite_checks")})
    width, means = choose_width(rows)
    selection = dict(selected_width=width, mean_validation_pct={str(k):v for k,v in means.items()},
                     criterion="Lowest mean validation percentage on full fits, tie to smaller width",
                     study_sha256=digest(root/"study.json"), inputs_and_fits=hashes)
    return selection, rows


def select(root, cfg):
    decision, rows = selection_data(root, cfg)
    commit_once(root/"selection.json", decision)
    _write_csv(root/"stopping.csv", list(rows[0]), rows)
    manifest = cfg["protocols"]
    _write_csv(root/"protocols.csv", list(manifest[0]), manifest)
    print("Locked width", decision["selected_width"], "validation %", decision["mean_validation_pct"])
    capped = sum(row["stop_reason"]=="max_epochs" for row in rows)
    print(f"{capped}/{len(rows)} fits reached the epoch cap. See stopping.csv.")


def locked_selection(root, cfg):
    if not (root/"selection.json").is_file():
        raise ValueError("No validation selection found. Complete train and select before testing.")
    saved = read_json(root/"selection.json")
    verified, _ = selection_data(root, cfg)
    if saved != verified:
        raise ValueError("Frozen validation decision or inputs changed. Use a new study directory.")
    return saved["selected_width"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan","train","select","test","collect","all"))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--index", type=int, help="Array index for a single train or test task.")
    parser.add_argument("--smoke", action="store_true", help="Use cheap pipeline checks only.")
    for key, default in STOP.items():
        parser.add_argument("--"+key.replace("_","-"), type=type(default),
                            help=f"Production default {default}. min-delta is in percentage points.")
    args = parser.parse_args(argv)
    try:
        cfg = make_study(args.smoke, **{key:getattr(args,key) for key in STOP})
    except ValueError as exc:
        parser.error(str(exc))
    root = args.run or Path("runs")/("viscoelastic-expanded-smoke" if args.smoke else "viscoelastic-expanded")
    seeds = cfg["seeds"]
    if args.index is not None:
        if args.stage not in ("train","test") or not 0 <= args.index < len(seeds):
            parser.error("--index must be a valid seed index for train or test")
        seeds = [seeds[args.index]]
    if args.stage == "plan":
        print("Output directory", root)
        print(json.dumps({k:v for k,v in cfg.items() if k not in ("protocols","code")}, indent=2))
        for p in cfg["protocols"]:
            print(p["split"], p["name"], p["description"])
        return
    stop = cfg["stopping"]
    if stop["max_epochs"] <= stop["min_epochs"] + stop["patience"] * stop["check_every"]:
        print("Warning: the chosen cap may prevent early stopping after the warm-up.")
    if args.stage in ("train","all"):
        for seed in seeds:
            train_seed(root, cfg, seed)
    if args.stage in ("select","all"):
        select(root, cfg)
    if args.stage in ("test","collect","all"):
        from .expanded_results import test_seed, collect
        width = locked_selection(root, cfg)
        if args.stage != "collect":
            for seed in seeds:
                test_seed(root, cfg, seed, width)
        if args.stage != "test":
            collect(root, cfg, width)


if __name__ == "__main__":
    main()

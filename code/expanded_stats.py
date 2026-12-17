"""Compare models on matched test flows, treating data seeds as the replicates."""

from math import hypot, isfinite, nan
from statistics import mean, stdev

from .protocols import expanded_protocols


SEEDS = (3101, 3102, 3103, 3104, 3105)
SMOKE_SEEDS = SEEDS[:2]
INITIALIZATIONS = (701, 702)
SCENARIOS = ("full", "reduced", "noisy")
BASELINES = ("ucm", "ptt", "fene_p")


def _index(rows, tests):
    results, references = {}, {}
    seeds = set()
    for row in rows:
        seed, scenario = row["seed"], row["scenario"]
        model, init, name = row["model"], row["initialization"], row["protocol"]
        key = (seed, scenario, model, init, name)
        if key in results:
            raise ValueError(f"Duplicate test result {key}")
        if (scenario not in SCENARIOS or model not in (*BASELINES, "neural")
                or init not in (INITIALIZATIONS if model == "neural" else ("",))
                or name not in tests or tests[name] != row["kind"]):
            raise ValueError(f"Unexpected test result {key} with family {row['kind']}")
        seeds.add(seed)
        ref = float(row["reference_rms"])
        if not isfinite(ref) or ref <= 0 or references.setdefault((seed, name), ref) != ref:
            raise ValueError(f"Invalid or inconsistent reference RMS for {key}")
        pct, error = float(row["relative_pct"]), float(row["frobenius_rmse"])
        if pct < 0 or error < 0:
            raise ValueError(f"Negative error for {key}")
        results[key] = (pct, error, ref)
    seeds = tuple(sorted(seeds))
    if seeds not in (SMOKE_SEEDS, SEEDS):
        raise ValueError(f"Expected the smoke or full set of data seeds, received {seeds}")
    return seeds, results


def _score(results, key, names, pooled):
    try:
        values = [results[(*key, name)] for name in names]
    except KeyError as exc:
        raise ValueError(f"Missing test result {exc.args[0]}") from exc
    if any(not (isfinite(pct) and isfinite(error)) for pct, error, _ in values):
        return nan
    percentages, errors, references = zip(*values)
    # All expanded histories have the same number of observation times.
    return 100 * (hypot(*errors) / hypot(*references)) if pooled else mean(percentages)


def _stats(seeds, scores, unit):
    failed = sum(not isfinite(x) for x in scores)
    return {
        **{f"seed_{s}": x if isfinite(x) else "" for s, x in zip(seeds, scores)},
        f"mean_{unit}": "" if failed else mean(scores),
        f"sample_sd_{unit}": "" if failed else stdev(scores),
        "failed_seeds": failed,
    }


def summarize(rows):
    """Return flat model and paired rows for the complete smoke or full study.

    'equal' and each family average individual flow percentages. 'pooled'
    divides the combined error norm by the combined reference norm. Neural
    scores average both starts within each seed. mean_init_gap_pp measures
    the mean absolute difference between starts in percentage points.
    """
    tests = {p.name: p.kind for p in expanded_protocols() if p.split == "test"}
    seeds, results = _index(rows, tests)
    groups = {"equal": list(tests), "pooled": list(tests)}
    for name, kind in tests.items():
        groups.setdefault(kind, []).append(name)

    summary, paired = [], []
    for scenario in SCENARIOS:
        for group, names in groups.items():
            scores = {}
            for model in (*BASELINES, "neural"):
                scores[model] = []
                gaps = []
                for seed in seeds:
                    inits = INITIALIZATIONS if model == "neural" else ("",)
                    starts = [_score(results, (seed, scenario, model, i), names, group == "pooled")
                              for i in inits]
                    scores[model].append(mean(starts))
                    if model == "neural":
                        gaps.append(abs(starts[0] - starts[1]))
                stats = _stats(seeds, scores[model], "pct")
                gap = mean(gaps) if gaps and not stats["failed_seeds"] else ""
                summary.append(dict(scenario=scenario, group=group, model=model,
                                    **stats, mean_init_gap_pp=gap))
            differences = [n - f for n, f in zip(scores["neural"], scores["fene_p"])]
            paired.append(dict(scenario=scenario, group=group, contrast="neural_minus_fene_p",
                               **_stats(seeds, differences, "pp")))
    return summary, paired

"""Figures 2 to 5. Each error is computed before averaging over the initial weights."""

import numpy as np
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator

from .expanded_summary import STRONG

INK, MUTED, GRID = "black", "0.3", "0.85"
NN, FP, PTT, UCM = "black", "0.23", "0.3", "0.46"
SAMPLE = dict(marker="o", ms=3.15, markeredgewidth=.72, markerfacecolor="white",
              markeredgecolor="black", ls="none")


def clean(ax, ygrid=True):
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=.4, ls=":")
    ax.tick_params(direction="in", length=2.8, width=.6, pad=4)


def title(ax, letter, text):
    ax.set_title(f"({letter.lower()}) {text}", pad=7, fontsize=9.8)


def save(dst, fig, name):
    fig.savefig(dst / f"{name}.pdf", metadata={"Creator": "ENM 5310", "CreationDate": None})


def learning(dst, cfg, validation):
    fig = Figure(figsize=(6.65, 2.48))
    ax, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.55, 1.]})
    fig.subplots_adjust(left=.08, right=.956, bottom=.195, top=.84, wspace=.33)
    clean(ax)
    clean(right)
    title(ax, "A", "Minimum validation error")
    title(right, "B", "Validation at width 32")
    for width, color, style in [(8, MUTED, "--"), (16, FP, ":"), (32, NN, "-")]:
        runs = []
        for seed in cfg["seeds"]:
            for init in cfg["initializations"]:
                rows = [r for r in validation if r["scenario"] == "full" and
                        (int(r["seed"]), int(r["initialization"]), int(r["width"])) == (seed, init, width)]
                rows = [r for r in rows if r["finite"] == "True"]
                epochs = np.array([int(r["epoch"]) for r in rows])
                scores = np.array([float(r["val_pct"]) for r in rows])
                runs.append((epochs, scores))
        grid = np.arange(60, 1600, 10)
        means = np.mean([np.interp(grid, x, np.minimum.accumulate(y)) for x, y in runs], axis=0)
        ax.plot(grid, means, color=color, ls=style, lw=1.35, label=f"{width} units")
    ax.set_ylabel("Mean error (%)", labelpad=3)
    ax.set_xscale("log")
    ax.set_xticks([60, 100, 200, 400, 800, 1500], labels=["60", "100", "200", "400", "800", "1,500"])
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlim(58, 1650)
    ax.set_xlabel("Epoch (log scale)", labelpad=2)
    ax.legend(frameon=True, framealpha=1, edgecolor="none", facecolor="white", loc="upper right", handlelength=2.2, fontsize=8.2, borderaxespad=.2)
    for _, y in runs:
        right.plot([0, 1], [min(y), y[-1]], lw=.9, color="0.64", marker="o", ms=2.75)
    best, last = [np.mean([f(y) for _, y in runs]) for f in (min, lambda y: y[-1])]
    right.plot([0, 1], [best, last], color=NN, lw=1.45, marker="s", ms=4)
    for x, y, ha, dx in [(0, best, "right", -5), (1, last, "left", 5)]:
        right.annotate(f"{y:.2f}", (x, y), xytext=(dx, 0), textcoords="offset points",
                       ha=ha, va="center", color=NN, fontsize=8.5)
    right.set_xlim(-.59, 1.59)
    right.set_xticks([0, 1], ["Best", "Last"])
    right.set_ylabel("Error (%)", labelpad=2)
    right.set_xlabel("Network weights", labelpad=2)
    save(dst, fig, "validation_expanded")


def comparison(dst, tests, t, truth, pred, errors):
    j = next(i for i, p in enumerate(tests) if p["name"] == STRONG)
    ref = truth[:, 0, j, :, 0, 0].mean(0)
    fig = Figure(figsize=(6.65, 2.74))
    ax, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.34, 1.]})
    fig.subplots_adjust(left=.075, right=.982, bottom=.31, top=.85, wspace=.34)
    clean(ax)
    clean(right)
    title(ax, "A", r"Planar extension, $e=0.825$")
    title(right, "B", "Error by extension rate")
    for m, color, style, name in [("ucm", UCM, "-.", "UCM"), ("ptt", PTT, ":", "PTT"),
                                   ("fene_p", FP, "--", "FENE-P"), ("neural", NN, "-", "Neural ODE")]:
        a = pred["full", m][:, :, j, :, 0, 0]
        ax.plot(t, a.mean((0, 1)), color=color, ls=style, lw=1.4, label=name)
    ax.plot(t[::2], ref[::2], label="Microscopic FENE", **SAMPLE)
    ax.set(xlim=(-.06, 8.12), ylim=(-.4, 16.5), yticks=[0, 4, 8, 12, 16],
           xlabel="Time", ylabel=r"Normal stress $S_{xx}$")
    x = np.arange(3)
    ids = [i for i, p in enumerate(tests) if p["kind"] == "extension"]
    for m, col, dx in [("neural", "0.2", -.185), ("fene_p", "white", .185)]:
        vals = errors["full", m][:, :, ids].mean((0, 1))
        bars = right.bar(x+dx, vals, width=.32, facecolor=col, edgecolor=INK, lw=.7)
        right.bar_label(bars, fmt="%.1f", padding=1.5, fontsize=8.1, color=INK)
    right.set_xticks(x, [str(tests[i]["amplitude"]) for i in ids])
    right.set(ylim=(0, 22), yticks=[0, 5, 10, 15, 20], xlabel="Extension rate", ylabel="Tensor error (%)")
    h, labs = ax.get_legend_handles_labels()
    order = [4, 3, 2, 1, 0]
    fig.legend([h[k] for k in order], [labs[k] for k in order], loc="lower center", ncol=5,
               frameon=False, fontsize=8.2, columnspacing=1.25, handletextpad=.48, handlelength=2.1)
    save(dst, fig, "extension_expanded")


def memory(dst, tests, t, truth, pred):
    fig = Figure(figsize=(6.65, 2.94))
    axes = fig.subplots(2, 2, sharex=True, gridspec_kw={"height_ratios": [1., 2.4]})
    fig.subplots_adjust(left=.093, right=.977, bottom=.265, top=.855, wspace=.23, hspace=.19)
    for k, (key, label) in enumerate([("test_cessation_3", r"Shear cessation at $t=4$"),
                                      ("test_double_reversal_3", "Double reversal")]):
        j = next(i for i, p in enumerate(tests) if p["name"] == key)
        a = tests[j]["amplitude"]
        top, bottom = axes[0, k], axes[1, k]
        clean(top, False)
        clean(bottom)
        title(top, "AB"[k], label)
        jumps, rates = ([0, 4, 8], [a, 0, 0]) if k == 0 else ([0, 2, 6, 8], [a, -a, a, a])
        top.step(jumps, rates, where="post", color=INK, lw=1.1)
        top.set_yticks([0, a] if k == 0 else [a, -a])
        top.set_ylim((-.56, 3.35) if k == 0 else (-3.65, 3.65))
        top.tick_params(axis="x", length=0)
        for x in jumps[1:-1]:
            bottom.axvline(x, lw=.9, color=MUTED, alpha=.85, ls=":")
        bottom.axhline(0, color=MUTED, lw=.7)
        bottom.plot(t, pred["full", "neural"][:, :, j, :, 0, 1].mean((0, 1)), color=NN, lw=1.45,
                    label="Neural ODE")
        bottom.plot(t, pred["full", "fene_p"][:, :, j, :, 0, 1].mean((0, 1)), color=UCM, ls="--",
                    lw=1.05, label="FENE-P")
        bottom.plot(t, truth[:, 0, j, :, 0, 1].mean(0), label="Microscopic FENE", **SAMPLE)
        bottom.set_xlim(-.04, 8.06)
        bottom.set_xticks([0, 2, 4, 6, 8])
        bottom.set_ylim((-.16, 2.2) if k == 0 else (-2.2, 2.2))
        bottom.set_yticks([0, 1, 2] if k == 0 else [-2, -1, 0, 1, 2])
        bottom.set_xlabel("Time", labelpad=2)
    axes[0, 0].set_ylabel(r"Rate $g$")
    axes[1, 0].set_ylabel(r"Shear stress $S_{xy}$")
    h, labs = axes[1, 0].get_legend_handles_labels()
    fig.legend([h[2], h[0], h[1]],
               [labs[2], labs[0], labs[1]], loc="lower center", ncol=3, frameon=False,
               columnspacing=1.4, fontsize=8.2, handletextpad=.5)
    save(dst, fig, "memory_expanded")


def coverage(dst, tests, t, truth, pred, errors):
    fig = Figure(figsize=(6.65, 2.52))
    ax, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1., 1.02]})
    fig.subplots_adjust(left=.075, right=.974, bottom=.215, top=.835, wspace=.42)
    clean(ax)
    clean(right, False)
    title(ax, "A", r"Neural ODE, $e=0.825$")
    title(right, "B", "Paired errors over 24 tests")
    j = next(i for i, p in enumerate(tests) if p["name"] == STRONG)
    for case, col, ls in [("full", NN, "-"), ("reduced", PTT, "--")]:
        vals = pred[case, "neural"][:, :, j, :, 0, 0]
        ax.fill_between(t, vals.min((0, 1)), vals.max((0, 1)), color="0.88", lw=0)
        ax.plot(t, vals.mean((0, 1)), color=col, ls=ls, lw=1.4)
    ax.plot(t[::2], truth[:, 0, j, ::2, 0, 0].mean(0), **SAMPLE)
    ax.text(6.6, 15.0, "9 flows", ha="center", color=NN, fontsize=8.75)
    ax.text(6.6, 4.55, "5 flows", ha="center", color=PTT, fontsize=8.75)
    ax.set(xlim=(-.06, 8.12), ylim=(-.4, 16.5), yticks=[0, 4, 8, 12, 16],
           xlabel="Time", ylabel=r"Normal stress $S_{xx}$")
    right.axvline(0, color=INK, lw=.7, ls="--")
    for y, case in [(2, "full"), (1, "noisy"), (0, "reduced")]:
        delta = errors[case, "neural"].mean((1, 2)) - errors[case, "fene_p"].mean((1, 2))
        right.hlines(y, delta.min(), delta.max(), color=GRID, lw=1.4)
        right.scatter(delta, y+np.linspace(-.16, .16, 5), s=15, marker="o", edgecolor=INK, facecolor="white", lw=.7, zorder=3)
        right.scatter(delta.mean(), y, marker="D", s=33, color=INK,
                      edgecolor="white", lw=.65, zorder=4)
    right.set_yticks([2, 1, 0], ["9 flows", "Noisy", "5 flows"])
    right.set_xticks([-1, -.5, 0, .5, 1, 1.5, 2])
    right.set_xticklabels(["−1", "−0.5", "0", "0.5", "1", "1.5", "2"])
    right.set_xlim(-1.02, 2.03)
    right.set_ylim(-.48, 2.5)
    right.spines["left"].set_visible(False)
    right.tick_params(axis="y", length=0)
    right.set_xlabel("Neural minus FENE-P (pp)")
    save(dst, fig, "coverage_expanded")


def draw_figures(dst, cfg, rows, tests, t, truth, pred, errors):
    with mpl.rc_context({"font.size": 8.4, "font.family": "DejaVu Serif", "pdf.fonttype": 42,
                         "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "axes.labelsize": 9.2, "axes.labelpad": 2.8, "axes.edgecolor": MUTED,
                         "axes.linewidth": .65, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 8.6,
                         "ytick.labelsize": 8.6, "axes.unicode_minus": True}):
        learning(dst, cfg, rows)
        comparison(dst, tests, t, truth, pred, errors)
        memory(dst, tests, t, truth, pred)
        coverage(dst, tests, t, truth, pred, errors)

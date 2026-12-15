"""Fit the models to data from a known PTT equation."""

import argparse
from pathlib import Path

from .experiment import fit_scenario, generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/ptt-check"))
    args = parser.parse_args()

    # These are the settings of the separate PTT experiment in the report.
    settings = argparse.Namespace(
        run=args.run, index=None, seed=2026, duration=8., epsilon=.1,
        observations=49, steps=768, substeps=2, long_factor=3,
        width=8, epochs=60, learning_rate=.003, l2=1e-6,
        b=30., particles=4096, noise=.05,
    )
    generate(settings, "ptt")
    fit_scenario(settings, "ptt", "full")
    print("PTT results in", args.run / "ptt/full/verification.json")


if __name__ == "__main__":
    main()

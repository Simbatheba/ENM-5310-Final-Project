"""Recalculate the results and draw the five figures of the FENE study."""

import argparse
import json
import logging
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

from analysis.expanded_summary import load, summaries, table
from analysis.final_figures import draw_figures
from analysis.flow_geometry import draw_geometry
from analysis.tables import write_tables


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data/expanded_results.zip"
PTT = ROOT / "data/ptt_verification.json"


def build_pdf(dst):
    if not shutil.which("pdflatex"):
        raise SystemExit("Install pdfLaTeX to compile the paper. The figures and CSV files are ready.")
    command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    for _ in range(2):
        subprocess.run(command, cwd=dst, check=True, stdout=subprocess.DEVNULL)
    print("Report written to", dst / "main.pdf")


def main():
    # Some bundled math fonts have no creation date.
    logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE, help="ZIP made by the full expanded run")
    parser.add_argument("--ptt", type=Path, default=PTT, help="verification.json from the separate PTT run")
    parser.add_argument("--out", type=Path, default=ROOT / "build", help="output folder (default build)")
    parser.add_argument("--pdf", action="store_true", help="also compile the paper with pdfLaTeX")
    args = parser.parse_args()
    dst = args.out.resolve()
    if dst in (ROOT / "report", ROOT / "latex"):
        parser.error("Use a separate output folder, for example --out build.")
    original = args.archive.resolve() == ARCHIVE and args.ptt.resolve() == PTT
    if args.pdf and not original:
        parser.error("The text and LaTeX tables refer to the saved data. Omit --pdf for new runs.")

    dst.mkdir(exist_ok=True, parents=True)
    ptt = json.loads(args.ptt.read_text(encoding="utf-8"))
    with ZipFile(args.archive) as z:
        cfg, tests, t, truth, pred, errors = load(z)
        print("Checked", sum(a.size for a in errors.values()), "trajectory errors against errors.csv")
        validation = table(z, "validation")
        write_tables(z, dst, ptt, check=original)
    summaries(dst, tests, errors)
    draw_geometry(dst)
    draw_figures(dst, cfg, validation, tests, t, truth, pred, errors)
    print("Figures and tables written to", dst)

    if original:
        print("All five tables agree with the report.")
        shutil.copyfile(ROOT / "latex/main.tex", dst / "main.tex")
    if args.pdf:
        build_pdf(dst)


if __name__ == "__main__":
    main()

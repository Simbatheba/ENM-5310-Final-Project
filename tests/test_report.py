"""Check the study design and the tables using the saved run."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from analysis.expanded_summary import load
from analysis.tables import write_tables
from viscoelastic.expanded import make_study


DATA = Path(__file__).resolve().parents[1] / "data"


class ReportTests(unittest.TestCase):
    def test_study_settings(self):
        with ZipFile(DATA / "expanded_results.zip") as z:
            saved = json.loads(z.read("study.json"))
        current = make_study()
        # A comment change also changes the file hashes. Compare the settings here.
        for key in saved:
            if key != "code":
                self.assertEqual(saved[key], current[key], key)

    def test_saved_predictions_and_tables(self):
        ptt = json.loads((DATA / "ptt_verification.json").read_text(encoding="utf-8"))
        with ZipFile(DATA / "expanded_results.zip") as z, TemporaryDirectory() as folder:
            *_, errors = load(z)
            self.assertEqual(sum(a.size for a in errors.values()), 1800)
            write_tables(z, Path(folder), ptt, check=True)
            self.assertEqual(len(list(Path(folder).glob("table_*.csv"))), 5)

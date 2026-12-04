import csv
import json
import tempfile
import unittest
from pathlib import Path

from neurofusion.baselines import digest
from neurofusion.figures import render,LABELS


class FigureTests(unittest.TestCase):
    def test_synthetic_aggregate_figures_and_hash_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=root/"source"
            source.mkdir()
            contrasts=[{"task":task,"contrast":name,"mean_difference":.01,"ci95":[-.02,.03]}
                       for task in ("valence","arousal") for name in LABELS]
            (source/"contrasts.csv").write_text("fixture\n")
            rows=[{"task":task,"family":family,"level":.25,"method":m,
                   "brier":.2,"coverage":.8,"selective_risk":.1}
                  for task in ("valence","arousal") for family in ("eeg_dropout","peripheral_dropout")
                  for m in ("equal_calibrated","ramf_calibrated")]
            with (source/"descriptive.csv").open("w",newline="") as handle:
                writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            report={"schema_version":1,"evidence":"development_only","cells":len(rows),
                    "contrasts":contrasts,"contrasts_sha256":digest(source/"contrasts.csv"),
                    "descriptive_sha256":digest(source/"descriptive.csv")}
            (source/"statistics.json").write_text(json.dumps(report))
            r=render(source,root/"out")
            self.assertEqual(len(r["files"]),6)
            self.assertEqual(r["evidence"],"development_only")
            self.assertIn("DEVELOPMENT ONLY",(root/"out"/"paired-contrasts.svg").read_text())
            (source/"descriptive.csv").write_text("tampered")
            with self.assertRaisesRegex(ValueError,"hash mismatch"):
                render(source,root/"bad")

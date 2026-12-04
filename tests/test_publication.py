import json
import tempfile
import unittest
from pathlib import Path
from neurofusion.publication import audit, sha, REQUIRED


class PublicationTests(unittest.TestCase):
    def fixture(self, root):
        for name in REQUIRED:
            p=root/name
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text("synthetic audit fixture")
        def write(name,obj):
            (root/name).write_text(json.dumps(obj))
        for stage in ("baselines","fusion","uncertainty","robustness"):
            write(stage+"/metrics.json",{"full_cohort_declared":True,
                "feature_manifest_sha256":"feature","split_sha256":"split",
                "predictions_sha256":sha(root/stage/"predictions.csv"),
                "task_method_scenario_cells":408,"repeats":3})
        write("statistics/statistics.json",{"evidence":"retrospective_unverified",
            "full_cohort_declared":True,"participants":32,"trials":1280,"cells":408,
            "holm_family_size":12,"contrasts":[{}]*12,
            "robustness_metrics_sha256":sha(root/"robustness/metrics.json"),
            "contrasts_sha256":sha(root/"statistics/contrasts.csv"),
            "descriptive_sha256":sha(root/"statistics/descriptive.csv")})
        write("figures/figure-manifest.json",{"evidence":"retrospective_unverified",
            "statistics_sha256":sha(root/"statistics/statistics.json"),
            "files":{name.split("/",1)[1]:sha(root/name) for name in REQUIRED
                if name.startswith("figures/") and not name.endswith("manifest.json")}})
        revision={"commit":"fixture","tracked_changes":False}
        manifest={"schema_version":1,"status":"completed","evidence":"retrospective_unverified",
            "participants":32,"trials":1280,"outer_folds":5,"seed":42,
            "feature_manifest_sha256":"feature","split_sha256":"split",
            "git_start":revision,"git_end":revision,"files":{name:sha(root/name) for name in REQUIRED}}
        write("experiment-manifest.json",manifest)
        return manifest

    def test_missing_manifest_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(audit(tmp)["integrity_passed"])

    def test_integrity_never_implies_submission_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.fixture(root)
            r=audit(root)
            self.assertTrue(r["integrity_passed"])
            self.assertFalse(r["submission_ready"])
            self.assertFalse(r["source_authenticity_independently_verified"])

    def test_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.fixture(root)
            (root/"statistics/contrasts.csv").write_text("changed")
            self.assertFalse(audit(root)["integrity_passed"])

    def test_development_only_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            m=self.fixture(root)
            m["evidence"]="development_only"
            (root/"experiment-manifest.json").write_text(json.dumps(m))
            self.assertFalse(audit(root)["integrity_passed"])

    def test_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            m=self.fixture(root)
            m["files"]["../outside"]="fake"
            (root/"experiment-manifest.json").write_text(json.dumps(m))
            self.assertFalse(audit(root)["integrity_passed"])

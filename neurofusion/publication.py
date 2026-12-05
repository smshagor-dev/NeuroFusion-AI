"""Read-only publication evidence audit; never asserts scientific or submission readiness."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

REQUIRED = {
    "baselines/metrics.json", "baselines/predictions.csv",
    "fusion/metrics.json", "fusion/predictions.csv",
    "uncertainty/metrics.json", "uncertainty/predictions.csv", "uncertainty/expert_attribution.npz",
    "robustness/metrics.json", "robustness/predictions.csv",
    "statistics/statistics.json", "statistics/contrasts.csv", "statistics/descriptive.csv",
    "figures/figure-manifest.json", "figures/paired-contrasts.svg", "figures/paired-contrasts.png",
    "figures/dropout-brier.svg", "figures/dropout-brier.png", "figures/coverage-risk.svg",
    "figures/coverage-risk.png", "models/valence.json", "models/arousal.json",
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def audit(directory):
    root = Path(directory).resolve()
    blockers = []
    result = {"schema_version": 1, "integrity_passed": False, "submission_ready": False,
              "source_authenticity_independently_verified": False, "blockers": blockers,
              "manual_requirements": ["authorized source and consent verification",
                  "scientific review and protocol gap resolution", "author and ethics declarations",
                  "release permissions and final manuscript review"]}
    try:
        manifest = read(root / "experiment-manifest.json")
        if (manifest.get("schema_version") != 1 or manifest.get("status") != "completed"
            or manifest.get("evidence") != "retrospective_unverified"
            or manifest.get("participants") != 32 or manifest.get("trials") != 1280
            or manifest.get("outer_folds") != 5 or manifest.get("seed") != 42):
            raise ValueError("completed full-cohort experiment manifest required")
        files = manifest["files"]
        if not isinstance(files, dict) or not REQUIRED.issubset(files):
            raise ValueError("missing required experiment artifacts")
        # Validate every manifest path before opening any artifact.
        for name in files:
            if (not isinstance(name, str) or not name
                or any(part in ("", ".", "..") for part in name.split("/"))
                or "\\" in name or ":" in name):
                raise ValueError("unsafe artifact path")
        for name, expected in files.items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name:
                raise ValueError("unsafe artifact path")
            path = root.joinpath(*relative.parts)
            if not path.resolve().is_relative_to(root) or not path.is_file() or sha(path) != expected:
                raise ValueError("artifact missing or hash mismatch: " + name)
        stats = read(root / "statistics/statistics.json")
        robust = read(root / "robustness/metrics.json")
        figure = read(root / "figures/figure-manifest.json")
        if (stats.get("evidence") != "retrospective_unverified" or stats.get("full_cohort_declared") is not True
            or stats.get("participants") != 32 or stats.get("trials") != 1280 or stats.get("cells") != 408
            or stats.get("holm_family_size") != 12 or len(stats.get("contrasts", [])) != 12
            or robust.get("task_method_scenario_cells") != 408 or robust.get("repeats") != 3):
            raise ValueError("incomplete or development-only statistical evidence")
        for stage in ("baselines", "fusion", "uncertainty", "robustness"):
            report = read(root / stage / "metrics.json")
            if (report.get("full_cohort_declared") is not True
                or report.get("feature_manifest_sha256") != manifest.get("feature_manifest_sha256")
                or report.get("split_sha256") != manifest.get("split_sha256")
                or report.get("predictions_sha256") != files[stage + "/predictions.csv"]):
                raise ValueError("stage provenance mismatch: " + stage)
        if (stats.get("robustness_metrics_sha256") != files["robustness/metrics.json"]
            or stats.get("contrasts_sha256") != files["statistics/contrasts.csv"]
            or stats.get("descriptive_sha256") != files["statistics/descriptive.csv"]
            or figure.get("statistics_sha256") != files["statistics/statistics.json"]
            or figure.get("evidence") != stats["evidence"]
            or any(figure.get("files", {}).get(name.split("/", 1)[1]) != files[name]
                   for name in REQUIRED if name.startswith("figures/") and not name.endswith("manifest.json"))):
            raise ValueError("statistics or figure provenance mismatch")
        start, end = manifest.get("git_start", {}), manifest.get("git_end", {})
        if (not start.get("commit") or start.get("commit") != end.get("commit")
            or start.get("tracked_changes") is not False or end.get("tracked_changes") is not False):
            raise ValueError("source revision unknown or changed during execution")
        result["integrity_passed"] = True
        result["checked_artifacts"] = len(files)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        blockers.append(str(exc))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.experiment)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["integrity_passed"] else 1)


if __name__ == "__main__":
    main()

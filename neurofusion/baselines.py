"""Nested participant-disjoint DEAP baseline experiments (retrospective)."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from neurofusion.deap import FEATURE_NAMES
from neurofusion.splits import validate_folds

VIEWS = {"eeg": slice(0, 128), "peripheral": slice(128, 152),
         "early": slice(0, 152)}
GRIDS = {"lr": (0.1, 1.0, 10.0), "svm": (0.1, 1.0, 10.0),
         "rf": (1, 4, 10)}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_inputs(directory, split_path, allow_partial=False):
    directory, split_path = Path(directory), Path(split_path)
    manifest = json.loads((directory / "manifest.json").read_text())
    splits = json.loads(split_path.read_text())
    if manifest.get("schema_version") != 1 or manifest.get("dataset") != "deap_preprocessed_python":
        raise ValueError("unsupported feature manifest")
    if manifest.get("complete") is not True and not allow_partial:
        raise ValueError("full cohort required; partial mode is development only")
    for filename, key in (("features.npz", "features_sha256"), ("trials.csv", "trials_sha256")):
        if digest(directory / filename) != manifest[key]:
            raise ValueError("feature or trial file hash mismatch")
    if splits.get("schema_version") != 1 or splits["input_sha256"] != manifest["trials_sha256"]:
        raise ValueError("split manifest does not match trials")
    with np.load(directory / "features.npz", allow_pickle=False) as data:
        X = data["features"].astype(float)
        groups, trials = data["participant_id"], data["trial_id"]
        targets, ratings = data["targets"], data["ratings"]
        mask = data["channel_valid"]
        names = tuple(data["feature_names"])
    n = len(groups)
    if (X.shape != (n, 152) or targets.shape != (n, 2) or ratings.shape != (n, 4)
            or groups.shape != (n,) or trials.shape != (n,) or mask.shape != (n, 40)
            or names != FEATURE_NAMES or mask.dtype != np.bool_ or np.isinf(X).any()):
        raise ValueError("invalid feature schema")
    expanded = np.concatenate((np.repeat(mask[:, :32], 4, axis=1),
                               np.repeat(mask[:, 32:], 3, axis=1)), axis=1)
    if not np.array_equal(np.isfinite(X), expanded):
        raise ValueError("channel mask disagrees with features")
    if (not np.isfinite(ratings).all() or np.any((ratings < 1) | (ratings > 9))
            or not np.array_equal(targets, (ratings[:, :2] > 5).astype(int))):
        raise ValueError("invalid ratings or targets")
    with (directory / "trials.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    expected = [("deap", str(g), str(t)) for g, t in zip(groups, trials)]
    if [(r["dataset"], r["participant_id"], r["trial_id"]) for r in rows] != expected:
        raise ValueError("trial order mismatch")
    if len(set(expected)) != n or manifest["trials"] != n or manifest["participants"] != len(set(groups)):
        raise ValueError("duplicate trial or incorrect manifest counts")
    if manifest["complete"] is True:
        if set(groups) != {f"s{i:02d}" for i in range(1, 33)} or n != 1280:
            raise ValueError("incorrect full cohort")
        if any(set(trials[groups == g]) != {f"{i:02d}" for i in range(1, 41)} for g in set(groups)):
            raise ValueError("incorrect trial coverage")
    assignments = splits["assignments"]
    validate_folds(assignments, splits["folds"])
    if any(a["dataset"] != "deap" for a in assignments):
        raise ValueError("unexpected dataset in split")
    lookup = {a["participant_id"]: a["fold"] for a in assignments}
    if set(lookup) != set(groups):
        raise ValueError("participant coverage mismatch")
    folds = np.array([lookup[g] for g in groups], dtype=int)
    return X, targets, groups, trials, folds, manifest


def make_model(kind, param, seed):
    if kind == "lr":
        model = LogisticRegression(C=param, max_iter=2000, random_state=seed)
    elif kind == "svm":
        model = SVC(C=param, kernel="rbf", probability=False)
    elif kind == "rf":
        model = RandomForestClassifier(n_estimators=100, min_samples_leaf=param,
                                       random_state=seed, n_jobs=1)
    else:
        raise ValueError("unknown model")
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), model)


def raw_scores(model, X, kind):
    if kind == "svm":
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def fit_predict(X, y, groups, train, test, kind, seed=42, inner_folds=4):
    if set(groups[train]) & set(groups[test]):
        raise ValueError("outer participant leakage")
    if len(set(groups[train])) < inner_folds or inner_folds < 2:
        raise ValueError("insufficient inner training participants")
    inner = list(GroupKFold(n_splits=inner_folds).split(X[train], y[train], groups[train]))
    if any(len(np.unique(y[train[a]])) != 2 for a, _ in inner):
        raise ValueError("inner training fold lacks both classes")
    best = None
    for param in GRIDS[kind]:
        scores = np.full(len(train), np.nan)
        for a, b in inner:
            model = make_model(kind, param, seed)
            model.fit(X[train[a]], y[train[a]])
            scores[b] = raw_scores(model, X[train[b]], kind)
        if not np.isfinite(scores).all():
            raise ValueError("incomplete inner predictions")
        threshold = 0 if kind == "svm" else 0.5
        pred = (scores >= threshold).astype(int)
        # Hyperparameters selected by pooled inner held-out balanced accuracy.
        value = balanced_accuracy_score(y[train], pred)
        if best is None or value > best[0]:
            best = (float(value), param, scores)
    value, param, oof = best
    model = make_model(kind, param, seed)
    model.fit(X[train], y[train])
    scores = raw_scores(model, X[test], kind)
    if kind == "svm":
        # Platt-style calibration on participant-disjoint inner OOF scores.
        calibrator = LogisticRegression(C=1.0, random_state=seed)
        calibrator.fit(oof.reshape(-1, 1), y[train])
        scores = calibrator.predict_proba(scores.reshape(-1, 1))[:, 1]
    available = np.isfinite(X[test]).any(axis=1)
    prior = float(y[train].mean())
    scores = np.where(available, scores, prior)
    return scores, available, {"parameter": param, "inner_balanced_accuracy": value,
                               "training_prior": prior}


def metrics(y, probability):
    pred = (probability >= 0.5).astype(int)
    return {"n": len(y), "balanced_accuracy": float(balanced_accuracy_score(y, pred))
            if len(np.unique(y)) == 2 else None,
            "macro_f1": float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0))
            if len(np.unique(y)) == 2 else None,
            "brier": float(np.mean((probability-y)**2)),
            "nll": float(log_loss(y, np.column_stack((1-probability, probability)), labels=[0, 1]))}


def evaluate(X, targets, groups, folds, seed=42, inner_folds=4, kinds=("lr", "svm", "rf")):
    if X.shape != (len(groups), 152) or targets.shape != (len(groups), 2):
        raise ValueError("invalid evaluation shape")
    if len(set(folds)) < 2 or any(len(set(folds[groups == g])) != 1 for g in set(groups)):
        raise ValueError("participant leakage or insufficient outer folds")
    if not np.isin(targets, [0, 1]).all() or np.isinf(X).any():
        raise ValueError("invalid targets or features")
    names = [f"{kind}_{view}" for kind in kinds for view in VIEWS]
    if "lr" in kinds:
        names.append("lr_late_equal")
    records, summaries = [], {}
    for task, y in zip(("valence", "arousal"), targets.T):
        probabilities = {name: np.full(len(y), np.nan) for name in names}
        availability = {name: np.zeros(len(y), dtype=bool) for name in names}
        selections = {name: [] for name in names}
        for fold in sorted(set(folds)):
            train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            for kind in kinds:
                for view, cols in VIEWS.items():
                    name = f"{kind}_{view}"
                    p, a, info = fit_predict(X[:, cols], y, groups, train, test,
                                              kind, seed, inner_folds)
                    probabilities[name][test], availability[name][test] = p, a
                    selections[name].append({"fold": int(fold), **info})
            if "lr" in kinds:
                name = "lr_late_equal"
                a, b = availability["lr_eeg"][test], availability["lr_peripheral"][test]
                count = a.astype(int) + b.astype(int)
                p = probabilities["lr_eeg"][test]*a + probabilities["lr_peripheral"][test]*b
                probabilities[name][test] = np.divide(p, count, out=np.full(len(test), y[train].mean()),
                                                      where=count > 0)
                availability[name][test] = count > 0
                selections[name].append({"fold": int(fold), "training_prior": float(y[train].mean())})
        for name in names:
            p, a = probabilities[name], availability[name]
            if not np.isfinite(p).all():
                raise ValueError("incomplete outer predictions")
            per_subject = [metrics(y[groups == g], p[groups == g]) for g in sorted(set(groups))]
            balanced = [m["balanced_accuracy"] for m in per_subject if m["balanced_accuracy"] is not None]
            f1 = [m["macro_f1"] for m in per_subject if m["macro_f1"] is not None]
            summaries[f"{task}/{name}"] = {"pooled": metrics(y, p),
                "mean_subject_balanced_accuracy": float(np.mean(balanced)) if balanced else None,
                "mean_subject_macro_f1": float(np.mean(f1)) if f1 else None,
                "subjects_with_both_classes": len(balanced),
                "prior_only_trials": int((~a).sum()), "selected": selections[name],
                "mean_subject_brier": float(np.mean([m["brier"] for m in per_subject])),
                "mean_subject_nll": float(np.mean([m["nll"] for m in per_subject]))}
            records.extend((task, name, i, int(y[i]), float(p[i]), bool(a[i])) for i in range(len(y)))
    return summaries, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    X, y, groups, trials, folds, manifest = load_inputs(args.features, args.splits, args.allow_partial)
    if args.output.exists():
        parser.error("output already exists")
    summary, records = evaluate(X, y, groups, folds, args.seed, args.inner_folds)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/"predictions.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task", "model", "participant_id", "trial_id", "outer_fold",
                         "target", "probability", "has_modality"])
        writer.writerows((task, model, groups[i], trials[i], folds[i], target, p, a)
                         for task, model, i, target, p, a in records)
    report = {"schema_version": 1, "full_cohort_declared": manifest["complete"],
              "source_authenticity_independently_verified": False,
              "seed": args.seed, "inner_folds": args.inner_folds,
              "outer_folds": len(set(folds)), "feature_manifest_sha256": digest(args.features/"manifest.json"),
              "split_sha256": digest(args.splits), "python": platform.python_version(),
              "numpy": np.__version__, "sklearn": sklearn.__version__, "results": summary,
              "predictions_sha256": digest(args.output/"predictions.csv")}
    (args.output/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(f"Completed {len(summary)} task/model combinations; local report written.")


if __name__ == "__main__":
    main()

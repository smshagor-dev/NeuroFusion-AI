"""Reliability-aware fusion with cross-fitted error estimates and paired ablations."""
import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.model_selection import GroupKFold

from neurofusion.baselines import digest, load_inputs, make_model, metrics

VIEWS = (slice(0, 128), slice(128, 152))
METHODS = ("equal", "quality", "global_reliability", "ramf")
QUALITY_EDGES = (0.25, 0.5, 0.75)
SHRINKAGE = 20.0
ERROR_FLOOR = 0.01


def quality(X):
    """Fraction of finite features per view; proxy for channel availability."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != 152 or np.isinf(X).any():
        raise ValueError("invalid feature matrix")
    return np.column_stack([np.isfinite(X[:, view]).mean(axis=1) for view in VIEWS])


def validate_prob_quality(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    if p.ndim != 2 or p.shape[1] != 2 or q.shape != p.shape:
        raise ValueError("expected paired probabilities and quality")
    if not np.isfinite(p).all() or not np.isfinite(q).all() or np.any((p<0)|(p>1)|(q<0)|(q>1)):
        raise ValueError("probabilities and quality must be finite and in [0,1]")
    return p, q


def learn_reliability(p, q, y):
    """Estimate Brier errors only from cross-fitted, outer-training predictions."""
    p, q = validate_prob_quality(p, q)
    y = np.asarray(y)
    if y.shape != (len(p),) or not np.isin(y, [0, 1]).all() or not len(y):
        raise ValueError("invalid targets")
    errors = (p-y[:, None])**2
    global_error = np.zeros(2)
    bins = np.zeros((2, 4))
    counts = np.zeros((2, 4), dtype=int)
    for m in range(2):
        available = q[:, m] > 0
        # A modality absent in all training rows must not gain reliability at test time.
        global_error[m] = errors[available, m].mean() if available.any() else 1.0
        index = np.digitize(q[:, m], QUALITY_EDGES)
        for k in range(4):
            keep = available & (index == k)
            counts[m, k] = keep.sum()
            bins[m, k] = (errors[keep, m].sum() + SHRINKAGE*global_error[m]) / (keep.sum()+SHRINKAGE)
    return {"global_error": global_error, "bin_error": bins, "bin_counts": counts,
            "trained": (q > 0).any(axis=0)}


def fuse(p, q, reliability, prior, method="ramf"):
    """Return probability, normalized weights and availability (prior if all absent)."""
    p, q = validate_prob_quality(p, q)
    if not np.isfinite(prior) or not 0 <= prior <= 1 or method not in METHODS:
        raise ValueError("invalid prior or method")
    active = (q > 0) & np.asarray(reliability["trained"], bool)
    if method == "equal":
        raw = active.astype(float)
    elif method == "quality":
        raw = q*active
    elif method == "global_reliability":
        raw = active / (ERROR_FLOOR + reliability["global_error"])
    else:
        index = np.digitize(q, QUALITY_EDGES)
        error = np.column_stack([reliability["bin_error"][m, index[:, m]] for m in range(2)])
        raw = q*active / (ERROR_FLOOR + error)
    total = raw.sum(axis=1)
    weights = np.divide(raw, total[:, None], out=np.zeros_like(raw), where=total[:, None] > 0)
    available = total > 0
    return np.where(available, (weights*p).sum(axis=1), prior), weights, available


def experts(X, y, train, test, seed, explain=False):
    """Fixed-C logistic experts shared across all four fusion variants."""
    if len(np.unique(y[train])) != 2:
        raise ValueError("expert training requires both classes")
    q = quality(X)
    prior = float(y[train].mean())
    result = np.full((len(test), 2), prior)
    contributions = np.full((len(test), 152), np.nan) if explain else None
    intercepts = np.full((len(test), 2), np.nan) if explain else None
    for m, view in enumerate(VIEWS):
        usable = train[q[train, m] > 0]
        if len(usable) and len(np.unique(y[usable])) == 2:
            model = make_model("lr", 1.0, seed)
            model.fit(X[usable, view], y[usable])
            valid = q[test, m] > 0
            if valid.any():
                result[valid, m] = model.predict_proba(X[test[valid], view])[:, 1]
                if explain:
                    transformed = model[:-1].transform(X[test[valid], view])
                    classifier = model.steps[-1][1]
                    contributions[valid, view] = transformed * classifier.coef_[0]
                    intercepts[valid, m] = classifier.intercept_[0]
        else:
            q[test, m] = 0
    if explain:
        return result, q[test], contributions, intercepts
    return result, q[test]


def fit_fold(X, y, groups, train, test, seed=42, inner_folds=4, explain=False):
    if set(groups[train]) & set(groups[test]):
        raise ValueError("outer participant leakage")
    if inner_folds < 2 or len(set(groups[train])) < inner_folds:
        raise ValueError("insufficient inner groups")
    inner = GroupKFold(n_splits=inner_folds)
    oof = np.full((len(train), 2), np.nan)
    oof_q = np.full_like(oof, np.nan)
    for a, b in inner.split(X[train], y[train], groups[train]):
        oof[b], oof_q[b] = experts(X, y, train[a], train[b], seed)
    reliability = learn_reliability(oof, oof_q, y[train])
    result = experts(X, y, train, test, seed, explain=explain)
    p, q = result[:2]
    output = (p, q, reliability, float(y[train].mean()))
    return output + result[2:] if explain else output


def evaluate(X, targets, groups, folds, seed=42, inner_folds=4):
    X, targets, groups, folds = map(np.asarray, (X, targets, groups, folds))
    quality(X)
    n = len(X)
    if targets.shape != (n, 2) or groups.shape != (n,) or folds.shape != (n,):
        raise ValueError("invalid evaluation shapes")
    if not np.isin(targets, [0, 1]).all() or len(set(folds)) < 2:
        raise ValueError("invalid targets or outer folds")
    if any(len(set(folds[groups == g])) != 1 for g in set(groups)):
        raise ValueError("participant leakage")
    summary, rows = {}, []
    for task, y in zip(("valence", "arousal"), targets.T):
        per_method = {m: np.full(n, np.nan) for m in METHODS}
        all_weights = {m: np.zeros((n, 2)) for m in METHODS}
        available = {m: np.zeros(n, bool) for m in METHODS}
        quality_oof, expert_oof = np.zeros((n, 2)), np.zeros((n, 2))
        audit = []
        for fold in sorted(set(folds)):
            train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            p, q, rel, prior = fit_fold(X, y, groups, train, test, seed, inner_folds)
            quality_oof[test], expert_oof[test] = q, p
            audit.append({"fold": int(fold), "prior": prior,
                          **{k: v.tolist() for k, v in rel.items()}})
            for m in METHODS:
                per_method[m][test], all_weights[m][test], available[m][test] = fuse(p,q,rel,prior,m)
        for m in METHODS:
            p, w, a = per_method[m], all_weights[m], available[m]
            if not np.isfinite(p).all():
                raise ValueError("missing outer prediction")
            subject = [metrics(y[groups == g],p[groups == g]) for g in sorted(set(groups))]
            summary[f"{task}/{m}"] = {"pooled": metrics(y,p),
                "mean_subject": {k: (float(np.mean([s[k] for s in subject if s[k] is not None]))
                                     if any(s[k] is not None for s in subject) else None)
                                 for k in ("balanced_accuracy","macro_f1","brier","nll")},
                "subjects_with_both_classes": sum(s["balanced_accuracy"] is not None for s in subject),
                "prior_only_trials": int((~a).sum()), "fold_reliability": audit}
            rows.extend((task,m,i,int(y[i]),float(p[i]),bool(a[i]),*w[i],
                         *quality_oof[i],*expert_oof[i]) for i in range(n))
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    X, y, groups, trials, folds, manifest = load_inputs(args.features,args.splits,args.allow_partial)
    if args.output.exists():
        parser.error("output already exists")
    summary, rows = evaluate(X,y,groups,folds,args.seed,args.inner_folds)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output/"predictions.csv"
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task","method","participant_id","trial_id","outer_fold","target",
                         "probability","has_modality","eeg_weight","peripheral_weight",
                         "eeg_quality","peripheral_quality","eeg_probability","peripheral_probability"])
        writer.writerows((task,m,groups[i],trials[i],folds[i],target,p,a,*tail)
                         for task,m,i,target,p,a,*tail in rows)
    report = {"schema_version":1,"full_cohort_declared":manifest["complete"],
              "source_authenticity_independently_verified":False,
              "seed":args.seed,"inner_folds":args.inner_folds,
              "outer_folds":len(set(folds)), "expert_C":1.0,"quality_edges":QUALITY_EDGES,
              "shrinkage":SHRINKAGE,"error_floor":ERROR_FLOOR,
              "feature_manifest_sha256":digest(args.features/"manifest.json"),
              "split_sha256":digest(args.splits),"predictions_sha256":digest(path),
              "python":platform.python_version(),"numpy":np.__version__,
              "sklearn":sklearn.__version__,"results":summary}
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(f"Completed {len(summary)} paired task/method comparisons.")


if __name__ == "__main__":
    main()

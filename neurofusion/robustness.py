"""Frozen-model, participant-disjoint feature-space robustness experiments."""
import argparse
import csv
import json
import platform
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import sklearn

from neurofusion.baselines import digest, load_inputs, metrics
from neurofusion.fusion import fit_fold, fuse, quality
from neurofusion.uncertainty import (partition, fit_calibrator, calibrated,
    choose_threshold, select, reliability_diagram, TARGET_COVERAGE)

METHODS = ("equal_raw", "quality_raw", "global_reliability_raw", "ramf_raw",
           "equal_calibrated", "ramf_calibrated")
RAW = ("equal", "quality", "global_reliability", "ramf")
DROPOUT = (0.25, 0.5, 0.75)
NOISE = (0.25, 0.5, 1.0)
SHIFT = (0.5, 1.0, 2.0)


@dataclass(frozen=True)
class Scenario:
    kind: str
    level: float
    repeat: int = 0

    @property
    def name(self):
        return f"{self.kind}:{self.level:g}:r{self.repeat}"


def scenarios(repeats=3):
    if not isinstance(repeats, int) or not 1 <= repeats <= 20:
        raise ValueError("repeats must be between 1 and 20")
    result = [Scenario("clean", 0)]
    for kind, levels in (("eeg_dropout", DROPOUT), ("peripheral_dropout", DROPOUT),
                         ("gaussian", NOISE)):
        result.extend(Scenario(kind, level, r) for level in levels for r in range(repeats))
    result.extend(Scenario("shift", level) for level in SHIFT)
    result.extend(Scenario(kind, 1) for kind in ("eeg_loss", "peripheral_loss", "all_loss"))
    return result


def training_scale(X):
    """Finite per-feature population SD, fitted on expert-fit rows only."""
    X = np.asarray(X, float)
    quality(X)
    valid = np.isfinite(X)
    count = valid.sum(axis=0)
    safe = np.where(valid, X, 0)
    mean = np.divide(safe.sum(axis=0), count, out=np.zeros(X.shape[1]), where=count>0)
    residual = np.where(valid, X-mean, 0)
    var = np.divide((residual**2).sum(axis=0),count,out=np.zeros(X.shape[1]),where=count>0)
    if not np.isfinite(var).all():
        raise ValueError("nonfinite training scale")
    return np.sqrt(var)


def corrupt(X, scale, scenario, seed, fold):
    """Corrupt a copy; preserve pre-existing NaNs. Never consult test labels."""
    X = np.asarray(X,float)
    quality(X)
    scale = np.asarray(scale,float)
    if scale.shape != (152,) or not np.isfinite(scale).all() or np.any(scale<0):
        raise ValueError("invalid training scale")
    kind, level, repeat = scenario.kind, scenario.level, scenario.repeat
    if not np.isfinite(level) or level<0 or repeat<0:
        raise ValueError("invalid scenario")
    out = X.copy()
    # Severity excluded from RNG seed: nested dropout and shared noise direction.
    codes = {"eeg_dropout":1,"peripheral_dropout":2,"gaussian":3}
    if kind in codes:
        rng = np.random.default_rng(np.random.SeedSequence([seed,fold,codes[kind],repeat]))
    if kind == "clean" and level == 0:
        pass
    elif kind in ("eeg_dropout","peripheral_dropout") and level<=1:
        n, width, offset = (32,4,0) if kind=="eeg_dropout" else (8,3,128)
        drop = rng.random((len(X),n)) < level
        out[:,offset:offset+n*width] = np.where(np.repeat(drop,width,axis=1),
                                               np.nan,out[:,offset:offset+n*width])
    elif kind == "gaussian":
        out += level*rng.standard_normal(X.shape)*scale
    elif kind == "shift":
        out += level*scale
    elif kind in ("eeg_loss","peripheral_loss","all_loss") and level==1:
        cols = {"eeg_loss":slice(0,128),"peripheral_loss":slice(128,152),
                "all_loss":slice(None)}[kind]
        out[:,cols] = np.nan
    else:
        raise ValueError("unsupported corruption scenario")
    quality(out)
    return out


def evaluate(X, targets, groups, folds, seed=42, inner_folds=4,
             coverage=TARGET_COVERAGE, repeats=3):
    X,targets,groups,folds = map(np.asarray,(X,targets,groups,folds))
    quality(X)
    n = len(X)
    if (targets.shape!=(n,2) or groups.shape!=(n,) or folds.shape!=(n,)
            or not np.isin(targets,[0,1]).all() or len(set(folds))<2
            or not np.issubdtype(folds.dtype,np.integer) or np.any(folds<0)
            or not isinstance(seed,int) or seed<0 or not 0<coverage<=1):
        raise ValueError("invalid experiment input")
    if any(len(set(folds[groups==g]))!=1 for g in set(groups)):
        raise ValueError("participant leakage")
    cases = scenarios(repeats)
    # Prepare each held-out fault matrix once, shared across both tasks and all methods.
    designs = []
    for fold in sorted(set(folds)):
        train,test = np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
        fit,cal = partition(groups,train,seed+int(fold),inner_folds)
        if set(groups[fit])&set(groups[cal]) or set(groups[fit])&set(groups[test]) or set(groups[cal])&set(groups[test]):
            raise ValueError("partition leakage")
        scale = training_scale(X[fit])
        variants = [corrupt(X[test],scale,s,seed,int(fold)) for s in cases]
        # Fit and calibration rows untouched; test variants only appear in inference.
        matrix = np.concatenate([X[fit],X[cal],*variants],axis=0)
        local_groups = np.concatenate([groups[fit],groups[cal],np.tile(groups[test],len(cases))])
        fit_ids = np.arange(len(fit))
        infer_ids = np.arange(len(fit),len(matrix))
        designs.append((int(fold),fit,cal,test,matrix,local_groups,fit_ids,infer_ids))
    summary, rows = {}, []
    for task,y in zip(("valence","arousal"),targets.T):
        outputs = {(s.name,m):{"p":np.full(n,np.nan),"a":np.zeros(n,bool),
                    "s":np.zeros(n,bool),"w":np.zeros((n,2)),"q":np.zeros((n,2))}
                   for s in cases for m in METHODS}
        audit = {m:[] for m in METHODS}
        for fold,fit,cal,test,matrix,local_groups,fit_ids,infer_ids in designs:
            # No test or calibration labels passed to expert/reliability fitting.
            fit_labels = np.zeros(len(matrix),dtype=int)
            fit_labels[fit_ids] = y[fit]
            p,q,rel,prior = fit_fold(matrix,fit_labels,local_groups,fit_ids,infer_ids,seed,inner_folds)
            k,b = len(cal),len(test)
            for method in RAW:
                raw,w,a = fuse(p,q,rel,prior,method)
                variants = [(method+"_raw",raw,{"status":"uncalibrated"})]
                if method in ("equal","ramf"):
                    model,info = fit_calibrator(raw[:k],y[cal],a[:k])
                    variants.append((method+"_calibrated",calibrated(model,raw,a),info))
                for name,all_p,info in variants:
                    threshold = choose_threshold(all_p[:k],a[:k],coverage)
                    audit[name].append({"fold":fold,"fit_groups":len(set(groups[fit])),
                        "calibration_groups":len(set(groups[cal])),"test_groups":len(set(groups[test])),
                        "threshold":threshold,"calibrator":info,
                        "calibration_coverage":float(select(all_p[:k],a[:k],threshold).mean())})
                    for j,case in enumerate(cases):
                        block = slice(k+j*b,k+(j+1)*b)
                        item = outputs[case.name,name]
                        item["p"][test],item["a"][test] = all_p[block],a[block]
                        item["s"][test] = select(all_p[block],a[block],threshold)
                        item["w"][test],item["q"][test] = w[block],q[block]
        for (case,name),item in outputs.items():
            p,a,s,w,q = (item[key] for key in ("p","a","s","w","q"))
            if not np.isfinite(p).all() or np.any(s&~a):
                raise ValueError("incomplete or invalid held-out predictions")
            pred = (p>=.5).astype(int)
            baseline = outputs[cases[0].name,name]["p"]
            summary[f"{task}/{case}/{name}"] = {
                "all_rows":metrics(y,p),"available_rows":metrics(y[a],p[a]) if a.any() else None,
                "availability":float(a.mean()),"coverage":float(s.mean()),
                "selective_risk":float((pred[s]!=y[s]).mean()) if s.any() else None,
                "accepted":int(s.sum()),"abstained":int((~s).sum()),
                "ece_available":reliability_diagram(y,p,a)["ece"],
                "mean_probability_shift":float(np.abs(p-baseline).mean()),
                "mean_effective_quality":q.mean(axis=0).tolist(),
                "mean_weights_available":w[a].mean(axis=0).tolist() if a.any() else None}
            rows.extend((task,case,name,i,int(y[i]),float(p[i]),bool(a[i]),bool(s[i]),
                         float(w[i,0]),float(w[i,1]),float(q[i,0]),float(q[i,1]))
                        for i in range(n))
        summary[task+"/fold_audit"] = audit
    return summary,rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features",type=Path,required=True)
    parser.add_argument("--splits",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--inner-folds",type=int,default=4)
    parser.add_argument("--coverage",type=float,default=TARGET_COVERAGE)
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--allow-partial",action="store_true")
    args = parser.parse_args()
    X,y,g,t,f,manifest = load_inputs(args.features,args.splits,args.allow_partial)
    if args.output.exists():
        parser.error("output already exists")
    summary,rows = evaluate(X,y,g,f,args.seed,args.inner_folds,args.coverage,args.repeats)
    args.output.mkdir(parents=True,exist_ok=False)
    path = args.output/"predictions.csv"
    with path.open("x",newline="",encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task","scenario","method","participant_id","trial_id","outer_fold",
                         "target","probability","available","accepted","eeg_weight",
                         "peripheral_weight","eeg_quality","peripheral_quality"])
        writer.writerows((task,case,m,g[i],t[i],f[i],target,p,a,s,*tail)
                         for task,case,m,i,target,p,a,s,*tail in rows)
    cases = scenarios(args.repeats)
    report = {"schema_version":1,"full_cohort_declared":manifest["complete"],
              "source_authenticity_independently_verified":False,
              "corruption_space":"extracted_features_not_raw_signals",
              "seed":args.seed,"inner_folds":args.inner_folds,"outer_folds":len(set(f)),
              "coverage_target":args.coverage,"repeats":args.repeats,
              "scenarios":[{"name":s.name,**asdict(s)} for s in cases],"methods":METHODS,
              "task_method_scenario_cells":2*len(METHODS)*len(cases),
              "python":platform.python_version(),"numpy":np.__version__,"sklearn":sklearn.__version__,
              "feature_manifest_sha256":digest(args.features/"manifest.json"),
              "split_sha256":digest(args.splits),"predictions_sha256":digest(path),"results":summary}
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(f"Completed {report['task_method_scenario_cells']} paired evaluation cells.")


if __name__ == "__main__":
    main()

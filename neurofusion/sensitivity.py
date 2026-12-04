"""DEAP midpoint-exclusion refit and matched-coverage analysis; no synthetic shortcut."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from neurofusion.baselines import load_inputs,digest,metrics
from neurofusion.fusion import fit_fold,fuse
from neurofusion.uncertainty import partition,fit_calibrator,calibrated,choose_threshold,select
from neurofusion.statistics import read_cells
from neurofusion.robustness import scenarios
from neurofusion.selective import compare

TASKS=("valence","arousal")
METHODS=("equal_raw","equal_calibrated","ramf_raw","ramf_calibrated")


def refit_clean(X,y,g,f,keep,seed=42,inner_folds=4):
    """Refit experts, reliability and calibrators without exact midpoint ratings."""
    eligible=np.flatnonzero(keep)
    predictions={m:np.full((len(y),3),np.nan) for m in METHODS}
    for fold in sorted(set(f)):
        train=eligible[f[eligible]!=fold]
        test=eligible[f[eligible]==fold]
        if not len(test):
            continue
        fit,cal=partition(g,train,seed+int(fold),inner_folds)
        p,q,rel,prior=fit_fold(X,y,g,fit,np.r_[cal,test],seed,inner_folds)
        k=len(cal)
        for method in ("equal","ramf"):
            raw,_,a=fuse(p,q,rel,prior,method)
            model,info=fit_calibrator(raw[:k],y[cal],a[:k])
            for name,all_p in ((method+"_raw",raw),(method+"_calibrated",calibrated(model,raw,a))):
                threshold=choose_threshold(all_p[:k],a[:k])
                predictions[name][test]=np.column_stack((all_p[k:],a[k:],select(all_p[k:],a[k:],threshold)))
    for m in METHODS:
        if not np.isfinite(predictions[m][eligible]).all():
            raise ValueError("incomplete midpoint-excluded predictions")
    return predictions


def summary(y,v):
    p,a,s=v.T
    a,s=a.astype(bool),s.astype(bool)
    return {**metrics(y,p),"availability":float(a.mean()),"coverage":float(s.mean()),
            "selective_risk":float(((p[s]>=.5)!=y[s]).mean()) if s.any() else None}


def run(features,splits,robustness,output):
    X,y,g,t,f,manifest=load_inputs(features,splits)
    robustness,output=Path(robustness),Path(output)
    report=json.loads((robustness/"metrics.json").read_text())
    if (report.get("full_cohort_declared") is not True or report.get("repeats")!=3
        or report.get("seed")!=42 or report.get("inner_folds")!=4
        or report.get("coverage_target")!=.8
        or report.get("feature_manifest_sha256")!=digest(Path(features)/"manifest.json")
        or report.get("split_sha256")!=digest(splits)
        or report.get("predictions_sha256")!=digest(robustness/"predictions.csv")):
        raise ValueError("robustness input provenance mismatch")
    cells=read_cells(robustness/"predictions.csv",y,g,t,f)
    with np.load(Path(features)/"features.npz",allow_pickle=False) as data:
        ratings=data["ratings"][:,:2]
    matched=[]
    midpoints={}
    for i,task in enumerate(TASKS):
        target=y[:,i]
        for case in scenarios():
            for candidate,reference in (("ramf_calibrated","equal_calibrated"),("ramf_calibrated","ramf_raw")):
                a,b=cells[task,case.name,candidate],cells[task,case.name,reference]
                for row in compare(target,(a[:,0],a[:,1].astype(bool)),(b[:,0],b[:,1].astype(bool))):
                    matched.append({"task":task,"scenario":case.name,"candidate":candidate,"reference":reference,**row})
        keep=ratings[:,i]!=5
        if not keep.any():
            raise ValueError("no non-midpoint ratings")
        predictions=refit_clean(X,target,g,f,keep)
        midpoints[task]={"excluded_exact_midpoint":int((~keep).sum()),
            "eligible_trials":int(keep.sum()),"eligible_participants":len(set(g[keep])),
            "methods":{m:{"full_fit_same_eligible_test":summary(target[keep],cells[task,"clean:0:r0",m][keep]),
                          "midpoint_excluded_refit":summary(target[keep],predictions[m][keep])} for m in METHODS}}
    output.mkdir(parents=True,exist_ok=False)
    path=output/"matched-coverage.csv"
    with path.open("x",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(matched[0]));writer.writeheader();writer.writerows(matched)
    result={"schema_version":1,"evidence":"retrospective_unverified","source_authenticity_independently_verified":False,
            "matched_coverage_scope":"descriptive ranked held-out predictions with expected uniform tie breaking",
            "midpoint_scope":"clean input; refit all stages; preserve outer participant assignment; calibration group selection may change if a group disappears",
            "matched_rows":len(matched),"midpoint":midpoints,"robustness_metrics_sha256":digest(robustness/"metrics.json"),
            "matched_coverage_sha256":digest(path)}
    (output/"sensitivity.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("features","splits","robustness","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    a=parser.parse_args()
    print(json.dumps(run(a.features,a.splits,a.robustness,a.output)))


if __name__=="__main__":
    main()

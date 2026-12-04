"""Paired participant-level analysis of the frozen robustness experiment."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from neurofusion.baselines import digest, load_inputs
from neurofusion.robustness import METHODS, scenarios

TASKS = ("valence", "arousal")
HEADER = ("task","scenario","method","participant_id","trial_id","outer_fold",
          "target","probability","available","accepted","eeg_weight",
          "peripheral_weight","eeg_quality","peripheral_quality")


def read_cells(path, targets, groups, trials, folds, repeats=3):
    """Require the complete paired grid and match every row to original labels/folds."""
    keys = [(str(g), str(t)) for g,t in zip(groups,trials)]
    lookup = {key:i for i,key in enumerate(keys)}
    if len(lookup)!=len(keys):
        raise ValueError("duplicate input trial")
    n=len(keys)
    cells={(task,s.name,m):np.full((n,3),np.nan)
           for task in TASKS for s in scenarios(repeats) for m in METHODS}
    with Path(path).open(newline="",encoding="utf-8") as handle:
        reader=csv.DictReader(handle)
        if tuple(reader.fieldnames or ())!=HEADER:
            raise ValueError("unexpected predictions schema")
        for r in reader:
            try:
                key=(r["task"],r["scenario"],r["method"])
                data=cells[key]
                i=lookup[r["participant_id"],r["trial_id"]]
                if not np.isnan(data[i,0]):
                    raise ValueError("duplicate cell/trial")
                if int(r["outer_fold"])!=folds[i] or int(r["target"])!=targets[i,TASKS.index(key[0])]:
                    raise ValueError("target or fold mismatch")
                p=float(r["probability"])
                if r["available"] not in ("True","False") or r["accepted"] not in ("True","False"):
                    raise ValueError("invalid boolean")
                a=r["available"]=="True"
                s=r["accepted"]=="True"
                w=np.array([float(r["eeg_weight"]),float(r["peripheral_weight"])])
                q=np.array([float(r["eeg_quality"]),float(r["peripheral_quality"])])
                if not 0<=p<=1 or not np.isfinite(np.r_[w,q]).all() or np.any((np.r_[w,q]<0)|(np.r_[w,q]>1)) or abs(w.sum()-int(a))>1e-6 or (s and not a):
                    raise ValueError("invalid prediction or weights")
                if (key[1].startswith("all_loss:") and (a or s)) or (key[1].startswith("eeg_loss:") and abs(w[0])>1e-6) or (key[1].startswith("peripheral_loss:") and abs(w[1])>1e-6):
                    raise ValueError("invalid complete loss behavior")
                data[i]=[p,a,s]
            except (KeyError,TypeError,OverflowError) as exc:
                raise ValueError("unknown or malformed prediction row") from exc
    if any(not np.isfinite(v).all() for v in cells.values()):
        raise ValueError("incomplete paired grid")
    return cells


def participant_metric(y, cell, metric):
    p=cell[:,0]
    accepted=cell[:,2].astype(bool)
    if metric=="brier":
        return float(np.mean((p-y)**2))
    if metric=="balanced_accuracy":
        if len(np.unique(y))<2:
            return np.nan
        return float(np.mean([np.mean((p[y==c]>=.5)==c) for c in (0,1)]))
    if metric=="coverage":
        return float(accepted.mean())
    if metric=="selective_risk":
        return float(np.mean((p[accepted]>=.5)!=y[accepted])) if accepted.any() else np.nan
    raise ValueError("unknown metric")


def paired_summary(differences, seed=42, draws=10000):
    """Conditional OOF participant bootstrap and two-sided sign-flip test."""
    d=np.asarray(differences,float)
    if d.ndim!=1 or not np.isfinite(d).all() or not 100<=draws<=100000:
        raise ValueError("invalid paired sample or draw count")
    n=len(d)
    if n<2:
        return {"n":n,"mean_difference":float(d.mean()) if n else None,
                "ci95":None,"p_value":None,"cohen_dz":None,"sign_flip_mode":None}
    rng=np.random.default_rng(seed)
    mean=float(d.mean())
    boot=d[rng.integers(0,n,size=(draws,n))].mean(axis=1)
    if n<=16:
        signs=1-2*((np.arange(2**n,dtype=np.uint64)[:,None]>>np.arange(n,dtype=np.uint64))&1).astype(int)
        null=np.abs((signs*d).mean(axis=1))
        p=float(np.mean(null>=abs(mean)-1e-12))
        mode="exact"
    else:
        signs=rng.choice([-1,1],size=(draws,n))
        null=np.abs((signs*d).mean(axis=1))
        p=float((1+np.count_nonzero(null>=abs(mean)-1e-12))/(draws+1))
        mode="monte_carlo"
    sd=float(d.std(ddof=1))
    return {"n":n,"mean_difference":mean,"ci95":np.percentile(boot,[2.5,97.5]).tolist(),
            "p_value":p,"cohen_dz":mean/sd if sd>0 else None,"sign_flip_mode":mode}


def holm(values):
    """Preserve the predeclared family size; undefined comparisons get no claim."""
    out=[None]*len(values)
    order=sorted(range(len(values)),key=lambda i:1.0 if values[i] is None else values[i])
    running=0.0
    for rank,i in enumerate(order):
        p=values[i]
        if p is None:
            continue
        if not np.isfinite(p) or not 0<=p<=1:
            raise ValueError("invalid p-value")
        running=max(running,min(1.0,(len(values)-rank)*p))
        out[i]=running
    return out


def compare(cells, targets, groups, repeats=3, seed=42, draws=10000):
    """Prospectively fixed contrasts; positive difference favors candidate."""
    cases=scenarios(repeats)
    subjects=sorted(set(groups))
    masks=[groups==g for g in subjects]
    # Pool repeats and severities within participant, not across pseudo-replicates.
    plans=[
        ("dropout_brier","ramf_raw","equal_raw","brier",("eeg_dropout","peripheral_dropout"),-1),
        ("dropout_balanced_accuracy","ramf_raw","equal_raw","balanced_accuracy",("eeg_dropout","peripheral_dropout"),1),
        ("dropout_vs_quality","ramf_raw","quality_raw","brier",("eeg_dropout","peripheral_dropout"),-1),
        ("dropout_vs_global","ramf_raw","global_reliability_raw","brier",("eeg_dropout","peripheral_dropout"),-1),
        ("noise_shift_brier","ramf_raw","equal_raw","brier",("gaussian","shift"),-1),
        ("clean_calibration_brier","ramf_calibrated","ramf_raw","brier",("clean",),-1)]
    reports=[]
    for ti,task in enumerate(TASKS):
        for j,(name,candidate,reference,metric,kinds,direction) in enumerate(plans):
            selected=[s.name for s in cases if s.kind in kinds]
            differences=[]
            for mask in masks:
                a=[participant_metric(targets[mask,ti],cells[task,s,candidate][mask],metric) for s in selected]
                b=[participant_metric(targets[mask,ti],cells[task,s,reference][mask],metric) for s in selected]
                if np.isfinite(a).all() and np.isfinite(b).all():
                    differences.append(direction*float(np.mean(np.asarray(a)-b)))
            reports.append({"task":task,"contrast":name,"candidate":candidate,"reference":reference,
                            "metric":metric,"scenario_count":len(selected),"eligible_subjects":len(differences),
                            "excluded_subjects":len(subjects)-len(differences),
                            **paired_summary(differences,seed+ti*len(plans)+j,draws)})
    adjusted=holm([r["p_value"] for r in reports])
    for r,p in zip(reports,adjusted):
        r["holm_p"]=p
    return reports


def descriptive(cells, targets, groups, repeats=3):
    """Separate coverage/risk; no superiority claim from unequal coverage."""
    out=[]
    for ti,task in enumerate(TASKS):
        y=targets[:,ti]
        for s in scenarios(repeats):
            for m in METHODS:
                c=cells[task,s.name,m]
                out.append({"task":task,"scenario":s.name,"family":s.kind,"level":s.level,
                    "repeat":s.repeat,"method":m,
                    "brier":participant_metric(y,c,"brier"),
                    "coverage":participant_metric(y,c,"coverage"),
                    "selective_risk":None if not c[:,2].any() else participant_metric(y,c,"selective_risk"),
                    "availability":float(c[:,1].mean())})
    return out


def analyze(features,splits,robustness,output,seed=42,draws=10000,allow_partial=False):
    X,y,g,t,f,manifest=load_inputs(features,splits,allow_partial)
    robustness,output=Path(robustness),Path(output)
    report=json.loads((robustness/"metrics.json").read_text())
    repeats=report["repeats"]
    expected=[s.name for s in scenarios(repeats)]
    if (report.get("schema_version")!=1 or report.get("corruption_space")!="extracted_features_not_raw_signals"
        or report.get("feature_manifest_sha256")!=digest(Path(features)/"manifest.json")
        or report.get("split_sha256")!=digest(splits)
        or report.get("predictions_sha256")!=digest(robustness/"predictions.csv")
        or report.get("full_cohort_declared")!=manifest["complete"]
        or report.get("methods")!=list(METHODS)
        or [s["name"] for s in report["scenarios"]]!=expected
        or report.get("task_method_scenario_cells")!=2*len(METHODS)*len(expected)):
        raise ValueError("robustness report provenance or grid mismatch")
    cells=read_cells(robustness/"predictions.csv",y,g,t,f,repeats)
    contrasts=compare(cells,y,g,repeats,seed,draws)
    desc=descriptive(cells,y,g,repeats)
    output.mkdir(parents=True,exist_ok=False)
    for name,rows in (("contrasts.csv",contrasts),("descriptive.csv",desc)):
        with (output/name).open("x",newline="",encoding="utf-8") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    result={"schema_version":1,"full_cohort_declared":manifest["complete"],
            "source_authenticity_independently_verified":False,
            "evidence":"retrospective_unverified" if manifest["complete"] else "development_only",
            "inference_scope":"conditional_on_fixed_out_of_fold_predictions",
            "participants":len(set(g)),"trials":len(g),"cells":len(cells),
            "bootstrap_draws":draws,"seed":seed,"holm_family_size":len(contrasts),
            "robustness_metrics_sha256":digest(robustness/"metrics.json"),
            "contrasts_sha256":digest(output/"contrasts.csv"),
            "descriptive_sha256":digest(output/"descriptive.csv"),"contrasts":contrasts}
    (output/"statistics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("features","splits","robustness","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--draws",type=int,default=10000)
    parser.add_argument("--allow-partial",action="store_true")
    args=parser.parse_args()
    result=analyze(args.features,args.splits,args.robustness,args.output,args.seed,args.draws,args.allow_partial)
    print(json.dumps({k:result[k] for k in ("participants","trials","cells","evidence")}))


if __name__=="__main__":
    main()

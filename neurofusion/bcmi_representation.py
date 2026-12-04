"""Exploratory paired representation/model comparison on expanded BCMI.
Nested group selection; clean-data evaluation only. No external cohort claim.
"""
import argparse
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold

from neurofusion.bcmi_full_runs import collect,splits
from neurofusion.bcmi_pilot import EEG,DOI,RELEASE
from neurofusion.representation import extract_eeg,N_COV,N_TEMP
from neurofusion.baselines import metrics
from neurofusion.statistics import paired_summary,holm
from neurofusion.exact_inference import exact_sign_flip

REPRESENTATIONS=("spectral","covariance","temporal","combined")
CLASSIFIERS=("linear","rbf")
GRID=(.001,.01,.1)


def extract(reader,channels,start,original):
    eeg=np.stack([reader.readSignal(channels[name],start,18000) for name in EEG])
    cov,temp=extract_eeg(eeg)
    return np.r_[original,cov,temp]


def representations(X):
    if X.ndim!=2 or X.shape[1]!=134+N_COV+N_TEMP or np.isinf(X).any():
        raise ValueError("unexpected representation schema")
    per=X[:,128:134]
    cov=X[:,134:134+N_COV]
    temp=X[:,134+N_COV:]
    return {"spectral":X[:,:134],"covariance":np.column_stack((cov,per)),
            "temporal":np.column_stack((temp,per)),"combined":X}


def model(kind,C,width):
    steps=[SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler()]
    if kind=="rbf":
        steps.append(RBFSampler(gamma=1/width,n_components=128,random_state=42))
    elif kind!="linear":
        raise ValueError("unknown classifier")
    steps.append(LogisticRegression(C=C,max_iter=2000,random_state=42))
    return make_pipeline(*steps)


def fit_predict(X,y,g,fit,test,kind):
    if set(g[fit])&set(g[test]):
        raise ValueError("outer participant leakage")
    inner=list(GroupKFold(n_splits=4).split(X[fit],y[fit],g[fit]))
    scores=[]
    for C in GRID:
        pred=np.full(len(fit),np.nan)
        for a,b in inner:
            if len(np.unique(y[fit[a]]))<2:raise ValueError("single-class inner training fold")
            learner=model(kind,C,X.shape[1]).fit(X[fit[a]],y[fit[a]])
            pred[b]=learner.predict_proba(X[fit[b]])[:,1]
        if not np.isfinite(pred).all():raise ValueError("incomplete inner predictions")
        scores.append(float(np.mean([np.mean((pred[g[fit]==s]-y[fit][g[fit]==s])**2)
                                     for s in np.unique(g[fit])])))
    best=int(np.argmin(scores))
    learner=model(kind,GRID[best],X.shape[1]).fit(X[fit],y[fit])
    p=learner.predict_proba(X[test])[:,1]
    return p,{"C":GRID[best],"inner_brier":scores}


def evaluate(X,ratings,g,runs,holdout_run=False):
    views=representations(X)
    if ratings.shape!=(len(X),2) or not np.isfinite(ratings).all() or g.shape!=(len(X),) or runs.shape!=g.shape:
        raise ValueError("invalid labels or groups")
    names=["prior"]+[r+"_"+m for r in REPRESENTATIONS for m in CLASSIFIERS]
    results,contrasts,selection={},[],{}
    for t,task in enumerate(("valence","arousal")):
        y=(ratings[:,t]>4.5).astype(int)
        out={name:np.full(len(y),np.nan) for name in names}
        audit=[]
        visits=np.zeros(len(y),int)
        for fold,fit,cal,test in splits(g,runs,holdout_run):
            if len(np.unique(y[fit]))<2:raise ValueError("single-class outer fitting partition")
            visits[test]+=1
            out["prior"][test]=y[fit].mean()
            row={"fold":fold,"heldout_run":int(runs[test[0]]) if holdout_run else None,
                 "fit_participants":len(set(g[fit])),"test_participants":len(set(g[test])),
                 "reserved_participants":len(set(g[cal])),"selected":{}}
            for r,Z in views.items():
                for kind in CLASSIFIERS:
                    name=r+"_"+kind
                    out[name][test],row["selected"][name]=fit_predict(Z,y,g,fit,test,kind)
            audit.append(row)
        if not np.all(visits==1):raise ValueError("invalid OOF coverage")
        for name,p in out.items():
            if not np.isfinite(p).all():raise ValueError("missing OOF prediction")
            results[task+"/"+name]=metrics(y,p)
        selection[task]=audit
        # Compare each fixed candidate with matched classifier on spectral features;
        # also test combined candidate against prior. No post-test winner selection.
        pairs=[(r+"_"+kind,"spectral_"+kind) for r in REPRESENTATIONS[1:] for kind in CLASSIFIERS]
        pairs.extend([("spectral_rbf","spectral_linear"),("combined_rbf","combined_linear"),
                      ("combined_linear","prior"),("combined_rbf","prior")])
        for candidate,reference in pairs:
            diffs=[]
            for s in sorted(set(g)):
                mask=g==s
                diffs.append(float(np.mean((out[reference][mask]-y[mask])**2-(out[candidate][mask]-y[mask])**2)))
            summary=paired_summary(diffs)
            if len(diffs)<=20:summary["exact_sign_flip_p"]=exact_sign_flip(diffs)
            contrasts.append({"task":task,"candidate":candidate,"reference":reference,**summary})
    for row,p in zip(contrasts,holm([r.get("exact_sign_flip_p",r["p_value"]) for r in contrasts])):
        row["holm_exact_p"]=p
    return {"results":results,"contrasts":contrasts,"selection":selection,"cells":2*len(names),
            "protocol":"subject_and_run_index_disjoint" if holdout_run else "subject_disjoint"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    start=perf_counter()
    with tempfile.TemporaryDirectory() as tmp:X,y,g,r,sources=collect(tmp,representation=extract)
    if len(sources)!=94 or len(g)!=1674 or len(set(g))!=19:raise ValueError("incomplete cohort")
    result={"evidence":"exploratory_expanded_same_cohort","dataset_doi":DOI,"metadata_commit":RELEASE,
            "participants":len(set(g)),"trials":len(g),"recordings":93,"sources":sources,
            "feature_counts":{k:v.shape[1] for k,v in representations(X).items()},
            "covariance_available_trials":int(np.isfinite(X[:,134:134+N_COV]).all(axis=1).sum()),
            "subject_disjoint":evaluate(X,y,g,r),"subject_and_run_disjoint":evaluate(X,y,g,r,True),
            "elapsed_seconds":perf_counter()-start}
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"aggregate.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:result[k] for k in ("participants","trials","feature_counts","covariance_available_trials","elapsed_seconds")}),flush=True)
if __name__=="__main__":main()

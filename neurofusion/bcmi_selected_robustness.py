"""Nested representation selection and frozen calibration under channel loss.
Same BCMI development cohort, not a confirmation or new participant sample.
"""
import argparse
import json
import tempfile
from pathlib import Path
from time import perf_counter
import numpy as np

from neurofusion.bcmi_full_runs import collect,splits
from neurofusion.bcmi_pilot import EEG,DOI,RELEASE
from neurofusion.representation import extract_eeg,N_TEMP
from neurofusion.masked_covariance import covariance_blocks,embed_covariance
from neurofusion.bcmi_representation import representations,model,fit_predict,REPRESENTATIONS,CLASSIFIERS
from neurofusion.robustness import scenarios
from neurofusion.uncertainty import fit_calibrator,calibrated,choose_threshold,select
from neurofusion.baselines import metrics
from neurofusion.statistics import paired_summary,holm
from neurofusion.exact_inference import exact_sign_flip
from neurofusion.selective import compare

FIXED=("spectral_linear","combined_linear","combined_rbf")
METHODS=("prior",*FIXED,"nested_selected","nested_selected_calibrated")


def extract(reader,channels,start,original):
    eeg=np.stack([reader.readSignal(channels[n],start,18000) for n in EEG])
    _,temp=extract_eeg(eeg)
    c=covariance_blocks(eeg)
    return np.r_[original,temp,c.ravel()]


def mask_for(n,case,fold):
    eeg=np.ones((n,32),bool);per=np.ones((n,2),bool)
    if case.kind in ("eeg_dropout","peripheral_dropout"):
        m=eeg if case.kind=="eeg_dropout" else per
        family=1 if case.kind=="eeg_dropout" else 2
        rng=np.random.default_rng(np.random.SeedSequence([42,fold,family,case.repeat]))
        m[:]=rng.random(m.shape)>=case.level
    elif case.kind in ("eeg_loss","peripheral_loss","all_loss"):
        if case.kind!="peripheral_loss":eeg[:]=False
        if case.kind!="eeg_loss":per[:]=False
    elif case.kind!="clean":raise ValueError("unsupported corruption")
    return eeg,per


def project(X,case,fold):
    if X.ndim!=2 or X.shape[1]!=134+N_TEMP+2048:
        raise ValueError("invalid representation cache")
    eeg,per=mask_for(len(X),case,fold)
    raw=X[:,:134].copy()
    raw[:,:128]=np.where(np.repeat(eeg,4,axis=1),raw[:,:128],np.nan)
    raw[:,128:]=np.where(np.repeat(per,3,axis=1),raw[:,128:],np.nan)
    temp=X[:,134:134+N_TEMP].copy().reshape(len(X),3,32,4)
    temp=np.where(eeg[:,None,:,None],temp,np.nan).reshape(len(X),N_TEMP)
    c=X[:,134+N_TEMP:].reshape(len(X),2,32,32)
    cov=np.array([np.concatenate([embed_covariance(block,mask) for block in row]) for row,mask in zip(c,eeg)])
    return representations(np.column_stack((raw,cov,temp)))


def probabilities(learner,Z,prior):
    available=np.isfinite(Z).any(axis=1)
    p=np.full(len(Z),prior)
    if available.any():p[available]=learner.predict_proba(Z[available])[:,1]
    return p,available


def summary(y,v):
    p,a,s=v.T;a=a.astype(bool);s=s.astype(bool)
    return {**metrics(y,p),"availability":float(a.mean()),"coverage":float(s.mean()),
            "selective_risk":float(((p[s]>=.5)!=y[s]).mean()) if s.any() else None}


def evaluate(X,ratings,g,runs,holdout_run=False):
    cases=[s for s in scenarios() if s.kind not in ("gaussian","shift")]
    clean=cases[0]
    if clean.kind!="clean":raise ValueError("unexpected scenario order")
    Z=project(X,clean,0)
    names=[r+"_"+m for r in REPRESENTATIONS for m in CLASSIFIERS]
    results,contrasts,selection={},[],{}
    for t,task in enumerate(("valence","arousal")):
        y=(ratings[:,t]>4.5).astype(int)
        out={(c.name,m):np.full((len(y),3),np.nan) for c in cases for m in METHODS}
        visits=np.zeros(len(y),int);audits=[]
        for fold,fit,cal,test in splits(g,runs,holdout_run):
            visits[test]+=1;prior=float(y[fit].mean())
            # Fit and rank all candidates using only inner fitting-subject OOF scores.
            candidates={}
            for name in names:
                r,kind=name.rsplit("_",1)
                _,info=fit_predict(Z[r],y,g,fit,cal,kind)
                candidates[name]=info
            winner=min(names,key=lambda n:min(candidates[n]["inner_brier"]))
            active={n:n for n in FIXED};active["nested_selected"]=winner
            learners={}
            gates={}
            for name in set(active.values()):
                r,kind=name.rsplit("_",1)
                learner=model(kind,candidates[name]["C"],Z[r].shape[1]).fit(Z[r][fit],y[fit])
                learners[name]=learner
                p,a=probabilities(learner,Z[r][cal],prior)
                threshold=choose_threshold(p,a)
                calibrator,info=fit_calibrator(p,y[cal],a)
                cp=calibrated(calibrator,p,a)
                gates[name]=(threshold,calibrator,choose_threshold(cp,a),info)
            audits.append({"fold":fold,"heldout_run":int(runs[test[0]]) if holdout_run else None,
                "selected":winner,"inner_candidates":candidates,"selected_calibration":gates[winner][3]})
            for case in cases:
                views=project(X[test],case,fold)
                out[case.name,"prior"][test]=[prior,0,0]
                for label,name in active.items():
                    r=name.rsplit("_",1)[0]
                    p,a=probabilities(learners[name],views[r],prior)
                    threshold,calibrator,cth,_=gates[name]
                    out[case.name,label][test]=np.column_stack((p,a,select(p,a,threshold)))
                    if label=="nested_selected":
                        cp=calibrated(calibrator,p,a)
                        out[case.name,"nested_selected_calibrated"][test]=np.column_stack((cp,a,select(cp,a,cth)))
        if not np.all(visits==1):raise ValueError("incomplete or duplicate OOF")
        for (case,m),v in out.items():
            if not np.isfinite(v).all():raise ValueError("incomplete predictions")
            results[task+"/"+case+"/"+m]=summary(y,v)
        selection[task]=audits
        results[task+"/matched_coverage"]={}
        for case in cases:
            a=out[case.name,"nested_selected_calibrated"]
            b=out[case.name,"nested_selected"]
            results[task+"/matched_coverage"][case.name]=compare(y,(a[:,0],a[:,1].astype(bool)),(b[:,0],b[:,1].astype(bool)))
        for candidate,reference in (("combined_linear","spectral_linear"),("nested_selected","spectral_linear"),
                ("nested_selected_calibrated","nested_selected"),("nested_selected_calibrated","prior")):
            for family in ("clean","dropout"):
                chosen=[s.name for s in cases if (s.kind=="clean" if family=="clean" else s.kind in ("eeg_dropout","peripheral_dropout"))]
                diffs=[]
                for subject in sorted(set(g)):
                    keep=g==subject
                    diffs.append(float(np.mean([np.mean((out[s,reference][keep,0]-y[keep])**2-(out[s,candidate][keep,0]-y[keep])**2) for s in chosen])))
                stats=paired_summary(diffs);stats["exact_sign_flip_p"]=exact_sign_flip(diffs)
                contrasts.append({"task":task,"candidate":candidate,"reference":reference,"family":family,**stats})
    for row,p in zip(contrasts,holm([r["exact_sign_flip_p"] for r in contrasts])):
        row["holm_exact_p"]=p
    return {"results":results,"contrasts":contrasts,"selection":selection,"cells":2*len(cases)*len(METHODS),
        "protocol":"subject_and_run_index_disjoint" if holdout_run else "subject_disjoint"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();start=perf_counter()
    with tempfile.TemporaryDirectory() as tmp:X,y,g,r,sources=collect(tmp,representation=extract)
    if len(sources)!=94 or len(g)!=1674 or len(set(g))!=19:raise ValueError("incomplete cohort")
    result={"evidence":"exploratory_nested_selection_same_cohort","dataset_doi":DOI,"metadata_commit":RELEASE,
        "participants":len(set(g)),"trials":len(g),"recordings":93,"sources":sources,
        "subject_disjoint":evaluate(X,y,g,r),"subject_and_run_disjoint":evaluate(X,y,g,r,True),
        "elapsed_seconds":perf_counter()-start}
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"aggregate.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:result[k] for k in ("participants","trials","elapsed_seconds")}),flush=True)
if __name__=="__main__":main()

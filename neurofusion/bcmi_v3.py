"""Actual raw-signal feature experiment, BCMI development cohort only.

Compare original and enhanced features under identical split and channel masks.
No external dataset outcome is used to tune this exploratory follow-up.
"""
import argparse
import csv
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pyedflib
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler,FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold

from neurofusion.bcmi_pilot import (META,DATA,EEG,PERIPH,DOI,RELEASE,fetch,
    normalize_edf_date,extract_window)
from neurofusion.physiology import eeg_features,ecg_features,eda_features,asymmetry
from neurofusion.adaptive_v2 import relative,perturb,scale,quality,views,clipped
from neurofusion.robustness import Scenario,scenarios
from neurofusion.uncertainty import partition
from neurofusion.fusion import learn_reliability,fuse
from neurofusion.baselines import metrics
from neurofusion.statistics import paired_summary,holm
from neurofusion.selective import compare

PAIRS=tuple((EEG.index(a),EEG.index(b)) for a,b in (
    ("FP1","FP2"),("F7","F8"),("F3","F4"),("FT9","FT10"),("FC5","FC6"),("FC1","FC2"),
    ("T7","T8"),("C3","C4"),("TP9","TP10"),("CP5","CP6"),("CP1","CP2"),("P7","P8"),
    ("P3","P4"),("O1","O2")))
METHODS=("prior","original_equal","original_ramf","physiology_equal","physiology_ramf",
         "asymmetry_equal","asymmetry_ramf")


def collect(directory):
    raw,enhanced,ratings,groups,sources=[],[],[],[],[]
    for person in range(1,20):
        sub=f"sub-{person:02d}"
        stem=sub+"/eeg/"+sub+"_task-run1"
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            tmp=Path(tmp)
            events,metadata,edf=(tmp/n for n in ("events.tsv","channels.tsv","recording.edf"))
            eh,_=fetch(META+stem+"_events.tsv",events,100000)
            ch,_=fetch(META+stem+"_channels.tsv",metadata,100000)
            dh,size=fetch(DATA+stem+"_eeg.edf",edf)
            with metadata.open(newline="") as f:
                names={r["name"] for r in csv.DictReader(f,delimiter="\t")}
            if not set((*EEG,*PERIPH,"VA1","VA2")).issubset(names):
                raise ValueError("missing channel metadata")
            with events.open(newline="") as f:
                starts=sorted({float(r["onset"]) for r in csv.DictReader(f,delimiter="\t") if 1<=int(r["trial_type"])<=9})
            if len(starts)!=18:raise ValueError("unexpected trial count")
            repairs=normalize_edf_date(edf)
            reader=pyedflib.EdfReader(str(edf))
            try:
                labels=[s.strip().upper() for s in reader.getSignalLabels()]
                if len(labels)!=len(set(labels)):raise ValueError("duplicate signal names")
                channels={name:labels.index(name.upper()) for name in (*EEG,*PERIPH,"VA1","VA2")}
                for onset in starts:
                    start=round((onset+1)*1000)
                    x,y=extract_window(reader,channels,start)
                    v=[]
                    for name in (*EEG,*PERIPH):
                        i=channels[name]
                        if reader.getSampleFrequency(i)!=1000:raise ValueError("unexpected rate")
                        signal=reader.readSignal(i,start,18000)
                        if len(signal)!=18000:raise ValueError("incomplete trial")
                        f=eeg_features(signal,1000) if name in EEG else (ecg_features(signal,1000) if name=="ECG" else eda_features(signal,1000))
                        v.extend(f)
                    raw.append(x);enhanced.append(v);ratings.append(y);groups.append(sub)
            finally:reader.close()
            sources.append({"participant":sub,"edf_sha256":dh,"events_sha256":eh,"channels_sha256":ch,"bytes":size,"normalized_edf_metadata_fields":repairs})
        print("Extracted original and physiological features:",sub,flush=True)
    return np.array(raw),np.array(enhanced),np.array(ratings),np.array(groups),sources


def design(X,m,with_pairs):
    Z=relative(X,32,2)
    if m==0:
        eeg=Z[:,:128]
        return np.column_stack((eeg,asymmetry(eeg,PAIRS))) if with_pairs else eeg
    return Z[:,128:]


def fit(X,y,with_pairs,seed):
    # Identical regularization and augmentation across feature representations.
    sd=scale(X)
    cases=[Scenario(k,l) for k in ("eeg_dropout","peripheral_dropout") for l in (.25,.5,.75)]
    cases += [Scenario("gaussian",.25),Scenario("gaussian",.5)]
    aug=np.concatenate([X,*[perturb(X,sd,c,32,2,seed+10000,0) for c in cases]])
    yy=np.tile(y,len(cases)+1)
    q=quality(aug,32,2)
    models=[]
    for m in range(2):
        keep=q[:,m]>0
        if len(np.unique(yy[keep]))<2:
            models.append(None)
            continue
        model=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),
            RobustScaler(),FunctionTransformer(clipped),
            LogisticRegression(C=.03/9,max_iter=2000,random_state=seed))
        model.fit(design(aug,m,with_pairs)[keep],yy[keep])
        models.append(model)
    return models,float(y.mean())


def predict(models,prior,X,with_pairs):
    q=quality(X,32,2)
    p=np.full((len(X),2),prior)
    for m,model in enumerate(models):
        if model is None:q[:,m]=0;continue
        keep=q[:,m]>0
        if keep.any():p[keep,m]=model.predict_proba(design(X,m,with_pairs)[keep])[:,1]
    return p,q


def reliability(X,y,g,with_pairs,seed):
    ps,qs,ys=[],[],[]
    for inner,(a,b) in enumerate(GroupKFold(n_splits=4).split(X,y,g)):
        model,pr=fit(X[a],y[a],with_pairs,seed+inner)
        validation=[X[b]]
        sd=scale(X[a])
        validation.extend(perturb(X[b],sd,Scenario(k,l),32,2,seed+20000,inner)
            for k in ("eeg_dropout","peripheral_dropout") for l in (.25,.5,.75))
        for matrix in validation:
            p,q=predict(model,pr,matrix,with_pairs)
            ps.append(p);qs.append(q);ys.append(y[b])
    return learn_reliability(np.concatenate(ps),np.concatenate(qs),np.concatenate(ys))


def evaluate(raw,enhanced,ratings,g):
    if raw.shape!=enhanced.shape or raw.shape!=(len(g),134) or ratings.shape!=(len(g),2):
        raise ValueError("feature pairing mismatch")
    subjects=np.array(sorted(set(g)));np.random.default_rng(42).shuffle(subjects)
    foldmap={s:i%5 for i,s in enumerate(subjects)}
    folds=np.array([foldmap[s] for s in g])
    # Channel dropout is paired exactly; feature noise differs in meaning across
    # representations, so only clean and channel-loss scenarios are compared.
    cases=[c for c in scenarios() if c.kind not in ("gaussian","shift")]
    results,contrasts={},[]
    for ti,task in enumerate(("valence","arousal")):
        y=(ratings[:,ti]>4.5).astype(int)
        out={(c.name,m):np.full((len(g),2),np.nan) for c in cases for m in METHODS}
        audits=[]
        for fold in range(5):
            train=np.flatnonzero(folds!=fold);test=np.flatnonzero(folds==fold)
            fit_ids,cal=partition(g,train,42+fold,4)
            if set(g[fit_ids])&set(g[test]) or set(g[cal])&set(g[test]) or set(g[fit_ids])&set(g[cal]):
                raise ValueError("participant leakage")
            prior=float(y[fit_ids].mean())
            if len(np.unique(y[fit_ids]))<2:raise ValueError("single-class fitting partition")
            for c in cases:out[c.name,"prior"][test]=[prior,0]
            for prefix,X,pairs in (("original",raw,False),("physiology",enhanced,False),("asymmetry",enhanced,True)):
                rel=reliability(X[fit_ids],y[fit_ids],g[fit_ids],pairs,42)
                models,pr=fit(X[fit_ids],y[fit_ids],pairs,42)
                matrix=np.concatenate([perturb(X[test],scale(X[fit_ids]),c,32,2,42,fold) for c in cases])
                p,q=predict(models,pr,matrix,pairs)
                for method in ("equal","ramf"):
                    v,_,a=fuse(p,q,rel,pr,method)
                    for j,c in enumerate(cases):
                        block=slice(j*len(test),(j+1)*len(test))
                        out[c.name,prefix+"_"+method][test]=np.column_stack((v[block],a[block]))
            audits.append({"fold":fold,"fit_groups":len(set(g[fit_ids])),"heldout_calibration_groups":len(set(g[cal])),"test_groups":len(set(g[test]))})
        for (case,m),v in out.items():
            if not np.isfinite(v).all():raise ValueError("missing prediction")
            results[task+"/"+case+"/"+m]={**metrics(y,v[:,0]),"availability":float(v[:,1].mean())}
        results[task+"/folds"]=audits
        for candidate,reference in (("physiology_equal","original_equal"),("asymmetry_equal","physiology_equal"),
                                    ("asymmetry_ramf","asymmetry_equal"),("asymmetry_ramf","prior")):
            for family in ("clean","dropout"):
                names=[c.name for c in cases if (c.kind=="clean" if family=="clean" else c.kind in ("eeg_dropout","peripheral_dropout"))]
                diffs=[]
                for subject in sorted(set(g)):
                    keep=g==subject
                    diffs.append(float(np.mean([np.mean((out[s,reference][keep,0]-y[keep])**2-(out[s,candidate][keep,0]-y[keep])**2) for s in names])))
                contrasts.append({"task":task,"candidate":candidate,"reference":reference,"family":family,**paired_summary(diffs)})
    for r,p in zip(contrasts,holm([r["p_value"] for r in contrasts])):r["holm_p"]=p
    return {"results":results,"contrasts":contrasts,"cells":2*len(cases)*len(METHODS),
        "scenario_count":len(cases),"feature_availability":{"original":quality(raw,32,2).mean(axis=0).tolist(),
        "enhanced":quality(enhanced,32,2).mean(axis=0).tolist(),
        "ecg_valid_trials":int(np.isfinite(enhanced[:,131:134]).all(axis=1).sum()),
        "gsr_valid_trials":int(np.isfinite(enhanced[:,128:131]).all(axis=1).sum())}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    start=perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        raw,enh,y,g,sources=collect(tmp)
    r=evaluate(raw,enh,y,g)
    r.update(dataset_doi=DOI,metadata_commit=RELEASE,evidence="exploratory_development_cohort",
             participants=len(set(g)),trials=len(g),sources=sources,elapsed_seconds=perf_counter()-start)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"aggregate.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:r[k] for k in ("participants","trials","cells","feature_availability")}),flush=True)
if __name__=="__main__":main()

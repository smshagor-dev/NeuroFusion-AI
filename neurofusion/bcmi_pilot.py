"""Exploratory real-data replication on public BCMI calibration run 1.

Distinct from DEAP: 32 EEG + ECG/GSR, 18-second windows, reported 0–9
ratings. Only aggregate outputs are written; never use target stimulus labels.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
import urllib.request
from pathlib import Path
from time import perf_counter

import numpy as np
import pyedflib
from scipy.signal import welch
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from neurofusion.exact_inference import exact_sign_flip

from neurofusion.baselines import make_model, metrics
from neurofusion.fusion import learn_reliability, fuse
from neurofusion.uncertainty import partition, fit_calibrator, calibrated, choose_threshold, select
from neurofusion.selective import compare
from neurofusion.robustness import scenarios
from neurofusion.statistics import paired_summary, holm

RELEASE="e171dcd1ccfde6fd341f0d8c096703f7e65106b0"
DOI="10.18112/openneuro.ds002722.v1.0.1"
META="https://raw.githubusercontent.com/OpenNeuroDatasets/ds002722/"+RELEASE+"/"
DATA="https://s3.amazonaws.com/openneuro.org/ds002722/"
EEG=("FP1","FPz","FP2","F7","F3","Fz","F4","F8","FT9","FC5","FC1","FC2","FC6","FT10","T7","C3","Cz","C4","T8","TP9","CP5","CP1","CP2","CP6","TP10","P7","P3","Pz","P4","P8","O1","O2")
PERIPH=("GSR","ECG")
VIEWS=(slice(0,128),slice(128,134))
METHODS=("equal_raw","quality_raw","global_reliability_raw","ramf_raw","equal_calibrated","ramf_calibrated")
BANDS=((4,8),(8,13),(13,30),(30,45))


def fetch(url, path, limit=200_000_000):
    h=hashlib.sha256()
    total=0
    req=urllib.request.Request(url,headers={"User-Agent":"NeuroFusion-research/0.1"})
    with urllib.request.urlopen(req,timeout=60) as response, path.open("xb") as out:
        while chunk:=response.read(1024*1024):
            total+=len(chunk)
            if total>limit:
                raise ValueError("download exceeds size limit")
            h.update(chunk)
            out.write(chunk)
    return h.hexdigest(),total


def normalize_edf_date(path):
    """Repair only invalid fixed-width EDF date/time fields in a temporary copy.

    Source digest is taken before this step; sample payload is untouched.
    An anonymized placeholder is used only when the field is not a valid date/time.
    """
    from datetime import datetime
    with path.open("r+b") as f:
        header=f.read(256)
        if len(header)!=256 or header[:8]!=b"0       ":
            raise ValueError("not a conventional EDF header")
        changed=[]
        for start,end,pattern,replacement,field in (
            (168,176,"%d.%m.%y",b"01.01.85","start_date"),
            (176,184,"%H.%M.%S",b"00.00.00","start_time")):
            raw=header[start:end]
            try:
                value=raw.decode("ascii")
                if not re.fullmatch(r"\d{2}\.\d{2}\.\d{2}",value):
                    raise ValueError("invalid fixed-width field")
                datetime.strptime(value,pattern)
            except (UnicodeError,ValueError):
                f.seek(start)
                f.write(replacement)
                changed.append(field)
    return changed


def extract_window(reader, channels, start, seconds=18):
    values=[]
    ratings=[]
    for name in (*EEG,*PERIPH,"VA1","VA2"):
        i=channels[name]
        fs=reader.getSampleFrequency(i)
        if fs!=1000:
            raise ValueError("unexpected sampling frequency")
        n=int(seconds*fs)
        if start+n>reader.getNSamples()[i]:
            raise ValueError("window extends beyond recording")
        x=reader.readSignal(i,start,n)
        if name in ("VA1","VA2"):
            if not np.isfinite(x).all() or np.any((x<-.01)|(x>9.01)):
                raise ValueError("reported rating outside documented physical 0–9 scale")
            ratings.append(float(np.clip(x,0,9).mean()))
            continue
        width=4 if name in EEG else 3
        if not np.isfinite(x).all() or np.mean(np.diff(x)==0)>=.99:
            values.extend([np.nan]*width)
        elif name in EEG:
            f,p=welch(x,fs=fs,nperseg=2000,noverlap=1000,detrend="constant")
            values.extend(np.log(max(float(p[(f>=lo)&(f<hi)].sum()*(f[1]-f[0])),1e-20)) for lo,hi in BANDS)
        else:
            values.extend([float(x.mean()),float(x.std()),float(np.abs(np.diff(x)).mean())])
    return np.asarray(values),ratings


def collect(directory):
    directory=Path(directory)
    X,Y,G,T=[],[],[],[]
    sources=[]
    for person in range(1,20):
        sub=f"sub-{person:02d}"
        stem=sub+"/eeg/"+sub+"_task-run1"
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            tmp=Path(tmp)
            events=tmp/"events.tsv"
            metadata=tmp/"channels.tsv"
            edf=tmp/"recording.edf"
            ehash,_=fetch(META+stem+"_events.tsv",events,100_000)
            chash,_=fetch(META+stem+"_channels.tsv",metadata,100_000)
            dhash,size=fetch(DATA+stem+"_eeg.edf",edf)
            with metadata.open(newline="") as handle:
                desc={r["name"]:r for r in csv.DictReader(handle,delimiter="\t")}
            for name in (*EEG,*PERIPH,"VA1","VA2"):
                if name not in desc:
                    raise ValueError("missing source channel "+name)
            with events.open(newline="") as handle:
                rows=list(csv.DictReader(handle,delimiter="\t"))
            starts=sorted({float(r["onset"]) for r in rows if 1<=int(r["trial_type"])<=9})
            if len(starts)!=18:
                raise ValueError(f"{sub}: expected 18 trial onsets, got {len(starts)}")
            normalized_fields=normalize_edf_date(edf)
            if normalized_fields:
                print(f"{sub}: normalized invalid EDF metadata fields {normalized_fields}",flush=True)
            reader=pyedflib.EdfReader(str(edf))
            try:
                labels=[s.strip().upper() for s in reader.getSignalLabels()]
                if len(labels)!=len(set(labels)):
                    raise ValueError("duplicate EDF channel labels")
                channels={name:labels.index(name.upper()) for name in (*EEG,*PERIPH,"VA1","VA2")}
                for index,onset in enumerate(starts):
                    x,y=extract_window(reader,channels,round((onset+1)*1000))
                    X.append(x);Y.append(y);G.append(sub);T.append(index+1)
            finally:
                reader.close()
            sources.append({"participant":sub,"edf_sha256":dhash,"bytes":size,"events_sha256":ehash,"channels_sha256":chash,"normalized_edf_metadata_fields":normalized_fields})
        print(f"Extracted {sub}: {len(starts)} trials",flush=True)
    return np.array(X),np.array(Y),np.array(G),np.array(T),sources


def quality(X):
    return np.column_stack([np.isfinite(X[:,v]).mean(axis=1) for v in VIEWS])


def expert(X,y,train,test,seed):
    q=quality(X)
    prior=float(y[train].mean())
    p=np.full((len(test),2),prior)
    for m,view in enumerate(VIEWS):
        usable=train[q[train,m]>0]
        valid=q[test,m]>0
        if len(np.unique(y[usable]))!=2:
            q[test,m]=0
        elif valid.any():
            model=make_model("lr",1.0,seed).fit(X[usable,view],y[usable])
            p[valid,m]=model.predict_proba(X[test[valid],view])[:,1]
    return p,q[test]


def perturb(X,scale,s,fold):
    out=X.copy()
    codes={"eeg_dropout":1,"peripheral_dropout":2,"gaussian":3}
    if s.kind in codes:
        rng=np.random.default_rng(np.random.SeedSequence([42,fold,codes[s.kind],s.repeat]))
    if s.kind in ("eeg_dropout","peripheral_dropout"):
        n,width,offset=(32,4,0) if s.kind=="eeg_dropout" else (2,3,128)
        mask=np.repeat(rng.random((len(X),n))<s.level,width,axis=1)
        out[:,offset:offset+n*width]=np.where(mask,np.nan,out[:,offset:offset+n*width])
    elif s.kind=="gaussian":
        out+=s.level*rng.standard_normal(X.shape)*scale
    elif s.kind=="shift":
        out+=s.level*scale
    elif s.kind in ("eeg_loss","peripheral_loss","all_loss"):
        out[:,{"eeg_loss":VIEWS[0],"peripheral_loss":VIEWS[1],"all_loss":slice(None)}[s.kind]]=np.nan
    return out


def evaluate(X,ratings,groups,repeats=3,exclude_midpoint=False):
    if X.shape!=(len(groups),134) or ratings.shape!=(len(groups),2):
        raise ValueError("invalid BCMI feature or target shape")
    subjects=np.array(sorted(set(groups)))
    rng=np.random.default_rng(42);rng.shuffle(subjects)
    foldmap={g:i%5 for i,g in enumerate(subjects)}
    folds=np.array([foldmap[g] for g in groups])
    cases=scenarios(repeats)
    summaries={}
    contrasts=[]
    for ti,task in enumerate(("valence","arousal")):
        eligible=np.flatnonzero(ratings[:,ti]!=4.5) if exclude_midpoint else np.arange(len(X))
        y=(ratings[:,ti]>4.5).astype(int)
        out={(s.name,m):np.full((len(X),3),np.nan) for s in cases for m in METHODS}
        audit=[]
        # Exploratory clean-data controls, evaluated on exactly the same fit/test partitions.
        controls={m:np.full(len(X),np.nan) for m in ("fit_prevalence","eeg_lr","peripheral_lr","early_hist_gradient_boosting")}
        for fold in range(5):
            train=eligible[folds[eligible]!=fold];test=eligible[folds[eligible]==fold]
            if not len(test):
                continue
            fit,cal=partition(groups,train,42+fold,4)
            if set(groups[fit])&set(groups[cal]) or set(groups[fit])&set(groups[test]) or set(groups[cal])&set(groups[test]):
                raise ValueError("participant leakage")
            oof=np.full((len(fit),2),np.nan);oq=oof.copy()
            for a,b in GroupKFold(n_splits=4).split(X[fit],y[fit],groups[fit]):
                oof[b],oq[b]=expert(X,y,fit[a],fit[b],42)
            rel=learn_reliability(oof,oq,y[fit])
            prior=float(y[fit].mean())
            controls["fit_prevalence"][test]=prior
            clean_p,_=expert(X,y,fit,test,42)
            controls["eeg_lr"][test]=clean_p[:,0]
            controls["peripheral_lr"][test]=clean_p[:,1]
            # Fixed settings, no test-guided tuning; independent tree-based comparator.
            tree=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,
                min_samples_leaf=15,l2_regularization=1.0,early_stopping=False,random_state=42)
            tree.fit(X[fit],y[fit])
            pred=tree.predict_proba(X[test])[:,1]
            controls["early_hist_gradient_boosting"][test]=np.where(np.isfinite(X[test]).any(axis=1),pred,prior)
            scale=np.array([np.std(v[np.isfinite(v)]) if np.isfinite(v).any() else 0 for v in X[fit].T])
            matrix=np.concatenate([X[fit],X[cal],*[perturb(X[test],scale,s,fold) for s in cases]])
            labels=np.zeros(len(matrix),int);labels[:len(fit)]=y[fit]
            p,q=expert(matrix,labels,np.arange(len(fit)),np.arange(len(fit),len(matrix)),42)
            k,b=len(cal),len(test)
            for method in ("equal","quality","global_reliability","ramf"):
                raw,w,a=fuse(p,q,rel,prior,method)
                variants=[(method+"_raw",raw)]
                if method in ("equal","ramf"):
                    model,info=fit_calibrator(raw[:k],y[cal],a[:k])
                    variants.append((method+"_calibrated",calibrated(model,raw,a)))
                    audit.append({"fold":fold,"method":method,"calibrator":info})
                for name,prob in variants:
                    threshold=choose_threshold(prob[:k],a[:k])
                    for j,s in enumerate(cases):
                        block=slice(k+j*b,k+(j+1)*b)
                        out[s.name,name][test]=np.column_stack((prob[block],a[block],select(prob[block],a[block],threshold)))
        for (case,m),v in out.items():
            p,a,s=v[eligible].T
            if not np.isfinite(p).all():
                raise ValueError("missing OOF predictions")
            a=a.astype(bool);s=s.astype(bool)
            summaries[task+"/"+case+"/"+m]={**metrics(y[eligible],p),"availability":float(a.mean()),"coverage":float(s.mean()),
                "selective_risk":float(((p[s]>=.5)!=y[eligible][s]).mean()) if s.any() else None}
        matched={}
        for scenario in cases:
            a=out[scenario.name,"ramf_calibrated"][eligible]
            b=out[scenario.name,"equal_calibrated"][eligible]
            matched[scenario.name]=compare(y[eligible],(a[:,0],a[:,1].astype(bool)),(b[:,0],b[:,1].astype(bool)))
        summaries[task+"/matched_coverage"]=matched
        summaries[task+"/clean_controls"]={m:metrics(y[eligible],v[eligible]) for m,v in controls.items()}
        summaries[task+"/cohort"]={"trials":len(eligible),"participants":len(set(groups[eligible])),
            "high_count":int(y[eligible].sum()),"calibration":audit,
            "exact_midpoint_trials_full_cohort":int((ratings[:,ti]==4.5).sum()),
            "participants_all_midpoint":sum(bool(np.all(ratings[groups==g,ti]==4.5)) for g in set(groups))}
        dropout=[s.name for s in cases if s.kind in ("eeg_dropout","peripheral_dropout")]
        for reference in ("equal_raw","quality_raw","global_reliability_raw"):
            differences=[]
            for g in sorted(set(groups[eligible])):
                keep=eligible[groups[eligible]==g]
                differences.append(float(np.mean([np.mean((out[s,reference][keep,0]-y[keep])**2-(out[s,"ramf_raw"][keep,0]-y[keep])**2) for s in dropout])))
            contrasts.append({"task":task,"reference":reference,"endpoint":"dropout_brier_improvement",**paired_summary(differences),
                              "exact_sign_flip_p":exact_sign_flip(differences)})
    for r,p in zip(contrasts,holm([r["p_value"] for r in contrasts])):
        r["holm_p"]=p
    for r,p in zip(contrasts,holm([r["exact_sign_flip_p"] for r in contrasts])):
        r["exact_holm_p"]=p
    return {"results":summaries,"exploratory_contrasts":contrasts}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        X,ratings,g,t,sources=collect(tmp)
    primary=evaluate(X,ratings,g)
    sensitivity=evaluate(X,ratings,g,exclude_midpoint=True)
    report={"schema_version":1,"dataset_doi":DOI,"metadata_commit":RELEASE,"evidence":"exploratory_public_dataset",
            "scope":"calibration run 1 only; not DEAP or independent confirmation of DEAP",
            "participants":len(set(g)),"trials":len(g),"feature_count":134,"rating_threshold":4.5,
            "elapsed_seconds":perf_counter()-start,"sources":sources,
            "primary":primary,"midpoint_excluded":sensitivity}
    (args.output/"aggregate.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:report[k] for k in ("participants","trials","elapsed_seconds","evidence")}),flush=True)


if __name__=="__main__":
    main()

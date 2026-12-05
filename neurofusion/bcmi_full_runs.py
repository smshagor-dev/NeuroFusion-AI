"""Frozen RAMF comparisons on all available BCMI calibration runs.
Within-cohort expansion, not independent participant or new-session validation.
"""
import argparse
import csv
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pyedflib

from neurofusion.bcmi_pilot import META,DATA,EEG,PERIPH,DOI,RELEASE,fetch,normalize_edf_date,extract_window
from neurofusion.adaptive_v2 import fit_experts,predict_experts,crossfit,scale,perturb,relative
from neurofusion.robustness import scenarios
from neurofusion.uncertainty import partition
from neurofusion.fusion import fuse
from neurofusion.baselines import metrics
from neurofusion.statistics import paired_summary,holm

# Pinned release tree has 94 of the nominal 95 pairs; never infer a missing run.
RECORDINGS=tuple((person,run) for person in range(1,20) for run in range(1,6)
                 if (person,run)!=(6,5))
METHODS=("prior","equal","quality","global_reliability","ramf","augmented_equal","augmented_ramf")
# Identified before any expanded-cohort model outcomes, from pinned events.tsv.
KNOWN_INVALID=(17,2)


def trial_starts(rows):
    starts=[float(r["onset"]) for r in rows if 1<=int(r["trial_type"])<=9]
    if len(starts)!=18 or len(set(starts))!=18 or not np.isfinite(starts).all() or min(starts)<=0:
        raise ValueError("expected 18 unique positive trial onsets")
    starts=sorted(starts)
    if min(np.diff(starts))<21:
        raise ValueError("overlapping annotated trial windows")
    return starts


def collect(directory, representation=None):
    X,Y,G,R,sources=[],[],[],[],[]
    for person,run in RECORDINGS:
        sub=f"sub-{person:02d}"
        stem=sub+"/eeg/"+sub+f"_task-run{run}"
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            tmp=Path(tmp)
            events,metadata,edf=(tmp/n for n in ("events.tsv","channels.tsv","recording.edf"))
            eh,_=fetch(META+stem+"_events.tsv",events,100000)
            ch,_=fetch(META+stem+"_channels.tsv",metadata,100000)
            dh,size=fetch(DATA+stem+"_eeg.edf",edf)
            with metadata.open(newline="") as f:
                names={r["name"] for r in csv.DictReader(f,delimiter="\t")}
            if not set((*EEG,*PERIPH,"VA1","VA2")).issubset(names):
                raise ValueError(f"{sub}/{run}: missing channel metadata")
            with events.open(newline="") as f:
                rows=list(csv.DictReader(f,delimiter="\t"))
            if (person,run)==KNOWN_INVALID:
                observed=[float(r["onset"]) for r in rows if 1<=int(r["trial_type"])<=9]
                if len(observed)!=18 or observed.count(0)!=12 or len(set(observed))!=7:
                    raise ValueError("pinned malformed event structure changed")
                sources.append({"participant":sub,"run":run,"status":"excluded",
                    "reason":"12 zero onsets among 18 events; seven unique onsets",
                    "edf_sha256":dh,"events_sha256":eh,"channels_sha256":ch,"bytes":size})
                print(f"Excluded {sub} run {run}: ambiguous event timestamps",flush=True)
                continue
            starts=trial_starts(rows)
            repairs=normalize_edf_date(edf)
            reader=pyedflib.EdfReader(str(edf))
            try:
                labels=[s.strip().upper() for s in reader.getSignalLabels()]
                if len(labels)!=len(set(labels)):raise ValueError("duplicate signal names")
                channels={name:labels.index(name.upper()) for name in (*EEG,*PERIPH,"VA1","VA2")}
                for onset in starts:
                    x,y=extract_window(reader,channels,round((onset+1)*1000))
                    if representation is not None:
                        x=representation(reader,channels,round((onset+1)*1000),x)
                    X.append(x);Y.append(y);G.append(sub);R.append(run)
            finally:reader.close()
            sources.append({"participant":sub,"run":run,"status":"included","trials":len(starts),"edf_sha256":dh,
                "events_sha256":eh,"channels_sha256":ch,"bytes":size,"normalized_edf_metadata_fields":repairs})
        print(f"Extracted {sub} run {run}: {len(starts)} trials",flush=True)
    return np.array(X),np.array(Y),np.array(G),np.array(R),sources


def splits(groups,runs,holdout_run):
    subjects=np.array(sorted(set(groups)));np.random.default_rng(42).shuffle(subjects)
    foldmap={s:i%5 for i,s in enumerate(subjects)}
    folds=np.array([foldmap[s] for s in groups])
    for fold in range(5):
        for run in (range(1,6) if holdout_run else [None]):
            train=np.flatnonzero((folds!=fold)&((runs!=run) if run is not None else True))
            test=np.flatnonzero((folds==fold)&((runs==run) if run is not None else True))
            if not len(test):continue
            if set(groups[train])&set(groups[test]):raise ValueError("subject leakage")
            if run is not None and set(runs[train])&set(runs[test]):raise ValueError("run leakage")
            fit,cal=partition(groups,train,42+fold,4)
            if set(groups[fit])&set(groups[cal]) or set(groups[fit])&set(groups[test]) or set(groups[cal])&set(groups[test]):
                raise ValueError("fit/calibration/test leakage")
            yield fold,fit,cal,test


def evaluate(X,ratings,g,runs,holdout_run=False):
    if X.shape!=(len(g),134) or ratings.shape!=(len(g),2) or runs.shape!=g.shape:
        raise ValueError("invalid BCMI features")
    cases=[c for c in scenarios() if c.kind not in ("gaussian","shift")]
    results,contrasts={},[]
    for ti,task in enumerate(("valence","arousal")):
        y=(ratings[:,ti]>4.5).astype(int)
        out={(c.name,m):np.full(len(g),np.nan) for c in cases for m in METHODS}
        visits=np.zeros(len(g),int)
        for fold,fit,cal,test in splits(g,runs,holdout_run):
            if len(np.unique(y[fit]))!=2:raise ValueError("single-class fitting partition")
            visits[test]+=1
            prior=float(y[fit].mean())
            matrix=np.concatenate([perturb(X[test],scale(X[fit]),c,32,2,42,fold) for c in cases])
            for c in cases:out[c.name,"prior"][test]=prior
            for style in ("original","augmented"):
                train=X[fit] if style=="original" else relative(X[fit],32,2)
                test_matrix=matrix if style=="original" else relative(matrix,32,2)
                rel=crossfit(train,y[fit],g[fit],32,2,style,42)
                models,pr=fit_experts(train,y[fit],32,2,style,42)
                p,q=predict_experts(models,pr,test_matrix,32,2)
                for m in (("equal","quality","global_reliability","ramf") if style=="original" else ("equal","ramf")):
                    prob,_,a=fuse(p,q,rel,pr,m)
                    name=m if style=="original" else "augmented_"+m
                    for j,c in enumerate(cases):out[c.name,name][test]=prob[j*len(test):(j+1)*len(test)]
        if not np.all(visits==1):raise ValueError("missing or duplicate OOF predictions")
        for (c,m),p in out.items():
            if not np.isfinite(p).all():raise ValueError("invalid OOF predictions")
            results[task+"/"+c+"/"+m]=metrics(y,p)
        results[task+"/cohort"]={"participants":len(set(g)),"trials":len(g),"high_count":int(y.sum())}
        for candidate,ref in (("ramf","equal"),("ramf","quality"),("ramf","global_reliability"),
                              ("augmented_ramf","augmented_equal"),("augmented_ramf","prior")):
            selected=[c.name for c in cases if c.kind in ("eeg_dropout","peripheral_dropout")]
            differences=[]
            for subject in sorted(set(g)):
                mask=g==subject
                differences.append(float(np.mean([np.mean((out[c,ref][mask]-y[mask])**2-(out[c,candidate][mask]-y[mask])**2) for c in selected])))
            contrasts.append({"task":task,"candidate":candidate,"reference":ref,"family":"dropout",**paired_summary(differences)})
    for r,p in zip(contrasts,holm([r["p_value"] for r in contrasts])):r["holm_p"]=p
    return {"results":results,"contrasts":contrasts,"cells":2*len(cases)*len(METHODS),
        "protocol":"subject_and_run_index_disjoint" if holdout_run else "subject_disjoint"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    start=perf_counter()
    with tempfile.TemporaryDirectory() as tmp:X,y,g,r,sources=collect(tmp)
    included=[s for s in sources if s["status"]=="included"]
    if len(sources)!=94 or len(included)!=93 or len(g)!=1674 or len(set(g))!=19:
        raise ValueError("incomplete pinned eligible release")
    result={"subject_disjoint":evaluate(X,y,g,r),"subject_and_run_disjoint":evaluate(X,y,g,r,True),
        "evidence":"expanded_same_development_cohort","dataset_doi":DOI,"metadata_commit":RELEASE,
        "participants":len(set(g)),"trials":len(g),"recordings":len(included),"source_recordings":len(sources),
        "missing_source_recordings":["sub-06/run5"],"sources":sources,"elapsed_seconds":perf_counter()-start}
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"aggregate.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:result[k] for k in ("participants","trials","recordings","elapsed_seconds")}),flush=True)
if __name__=="__main__":main()

"""Independent EEG-only stimulus-valence stress test.

The outcome is the documented stimulus category, not self-reported affect.
The released numeric reordered EEG is used; no pickle or peripheral join.
"""
import argparse,json,tempfile,subprocess
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.signal import welch
from sklearn.model_selection import GroupKFold
from neurofusion.emo_eeg_preflight import RELEASE,DOI,fetch_verified,inspect_npy
from neurofusion.baselines import make_model,metrics
from neurofusion.fusion import learn_reliability,fuse,METHODS
from neurofusion.robustness import scenarios
from neurofusion.uncertainty import partition
from neurofusion.statistics import paired_summary,holm

SUBJECTS=tuple(range(1,55))
BANDS=((4,8),(8,13),(13,30),(30,45))
VIEWS=(slice(0,128),slice(128,256))
CONTROLS=("prior",*METHODS)
# Documented reordered stimulus blocks: sad, disgust, fear, neutral, joy,
# tenderness, inspiration, three stimuli each. Neutral is excluded.
INDICES=np.r_[np.arange(9),np.arange(12,21)]
LABELS=np.repeat([0,1],9)

def numeric_trials(path):
    header=inspect_npy(path)
    if header["contains_objects"]:
        raise ValueError("object arrays forbidden")
    x=np.load(path,allow_pickle=False)
    if x.dtype.kind not in "fi" or x.shape not in ((64,21,6000),(21,64,6000)):
        raise ValueError("unexpected released EEG derivative geometry")
    if x.shape[0]==64:x=x.transpose(1,0,2)
    return x

def extract(trials):
    if trials.shape!=(21,64,6000):raise ValueError("invalid trial geometry")
    out=[]
    for i in INDICES:
        x=np.asarray(trials[i,:,-3600:],float)
        valid=np.isfinite(x).all(axis=1)&(np.mean(np.diff(x,axis=1)==0,axis=1)<.99)
        features=np.full((64,4),np.nan)
        if valid.any():
            f,p=welch(x[valid],fs=200,nperseg=400,noverlap=200,axis=1,detrend="constant")
            for j,(lo,hi) in enumerate(BANDS):
                features[valid,j]=np.log(np.maximum(p[:,(f>=lo)&(f<hi)].sum(axis=1)*(f[1]-f[0]),1e-20))
        out.append(features.ravel())
    return np.array(out)

def collect(checkout,directory):
    if subprocess.check_output(["git","-C",str(checkout),"rev-parse","HEAD"],text=True).strip()!=RELEASE:
        raise ValueError("metadata revision mismatch")
    X,Y,G,C,sources=[],[],[],[],[]
    for person in SUBJECTS:
        sub=f"sub-{person:02d}"
        for context in ("ima","vid"):
            relative=f"derivatives/{sub}/ses-{context}/eeg/{sub}_ses-{context}_task-emotion_reorder.npy"
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                path=Path(tmp)/"source.npy"
                provenance=fetch_verified(checkout,relative,path)
                header=inspect_npy(path)
                x=extract(numeric_trials(path))
            X.extend(x);Y.extend(LABELS);G.extend([person]*18);C.extend([context]*18)
            sources.append({"participant":sub,"context":context,"header":header,"source":provenance,"trials":18})
            print(f"Extracted {sub} {context}: 18 nonneutral stimulus trials",flush=True)
    return np.array(X),np.array(Y),np.array(G),np.array(C),sources

def quality(X):
    return np.column_stack([np.isfinite(X[:,v]).mean(axis=1) for v in VIEWS])

def experts(X,y,train,test):
    q=quality(X);prior=float(y[train].mean())
    result=np.full((len(test),2),prior)
    for m,v in enumerate(VIEWS):
        keep=train[q[train,m]>0]
        if len(np.unique(y[keep]))!=2:
            q[test,m]=0
            continue
        model=make_model("lr",1.,42).fit(X[keep,v],y[keep])
        a=q[test,m]>0
        if a.any():result[a,m]=model.predict_proba(X[test[a],v])[:,1]
    return result,q[test]

def corrupt(X,case,fold):
    out=X.copy()
    if case.kind in ("eeg_dropout","peripheral_dropout"):
        m=int(case.kind=="peripheral_dropout")
        rng=np.random.default_rng(np.random.SeedSequence([42,fold,m+1,case.repeat]))
        mask=np.repeat(rng.random((len(X),32))<case.level,4,axis=1)
        out[:,VIEWS[m]]=np.where(mask,np.nan,out[:,VIEWS[m]])
    elif case.kind in ("eeg_loss","peripheral_loss","all_loss"):
        if case.kind!="peripheral_loss":out[:,VIEWS[0]]=np.nan
        if case.kind!="eeg_loss":out[:,VIEWS[1]]=np.nan
    elif case.kind!="clean":raise ValueError("unexpected scenario")
    return out

def scenario_name(c):
    return c.name.replace("eeg_","group_a_").replace("peripheral_","group_b_")

def evaluate(X,y,g,c,train_context,test_context):
    subjects=np.array(sorted(set(g)));np.random.default_rng(42).shuffle(subjects)
    foldmap={s:i%5 for i,s in enumerate(subjects)}
    folds=np.array([foldmap[s] for s in g])
    cases=[s for s in scenarios() if s.kind not in ("gaussian","shift")]
    eligible=np.flatnonzero(c==test_context)
    out={(s.name,m):np.full(len(y),np.nan) for s in cases for m in CONTROLS}
    visits=np.zeros(len(y),int)
    for fold in range(5):
        train=np.flatnonzero((folds!=fold)&(c==train_context))
        test=np.flatnonzero((folds==fold)&(c==test_context))
        fit,cal=partition(g,train,42+fold,4)
        if set(g[fit])&set(g[test]) or set(g[cal])&set(g[test]) or set(g[fit])&set(g[cal]):
            raise ValueError("participant leakage")
        if train_context!=test_context and set(c[fit])&set(c[test]):
            raise ValueError("context leakage")
        prior=float(y[fit].mean())
        p=np.full((len(fit),2),np.nan);q=p.copy()
        for a,b in GroupKFold(n_splits=4).split(X[fit],y[fit],g[fit]):
            p[b],q[b]=experts(X,y,fit[a],fit[b])
        rel=learn_reliability(p,q,y[fit])
        matrix=np.concatenate([X[fit],*[corrupt(X[test],s,fold) for s in cases]])
        labels=np.zeros(len(matrix),int);labels[:len(fit)]=y[fit]
        p,q=experts(matrix,labels,np.arange(len(fit)),np.arange(len(fit),len(matrix)))
        for j,s in enumerate(cases):
            out[s.name,"prior"][test]=prior
            b=slice(j*len(test),(j+1)*len(test))
            for method in METHODS:
                prob,_,a=fuse(p[b],q[b],rel,prior,method)
                out[s.name,method][test]=prob
        visits[test]+=1
    if not np.all(visits[eligible]==1) or np.any(visits[c!=test_context]):
        raise ValueError("invalid OOF coverage")
    results={}
    for s in cases:
        for method in CONTROLS:
            p=out[s.name,method][eligible]
            if not np.isfinite(p).all():raise ValueError("incomplete prediction")
            results[scenario_name(s)+"/"+method]=metrics(y[eligible],p)
    contrasts=[]
    dropout=[s.name for s in cases if s.kind in ("eeg_dropout","peripheral_dropout")]
    for ref in ("equal","quality","global_reliability","prior"):
        diffs=[]
        for subject in sorted(set(g[eligible])):
            keep=eligible[g[eligible]==subject]
            diffs.append(float(np.mean([np.mean((out[s,ref][keep]-y[keep])**2-(out[s,"ramf"][keep]-y[keep])**2) for s in dropout])))
        contrasts.append({"candidate":"ramf","reference":ref,**paired_summary(diffs)})
    for row,p in zip(contrasts,holm([r["p_value"] for r in contrasts])):row["holm_p"]=p
    return {"train_context":train_context,"test_context":test_context,"test_trials":len(eligible),
        "cells":len(results),"results":results,"contrasts":contrasts}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();start=perf_counter()
    with tempfile.TemporaryDirectory() as tmp:X,y,g,c,sources=collect(a.checkout,tmp)
    if len(sources)!=108 or X.shape!=(1944,256) or len(set(g))!=54:
        raise ValueError("incomplete fixed EEG cohort")
    protocols={}
    for train,test in (("ima","ima"),("vid","vid"),("ima","vid"),("vid","ima")):
        protocols[train+"_to_"+test]=evaluate(X,y,g,c,train,test)
    result={"dataset_doi":DOI,"metadata_commit":RELEASE,"evidence":"independent_eeg_only_stimulus_category",
        "target":"assigned positive versus negative stimulus, not self-reported affect",
        "participants":len(set(g)),"trials":len(g),"sources":sources,"protocols":protocols,
        "cells":sum(r["cells"] for r in protocols.values()),"elapsed_seconds":perf_counter()-start}
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"aggregate.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:result[k] for k in ("participants","trials","cells","evidence")}),flush=True)
if __name__=="__main__":main()

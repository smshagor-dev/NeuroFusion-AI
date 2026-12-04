"""Independent, peripheral-only CASE replication of reliability weighting.
Fixed first 18-s windows, concurrent self-report, no EEG or transfer claim.
"""
import argparse
import hashlib
import io
import json
import re
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import GroupKFold
from neurofusion.adaptive_v2 import fit_experts,predict_experts,crossfit,scale,perturb
from neurofusion.robustness import scenarios
from neurofusion.uncertainty import partition
from neurofusion.fusion import fuse
from neurofusion.baselines import metrics
from neurofusion.statistics import paired_summary,holm

DOI="10.6084/m9.figshare.8869157.v1"
FILE_ID=16260497
API="https://api.figshare.com/v2/articles/8869157/versions/1"
SOURCE="https://springernature.figshare.com/ndownloader/files/16260497"
CARDIAC=("ecg","bvp")
OTHER=("gsr","rsp","skt","emg_zygo","emg_coru","emg_trap")
METHODS=("prior","equal","quality","global_reliability","ramf","augmented_equal","augmented_ramf")
NEEG,NPER=len(CARDIAC),len(OTHER) # generic block layout only; no EEG in this study.


def download(path):
    with urllib.request.urlopen(API,timeout=60) as f:
        meta=json.load(f)
    if meta.get("version")!=1 or meta.get("doi")!=DOI:
        raise ValueError("unexpected source version")
    records=[x for x in meta["files"] if x["id"]==FILE_ID]
    if len(records)!=1:raise ValueError("pinned archive not in release")
    record=records[0]
    expected=record.get("computed_md5") or record.get("supplied_md5")
    size=int(record["size"])
    if not expected or not 1<=size<=6_000_000_000:raise ValueError("invalid pinned size/digest")
    sha=hashlib.sha256();md5=hashlib.md5(usedforsecurity=False);total=0
    with urllib.request.urlopen(SOURCE,timeout=120) as f,path.open("xb") as out:
        while chunk:=f.read(1024*1024):
            total+=len(chunk)
            if total>size:raise ValueError("archive exceeds pinned size")
            sha.update(chunk);md5.update(chunk);out.write(chunk)
    if total!=size or md5.hexdigest()!=expected:raise ValueError("release archive hash mismatch")
    return {"doi":DOI,"file_id":FILE_ID,"filename":record["name"],"bytes":size,"md5":expected,"sha256":sha.hexdigest()}


def load_csv(archive,name,required):
    with archive.open(name) as f:
        header=f.readline().decode("utf-8-sig").strip().split(",")
        if not set(required).issubset(header) or len(set(header))!=len(header):
            raise ValueError("unexpected CASE column schema: "+name)
        cols=[header.index(c) for c in required]
        data=np.loadtxt(f,delimiter=",",usecols=cols,ndmin=2)
    if len(data)<2:raise ValueError("empty recording")
    return data


def describe_signal(x,width):
    if not np.isfinite(x).all() or np.mean(np.diff(x)==0)>=.99:
        return np.full(width,np.nan)
    f=[float(np.mean(x)),float(np.std(x)),float(np.mean(np.abs(np.diff(x))))]
    if width==4:f.append(float(np.quantile(x,.75)-np.quantile(x,.25)))
    return np.array(f)


def extract(ann,phys):
    # Input columns: time, ratings or signal samples, then source video ID.
    if ann.shape[1]!=4 or phys.shape[1]!=10:raise ValueError("invalid array shape")
    if not np.isfinite(ann).all() or not np.isfinite(phys[:,[0,-1]]).all():
        raise ValueError("nonfinite timing/annotations")
    if not np.allclose(np.diff(ann[:,0]),50,rtol=0,atol=.01) or not np.allclose(np.diff(phys[:,0]),1,rtol=0,atol=.01):
        raise ValueError("unexpected interpolated sampling grid")
    if np.any((ann[:,1:3]<.499)|(ann[:,1:3]>9.501)):
        raise ValueError("ratings outside documented scale")
    X,Y,alignment=[],[],[]
    for video in range(1,9):
        a=np.flatnonzero(ann[:,-1]==video);p=np.flatnonzero(phys[:,-1]==video)
        if not len(a) or not len(p) or np.any(np.diff(a)!=1) or np.any(np.diff(p)!=1):
            raise ValueError("missing or noncontiguous source video")
        # Both published timestamps share the same acquisition clock. Select
        # the intersection of explicitly matching video IDs, not a row-index
        # alignment or a guessed clock shift. Record discrepancies.
        onset_delta=float(ann[a[0],0]-phys[p[0],0])
        start=max(ann[a[0],0],phys[p[0],0])+1000
        stop=start+18000
        ar=a[(ann[a,0]>=start)&(ann[a,0]<stop)]
        pr=p[(phys[p,0]>=start)&(phys[p,0]<stop)]
        if len(ar)!=360 or len(pr)!=18000:raise ValueError("incomplete synchronized window")
        x=phys[pr,1:-1]
        X.append(np.concatenate([describe_signal(x[:,i],4 if i<2 else 3) for i in range(8)]))
        Y.append(ann[ar,1:3].mean(axis=0))
        alignment.append({"video":video,"onset_delta_ms":onset_delta,"annotation_samples":len(ar),"physiological_samples":len(pr),"window_start_ms":float(start),"window_stop_ms":float(stop)})
    return np.asarray(X),np.asarray(Y),alignment


def collect(path):
    X,Y,G,sources=[],[],[],[]
    # Read individual members without extracting the multi-GB archive to disk.
    with zipfile.ZipFile(path) as z:
        members={}
        for info in z.infolist():
            match=re.search(r"(?:^|/)interpolated/(annotations|physiological)/sub_(\d+)\.csv$",info.filename,re.I)
            if match:
                key=(match[1].lower(),int(match[2]))
                if key in members or info.file_size>500_000_000:raise ValueError("ambiguous or oversized member")
                members[key]=info.filename
        if set(members)!={(k,i) for k in ("annotations","physiological") for i in range(1,31)}:
            raise ValueError("archive does not contain all 30 paired interpolated recordings")
        for i in range(1,31):
            a=load_csv(z,members["annotations",i],("jstime","valence","arousal","video"))
            p=load_csv(z,members["physiological",i],("daqtime",*CARDIAC,*OTHER,"video"))
            x,y,alignment=extract(a,p)
            X.extend(x);Y.extend(y);G.extend([i]*len(x))
            sources.append({"participant_index":i,"windows":len(x),"alignment":alignment})
            print(f"Extracted synchronized CASE participant {i}: {len(x)} windows",flush=True)
    return np.array(X),np.array(Y),np.array(G),sources


def evaluate(X,ratings,g,holdout_video=False):
    if X.shape!=(len(g),26) or ratings.shape!=(len(g),2) or len(set(g))!=30:
        raise ValueError("incomplete CASE cohort")
    subjects=np.array(sorted(set(g)));np.random.default_rng(42).shuffle(subjects)
    foldmap={s:i%5 for i,s in enumerate(subjects)};folds=np.array([foldmap[s] for s in g])
    # collect() always emits exactly eight ordered video windows per subject.
    if len(g)!=240 or any(np.count_nonzero(g==s)!=8 for s in subjects):
        raise ValueError("expected exactly eight windows per subject")
    videos=np.tile(np.arange(1,9),30)
    cases=[c for c in scenarios() if c.kind not in ("gaussian","shift")]
    results,contrasts={},[]
    for ti,task in enumerate(("valence","arousal")):
        y=(ratings[:,ti]>5).astype(int)
        out={(c.name,m):np.full(len(g),np.nan) for c in cases for m in METHODS}
        for fold,held in [(f,v) for f in range(5) for v in (range(1,9) if holdout_video else [None])]:
            train=np.flatnonzero((folds!=fold)&((videos!=held) if held is not None else True))
            test=np.flatnonzero((folds==fold)&((videos==held) if held is not None else True))
            if held is not None and set(videos[train])&set(videos[test]):raise ValueError("video leakage")
            fit,cal=partition(g,train,42+fold,4)
            if len(np.unique(y[fit]))!=2 or set(g[fit])&set(g[test]) or set(g[cal])&set(g[test]) or set(g[fit])&set(g[cal]):raise ValueError("invalid fit partition")
            prior=float(y[fit].mean())
            matrix=np.concatenate([perturb(X[test],scale(X[fit]),c,NEEG,NPER,42,fold) for c in cases])
            for c in cases:out[c.name,"prior"][test]=prior
            for style in ("original","augmented"):
                rel=crossfit(X[fit],y[fit],g[fit],NEEG,NPER,style,42)
                models,pr=fit_experts(X[fit],y[fit],NEEG,NPER,style,42)
                p,q=predict_experts(models,pr,matrix,NEEG,NPER)
                methods=("equal","quality","global_reliability","ramf") if style=="original" else ("equal","ramf")
                for m in methods:
                    prob,_,a=fuse(p,q,rel,pr,m)
                    name=m if style=="original" else "augmented_"+m
                    for j,c in enumerate(cases):out[c.name,name][test]=prob[j*len(test):(j+1)*len(test)]
        for (c,m),p in out.items():
            if not np.isfinite(p).all():raise ValueError("missing OOF probabilities")
            # Existing scenario identifiers are mapped to actual modality names in output.
            key=c.replace("eeg_","cardiac_").replace("peripheral_","other_")
            results[task+"/"+key+"/"+m]=metrics(y,p)
        results[task+"/cohort"]={"participants":len(set(g)),"windows":len(g),"high_count":int(y.sum())}
        for candidate,ref in (("ramf","equal"),("ramf","quality"),("ramf","global_reliability"),("augmented_ramf","augmented_equal"),("augmented_ramf","prior")):
            selected=[c.name for c in cases if c.kind in ("eeg_dropout","peripheral_dropout")]
            differences=[]
            for subject in sorted(set(g)):
                mask=g==subject
                differences.append(float(np.mean([np.mean((out[c,ref][mask]-y[mask])**2-(out[c,candidate][mask]-y[mask])**2) for c in selected])))
            contrasts.append({"task":task,"candidate":candidate,"reference":ref,"family":"cardiac_and_other_channel_dropout",**paired_summary(differences)})
    for r,p in zip(contrasts,holm([r["p_value"] for r in contrasts])):r["holm_p"]=p
    return {"results":results,"contrasts":contrasts,"cells":2*len(cases)*len(METHODS),"protocol":"subject_and_video_disjoint" if holdout_video else "subject_disjoint"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    start=perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"source.zip"
        provenance=download(path)
        X,y,g,sources=collect(path)
    result=evaluate(X,y,g)
    result["unseen_video"]=evaluate(X,y,g,holdout_video=True)
    result.update(evidence="independent_peripheral_only_algorithm_replication",source=provenance,
                  participants=len(set(g)),windows=len(g),sources=sources,elapsed_seconds=perf_counter()-start)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"aggregate.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:result[k] for k in ("participants","windows","cells","evidence")}),flush=True)
if __name__=="__main__":main()

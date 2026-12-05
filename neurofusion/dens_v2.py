"""Independent-cohort DENS evaluation of the frozen V2 algorithm.
Strict source alignment: EEGLAB sample latency corroborates the nonstandard
events.tsv onset column; behavioral labels joined by stimulus and trial order.
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from scipy.signal import welch

from neurofusion.bcmi_pilot import fetch, BANDS
from neurofusion.adaptive_v2 import evaluate

RELEASE="a91a171487f847bfe9404a13237cc2a397558e9b"
DOI="10.18112/openneuro.ds003751.v1.0.2"
META="https://raw.githubusercontent.com/OpenNeuroDatasets/ds003751/"+RELEASE+"/"
DATA="https://s3.amazonaws.com/openneuro.org/ds003751/"
SUBJECTS=tuple("sub-mit"+s for s in (
    "003","004","007","014","017","022","023","024","032","035","039","040","051","052",
    "054","061","067","072","074","076","079","080","082","096","097","099","104","106",
    "107","111","113","114","116","117","121","122","123","b2017007"))


def read_tsv(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f,delimiter="\t"))


def items(value):
    if isinstance(value,dict):
        return [value]
    if isinstance(value,(list,np.ndarray)):
        return list(value)
    raise ValueError("unexpected EEGLAB structure")


def trial_alignment(events,beh,header_events,fs,n_samples):
    starts=[r for r in events if r["trial_type"].strip().lower()=="stm"]
    if len(starts)!=len(beh) or not starts:
        raise ValueError("stimulus/behavior count mismatch")
    # Match the event stem to the corresponding video in the behavioral file;
    # suffix must be the one-based trial index, not an emotion target.
    samples=[]
    ratings=[]
    for index,(event,row) in enumerate(zip(starts,beh),1):
        label=event["label"].strip()
        match=re.fullmatch(r"(.+)_(\d+)",label)
        stem=Path(row["stimuliName"].strip()).stem
        if not match or match[1]!=stem or int(match[2])!=index:
            raise ValueError("stimulus identity or trial index mismatch")
        sample=float(event["onset"])
        rating=[float(row["valence"]),float(row["arousal"])]
        if not np.isfinite(sample) or not np.isfinite(rating).all() or any(not 1<=v<=9 for v in rating):
            raise ValueError("invalid event or self-report rating")
        samples.append(sample);ratings.append(rating)
    # The release TSV has nonstandard sample-valued onsets. Do not silently
    # interpret them as seconds: require confirmation from the binary header.
    labels={r["label"].strip().lower() for r in starts}
    candidate=[float(e["latency"]) for e in header_events if str(e.get("type","")).strip().lower() in labels|{"stm"}]
    candidate=np.array(sorted(candidate))
    observed=np.array(samples)
    if candidate.shape!=observed.shape or not np.all(np.abs(candidate-observed)<=2):
        raise ValueError("EEGLAB event latency does not corroborate sample-valued TSV onsets")
    # EEGLAB latency is one-based. Use its corroborated offsets as authority.
    offsets=np.rint(candidate-1).astype(int)
    length=int(18*fs)
    if np.any(offsets<0) or np.any(offsets+length>n_samples) or np.any(np.diff(offsets)<length):
        raise ValueError("invalid or overlapping stimulus windows")
    # Ensure no ratings screen or recording interruption enters the 18-s segment.
    for i,offset in enumerate(offsets):
        start=observed[i]
        end=start+length
        next_stimulus=observed[i+1] if i+1<len(observed) else float("inf")
        rating_events=[float(r["onset"]) for r in events if r["trial_type"].strip().lower()=="vlnc"
                       and start<float(r["onset"])<next_stimulus]
        if len(rating_events)!=1 or rating_events[0]<end:
            raise ValueError("stimulus window not independently bounded by rating onset")
        if any(start<float(r["onset"])<end and r["trial_type"].strip().lower() in
               ("boundary","puse","ibeg","stop") for r in events):
            raise ValueError("recording interruption within stimulus window")
    return offsets,np.array(ratings)


def channel_layout(header):
    locs=items(header["chanlocs"])
    names=[str(c.get("labels","")).strip() for c in locs]
    if len(names) not in (131,132) or len(set(names))!=len(names) or any(not n for n in names):
        raise ValueError("expected 131 or 132 distinct named channels")
    # Explicit labels or channel type; no positional guess of physiological channels.
    ecg=[];emg=[]
    for i,c in enumerate(locs):
        label=(names[i]+" "+str(c.get("type",""))).upper()
        if re.search(r"ECG|EKG",label):ecg.append(i)
        elif "EMG" in label:emg.append(i)
    if len(ecg)!=1 or len(emg)!=2:
        raise ValueError("cannot independently identify one ECG and two EMG channels")
    # Select explicitly named 128 common scalp channels. Some files contain
    # E129 as an additional EEG channel; do not assume its physiological role.
    required=[f"E{i}" for i in range(1,129)]
    eeg=[names.index(n) for n in required]
    if any(str(locs[i].get("type","")).upper() not in ("EEG","") for i in eeg):
        raise ValueError("scalp channel type mismatch")
    extra=set(range(len(names)))-set(eeg+ecg+emg)
    if extra and (len(extra)!=1 or names[next(iter(extra))]!="E129"):
        raise ValueError("unrecognized additional channel")
    return eeg,ecg+emg,[names[i] for i in eeg+ecg+emg]


def features(segment,fs):
    values=[]
    for i,x in enumerate(segment):
        x=np.asarray(x,float)
        width=4 if i<128 else 3
        if not np.isfinite(x).all() or np.mean(np.diff(x)==0)>=.99:
            values.extend([np.nan]*width)
        elif i<128:
            f,p=welch(x,fs=fs,nperseg=int(2*fs),noverlap=int(fs),detrend="constant")
            values.extend(np.log(max(float(p[(f>=lo)&(f<hi)].sum()*(f[1]-f[0])),1e-20)) for lo,hi in BANDS)
        else:
            values.extend([float(x.mean()),float(x.std()),float(np.abs(np.diff(x)).mean())])
    return np.asarray(values)


def verify_annex(path,relative,checkout):
    pointer=subprocess.check_output(["git","-C",str(checkout),"show",RELEASE+":"+relative],text=True).strip()
    match=re.fullmatch(r"MD5E-s(\d+)--([a-f0-9]{32})\.(set|fdt)",pointer.split("/")[-1])
    if not match or path.stat().st_size!=int(match[1]):
        raise RuntimeError("pinned annex file size differs: "+relative)
    h=hashlib.md5(usedforsecurity=False)
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    if h.hexdigest()!=match[2]:
        raise RuntimeError("pinned annex content digest differs: "+relative)
    return h.hexdigest()


def collect(directory,checkout,subjects=SUBJECTS,allow_exclusions=False):
    revision=subprocess.check_output(["git","-C",str(checkout),"rev-parse","HEAD"],text=True).strip()
    if revision!=RELEASE:
        raise RuntimeError("metadata checkout does not match pinned release")
    X,Y,G,sources=[],[],[],[]
    channel_names=None
    for sub in subjects:
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            tmp=Path(tmp)
            stem=sub+"/eeg/"+sub+"_task-Emotion"
            paths={k:tmp/name for k,name in (("set","recording.set"),("fdt","recording.fdt"),("events","events.tsv"),("beh","beh.tsv"))}
            hashes={}
            for key,relative,limit in (
                ("set",stem+"_eeg.set",50_000_000),
                ("fdt",stem+"_eeg.fdt",600_000_000),
                ("events",sub+"/eeg/"+sub+"_task-emotion_events.tsv",1_000_000),
                ("beh",sub+"/beh/"+sub+"_task-Emotion_beh.tsv",1_000_000)):
                h,size=fetch((DATA if key in ("set","fdt") else META)+relative,paths[key],limit)
                hashes[key]={"sha256":h,"bytes":size}
                if key in ("set","fdt"):
                    hashes[key]["verified_annex_md5"]=verify_annex(paths[key],relative,checkout)
            item={"participant":sub,"files":hashes}
            # Only explicit geometry/alignment validation failures can exclude
            # recordings. Download, pinned hash, parser and inference failures abort.
            raw=loadmat(paths["set"],simplify_cells=True)
            header=raw.get("EEG",raw)
            fs=float(header["srate"])
            n=int(header["pnts"])
            geometry={"sampling_hz":fs,"channels":int(header["nbchan"]),"trials":int(header["trials"]),
                      "points":n,"fdt_bytes":paths["fdt"].stat().st_size}
            item["geometry"]=geometry
            try:
                if fs!=250 or int(header["nbchan"]) not in (131,132) or int(header["trials"])!=1:
                    raise ValueError("unexpected continuous EEGLAB geometry")
                if paths["fdt"].stat().st_size!=int(header["nbchan"])*n*4:
                    raise ValueError("FDT length does not match float32 continuous EEG")
                eeg,per,names=channel_layout(header)
                if channel_names is not None and names!=channel_names:
                    raise ValueError("channel order differs across recordings")
                offsets,ratings=trial_alignment(read_tsv(paths["events"]),read_tsv(paths["beh"]),items(header["event"]),fs,n)
            except ValueError as exc:
                if not allow_exclusions:raise
                item.update(status="excluded",reason=str(exc))
                sources.append(item)
                print(f"Excluded {sub}: {exc}",flush=True)
                continue
            if channel_names is None:channel_names=names
            data=np.memmap(paths["fdt"],dtype="<f4",mode="r",shape=(int(header["nbchan"]),n),order="F")
            for offset,rating in zip(offsets,ratings):
                segment=data[eeg+per,offset:offset+int(18*fs)]
                X.append(features(segment,fs));Y.append(rating);G.append(sub)
            del data
            item.update(status="included",trials=len(ratings),excluded_channels=[
                str(c.get("labels","")) for c in items(header["chanlocs"]) if str(c.get("labels","")) not in names])
            sources.append(item)
            print(f"Verified alignment and extracted {sub}: {len(ratings)} trials",flush=True)
    return np.asarray(X),np.asarray(Y),np.asarray(G),sources,channel_names


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--preflight",action="store_true")
    parser.add_argument("--metadata-checkout",type=Path,required=True)
    args=parser.parse_args()
    start=perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        X,y,g,sources,names=collect(tmp,args.metadata_checkout,SUBJECTS[:1] if args.preflight else SUBJECTS,allow_exclusions=not args.preflight)
    if args.preflight:
        result={"evidence":"source_preflight_only","participants":len(set(g)),"trials":len(g),
                "feature_count":X.shape[1],"channels":names}
    else:
        if len(sources)!=len(SUBJECTS) or len(set(g))<20:
            raise ValueError("incomplete source inventory or fewer than 20 valid participants")
        result=evaluate(X,y,g,128,3,5.)
        result.update(evidence="independent_cohort_algorithm_evaluation",participants=len(set(g)),trials=len(g),
                      feature_count=X.shape[1],channels=names,expected_recordings=len(SUBJECTS),excluded_recordings=sum(s["status"]=="excluded" for s in sources))
    result.update(dataset_doi=DOI,metadata_commit=RELEASE,sources=sources,
                  elapsed_seconds=perf_counter()-start)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"aggregate.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:result[k] for k in ("participants","trials","evidence")}),flush=True)
if __name__=="__main__":main()

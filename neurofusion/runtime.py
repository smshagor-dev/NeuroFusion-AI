"""Frozen JSON model bundles for research-only trial-feature inference."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold

from neurofusion.baselines import digest, load_inputs, make_model
from neurofusion.deap import FEATURE_NAMES
from neurofusion.fusion import VIEWS, quality, experts, learn_reliability, fuse
from neurofusion.uncertainty import (partition, fit_calibrator, calibrated,
                                     choose_threshold, select, entropy, EPS)


def array(value, shape):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("invalid bundle array")
    return a


def validate(bundle):
    if (bundle.get("schema_version") != 1 or bundle.get("feature_names") != list(FEATURE_NAMES)
            or bundle.get("task") not in ("valence", "arousal")
            or bundle.get("evidence") not in ("retrospective_unverified", "synthetic")):
        raise ValueError("invalid bundle schema")
    prior = float(bundle["prior"])
    if not 0 <= prior <= 1:
        raise ValueError("invalid prior")
    models = bundle["experts"]
    if not isinstance(models,list) or len(models)!=2:
        raise ValueError("invalid experts")
    for model,n in zip(models,(128,24)):
        if model is not None:
            for field in ("median","mean","scale","coef"):
                a = array(model[field],(n,))
                if field=="scale" and np.any(a<=0):
                    raise ValueError("invalid scale")
            array(model["intercept"],())
    r=bundle["reliability"]
    for field,shape in (("global_error",(2,)),("bin_error",(2,4))):
        a=array(r[field],shape)
        if np.any((a<0)|(a>1)):
            raise ValueError("invalid reliability")
    if len(r["trained"])!=2 or any(type(v) is not bool for v in r["trained"]):
        raise ValueError("invalid trained mask")
    if any(v and model is None for v,model in zip(r["trained"],models)):
        raise ValueError("trained modality missing expert")
    c=bundle["calibrator"]
    if c["status"]=="fitted":
        if float(array(c["slope"],()))<=0:
            raise ValueError("invalid calibration slope")
        array(c["intercept"],())
    elif c["status"] not in ("identity_insufficient_calibration","identity_nonpositive_slope"):
        raise ValueError("invalid calibration status")
    threshold=bundle["threshold"]
    if threshold is not None and not .5<=float(threshold)<=1:
        raise ValueError("invalid threshold")
    return bundle


def predict(bundle, X):
    X=np.asarray(X,float)
    q=quality(X)
    prior=float(bundle["prior"])
    p=np.full((len(X),2),prior)
    for m,view in enumerate(VIEWS):
        model=bundle["experts"][m]
        if model is None:
            q[:,m]=0
            continue
        x=X[:,view]
        z=(np.where(np.isnan(x),model["median"],x)-model["mean"])/model["scale"]
        score=z@np.asarray(model["coef"])+model["intercept"]
        if not np.isfinite(score).all():
            raise ValueError("invalid inference score")
        p[:,m]=np.where(q[:,m]>0,expit(score),prior)
    r=bundle["reliability"]
    rel={k:np.asarray(v) for k,v in r.items()}
    raw,w,a=fuse(p,q,rel,prior)
    prob=raw.copy()
    c=bundle["calibrator"]
    if c["status"]=="fitted":
        prob[a]=expit(c["slope"]*logit(np.clip(raw[a],EPS,1-EPS))+c["intercept"])
    accepted=select(prob,a,bundle["threshold"])
    uncertainty=entropy(prob)
    return [{"task":bundle["task"],"probability":float(prob[i]) if a[i] else None,
             "available":bool(a[i]),"accepted":bool(accepted[i]),
             "entropy":float(uncertainty[i]) if a[i] else None,
             "weights":w[i].tolist(),"quality":q[i].tolist(),
             "evidence":bundle["evidence"]} for i in range(len(X))]


def train_bundle(X,y,groups,folds,holdout,task,seed=42,inner_folds=4,evidence="retrospective_unverified"):
    if holdout not in set(folds) or task not in ("valence","arousal"):
        raise ValueError("invalid holdout or task")
    if any(len(set(folds[groups==g]))!=1 for g in set(groups)):
        raise ValueError("participant leakage")
    train=np.flatnonzero(folds!=holdout)
    fit,cal=partition(groups,train,seed+int(holdout),inner_folds)
    q=quality(X)
    oof=np.full((len(fit),2),np.nan)
    oq=oof.copy()
    for a,b in GroupKFold(n_splits=inner_folds).split(X[fit],y[fit],groups[fit]):
        oof[b],oq[b]=experts(X,y,fit[a],fit[b],seed)
    rel=learn_reliability(oof,oq,y[fit])
    models=[]
    for m,view in enumerate(VIEWS):
        usable=fit[q[fit,m]>0]
        if not len(usable) or len(np.unique(y[usable]))!=2:
            models.append(None)
            rel["trained"][m]=False
            continue
        model=make_model("lr",1.0,seed).fit(X[usable,view],y[usable])
        imp,scaler,lr=(v for _,v in model.steps)
        models.append({"median":imp.statistics_.tolist(),"mean":scaler.mean_.tolist(),
            "scale":scaler.scale_.tolist(),"coef":lr.coef_[0].tolist(),"intercept":float(lr.intercept_[0])})
    prior=float(y[fit].mean())
    cp,cq=experts(X,y,fit,cal,seed)
    raw,_,a=fuse(cp,cq,rel,prior)
    model,info=fit_calibrator(raw,y[cal],a)
    threshold=choose_threshold(calibrated(model,raw,a),a)
    return validate({"schema_version":1,"feature_names":list(FEATURE_NAMES),"task":task,
        "evidence":evidence,"prior":prior,"experts":models,
        "reliability":{k:v.tolist() for k,v in rel.items() if k!="bin_counts"},
        "calibrator":info,"threshold":threshold,"holdout_fold":int(holdout),
        "fit_groups":len(set(groups[fit])),"calibration_groups":len(set(groups[cal]))})


def benchmark(bundle,X,repeats=100):
    if not 1<=repeats<=10000:
        raise ValueError("invalid repeat count")
    predict(bundle,X)
    times=[]
    for _ in range(repeats):
        start=perf_counter_ns()
        predict(bundle,X)
        times.append((perf_counter_ns()-start)/1e6)
    return {"repeats":repeats,"batch":len(X),"p50_ms":float(np.percentile(times,50)),
            "p95_ms":float(np.percentile(times,95)),
            "scope":"CPU feature inference only; excludes capture, preprocessing and transport"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features",type=Path,required=True)
    parser.add_argument("--splits",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--task",choices=["valence","arousal"],default="valence")
    parser.add_argument("--holdout",type=int,default=0)
    args=parser.parse_args()
    X,y,g,t,f,manifest=load_inputs(args.features,args.splits)
    b=train_bundle(X,y[:,0 if args.task=="valence" else 1],g,f,args.holdout,args.task)
    b["feature_manifest_sha256"]=digest(args.features/"manifest.json")
    b["split_sha256"]=digest(args.splits)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as handle:
        json.dump(b,handle,allow_nan=False)
    print(json.dumps(benchmark(b,X[f==args.holdout][:1])))


if __name__=="__main__":
    main()

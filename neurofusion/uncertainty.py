"""Participant-disjoint calibration, selective prediction and model explanations."""
import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

from neurofusion.baselines import digest, load_inputs, metrics
from neurofusion.fusion import fit_fold, fuse, quality, VIEWS

EPS = 1e-6
MIN_CALIBRATION = 20
TARGET_COVERAGE = 0.8
METHODS = ("equal_raw", "equal_calibrated", "ramf_raw", "ramf_calibrated")


def check_prob(p):
    p = np.asarray(p, float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("invalid probability vector")
    return p


def check_available(a, n):
    a = np.asarray(a)
    if a.shape != (n,) or a.dtype != np.bool_:
        raise ValueError("invalid availability mask")
    return a


def check_target(y, n):
    y = np.asarray(y)
    if y.shape != (n,) or not np.isin(y, [0, 1]).all():
        raise ValueError("invalid binary targets")
    return y


def entropy(p):
    p = check_prob(p)
    z = np.clip(p, EPS, 1-EPS)
    h = -(z*np.log2(z) + (1-z)*np.log2(1-z))
    return np.where((p == 0) | (p == 1), 0.0, h)


def partition(groups, train, seed, inner_folds):
    """Fixed group split without label-based selection."""
    groups, train = np.asarray(groups), np.asarray(train)
    n = len(set(groups[train]))
    count = max(2, int(np.ceil(n*0.25)))
    if n-count < inner_folds or inner_folds < 2:
        raise ValueError("insufficient groups for separate calibration")
    splitter = GroupShuffleSplit(n_splits=1, test_size=count, random_state=seed)
    a, b = next(splitter.split(train, groups=groups[train]))
    return train[a], train[b]


def fit_calibrator(p, y, a):
    p = check_prob(p)
    y, a = check_target(y,len(p)), check_available(a,len(p))
    count = int(a.sum())
    if count < MIN_CALIBRATION or len(np.unique(y[a])) < 2:
        return None, {"status":"identity_insufficient_calibration", "available_rows":count}
    model = LogisticRegression(C=1.0, max_iter=1000, random_state=0)
    model.fit(logit(np.clip(p[a], EPS, 1-EPS)).reshape(-1,1),y[a])
    # Confidence ordering should not be inverted by a noisy calibration fit.
    if model.coef_[0,0] <= 0:
        return None, {"status":"identity_nonpositive_slope","available_rows":count}
    return model, {"status":"fitted","available_rows":count,
                   "slope":float(model.coef_[0,0]),"intercept":float(model.intercept_[0])}


def calibrated(model,p,a):
    p = check_prob(p)
    a = check_available(a,len(p))
    result = p.copy()
    if model is not None and a.any():
        result[a] = model.predict_proba(logit(np.clip(p[a],EPS,1-EPS)).reshape(-1,1))[:,1]
    return result


def choose_threshold(p,a,target=TARGET_COVERAGE):
    """Choose calibration threshold for desired total coverage; ties included."""
    p = check_prob(p)
    a = check_available(a,len(p))
    if not len(p) or not np.isfinite(target) or not 0 < target <= 1:
        raise ValueError("invalid coverage target or empty calibration")
    if not a.any():
        return None
    confidence = np.sort(np.maximum(p[a],1-p[a]))[::-1]
    k = min(len(confidence),int(np.ceil(target*len(p))))
    return float(confidence[k-1])


def select(p,a,threshold):
    p = check_prob(p)
    a = check_available(a,len(p))
    if threshold is None:
        return np.zeros(len(p),bool)
    if not np.isfinite(threshold) or not 0.5 <= threshold <= 1:
        raise ValueError("invalid confidence threshold")
    return a & (np.maximum(p,1-p) >= threshold)


def reliability_diagram(y,p,a,bins=10):
    """Positive-class probability calibration, not confidence calibration."""
    p = check_prob(p)
    y,a = check_target(y,len(p)),check_available(a,len(p))
    if not isinstance(bins,int) or bins < 2:
        raise ValueError("invalid bin count")
    ids = np.minimum((p*bins).astype(int),bins-1)
    rows, ece = [], 0.0
    count = int(a.sum())
    for i in range(bins):
        mask = a & (ids==i)
        n = int(mask.sum())
        mean_p = float(p[mask].mean()) if n else None
        observed = float(y[mask].mean()) if n else None
        if n:
            ece += n/count*abs(mean_p-observed)
        rows.append({"lower":i/bins,"upper":(i+1)/bins,"n":n,
                     "mean_probability":mean_p,"positive_fraction":observed})
    return {"ece":ece if count else None,"available_rows":count,"bins":rows}


def risk_curve(y,p,a):
    """Descriptive held-out risk/coverage; never used to set operating threshold."""
    p = check_prob(p)
    y,a = check_target(y,len(p)),check_available(a,len(p))
    result = [{"threshold":None,"coverage":0.0,"risk":None,"accepted":0}]
    if not a.any():
        return result
    conf = np.maximum(p[a],1-p[a])
    err = ((p[a]>=0.5)!=y[a]).astype(int)
    order = np.argsort(-conf,kind="stable")
    conf, err = conf[order],err[order]
    cumulative = np.cumsum(err)
    ends = np.r_[np.flatnonzero(conf[:-1]!=conf[1:]),len(conf)-1]
    for i in ends:
        result.append({"threshold":float(conf[i]),"coverage":float((i+1)/len(p)),
                       "risk":float(cumulative[i]/(i+1)),"accepted":int(i+1)})
    return result


def modality_contribution(expert,w,prior):
    """Exact raw-fusion probability difference relative to training prior."""
    return np.asarray(w)*(np.asarray(expert)-prior)


def evaluate(X,targets,groups,folds,seed=42,inner_folds=4,target=TARGET_COVERAGE):
    X,targets,groups,folds = map(np.asarray,(X,targets,groups,folds))
    quality(X)
    n = len(X)
    if targets.shape!=(n,2) or groups.shape!=(n,) or folds.shape!=(n,):
        raise ValueError("invalid input shapes")
    if not np.isin(targets,[0,1]).all() or len(set(folds))<2 or not 0<target<=1:
        raise ValueError("invalid targets, folds or coverage")
    if any(len(set(folds[groups==g]))!=1 for g in set(groups)):
        raise ValueError("participant leakage")
    summaries,rows,explanations = {},[],{}
    for task,y in zip(("valence","arousal"),targets.T):
        probs = {m:np.full(n,np.nan) for m in METHODS}
        available = {m:np.zeros(n,bool) for m in METHODS}
        accepted = {m:np.zeros(n,bool) for m in METHODS}
        audit = {m:[] for m in METHODS}
        raw_delta = {m:np.zeros((n,2)) for m in ("equal","ramf")}
        weights = {m:np.zeros((n,2)) for m in ("equal","ramf")}
        contrib = np.full((n,152),np.nan)
        intercept = np.full((n,2),np.nan)
        expert_p = np.full((n,2),np.nan)
        prior_vec = np.full(n,np.nan)
        for fold in sorted(set(folds)):
            train,test = np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
            fit,cal = partition(groups,train,seed+int(fold),inner_folds)
            if set(groups[fit])&set(groups[cal]) or set(groups[cal])&set(groups[test]):
                raise ValueError("calibration participant leakage")
            both = np.r_[cal,test]
            p,q,rel,prior,c,b = fit_fold(X,y,groups,fit,both,seed,inner_folds,explain=True)
            k = len(cal)
            contrib[test],intercept[test],expert_p[test],prior_vec[test] = c[k:],b[k:],p[k:],prior
            for method in ("equal","ramf"):
                raw,w,a = fuse(p,q,rel,prior,method)
                raw_delta[method][test] = modality_contribution(p[k:],w[k:],prior)
                weights[method][test] = w[k:]
                model,info = fit_calibrator(raw[:k],y[cal],a[:k])
                for name,all_p,cal_info in (
                    (method+"_raw",raw,{"status":"uncalibrated"}),
                    (method+"_calibrated",calibrated(model,raw,a),info)):
                    threshold = choose_threshold(all_p[:k],a[:k],target)
                    probs[name][test],available[name][test] = all_p[k:],a[k:]
                    accepted[name][test] = select(all_p[k:],a[k:],threshold)
                    audit[name].append({"fold":int(fold),"fit_groups":len(set(groups[fit])),
                        "calibration_groups":len(set(groups[cal])),"test_groups":len(set(groups[test])),
                        "threshold":threshold,"calibration_coverage":float(select(all_p[:k],a[:k],threshold).mean()),
                        "calibrator":cal_info})
        for name in METHODS:
            p,a,s = probs[name],available[name],accepted[name]
            if not np.isfinite(p).all():
                raise ValueError("missing outer prediction")
            base = name.split("_")[0]
            risks = ((p>=0.5)!=y)
            summaries[f"{task}/{name}"] = {"all_rows":metrics(y,p),
                "available_rows":metrics(y[a],p[a]) if a.any() else None,
                "availability":float(a.mean()),"coverage":float(s.mean()),
                "selective_risk":float(risks[s].mean()) if s.any() else None,
                "accepted":int(s.sum()),"abstained":int((~s).sum()),
                "reliability":reliability_diagram(y,p,a),"risk_coverage":risk_curve(y,p,a),
                "fold_audit":audit[name]}
            h = entropy(p)
            rows.extend((task,name,i,int(y[i]),float(p[i]),bool(a[i]),bool(s[i]),
                         float(h[i]) if a[i] else None,*weights[base][i],*raw_delta[base][i])
                        for i in range(n))
        explanations[task] = {"logit_contributions":contrib,"expert_intercepts":intercept,
            "expert_probability":expert_p,"training_prior":prior_vec}
    return summaries,rows,explanations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features",type=Path,required=True)
    parser.add_argument("--splits",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--inner-folds",type=int,default=4)
    parser.add_argument("--coverage",type=float,default=TARGET_COVERAGE)
    parser.add_argument("--allow-partial",action="store_true")
    args = parser.parse_args()
    X,y,g,t,f,manifest = load_inputs(args.features,args.splits,args.allow_partial)
    if args.output.exists():
        parser.error("output already exists")
    summary,rows,exp = evaluate(X,y,g,f,args.seed,args.inner_folds,args.coverage)
    args.output.mkdir(parents=True,exist_ok=False)
    path = args.output/"predictions.csv"
    with path.open("x",newline="",encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task","method","participant_id","trial_id","outer_fold","target",
                         "probability","available","accepted","entropy_bits","eeg_weight",
                         "peripheral_weight","eeg_raw_delta","peripheral_raw_delta"])
        writer.writerows((task,m,g[i],t[i],f[i],target,p,a,s,h,*tail)
                         for task,m,i,target,p,a,s,h,*tail in rows)
    from neurofusion.deap import FEATURE_NAMES
    attribution = args.output/"expert_attribution.npz"
    np.savez_compressed(attribution,participant_id=g,trial_id=t,outer_fold=f,
                        feature_names=np.asarray(FEATURE_NAMES),feature_observed=np.isfinite(X),
                        **{task+"_"+key:value for task,item in exp.items() for key,value in item.items()})
    report = {"schema_version":1,"full_cohort_declared":manifest["complete"],
              "source_authenticity_independently_verified":False,"seed":args.seed,
              "inner_folds":args.inner_folds,"outer_folds":len(set(f)),
              "target_coverage":args.coverage,"minimum_calibration_rows":MIN_CALIBRATION,
              "python":platform.python_version(),"numpy":np.__version__,"sklearn":sklearn.__version__,
              "feature_manifest_sha256":digest(args.features/"manifest.json"),
              "split_sha256":digest(args.splits),"predictions_sha256":digest(path),
              "attribution_sha256":digest(attribution),"results":summary}
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(f"Completed {len(summary)} task/method selective evaluations.")


if __name__ == "__main__":
    main()

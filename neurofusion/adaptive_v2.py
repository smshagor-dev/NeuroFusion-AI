"""Exploratory relative-spectrum, regularized, corruption-trained fusion.
Frozen after BCMI run-1 pilot; no external outcomes used in design.
"""
import numpy as np
from scipy.special import logsumexp
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold

from neurofusion.fusion import learn_reliability, fuse
from neurofusion.uncertainty import partition
from neurofusion.baselines import metrics, make_model
from neurofusion.robustness import scenarios, Scenario
from neurofusion.statistics import paired_summary, holm
from neurofusion.selective import compare

METHODS=("prior","original_equal","original_ramf","relative_equal","augmented_equal",
         "augmented_ramf","augmented_equal_shrunk","augmented_ramf_shrunk")
SHRINK_GRID=(0.,.25,.5,.75,1.)


def views(neeg,nper):
    return (slice(0,4*neeg),slice(4*neeg,4*neeg+3*nper))


def quality(X,neeg,nper):
    return np.column_stack([np.isfinite(X[:,v]).mean(axis=1) for v in views(neeg,nper)])


def relative(X,neeg,nper):
    """Within-channel relative power in the four measured bands; no population fit."""
    X=np.asarray(X,float)
    if X.ndim!=2 or X.shape[1]!=4*neeg+3*nper or np.isinf(X).any():
        raise ValueError("invalid feature schema")
    out=X.copy()
    eeg=out[:,:4*neeg].reshape(len(X),neeg,4)
    good=np.isfinite(eeg).all(axis=2)
    if np.any(np.isfinite(eeg).any(axis=2)!=good):
        raise ValueError("partial EEG band block")
    eeg[good]=eeg[good]-logsumexp(eeg[good],axis=1,keepdims=True)
    return out


def scale(X):
    return np.array([np.std(v[np.isfinite(v)]) if np.isfinite(v).any() else 0 for v in X.T])


def perturb(X,sd,case,neeg,nper,seed,fold):
    out=X.copy()
    kind=case.kind
    code={"eeg_dropout":1,"peripheral_dropout":2,"gaussian":3}
    if kind in code:
        rng=np.random.default_rng(np.random.SeedSequence([seed,fold,code[kind],case.repeat]))
    if kind in ("eeg_dropout","peripheral_dropout"):
        n,w,start=(neeg,4,0) if kind=="eeg_dropout" else (nper,3,4*neeg)
        mask=np.repeat(rng.random((len(X),n))<case.level,w,axis=1)
        out[:,start:start+n*w]=np.where(mask,np.nan,out[:,start:start+n*w])
    elif kind=="gaussian":
        out+=case.level*rng.standard_normal(X.shape)*sd
    elif kind=="shift":
        out+=case.level*sd
    elif kind in ("eeg_loss","peripheral_loss","all_loss"):
        out[:,{"eeg_loss":views(neeg,nper)[0],"peripheral_loss":views(neeg,nper)[1],"all_loss":slice(None)}[kind]]=np.nan
    elif kind!="clean":
        raise ValueError("invalid perturbation")
    return out


def clipped(X):
    return np.clip(X,-5,5)


def fit_experts(X,y,neeg,nper,style,seed):
    """Only expert-fit data enter preprocessing, regularization and augmentation."""
    prior=float(y.mean())
    sd=scale(X)
    if style=="augmented":
        # Separate training corruption seeds; never reuse held-out perturbations.
        aug=[Scenario(k,l) for k in ("eeg_dropout","peripheral_dropout") for l in (.25,.5,.75)]
        aug += [Scenario("gaussian",.25),Scenario("gaussian",.5)]
        matrices=[X]+[perturb(X,sd,c,neeg,nper,seed+10000,0) for c in aug]
        fit=np.concatenate(matrices)
        yy=np.tile(y,len(matrices))
    else:
        fit,yy=X,y
    q=quality(fit,neeg,nper)
    models=[]
    for m,v in enumerate(views(neeg,nper)):
        keep=q[:,m]>0
        if len(np.unique(yy[keep]))<2:
            models.append(None)
            continue
        if style=="original":
            model=make_model("lr",1.,seed)
        else:
            model=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),
                RobustScaler(),FunctionTransformer(clipped),
                LogisticRegression(C=.03/(9 if style=="augmented" else 1),max_iter=2000,random_state=seed))
        model.fit(fit[keep,v],yy[keep])
        models.append(model)
    return models,prior


def predict_experts(models,prior,X,neeg,nper):
    q=quality(X,neeg,nper)
    p=np.full((len(X),2),prior)
    for m,v in enumerate(views(neeg,nper)):
        if models[m] is None:
            q[:,m]=0
        else:
            keep=q[:,m]>0
            if keep.any():
                p[keep,m]=models[m].predict_proba(X[keep,v])[:,1]
    return p,q


def crossfit(X,y,g,neeg,nper,style,seed):
    ps,qs,ys=[],[],[]
    for inner,(a,b) in enumerate(GroupKFold(n_splits=4).split(X,y,g)):
        model,prior=fit_experts(X[a],y[a],neeg,nper,style,seed+inner)
        validation=[X[b]]
        if style=="augmented":
            # Reliability estimated under simulated missing channels, using held-out fitting subjects.
            sd=scale(X[a])
            validation.extend(perturb(X[b],sd,Scenario(k,l),neeg,nper,seed+20000,inner)
                              for k in ("eeg_dropout","peripheral_dropout") for l in (.25,.5,.75))
        for matrix in validation:
            p,q=predict_experts(model,prior,matrix,neeg,nper)
            ps.append(p);qs.append(q);ys.append(y[b])
    return learn_reliability(np.concatenate(ps),np.concatenate(qs),np.concatenate(ys))


def shrink(p,y,available,prior):
    if not available.any():
        return 0.
    # Fixed convex grid, fitted only on clean calibration participants.
    return min(SHRINK_GRID,key=lambda alpha:float(np.mean((prior+alpha*(p[available]-prior)-y[available])**2)))


def evaluate(X,ratings,g,neeg,nper,midpoint,seed=42):
    X,ratings,g=np.asarray(X,float),np.asarray(ratings,float),np.asarray(g)
    if ratings.shape!=(len(X),2) or g.shape!=(len(X),) or not np.isfinite(ratings).all() or len(set(g))<10:
        raise ValueError("invalid cohort")
    transformed=relative(X,neeg,nper)
    subjects=np.array(sorted(set(g)));np.random.default_rng(seed).shuffle(subjects)
    foldmap={s:i%5 for i,s in enumerate(subjects)}
    folds=np.array([foldmap[s] for s in g])
    cases=scenarios()
    results,contrasts={},[]
    for ti,task in enumerate(("valence","arousal")):
        y=(ratings[:,ti]>midpoint).astype(int)
        out={(c.name,m):np.full((len(X),2),np.nan) for c in cases for m in METHODS}
        audit=[]
        for fold in range(5):
            train=np.flatnonzero(folds!=fold);test=np.flatnonzero(folds==fold)
            fit,cal=partition(g,train,seed+fold,4)
            assert not (set(g[fit])&set(g[cal]) or set(g[fit])&set(g[test]) or set(g[cal])&set(g[test]))
            if len(np.unique(y[fit]))!=2:
                raise ValueError("expert-fit partition lacks both classes")
            prior=float(y[fit].mean())
            # Shared raw-feature perturbations for all models, transformed afterwards.
            variants=[perturb(X[test],scale(X[fit]),c,neeg,nper,seed,fold) for c in cases]
            raw=np.concatenate([X[cal],*variants])
            norm=relative(raw,neeg,nper)
            k,b=len(cal),len(test)
            for case in cases:
                out[case.name,"prior"][test]=[prior,0.]
            info={"fold":fold,"fit_groups":len(set(g[fit])),"calibration_groups":len(set(g[cal])),"test_groups":len(set(g[test]))}
            for style,xx,tt in (("original",X,raw),("relative",transformed,norm),("augmented",transformed,norm)):
                rel=crossfit(xx[fit],y[fit],g[fit],neeg,nper,style,seed)
                models,pr=fit_experts(xx[fit],y[fit],neeg,nper,style,seed)
                p,q=predict_experts(models,pr,tt,neeg,nper)
                methods=("equal","ramf") if style!="relative" else ("equal",)
                for method in methods:
                    prob,_,a=fuse(p,q,rel,pr,method)
                    name=style+"_"+method
                    variants_p=[(name,prob)]
                    if style=="augmented":
                        alpha=shrink(prob[:k],y[cal],a[:k],pr)
                        variants_p.append((name+"_shrunk",pr+alpha*(prob-pr)))
                        info[name+"_alpha"]=alpha
                    for label,values in variants_p:
                        for j,c in enumerate(cases):
                            block=slice(k+j*b,k+(j+1)*b)
                            out[c.name,label][test]=np.column_stack((values[block],a[block]))
            audit.append(info)
        for (case,m),v in out.items():
            if not np.isfinite(v).all():raise ValueError("incomplete predictions")
            results[task+"/"+case+"/"+m]={**metrics(y,v[:,0]),"availability":float(v[:,1].mean())}
        results[task+"/cohort"]={"trials":len(y),"participants":len(set(g)),"high_count":int(y.sum()),"folds":audit}
        # Fixed exploratory contrasts, average within participant first.
        for ref,family in (("original_ramf","clean"),("prior","clean"),("augmented_equal","dropout"),("original_ramf","dropout"),("augmented_equal_shrunk","dropout")):
            candidate="augmented_ramf_shrunk" if ref.endswith("shrunk") or family=="clean" else "augmented_ramf"
            names=[c.name for c in cases if (c.kind=="clean" if family=="clean" else c.kind in ("eeg_dropout","peripheral_dropout"))]
            d=[]
            for subject in sorted(set(g)):
                mask=g==subject
                d.append(float(np.mean([np.mean((out[s,ref][mask,0]-y[mask])**2-(out[s,candidate][mask,0]-y[mask])**2) for s in names])))
            contrasts.append({"task":task,"candidate":candidate,"reference":ref,"family":family,**paired_summary(d)})
        results[task+"/matched_coverage"]={c.name:compare(y,(out[c.name,"augmented_ramf_shrunk"][:,0],out[c.name,"augmented_ramf_shrunk"][:,1].astype(bool)),
            (out[c.name,"augmented_equal_shrunk"][:,0],out[c.name,"augmented_equal_shrunk"][:,1].astype(bool))) for c in cases}
    for r,p in zip(contrasts,holm([r["p_value"] for r in contrasts])):r["holm_p"]=p
    return {"results":results,"contrasts":contrasts,"cells":2*len(cases)*len(METHODS)}

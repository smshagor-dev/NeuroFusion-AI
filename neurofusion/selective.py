"""Descriptive matched-coverage comparison on frozen held-out predictions."""
import numpy as np


def matched_risk(y, p, available, count):
    """Expected risk with uniform random tie breaking at a fixed accepted count.

    No labels participate in selection. Not an independently fitted operating gate.
    """
    y,p,a=np.asarray(y),np.asarray(p,float),np.asarray(available)
    if (y.ndim!=1 or p.shape!=y.shape or a.shape!=y.shape or a.dtype!=np.bool_
        or not np.isin(y,[0,1]).all() or not np.isfinite(p).all()
        or np.any((p<0)|(p>1)) or type(count) is not int or count<0 or count>a.sum()):
        raise ValueError("invalid matched-risk inputs")
    if count==0:
        return None
    confidence=np.maximum(p[a],1-p[a])
    error=((p[a]>=.5)!=y[a]).astype(float)
    cutoff=np.sort(confidence)[-count]
    above=confidence>cutoff
    tied=confidence==cutoff
    return float((error[above].sum()+(count-int(above.sum()))*error[tied].mean())/count)


def compare(y, candidate, reference, coverages=(.25,.5,.75,.8,1.0)):
    y=np.asarray(y)
    result=[]
    for fraction in coverages:
        if not 0<fraction<=1:
            raise ValueError("invalid requested coverage")
        p,a=candidate
        q,b=reference
        count=min(int(np.floor(fraction*len(y))),int(np.count_nonzero(a)),int(np.count_nonzero(b)))
        r=matched_risk(y,p,a,count)
        s=matched_risk(y,q,b,count)
        result.append({"target_coverage":fraction,"matched_coverage":count/len(y),
                       "accepted_count":count,"candidate_risk":r,"reference_risk":s,
                       "risk_reduction":None if r is None else s-r})
    return result

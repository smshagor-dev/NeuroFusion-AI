"""Covariance computed on observed channels only, with fixed coordinate embedding."""
import numpy as np
from scipy.signal import butter,sosfiltfilt,resample_poly
from neurofusion.representation import COV_BANDS,N_EEG


def covariance_blocks(eeg):
    x=np.asarray(eeg,float)
    if x.shape!=(32,18000):
        raise ValueError("unexpected EEG window")
    good=np.isfinite(x).all(axis=1)&(np.mean(np.diff(x,axis=1)==0,axis=1)<.99)
    idx=np.flatnonzero(good)
    out=np.full((2,32,32),np.nan)
    if len(idx):
        z=resample_poly(x[idx],1,4,axis=1)
        for k,(lo,hi) in enumerate(COV_BANDS):
            band=sosfiltfilt(butter(4,[lo,hi],fs=250,btype="bandpass",output="sos"),z,axis=1)
            centered=band-band.mean(axis=1,keepdims=True)
            c=centered@centered.T/band.shape[1]
            out[k][np.ix_(idx,idx)]=c
    return out


def embed_covariance(c,keep,shrink=.1):
    """No removed channel contributes to trace, shrinkage, log or embedding."""
    c=np.asarray(c,float);keep=np.asarray(keep,bool)
    if c.shape!=(32,32) or keep.shape!=(32,) or not 0<shrink<=1:
        raise ValueError("invalid covariance geometry")
    idx=np.flatnonzero(keep&np.isfinite(np.diag(c))&(np.diag(c)>0))
    out=np.full((32,32),np.nan)
    if len(idx)>=2:
        block=c[np.ix_(idx,idx)]
        if not np.isfinite(block).all() or not np.allclose(block,block.T):
            raise ValueError("invalid observed covariance")
        n=len(idx)
        normalized=(1-shrink)*block/np.trace(block)+shrink*np.eye(n)/n
        vals,vec=np.linalg.eigh(normalized)
        if np.any(vals<=0):raise ValueError("nonpositive shrunk eigenvalue")
        out[np.ix_(idx,idx)]=(vec*np.log(vals))@vec.T
    i,j=np.triu_indices(32)
    result=out[i,j]
    result[i!=j]*=np.sqrt(2)
    return result

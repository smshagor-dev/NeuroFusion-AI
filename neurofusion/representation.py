"""Window-local log-Euclidean spatial covariance and temporal spectral features."""
import numpy as np
from scipy.signal import butter,sosfiltfilt,resample_poly,welch

BANDS=((4,8),(8,13),(13,30),(30,45))
COV_BANDS=((4,13),(13,45))
N_EEG=32
N_COV=2*32*33//2
N_TEMP=3*32*4


def log_covariance(x,shrink=.1):
    """Trace-normalized shrinkage covariance and isometric symmetric vectorization."""
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[0]<2 or x.shape[1]<x.shape[0] or not 0<shrink<=1:
        raise ValueError("invalid covariance input")
    n=x.shape[0]
    width=n*(n+1)//2
    if not np.isfinite(x).all():
        return np.full(width,np.nan)
    c=np.cov(x,bias=True)
    trace=float(np.trace(c))
    if trace<=0 or np.any(np.diag(c)<=0):
        return np.full(width,np.nan)
    c=(1-shrink)*c/trace+shrink*np.eye(n)/n
    vals,vec=np.linalg.eigh(c)
    if np.any(vals<=0):raise ValueError("nonpositive shrunk eigenvalue")
    matrix=(vec*np.log(vals))@vec.T
    i,j=np.triu_indices(n)
    v=matrix[i,j]
    v[i!=j]*=np.sqrt(2)
    return v


def extract_eeg(eeg,fs=1000):
    """32 channels × 18 s, preserving missingness; fixed local transforms only."""
    x=np.asarray(eeg,float)
    if x.shape!=(32,18*fs) or fs!=1000:
        raise ValueError("unexpected BCMI EEG window")
    valid=np.isfinite(x).all(axis=1)&(np.mean(np.diff(x,axis=1)==0,axis=1)<.99)
    z=np.full((32,4500),np.nan)
    if valid.any():
        z[valid]=resample_poly(x[valid],1,4,axis=1)
    cov=[]
    for lo,hi in COV_BANDS:
        if valid.all():
            band=sosfiltfilt(butter(4,[lo,hi],fs=250,btype="bandpass",output="sos"),z,axis=1)
            cov.extend(log_covariance(band))
        else:
            cov.extend([np.nan]*(32*33//2))
    temp=[]
    for chunk in np.split(z,3,axis=1):
        block=np.full((32,4),np.nan)
        if valid.any():
            f,p=welch(chunk[valid],fs=250,nperseg=500,noverlap=250,axis=1)
            for i,(lo,hi) in enumerate(BANDS):
                block[valid,i]=np.log(np.maximum(p[:,(f>=lo)&(f<hi)].sum(axis=1)*(f[1]-f[0]),1e-20))
            # Flat subwindows are not valid spectral measurements.
            block[np.mean(np.diff(chunk,axis=1)==0,axis=1)>=.99]=np.nan
        temp.extend(block.ravel())
    return np.asarray(cov),np.asarray(temp)

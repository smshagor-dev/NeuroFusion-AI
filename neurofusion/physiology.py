"""Window-local research features. No participant-wide or label-dependent normalization."""
import numpy as np
from scipy.signal import butter,sosfiltfilt,welch,find_peaks
from scipy.ndimage import uniform_filter1d

BANDS=((4,8),(8,13),(13,30),(30,45))


def usable(x,check_spikes=True):
    x=np.asarray(x,float)
    if x.ndim!=1 or len(x)<100 or not np.isfinite(x).all():
        return False
    if np.mean(np.diff(x)==0)>=.99:
        return False
    center=np.median(x)
    mad=np.median(np.abs(x-center))
    if mad<=0:
        return False
    # Unit-invariant spike/plateau screen, not a validated artifact detector.
    extreme=np.mean(np.abs(x-center)>12*1.4826*mad)
    plateau=max(np.mean(x==x.min()),np.mean(x==x.max()))
    return bool((not check_spikes or extreme<=.05) and plateau<=.05)


def filtered(x,fs,low,high):
    if not 0<low<high<fs/2:
        raise ValueError("unsupported filter frequency")
    return sosfiltfilt(butter(4,[low,high],btype="bandpass",fs=fs,output="sos"),x)


def eeg_features(x,fs):
    """Four natural-log band powers from filtered EEG.

    Gaussian differential entropy is an affine transform of log variance,
    so no duplicate entropy features are appended.
    """
    if not usable(x):
        return np.full(4,np.nan)
    z=filtered(x,fs,1,45)
    f,p=welch(z,fs=fs,nperseg=int(2*fs),noverlap=int(fs),detrend="constant")
    return np.array([np.log(max(float(p[(f>=lo)&(f<hi)].sum()*(f[1]-f[0])),1e-20))
                     for lo,hi in BANDS])


def ecg_features(x,fs):
    """Heuristic short-window ECG: median HR, RR IQR, successive RR RMSSD.

    Returns missing for unreliable/insufficient intervals. Not clinical HRV.
    """
    # QRS complexes are legitimate sharp excursions; do not apply the EEG
    # amplitude-outlier gate to ECG. Use interval plausibility after detection.
    if not usable(x,check_spikes=False):
        return np.full(3,np.nan)
    z=filtered(x,fs,5,20)
    center=np.median(z)
    z=z-center
    mad=1.4826*np.median(np.abs(z))
    if mad<=0:
        return np.full(3,np.nan)
    if np.quantile(z,.995)<-np.quantile(z,.005):
        z=-z
    peaks,_=find_peaks(z,distance=max(1,int(.30*fs)),prominence=3*mad,
                       height=2*mad)
    rr=np.diff(peaks)/fs
    valid=(rr>=.30)&(rr<=2.)
    if len(rr)<8 or valid.mean()<.8 or valid.sum()<8:
        return np.full(3,np.nan)
    # Never bridge rejected intervals when computing successive differences.
    pairs=valid[:-1]&valid[1:]
    if pairs.sum()<6:
        return np.full(3,np.nan)
    r=rr[valid]
    return np.array([60/np.median(r),1000*(np.quantile(r,.75)-np.quantile(r,.25)),
                     1000*np.sqrt(np.mean(np.diff(rr)[pairs]**2))])


def eda_features(x,fs):
    """Slow trend plus residual descriptors; not validated SCR/tonic decomposition."""
    if not usable(x) or fs<=3:
        return np.full(3,np.nan)
    smooth=sosfiltfilt(butter(3,1.5,btype="lowpass",fs=fs,output="sos"),x)
    trend=uniform_filter1d(smooth,size=max(1,int(4*fs)),mode="nearest")
    residual=smooth-trend
    seconds=len(x)/fs
    slope=(np.mean(trend[-int(fs):])-np.mean(trend[:int(fs)]))/max(seconds-1,1)
    return np.array([np.median(trend),slope,np.sqrt(np.mean(residual**2))])


def emg_features(x,fs):
    """Optional EMG research descriptors for later independent validation."""
    if not usable(x):
        return np.full(3,np.nan)
    z=filtered(x,fs,20,min(100,fs*.45))
    return np.array([np.sqrt(np.mean(z**2)),np.mean(np.abs(z)),np.mean(np.abs(np.diff(z)))])


def asymmetry(relative_eeg,pairs):
    """Left-minus-right log-relative power; absent channels propagate NaN."""
    x=np.asarray(relative_eeg,float)
    if x.ndim!=2 or x.shape[1]%4:
        raise ValueError("invalid EEG band layout")
    bands=x.reshape(len(x),-1,4)
    if any(a==b or min(a,b)<0 or max(a,b)>=bands.shape[1] for a,b in pairs):
        raise ValueError("invalid homologous electrode pair")
    return np.concatenate([bands[:,a]-bands[:,b] for a,b in pairs],axis=1) if pairs else np.empty((len(x),0))

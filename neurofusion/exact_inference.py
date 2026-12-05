"""Exhaustive paired sign flips for small-cohort conditional inference."""
import numpy as np


def exact_sign_flip(differences):
    d=np.asarray(differences,dtype=float)
    if d.ndim!=1 or not 1<=len(d)<=20 or not np.isfinite(d).all():
        raise ValueError("finite paired sample of 1–20 participants required")
    # Enumerate signed sums by doubling; avoid a 2**n by n sign matrix.
    sums=np.array([0.0])
    for value in d:
        sums=np.concatenate((sums+value,sums-value))
    observed=abs(float(d.sum()))
    # Same tolerance on mean as the original Monte Carlo implementation.
    return float(np.mean(np.abs(sums)>=observed-1e-12*len(d)))

import unittest
import numpy as np
from neurofusion.masked_covariance import embed_covariance
from neurofusion.representation import log_covariance

class MaskedCovarianceTests(unittest.TestCase):
    def test_clean_matches_original(self):
        x=np.random.default_rng(42).normal(size=(32,500))
        c=np.cov(x,bias=True)
        np.testing.assert_allclose(embed_covariance(c,np.ones(32,bool)),log_covariance(x),atol=1e-10)
    def test_dropped_values_do_not_contribute(self):
        x=np.random.default_rng(42).normal(size=(32,500))
        c=np.cov(x,bias=True)
        keep=np.arange(32)%2==0
        expected=embed_covariance(c,keep)
        c[~keep,:]=np.nan;c[:,~keep]=np.nan
        np.testing.assert_allclose(expected,embed_covariance(c,keep))
        i,j=np.triu_indices(32)
        self.assertTrue(np.isnan(expected[~(keep[i]&keep[j])]).all())
    def test_complete_loss(self):
        self.assertTrue(np.isnan(embed_covariance(np.eye(32),np.zeros(32,bool))).all())

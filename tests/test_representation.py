import unittest
import numpy as np
from neurofusion.representation import log_covariance,extract_eeg,N_COV,N_TEMP

class RepresentationTests(unittest.TestCase):
    def test_scale_invariance_and_spd(self):
        x=np.random.default_rng(42).normal(size=(4,500))
        a=log_covariance(x)
        np.testing.assert_allclose(a,log_covariance(10*x),atol=1e-10)
        self.assertEqual(a.shape,(10,))
        self.assertTrue(np.isfinite(log_covariance(np.repeat(x[:1],4,axis=0))).all())
    def test_missing_covariance(self):
        x=np.ones((4,500));x[0,0]=np.nan
        self.assertTrue(np.isnan(log_covariance(x)).all())
    def test_raw_window(self):
        x=np.random.default_rng(42).normal(size=(32,18000))
        c,t=extract_eeg(x)
        self.assertEqual(c.shape,(N_COV,))
        self.assertEqual(t.shape,(N_TEMP,))
        self.assertTrue(np.isfinite(c).all() and np.isfinite(t).all())
        x[0]=0
        c,t=extract_eeg(x)
        self.assertTrue(np.isnan(c).all())
        self.assertTrue(np.isnan(t.reshape(3,32,4)[:,0]).all())

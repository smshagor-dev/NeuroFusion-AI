import unittest
import numpy as np
from neurofusion.physiology import usable,eeg_features,ecg_features,eda_features,asymmetry

class PhysiologyTests(unittest.TestCase):
    def test_spectral_band(self):
        t=np.arange(18000)/1000
        v=eeg_features(np.sin(2*np.pi*10*t),1000)
        self.assertEqual(int(v.argmax()),1)
    def test_flat_and_nonfinite_rejected(self):
        self.assertFalse(usable(np.ones(18000)))
        x=np.ones(18000);x[0]=np.nan
        self.assertTrue(np.isnan(eeg_features(x,1000)).all())
        self.assertTrue(np.isnan(ecg_features(x,1000)).all())
    def test_synthetic_ecg_regular_beats(self):
        t=np.arange(18000)/1000
        x=.01*np.sin(2*np.pi*3*t)
        for peak in np.arange(.5,18,1):
            x+=np.exp(-.5*((t-peak)/.018)**2)
        f=ecg_features(x,1000)
        self.assertTrue(np.isfinite(f).all())
        self.assertAlmostEqual(f[0],60,delta=2)
        self.assertLess(f[2],10)
    def test_eda_trend(self):
        t=np.arange(18000)/1000
        f=eda_features(.1*t+.03*np.sin(2*np.pi*.5*t),1000)
        self.assertTrue(np.isfinite(f).all())
        self.assertGreater(f[1],0)
    def test_asymmetry_propagates_missing(self):
        x=np.array([[1.,2.,3.,4.,.5,1,1.5,2],[1,2,3,4,np.nan,np.nan,np.nan,np.nan]])
        z=asymmetry(x,[(0,1)])
        np.testing.assert_array_equal(z[0],[.5,1,1.5,2])
        self.assertTrue(np.isnan(z[1]).all())

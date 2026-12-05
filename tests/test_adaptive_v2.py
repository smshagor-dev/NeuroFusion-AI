import unittest
import numpy as np
from neurofusion.adaptive_v2 import relative, perturb, shrink, evaluate, scale
from neurofusion.robustness import Scenario

class AdaptiveTests(unittest.TestCase):
    def test_relative_power_invariant_to_common_log_offset(self):
        X=np.array([[1.,2.,3.,4.,5.,6.,7.]])
        Y=X.copy();Y[:,:4]+=100
        np.testing.assert_allclose(relative(X,1,1),relative(Y,1,1))
        self.assertAlmostEqual(np.exp(relative(X,1,1)[0,:4]).sum(),1)
    def test_missing_and_grouped_dropout(self):
        X=np.ones((20,11));X[0,:4]=np.nan
        out=perturb(X,scale(X),Scenario("eeg_dropout",.5),2,1,42,0)
        self.assertTrue(np.isnan(out[0,:4]).all())
        self.assertTrue(np.all(np.isnan(out[:,:8]).reshape(20,2,4)==np.isnan(out[:,:8]).reshape(20,2,4)[:,:,:1]))
        np.testing.assert_array_equal(out[:,8:],X[:,8:])
    def test_shrink_prior(self):
        self.assertEqual(shrink(np.array([.99,.01]),np.array([0,1]),np.ones(2,bool),.5),0.)
    def test_full_fixture(self):
        rng=np.random.default_rng(42);g=np.repeat(np.arange(20),4)
        y=np.tile([0,1,0,1],20)
        X=rng.normal(size=(80,11))
        X[:,0]+=y
        r=evaluate(X,np.column_stack((y,1-y)),g,2,1,.5)
        self.assertEqual(r["cells"],544)
        self.assertEqual(len(r["contrasts"]),10)
        self.assertEqual(r["results"]["valence/all_loss:1:r0/augmented_ramf"]["availability"],0)

import unittest
import numpy as np
from neurofusion.sensitivity import refit_clean, METHODS


class SensitivityTests(unittest.TestCase):
    def test_midpoint_excluded_predictions_and_label_isolation(self):
        rng=np.random.default_rng(42)
        g=np.repeat(np.arange(24),5);f=g%3
        y=np.tile([0,1,0,1,0],24)
        X=rng.normal(size=(len(g),152));X[:,0]+=2*y
        keep=np.tile([True,True,True,True,False],24)
        a=refit_clean(X,y,g,f,keep,inner_folds=2)
        y[~keep]=1-y[~keep]
        b=refit_clean(X,y,g,f,keep,inner_folds=2)
        for m in METHODS:
            self.assertTrue(np.isnan(a[m][~keep]).all())
            self.assertTrue(np.isfinite(a[m][keep]).all())
            np.testing.assert_array_equal(a[m],b[m])

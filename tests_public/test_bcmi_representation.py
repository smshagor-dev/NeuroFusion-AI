import unittest
import numpy as np
from neurofusion.bcmi_representation import fit_predict,representations
from neurofusion.representation import N_COV,N_TEMP

class NestedTests(unittest.TestCase):
    def test_test_label_isolation(self):
        g=np.repeat(np.arange(12),4)
        y=np.tile([0,1,0,1],12)
        X=np.random.default_rng(42).normal(size=(48,8))
        X[:,0]+=y
        fit=np.arange(40);test=np.arange(40,48)
        for kind in ("linear","rbf"):
            a,selection=fit_predict(X,y,g,fit,test,kind)
            yy=y.copy();yy[test]=1-yy[test]
            b,other=fit_predict(X,yy,g,fit,test,kind)
            np.testing.assert_array_equal(a,b)
            self.assertEqual(selection,other)
        with self.assertRaisesRegex(ValueError,"leakage"):
            fit_predict(X,y,g,fit,np.array([0]),"linear")
    def test_view_widths(self):
        x=np.zeros((2,134+N_COV+N_TEMP))
        self.assertEqual({k:v.shape[1] for k,v in representations(x).items()},
            {"spectral":134,"covariance":1062,"temporal":390,"combined":1574})

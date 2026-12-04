import unittest

import numpy as np

from neurofusion.fusion import quality, learn_reliability, fuse, fit_fold, evaluate, METHODS


def fixture():
    rng = np.random.default_rng(42)
    groups = np.repeat(np.arange(12),4)
    y = np.tile([0,1,0,1],12)
    X = rng.normal(size=(48,152))
    X[:,0] += 3*y
    X[:,128] += y
    return X,np.column_stack((y,1-y)),groups,groups%3


class FusionTests(unittest.TestCase):
    def setUp(self):
        y = np.array([0,1]*8)
        self.p = np.column_stack((0.1+0.8*y, np.full(len(y),0.5)))
        self.q = np.ones_like(self.p)
        self.rel = learn_reliability(self.p,self.q,y)

    def test_quality_fraction(self):
        X = np.ones((3,152))
        X[0,:64] = np.nan
        X[1,128:] = np.nan
        np.testing.assert_array_equal(quality(X),[[0.5,1],[1,0],[1,1]])

    def test_reliable_modality_has_greater_weight(self):
        _,w,_ = fuse(self.p,self.q,self.rel,0.5)
        self.assertTrue(np.all(w[:,0]>w[:,1]))
        np.testing.assert_allclose(w.sum(axis=1),1)

    def test_quality_only_and_equal(self):
        p = np.array([[0.8,0.2]])
        q = np.array([[0.25,1]])
        _,w,_ = fuse(p,q,self.rel,0.5,"quality")
        np.testing.assert_allclose(w,[[0.2,0.8]])
        f,w,_ = fuse(p,q,self.rel,0.5,"equal")
        np.testing.assert_allclose(f,[0.5])

    def test_missing_and_all_missing(self):
        p = np.array([[0.8,0.2],[0.8,0.2]])
        q = np.array([[0,1],[0,0]])
        for method in METHODS:
            f,w,a = fuse(p,q,self.rel,0.4,method)
            np.testing.assert_allclose(f,[0.2,0.4])
            np.testing.assert_array_equal(w,[[0,1],[0,0]])
            np.testing.assert_array_equal(a,[True,False])

    def test_untrained_modality_excluded(self):
        q = self.q.copy()
        q[:,0] = 0
        rel = learn_reliability(self.p,q,np.array([0,1]*8))
        _,w,_ = fuse(self.p,self.q,rel,0.5)
        np.testing.assert_array_equal(w[:,0],0)

    def test_invalid_probability_rejected(self):
        with self.assertRaises(ValueError):
            fuse([[1.1,0.3]],[[1,1]],self.rel,0.5)

    def test_outer_label_invariance(self):
        X,y,g,f = fixture()
        train,test = np.flatnonzero(f!=0),np.flatnonzero(f==0)
        a = y[:,0].copy()
        p,q,r,prior = fit_fold(X,a,g,train,test,inner_folds=2)
        a[test] = 1-a[test]
        p2,q2,r2,prior2 = fit_fold(X,a,g,train,test,inner_folds=2)
        np.testing.assert_array_equal(p,p2)
        np.testing.assert_array_equal(q,q2)
        for key in r:
            np.testing.assert_array_equal(r[key],r2[key])
        self.assertEqual(prior,prior2)

    def test_paired_nested_evaluation(self):
        X,y,g,f = fixture()
        X[0] = np.nan
        X[1,:128] = np.nan
        summary,rows = evaluate(X,y,g,f,inner_folds=2)
        self.assertEqual(len(summary),8)
        self.assertEqual(len(rows),8*len(X))
        for task,m,i,target,p,a,w0,w1,*_ in rows:
            self.assertTrue(0 <= p <= 1)
            self.assertAlmostEqual(w0+w1,float(a))
            if i==0:
                self.assertFalse(a)
                self.assertEqual(p,0.5)
            if i==1:
                self.assertEqual(w0,0)
                self.assertEqual(w1,1)

    def test_entire_outer_fold_missing_modality(self):
        X,y,g,f = fixture()
        X[f==0,:128] = np.nan
        train,test = np.flatnonzero(f!=0),np.flatnonzero(f==0)
        p,q,rel,prior = fit_fold(X,y[:,0],g,train,test,inner_folds=2)
        _,w,a = fuse(p,q,rel,prior)
        np.testing.assert_array_equal(w[:,0],0)
        np.testing.assert_array_equal(w[:,1],1)
        self.assertTrue(a.all())

    def test_group_leakage_rejected(self):
        X,y,g,f = fixture()
        f[0] = 2
        with self.assertRaisesRegex(ValueError,"leakage"):
            evaluate(X,y,g,f,inner_folds=2)

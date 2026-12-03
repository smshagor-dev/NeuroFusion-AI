import unittest

import numpy as np
from scipy.special import expit

from neurofusion.uncertainty import (entropy, partition, fit_calibrator, calibrated,
    choose_threshold, select, reliability_diagram, risk_curve, evaluate)
from neurofusion.fusion import fit_fold, fuse
from neurofusion.uncertainty import modality_contribution


def fixture():
    rng = np.random.default_rng(42)
    g = np.repeat(np.arange(24),4)
    y = np.tile([0,1,0,1],24)
    X = rng.normal(size=(len(g),152))
    X[:,0] += 3*y
    X[:,128] += y
    return X,np.column_stack((y,1-y)),g,g%3


class UncertaintyTests(unittest.TestCase):
    def test_entropy_bounds(self):
        np.testing.assert_allclose(entropy([0,.5,1]),[0,1,0])
        with self.assertRaises(ValueError):
            entropy([np.nan])

    def test_group_partition(self):
        X,y,g,f = fixture()
        train = np.flatnonzero(f!=0)
        a,b = partition(g,train,42,2)
        self.assertFalse(set(g[a])&set(g[b]))
        self.assertEqual(set(np.r_[a,b]),set(train))

    def test_calibration_and_missing_identity(self):
        y = np.tile([0,1],20)
        p = .2+.6*y
        a = np.ones(40,bool)
        a[0] = False
        model,info = fit_calibrator(p,y,a)
        self.assertEqual(info["status"],"fitted")
        result = calibrated(model,p,a)
        self.assertEqual(result[0],p[0])
        self.assertTrue(np.all((result>=0)&(result<=1)))

    def test_insufficient_calibration_is_explicit(self):
        p = np.array([.2,.8])
        a = np.ones(2,bool)
        model,info = fit_calibrator(p,[0,1],a)
        self.assertIsNone(model)
        self.assertEqual(info["status"],"identity_insufficient_calibration")
        np.testing.assert_array_equal(calibrated(model,p,a),p)

    def test_negative_slope_fallback(self):
        y = np.tile([0,1],20)
        model,info = fit_calibrator(.8-.6*y,y,np.ones(40,bool))
        self.assertIsNone(model)
        self.assertEqual(info["status"],"identity_nonpositive_slope")

    def test_abstention_and_ties(self):
        p = np.array([.9,.8,.8,.99])
        a = np.array([True,True,True,False])
        t = choose_threshold(p,a,.5)
        np.testing.assert_array_equal(select(p,a,t),[True,True,True,False])
        self.assertIsNone(choose_threshold(p,~np.ones(4,bool)))
        self.assertFalse(select(p,a,None).any())

    def test_reliability_and_risk(self):
        p = [.9,.9,.2,1.0]
        y = [1,0,0,0]
        a = np.array([True,True,True,False])
        d = reliability_diagram(y,p,a)
        self.assertAlmostEqual(d["ece"],1/3)
        curve = risk_curve(y,p,a)
        self.assertEqual(len(curve),3)
        self.assertAlmostEqual(curve[1]["coverage"],.5)
        self.assertAlmostEqual(curve[1]["risk"],.5)
        self.assertAlmostEqual(curve[-1]["coverage"],.75)
        self.assertAlmostEqual(curve[-1]["risk"],1/3)

    def test_exact_expert_logit_and_modality_delta(self):
        X,y,g,f = fixture()
        X[0,:128] = np.nan
        X[1,128] = np.nan
        train,test = np.flatnonzero(f!=0),np.flatnonzero(f==0)
        p,q,rel,prior,c,b = fit_fold(X,y[:,0],g,train,test,inner_folds=2,explain=True)
        for m,v in enumerate((slice(0,128),slice(128,152))):
            a = q[:,m]>0
            np.testing.assert_allclose(expit(c[a,v].sum(axis=1)+b[a,m]),p[a,m])
            self.assertTrue(np.isnan(c[~a,v]).all())
        raw,w,a = fuse(p,q,rel,prior)
        np.testing.assert_allclose(prior+modality_contribution(p,w,prior).sum(axis=1),raw)

    def test_calibration_and_test_labels_isolated(self):
        X,y,g,f = fixture()
        train,test = np.flatnonzero(f!=0),np.flatnonzero(f==0)
        fit,cal = partition(g,train,42,2)
        p,q,rel,prior = fit_fold(X,y[:,0],g,fit,np.r_[cal,test],inner_folds=2)
        y[test,0] = 1-y[test,0]
        p2,q2,rel2,prior2 = fit_fold(X,y[:,0],g,fit,np.r_[cal,test],inner_folds=2)
        np.testing.assert_array_equal(p,p2)
        raw,_,a = fuse(p,q,rel,prior)
        raw2,_,a2 = fuse(p2,q2,rel2,prior2)
        k=len(cal)
        m1,_=fit_calibrator(raw[:k],y[cal,0],a[:k])
        m2,_=fit_calibrator(raw2[:k],y[cal,0],a2[:k])
        np.testing.assert_array_equal(calibrated(m1,raw,a),calibrated(m2,raw2,a2))

    def test_nested_selective_evaluation(self):
        X,y,g,f = fixture()
        X[0] = np.nan
        summary,rows,exp = evaluate(X,y,g,f,inner_folds=2)
        self.assertEqual(len(summary),8)
        self.assertEqual(len(rows),8*len(X))
        for task,m,i,target,p,a,s,h,*_ in rows:
            if i==0:
                self.assertFalse(a)
                self.assertFalse(s)
                self.assertIsNone(h)
        self.assertEqual(exp["valence"]["logit_contributions"].shape,X.shape)
        for report in summary.values():
            self.assertLessEqual(report["coverage"],report["availability"])
            self.assertEqual(report["accepted"]+report["abstained"],len(X))

    def test_leakage_rejected(self):
        X,y,g,f = fixture()
        f[0] = 2
        with self.assertRaisesRegex(ValueError,"leakage"):
            evaluate(X,y,g,f,inner_folds=2)

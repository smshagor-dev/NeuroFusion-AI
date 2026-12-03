import unittest

import numpy as np

from neurofusion.robustness import (Scenario, scenarios, training_scale, corrupt,
                                   evaluate, METHODS)
from neurofusion.uncertainty import evaluate as clean_evaluate


def fixture():
    rng = np.random.default_rng(42)
    g = np.repeat(np.arange(24),4)
    y = np.tile([0,1,0,1],24)
    X = rng.normal(size=(len(g),152))
    X[:,0] += 3*y
    X[:,128] += y
    X[0] = np.nan
    return X,np.column_stack((y,1-y)),g,g%3


class RobustnessTests(unittest.TestCase):
    def test_matrix_count_and_unique_keys(self):
        cases = scenarios()
        self.assertEqual(len(cases),34)
        self.assertEqual(len({s.name for s in cases}),34)
        self.assertEqual(2*len(METHODS)*len(cases),408)

    def test_training_scale_missing_and_constant(self):
        X = np.ones((3,152))
        X[:,0] = np.nan
        X[:,1] = [1,2,3]
        scale = training_scale(X)
        self.assertEqual(scale[0],0)
        self.assertAlmostEqual(scale[1],np.std([1,2,3]))
        self.assertEqual(scale[2],0)

    def test_dropout_channel_grouping_nested_and_immutable(self):
        X = np.ones((20,152))
        scale = np.ones(152)
        low = corrupt(X,scale,Scenario("eeg_dropout",.25),42,0)
        high = corrupt(X,scale,Scenario("eeg_dropout",.75),42,0)
        np.testing.assert_array_equal(low,corrupt(X,scale,Scenario("eeg_dropout",.25),42,0))
        self.assertTrue(np.all(~np.isnan(low)|np.isnan(high)))
        grouped = np.isnan(low[:,:128]).reshape(20,32,4)
        self.assertTrue(np.all(grouped==grouped[:,:,:1]))
        np.testing.assert_array_equal(high[:,128:],X[:,128:])
        np.testing.assert_array_equal(X,1)

    def test_peripheral_dropout_keeps_eeg(self):
        X = np.ones((20,152))
        out = corrupt(X,np.ones(152),Scenario("peripheral_dropout",.5),42,0)
        np.testing.assert_array_equal(out[:,:128],X[:,:128])
        grouped = np.isnan(out[:,128:]).reshape(20,8,3)
        self.assertTrue(np.all(grouped==grouped[:,:,:1]))

    def test_gaussian_shared_direction_and_preserved_missingness(self):
        X = np.ones((4,152))
        X[0,0] = np.nan
        scale = np.ones(152)
        a = corrupt(X,scale,Scenario("gaussian",.25),42,0)
        b = corrupt(X,scale,Scenario("gaussian",1),42,0)
        np.testing.assert_allclose(b-X,4*(a-X),atol=1e-14)
        np.testing.assert_array_equal(np.isnan(a),np.isnan(X))
        c = corrupt(X,scale,Scenario("gaussian",.25,1),42,0)
        self.assertFalse(np.array_equal(a[1:],c[1:]))

    def test_shift_and_full_loss(self):
        X = np.ones((2,152))
        scale = np.arange(152,dtype=float)
        np.testing.assert_array_equal(corrupt(X,scale,Scenario("shift",2),42,0),X+2*scale)
        out = corrupt(X,scale,Scenario("all_loss",1),42,0)
        self.assertTrue(np.isnan(out).all())

    def test_invalid_scenario(self):
        with self.assertRaises(ValueError):
            corrupt(np.ones((2,152)),np.ones(152),Scenario("eeg_dropout",2),42,0)

    def test_paired_evaluation_and_clean_equivalence(self):
        X,y,g,f = fixture()
        summary,rows = evaluate(X,y,g,f,inner_folds=2,repeats=1)
        self.assertEqual(len(rows),2*len(scenarios(1))*len(METHODS)*len(X))
        clean,clean_rows,_ = clean_evaluate(X,y,g,f,inner_folds=2)
        lookup = {(task,m,i):(p,a,s) for task,m,i,_,p,a,s,*_ in clean_rows}
        for task,case,m,i,_,p,a,s,w0,w1,*_ in rows:
            self.assertAlmostEqual(w0+w1,float(a))
            self.assertFalse(s and not a)
            if case=="clean:0:r0" and (task,m,i) in lookup:
                p0,a0,s0 = lookup[task,m,i]
                self.assertAlmostEqual(p,p0,places=12)
                self.assertEqual(a,a0)
                self.assertEqual(s,s0)
            if case=="all_loss:1:r0":
                self.assertFalse(a)
                self.assertFalse(s)
                self.assertEqual(p,.5)
            if case=="eeg_loss:1:r0":
                self.assertEqual(w0,0)
        self.assertIsNone(summary["valence/all_loss:1:r0/ramf_calibrated"]["selective_risk"])

    def test_label_invariance_for_heldout_fold(self):
        X,y,g,f = fixture()
        _,a = evaluate(X,y,g,f,inner_folds=2,repeats=1)
        y[f==0] = 1-y[f==0]
        _,b = evaluate(X,y,g,f,inner_folds=2,repeats=1)
        for old,new in zip(a,b):
            if f[old[3]]==0:
                self.assertEqual(old[:4],new[:4])
                self.assertEqual(old[5:],new[5:])

    def test_leakage_rejected(self):
        X,y,g,f = fixture()
        f[0] = 2
        with self.assertRaisesRegex(ValueError,"leakage"):
            evaluate(X,y,g,f,inner_folds=2,repeats=1)

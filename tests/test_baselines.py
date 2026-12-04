import unittest

import numpy as np

from neurofusion.baselines import evaluate, fit_predict, metrics


def fixture():
    rng = np.random.default_rng(42)
    groups = np.repeat(np.arange(12), 4)
    y = np.tile([0, 1, 0, 1], 12)
    X = rng.normal(size=(48, 152))
    X[:, 0] += y*3
    X[:, 128] += y*3
    folds = groups % 3
    return X, np.column_stack((y, 1-y)), groups, folds


class BaselineTests(unittest.TestCase):
    def test_lr_nested_oof_and_late_fusion(self):
        X, y, groups, folds = fixture()
        X[0] = np.nan
        X[1, :128] = np.nan
        summary, records = evaluate(X, y, groups, folds, inner_folds=2, kinds=("lr",))
        self.assertEqual(len(summary), 8)
        self.assertEqual(len(records), 8*len(groups))
        r = {(task, name, i): (p, a) for task, name, i, _, p, a in records}
        self.assertEqual(r["valence", "lr_late_equal", 0], (0.5, False))
        self.assertEqual(r["valence", "lr_late_equal", 1],
                         r["valence", "lr_peripheral", 1])
        self.assertTrue(all(0 <= p <= 1 for _, _, _, _, p, _ in records))

    def test_outer_leakage_rejected(self):
        X, y, groups, folds = fixture()
        folds[0] = 2
        with self.assertRaisesRegex(ValueError, "leakage"):
            evaluate(X, y, groups, folds, kinds=("lr",))

    def test_svm_group_calibrated(self):
        X, y, groups, folds = fixture()
        p, a, _ = fit_predict(X[:, :3], y[:, 0], groups,
                               np.flatnonzero(folds != 0), np.flatnonzero(folds == 0),
                               "svm", inner_folds=2)
        self.assertTrue(a.all())
        self.assertTrue(np.all((p >= 0) & (p <= 1)))

    def test_rf_probabilities(self):
        X, y, groups, folds = fixture()
        p, _, _ = fit_predict(X[:, :3], y[:, 0], groups,
                              np.flatnonzero(folds != 0), np.flatnonzero(folds == 0),
                              "rf", inner_folds=2)
        self.assertTrue(np.all((p >= 0) & (p <= 1)))

    def test_single_class_metric_is_undefined(self):
        m = metrics(np.zeros(3), np.array([0.1, 0.2, 0.3]))
        self.assertIsNone(m["balanced_accuracy"])
        self.assertIsNone(m["macro_f1"])
        self.assertAlmostEqual(m["brier"], 0.14/3)

    def test_holdout_labels_do_not_change_prediction(self):
        X, y, groups, folds = fixture()
        train, test = np.flatnonzero(folds != 0), np.flatnonzero(folds == 0)
        a = y[:, 0].copy()
        p, _, info = fit_predict(X, a, groups, train, test, "lr", inner_folds=2)
        a[test] = 1-a[test]
        q, _, other = fit_predict(X, a, groups, train, test, "lr", inner_folds=2)
        np.testing.assert_array_equal(p, q)
        self.assertEqual(info, other)

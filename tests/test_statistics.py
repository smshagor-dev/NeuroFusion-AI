import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neurofusion.robustness import evaluate, scenarios, METHODS
from neurofusion.statistics import paired_summary, holm, compare, read_cells, HEADER, descriptive


class StatisticalTests(unittest.TestCase):
    def test_exact_sign_flip(self):
        r=paired_summary([1,1,1,1],draws=100)
        self.assertEqual(r["p_value"],.125)
        self.assertEqual(r["ci95"],[1,1])
        self.assertIsNone(r["cohen_dz"])

    def test_monte_carlo_reproducible(self):
        a=paired_summary(np.arange(20),draws=100)
        self.assertEqual(a,paired_summary(np.arange(20),draws=100))
        self.assertGreater(a["p_value"],0)

    def test_zero_and_small_sample(self):
        self.assertEqual(paired_summary([0,0],draws=100)["p_value"],1)
        self.assertIsNone(paired_summary([1],draws=100)["p_value"])

    def test_holm_keeps_family_size(self):
        np.testing.assert_allclose(holm([.03,.01,.04]),[.06,.03,.06])
        self.assertEqual(holm([.01,None]),[.02,None])

    def test_full_408_cell_synthetic_execution_and_pairing(self):
        rng=np.random.default_rng(42)
        groups=np.repeat(np.arange(24),4)
        folds=groups%3
        y=np.tile([0,1,0,1],24)
        targets=np.column_stack((y,1-y))
        X=rng.normal(size=(len(y),152))
        X[:,0]+=2*y
        X[0]=np.nan
        trials=np.tile(np.arange(4),24)
        _,rows=evaluate(X,targets,groups,folds,inner_folds=2)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"predictions.csv"
            with path.open("w",newline="") as handle:
                writer=csv.writer(handle)
                writer.writerow(HEADER)
                writer.writerows((task,case,m,groups[i],trials[i],folds[i],target,p,a,s,*tail)
                                 for task,case,m,i,target,p,a,s,*tail in rows)
            cells=read_cells(path,targets,groups,trials,folds)
            self.assertEqual(len(cells),408)
            result=compare(cells,targets,groups,draws=100)
            self.assertEqual(len(result),12)
            self.assertTrue(all(r["n"]==24 for r in result))
            self.assertEqual(len(descriptive(cells,targets,groups)),408)
            with path.open("a",newline="") as handle:
                task,case,m,i,target,p,a,s,*tail=rows[0]
                csv.writer(handle).writerow((task,case,m,groups[i],trials[i],folds[i],target,p,a,s,*tail))
            with self.assertRaisesRegex(ValueError,"duplicate"):
                read_cells(path,targets,groups,trials,folds)

    def test_repeated_scenarios_not_independent(self):
        groups=np.repeat(np.arange(3),2)
        y=np.tile([0,1],3)
        targets=np.column_stack((y,y))
        cells={}
        for task in ("valence","arousal"):
            for s in scenarios():
                for m in METHODS:
                    p=.2+.6*y if m.startswith("ramf") else np.full(len(y),.5)
                    cells[task,s.name,m]=np.column_stack((p,np.ones(len(y)),np.ones(len(y))))
        r=compare(cells,targets,groups,draws=100)
        self.assertEqual(r[0]["n"],3)
        self.assertEqual(r[0]["scenario_count"],18)
        self.assertAlmostEqual(r[0]["mean_difference"],.21)

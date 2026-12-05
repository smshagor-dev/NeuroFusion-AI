import unittest
import numpy as np
from neurofusion.selective import matched_risk, compare


class SelectiveTests(unittest.TestCase):
    def test_uniform_ties(self):
        y=[1,0,1,0]
        p=[.9,.9,.8,.8]
        self.assertAlmostEqual(matched_risk(y,p,np.ones(4,bool),1),.5)

    def test_exact_common_coverage(self):
        a=np.array([True,True,False,False])
        b=np.ones(4,bool)
        r=compare([1,0,1,0],([.9,.1,.9,.1],a),([.9,.9,.9,.9],b),[1.0])[0]
        self.assertEqual(r["matched_coverage"],.5)
        self.assertAlmostEqual(r["risk_reduction"],.5)

    def test_all_missing(self):
        self.assertIsNone(matched_risk([1],[.9],np.zeros(1,bool),0))

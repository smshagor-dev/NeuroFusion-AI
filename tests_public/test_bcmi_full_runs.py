import unittest
import numpy as np
from neurofusion.bcmi_full_runs import trial_starts,splits,RECORDINGS,KNOWN_INVALID

class ExpandedTests(unittest.TestCase):
    def test_pinned_inventory(self):
        self.assertEqual(len(RECORDINGS),94)
        self.assertNotIn((6,5),RECORDINGS)
        self.assertIn(KNOWN_INVALID,RECORDINGS)
    def test_duplicate_zero_onsets_rejected(self):
        rows=[{"onset":str(v),"trial_type":"1"} for v in [0]*12+[10,60,110,160,210,260]]
        with self.assertRaisesRegex(ValueError,"unique positive"):
            trial_starts(rows)
    def test_valid_annotations(self):
        rows=[{"onset":str(10+45*i),"trial_type":"1"} for i in range(18)]
        self.assertEqual(len(trial_starts(rows)),18)
    def test_subject_run_holdout_complete(self):
        eligible=[(p,r) for p,r in RECORDINGS if (p,r)!=KNOWN_INVALID]
        g=np.array([p for p,r in eligible]);runs=np.array([r for p,r in eligible])
        for mode in (False,True):
            count=np.zeros(len(g),int)
            for _,fit,cal,test in splits(g,runs,mode):
                count[test]+=1
                self.assertFalse(set(g[fit])&set(g[test]))
                self.assertFalse(set(g[cal])&set(g[test]))
                if mode:
                    self.assertFalse(set(runs[fit])&set(runs[test]))
                    self.assertFalse(set(runs[cal])&set(runs[test]))
            np.testing.assert_array_equal(count,np.ones(len(g),int))

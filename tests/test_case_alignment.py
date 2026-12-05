import unittest
import numpy as np
from neurofusion.case_replication import extract

class CaseAlignmentTests(unittest.TestCase):
    def fixture(self):
        # Continuous common-clock grids, eight 22-second videos.
        ta=np.arange(0,8*22000,50);tp=np.arange(0,8*22000)
        av=ta//22000+1
        pv=tp//22000+1
        # The second video begins 100 ms later in annotation labels.
        av[(ta>=22000)&(ta<22100)]=1
        ann=np.column_stack((ta,np.full(len(ta),6.),np.full(len(ta),4.),av))
        phys=np.column_stack((tp,np.tile(np.sin(tp/10)[:,None],(1,8)),pv))
        return ann,phys
    def test_overlap_with_different_label_onsets(self):
        a,p=self.fixture()
        x,y,alignment=extract(a,p)
        self.assertEqual(x.shape,(8,26))
        self.assertEqual(alignment[1]["onset_delta_ms"],100)
        self.assertEqual(alignment[1]["annotation_samples"],360)
        self.assertEqual(alignment[1]["physiological_samples"],18000)
        np.testing.assert_array_equal(y,np.tile([6.,4.],(8,1)))
    def test_missing_video_rejected(self):
        a,p=self.fixture()
        a[a[:,-1]==2,-1]=1
        with self.assertRaisesRegex(ValueError,"missing or noncontiguous"):
            extract(a,p)

import unittest
import numpy as np
from neurofusion.dens_v2 import trial_alignment,channel_layout

class AlignmentTests(unittest.TestCase):
    def fixture(self):
        return ([{"trial_type":"stm","label":"neutral_1_1","onset":"1001"},
                 {"trial_type":"vlnc","label":"Valence","onset":"5600"},
                 {"trial_type":"stm","label":"12_2","onset":"6001"},
                 {"trial_type":"vlnc","label":"Valence","onset":"10600"}],
                [{"stimuliName":"neutral_1.mp4","valence":"5","arousal":"6"},
                 {"stimuliName":"12.m4v","valence":"1","arousal":"9"}],
                [{"type":"stm","latency":1001.1},{"type":"stm","latency":6001.0}])
    def test_alignment_and_one_based_offsets(self):
        e,b,h=self.fixture()
        o,y=trial_alignment(e,b,h,250,12000)
        np.testing.assert_array_equal(o,[1000,6000])
        np.testing.assert_array_equal(y,[[5,6],[1,9]])
    def test_mismatch_refused(self):
        e,b,h=self.fixture()
        h[0]["latency"]=2000
        with self.assertRaisesRegex(ValueError,"corroborate"):
            trial_alignment(e,b,h,250,12000)
    def test_channel_layout(self):
        loc=[{"labels":"E"+str(i)} for i in range(1,129)]+[{"labels":"ECG"},{"labels":"EMG1"},{"labels":"EMG2"}]
        e,p,n=channel_layout({"chanlocs":loc})
        self.assertEqual(len(e),128)
        self.assertEqual(p,[128,129,130])

    def test_explicit_extra_e129(self):
        loc=[{"labels":"E"+str(i),"type":"EEG"} for i in range(1,130)]+[{"labels":"ECG"},{"labels":"EMG"},{"labels":"EMG_2"}]
        e,p,n=channel_layout({"chanlocs":loc})
        self.assertEqual(len(e),128)
        self.assertEqual(p,[129,130,131])
        self.assertNotIn("E129",n)

    def test_rating_window_overlap_refused(self):
        e,b,h=self.fixture()
        e[1]["onset"]="4000"
        with self.assertRaisesRegex(ValueError,"rating onset"):
            trial_alignment(e,b,h,250,12000)

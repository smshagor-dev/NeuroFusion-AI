import unittest,tempfile
from pathlib import Path
import numpy as np
from neurofusion.emo_eeg_stimulus import numeric_trials,corrupt,LABELS,INDICES
from neurofusion.robustness import Scenario

class EmoStimulusTests(unittest.TestCase):
    def test_fixed_target_order(self):
        np.testing.assert_array_equal(INDICES,np.r_[np.arange(9),np.arange(12,21)])
        np.testing.assert_array_equal(LABELS,np.repeat([0,1],9))
    def test_object_arrays_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"object.npy";np.save(p,{"fake":1})
            with self.assertRaisesRegex(ValueError,"object arrays"):
                numeric_trials(p)
    def test_group_dropout(self):
        x=np.ones((5,256))
        z=corrupt(x,Scenario("eeg_loss",1),0)
        self.assertTrue(np.isnan(z[:,:128]).all())
        np.testing.assert_array_equal(z[:,128:],x[:,128:])
        z=corrupt(x,Scenario("all_loss",1),0)
        self.assertTrue(np.isnan(z).all())

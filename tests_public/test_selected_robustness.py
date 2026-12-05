import unittest
import numpy as np
from neurofusion.bcmi_selected_robustness import project,probabilities
from neurofusion.robustness import Scenario
from neurofusion.representation import N_TEMP

class SelectedRobustnessTests(unittest.TestCase):
    def test_complete_loss_fallback(self):
        x=np.column_stack((np.ones((2,134+N_TEMP)),np.tile(np.stack([np.eye(32)]*2).ravel(),(2,1))))
        for z in project(x,Scenario("all_loss",1),0).values():
            p,a=probabilities(None,z,.4)
            np.testing.assert_array_equal(p,[.4,.4])
            self.assertFalse(a.any())
    def test_eeg_loss_preserves_peripheral(self):
        x=np.column_stack((np.ones((2,134+N_TEMP)),np.tile(np.stack([np.eye(32)]*2).ravel(),(2,1))))
        z=project(x,Scenario("eeg_loss",1),0)["combined"]
        self.assertEqual(int(np.isfinite(z).sum()),12)

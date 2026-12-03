import unittest

from neurofusion.osc_bridge import frame


class OscBridgeTests(unittest.TestCase):
    def test_gaze_mapping(self):
        v=frame("gaze",(12,25,3.0,3.1),1)
        self.assertEqual(v["x_px"],12)
        self.assertEqual(v["left_mm"],3.0)
        self.assertEqual(v["source"],"external_unverified")

    def test_eeg_mapping(self):
        self.assertEqual(frame("eeg",(1.0,2.0),0)["samples"],[1.0,2.0])

    def test_invalid_frame(self):
        for kind,args in [("gaze",(1,)),("eeg",()),("gaze",(float("nan"),1))]:
            with self.assertRaises(ValueError):
                frame(kind,args,0)

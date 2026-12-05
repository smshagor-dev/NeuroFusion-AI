import itertools
import unittest
import numpy as np
from neurofusion.exact_inference import exact_sign_flip


class ExactInferenceTests(unittest.TestCase):
    def test_matches_independent_brute_force(self):
        d=np.array([.2,-.1,.3,.2,-.05])
        brute=[abs(np.dot(s,d)) for s in itertools.product((-1,1),repeat=len(d))]
        expected=np.mean(np.array(brute)>=abs(d.sum())-1e-12*len(d))
        self.assertAlmostEqual(exact_sign_flip(d),expected)

    def test_constant_direction(self):
        self.assertEqual(exact_sign_flip([1]*19),2/2**19)
        self.assertEqual(exact_sign_flip([0]*19),1)

    def test_invalid_inputs(self):
        for d in ([],[float("nan")],[1]*21):
            with self.assertRaises(ValueError):
                exact_sign_flip(d)

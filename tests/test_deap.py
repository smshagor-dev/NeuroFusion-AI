import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neurofusion.deap import (BASELINE, STIMULUS, FS, FEATURE_NAMES,
                             extract_trial, validate_subject, load_subject, run)


def fixture():
    time = np.arange(BASELINE + STIMULUS) / FS
    return np.tile(np.sin(2*np.pi*10*time), (40, 1))


class DeapTests(unittest.TestCase):
    def test_alpha_dominance_and_shape(self):
        features, valid, flat = extract_trial(fixture())
        self.assertEqual(len(features), len(FEATURE_NAMES))
        self.assertEqual(len(features), 152)
        self.assertTrue(valid.all())
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(np.argmax(features[:4]), 1)

    def test_missing_and_flat_channels(self):
        trial = fixture()
        trial[0] = np.nan
        trial[33] = 4
        features, valid, flat = extract_trial(trial)
        self.assertFalse(valid[0])
        self.assertFalse(valid[33])
        self.assertTrue(np.isnan(features[:4]).all())
        self.assertTrue(np.isnan(features[131:134]).all())
        self.assertEqual(flat[33], 1)
        self.assertTrue(valid[1])

    def test_peripheral_baseline_correction(self):
        trial = fixture()
        trial[39, BASELINE:] += 3
        features, _, _ = extract_trial(trial)
        self.assertAlmostEqual(features[149], 3, places=10)

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            extract_trial(np.zeros((40, STIMULUS)))
        with self.assertRaises(ValueError):
            validate_subject(np.zeros((1, 40, BASELINE+STIMULUS)), np.ones((1, 4)))

    def test_bad_labels(self):
        data = np.broadcast_to(fixture(), (40, 40, BASELINE+STIMULUS))
        labels = np.full((40, 4), 10)
        with self.assertRaises(ValueError):
            validate_subject(data, labels)

    def test_pickle_requires_acknowledgement(self):
        with self.assertRaisesRegex(ValueError, "acknowledgement"):
            load_subject("s01.dat")

    def test_missing_cohort_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "0/32"):
                run(tmp, Path(tmp)/"out", trusted_pickle=True)

    def test_partial_synthetic_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = np.broadcast_to(fixture().astype(np.float32),
                                   (40, 40, BASELINE+STIMULUS))
            labels = np.tile([5, 6, 4, 8], (40, 1))
            (root/"s01.dat").write_bytes(pickle.dumps({"data": data, "labels": labels}))
            out = root/"out"
            report = run(root, out, trusted_pickle=True, allow_partial=True)
            self.assertFalse(report["complete"])
            self.assertEqual(report["trials"], 40)
            with np.load(out/"features.npz", allow_pickle=False) as archive:
                self.assertEqual(archive["features"].shape, (40, 152))
                np.testing.assert_array_equal(archive["targets"][0], [0, 1])
            self.assertEqual(len((out/"trials.csv").read_text().splitlines()), 41)
            with self.assertRaises(FileExistsError):
                run(root, out, trusted_pickle=True, allow_partial=True)


if __name__ == "__main__":
    unittest.main()

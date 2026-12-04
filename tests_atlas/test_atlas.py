import base64
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from neurofusion.atlas import export


class AtlasTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.mri = self.root/"mri.nii.gz"
        self.labels = self.root/"labels.nii.gz"
        self.regions = self.root/"regions.csv"
        self.out = self.root/"volume.json"
        self.shape = (12,10,8)
        self.affine = np.diag([1.,2.,3.,1.])
        self.data = np.arange(np.prod(self.shape),dtype=np.float32).reshape(self.shape)
        self.label_data = np.zeros(self.shape,dtype=np.int16)
        self.label_data[2:8,2:8,2:6] = 1
        self.save(self.mri,self.data,self.affine)
        self.save(self.labels,self.label_data,self.affine)
        self.regions.write_text("id,name,color\n1,Fixture,#123456\n")

    def save(self,path,data,affine,units="mm"):
        image = nib.Nifti1Image(data,affine)
        image.header.set_xyzt_units(units)
        nib.save(image,path)

    def run_export(self,**kwargs):
        return export(self.mri,self.labels,self.regions,"Synthetic fixture",self.out,**kwargs)

    def test_roundtrip_x_fastest(self):
        report = self.run_export()
        restored = np.frombuffer(base64.b64decode(report["labels_u16le_base64"]),dtype="<u2").reshape(self.shape,order="F")
        np.testing.assert_array_equal(restored,self.label_data)
        self.assertEqual(report["spacing_mm"],[1,2,3])
        self.assertFalse(report["provenance"]["source_authenticity_independently_verified"])
        self.assertEqual(len(report["provenance"]["mri_sha256"]),64)
        with self.assertRaises(FileExistsError):
            self.run_export()

    def test_downsampling_spacing_and_label_integrity(self):
        report = self.run_export(max_dim=8)
        self.assertEqual(report["shape"],[6,5,4])
        self.assertEqual(report["spacing_mm"],[2,4,6])
        self.assertEqual(set(np.frombuffer(base64.b64decode(report["labels_u16le_base64"]),dtype="<u2")),{0,1})

    def test_affine_mismatch(self):
        affine = self.affine.copy()
        affine[0,3] = 1
        self.save(self.labels,self.label_data,affine)
        with self.assertRaisesRegex(ValueError,"affine mismatch"):
            self.run_export()

    def test_fractional_labels_rejected(self):
        labels = self.label_data.astype(np.float32)
        labels[0,0,0] = 1.5
        self.save(self.labels,labels,self.affine)
        with self.assertRaisesRegex(ValueError,"integer labels"):
            self.run_export()

    def test_unknown_label_rejected(self):
        self.label_data[0,0,0] = 2
        self.save(self.labels,self.label_data,self.affine)
        with self.assertRaisesRegex(ValueError,"missing label metadata"):
            self.run_export()

    def test_unknown_units_require_acknowledgement(self):
        self.save(self.mri,self.data,self.affine,"unknown")
        with self.assertRaisesRegex(ValueError,"millimeter units"):
            self.run_export()
        self.assertTrue(self.run_export(assume_mm=True)["provenance"]["unknown_units_assumed_mm"])

"""Convert authorized, aligned NIfTI volumes to a local Brain Studio package."""
import argparse
import base64
import csv
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np

from neurofusion.baselines import digest

MAX_DIM = 96
MAX_REGIONS = 512
PALETTE = ("#79a7ff", "#66cfbd", "#c49bf5", "#edb775", "#ed8f9b",
           "#a0c98e", "#8cc9ee", "#d9a6d2")


def load_regions(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"id", "name"}.issubset(reader.fieldnames or []):
            raise ValueError("region CSV must have id,name columns")
        result = {}
        for row in reader:
            i = int(row["id"])
            name = row["name"].strip()
            color = (row.get("color") or PALETTE[(i-1)%len(PALETTE)]).strip()
            if not 1<=i<=65535 or i in result or not name or len(name)>150 or not re.fullmatch(r"#[0-9a-fA-F]{6}",color):
                raise ValueError("invalid or duplicate label metadata")
            result[i] = {"id":i,"name":name,"color":color}
    if not result or len(result)>MAX_REGIONS:
        raise ValueError("invalid region count")
    return result


def aligned(mri_path, atlas_path, assume_mm=False):
    mri, atlas = (nib.as_closest_canonical(nib.load(str(p))) for p in (mri_path,atlas_path))
    if len(mri.shape)!=3 or len(atlas.shape)!=3 or mri.shape!=atlas.shape:
        raise ValueError("MRI and atlas must be aligned 3D volumes with identical canonical shape")
    if min(mri.shape)<2 or np.prod(mri.shape,dtype=np.int64)>32_000_000:
        raise ValueError("unsupported source volume dimensions")
    for image in (mri,atlas):
        units = image.header.get_xyzt_units()[0]
        if units!="mm" and not (assume_mm and units=="unknown"):
            raise ValueError("millimeter units required; unknown units need explicit acknowledgement")
        affine = image.affine
        linear = affine[:3,:3]
        if (not np.isfinite(affine).all() or not np.allclose(affine[3],[0,0,0,1],atol=1e-6)
            or not np.allclose(linear,np.diag(np.diag(linear)),atol=1e-5,rtol=0)
            or np.any(np.diag(linear)<=0)):
            raise ValueError("axis-aligned RAS+ grid required; register/resample externally")
    if not np.allclose(mri.affine,atlas.affine,atol=1e-4,rtol=0):
        raise ValueError("MRI and atlas affine mismatch; no implicit registration")
    return mri,atlas


def encode(data):
    return base64.b64encode(data.tobytes(order="F")).decode("ascii")


def export(mri_path,atlas_path,regions_path,source,output,max_dim=MAX_DIM,assume_mm=False):
    if not isinstance(max_dim,int) or not 8<=max_dim<=MAX_DIM:
        raise ValueError("max dimension must be 8–96")
    if not isinstance(source,str) or not source.strip() or len(source)>500:
        raise ValueError("explicit source/release provenance required")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    regions = load_regions(regions_path)
    mri,atlas = aligned(mri_path,atlas_path,assume_mm)
    # Validate labels before sampling; do not silently round fractional atlas values.
    labels = atlas.get_fdata(dtype=np.float32,caching="unchanged")
    if (not np.isfinite(labels).all() or np.any((labels<0)|(labels>65535))
        or np.any(labels!=np.floor(labels))):
        raise ValueError("atlas must contain finite integer labels in [0,65535]")
    original_ids = set(map(int,np.unique(labels)))-{0}
    if not original_ids or not original_ids.issubset(regions):
        raise ValueError("atlas contains missing label metadata or no anatomy")
    stride = max(1,int(np.ceil(max(mri.shape)/max_dim)))
    steps = tuple(slice(None,None,stride) for _ in range(3))
    sampled = labels[steps].astype("<u2")
    if min(sampled.shape)<2:
        raise ValueError("sampling collapses an axis; use larger max dimension")
    spacing = np.diag(mri.affine[:3,:3])*stride
    if np.any(spacing>100):
        raise ValueError("sampled spacing exceeds viewer limit")
    present = set(map(int,np.unique(sampled)))-{0}
    if not present:
        raise ValueError("sampling removed all labels")
    # Sample without interpolation, so integer labels retain their identities.
    image = mri.get_fdata(dtype=np.float32,caching="unchanged")[steps]
    if not np.isfinite(image).all():
        raise ValueError("MRI contains nonfinite sampled intensities")
    lo,hi = map(float,np.percentile(image,[1,99]))
    if hi<=lo:
        lo,hi = float(image.min()),float(image.max())
    if hi<=lo:
        raise ValueError("MRI lacks intensity variation")
    display = np.rint(np.clip((image.astype(np.float64)-lo)/(hi-lo),0,1)*255).astype(np.uint8)
    report = {"schema_version":1,"axis_order":"RAS_xyz_x_fastest","source":source,
              "shape":list(sampled.shape),"spacing_mm":spacing.tolist(),
              "origin_mm":mri.affine[:3,3].tolist(),"intensity_base64":encode(display),
              "labels_u16le_base64":encode(sampled),
              "regions":[regions[i] for i in sorted(present)],
              "provenance":{"mri_sha256":digest(mri_path),"atlas_sha256":digest(atlas_path),
                            "region_table_sha256":digest(regions_path),"source_shape":list(mri.shape),
                            "source_affine":mri.affine.tolist(),"stride":stride,
                            "display_window":[lo,hi],"omitted_labels":sorted(original_ids-present),
                            "unknown_units_assumed_mm":bool(assume_mm),
                            "source_authenticity_independently_verified":False}}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8") as handle:
        json.dump(report,handle,allow_nan=False,separators=(",",":"))
        handle.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mri",type=Path,required=True)
    parser.add_argument("--atlas",type=Path,required=True)
    parser.add_argument("--regions",type=Path,required=True)
    parser.add_argument("--source",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--max-dim",type=int,default=MAX_DIM)
    parser.add_argument("--assume-mm",action="store_true",help="acknowledge unknown NIfTI units are mm")
    args = parser.parse_args()
    report = export(args.mri,args.atlas,args.regions,args.source,args.output,args.max_dim,args.assume_mm)
    print(json.dumps({"shape":report["shape"],"regions":len(report["regions"]),
                      "omitted_labels":report["provenance"]["omitted_labels"]}))


if __name__=="__main__":
    main()

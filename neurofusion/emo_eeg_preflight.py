"""Inspect the official EmoEEG-MC processed source format without reading outcomes."""
import argparse,csv,hashlib,json,re,subprocess,tempfile,urllib.request
from pathlib import Path
import numpy as np
RELEASE="83b5b7f28dea9964a5389509548219a27b755cc4"
DOI="10.18112/openneuro.ds005540.v1.0.7"
DATA="https://s3.amazonaws.com/openneuro.org/ds005540/"
SUBJECTS=(2,4,5,7,8,9,11,12,13,14,15,16,17,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,54)
def fetch_verified(checkout,relative,path):
    pointer=subprocess.check_output(["git","-C",str(checkout),"show",RELEASE+":"+relative],text=True).strip()
    match=re.fullmatch(r"SHA256E-s(\d+)--([a-f0-9]{64})\.(npy|csv)",pointer.split("/")[-1])
    if not match:raise ValueError("unsupported annex pointer")
    size=int(match[1]);h=hashlib.sha256();n=0
    if not 0<size<=100_000_000:raise ValueError("invalid pinned size")
    with urllib.request.urlopen(DATA+relative,timeout=60) as response,path.open("xb") as f:
        while chunk:=response.read(1024*1024):
            n+=len(chunk)
            if n>size:raise ValueError("download exceeds pinned size")
            h.update(chunk);f.write(chunk)
    if n!=size or h.hexdigest()!=match[2]:raise ValueError("release hash mismatch")
    return {"bytes":n,"sha256":h.hexdigest()}
def inspect_npy(path):
    # Read header only. Object/pickle arrays must not be deserialized.
    with path.open("rb") as f:
        version=np.lib.format.read_magic(f)
        if version==(1,0):shape,order,dtype=np.lib.format.read_array_header_1_0(f)
        elif version==(2,0):shape,order,dtype=np.lib.format.read_array_header_2_0(f)
        else:raise ValueError("unsupported NPY header version")
        return {"shape":list(shape),"fortran_order":order,"dtype":str(dtype),"contains_objects":dtype.hasobject}
def inspect_csv(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        reader=csv.reader(f)
        header=next(reader)
        count=0;bad=0
        for row in reader:
            count+=1
            if len(row)!=len(header):bad+=1
    return {"columns":header,"rows":count,"inconsistent_row_width":bad}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    revision=subprocess.check_output(["git","-C",str(a.checkout),"rev-parse","HEAD"],text=True).strip()
    if revision!=RELEASE:raise ValueError("metadata revision mismatch")
    results=[]
    # Two source examples, both contexts, before designing an independent model.
    for person in SUBJECTS[:2]:
        sub=f"sub-{person:02d}"
        for ses in ("ima","vid"):
            base=f"derivatives/{sub}/ses-{ses}/"
            stem=f"{sub}_ses-{ses}_task-emotion"
            with tempfile.TemporaryDirectory() as tmp:
                for kind,relative in (("psd",base+"eeg/"+stem+"_psd.npy"),
                    ("gsr",base+"physio/"+stem+"_GSRfeatures.csv"),
                    ("hr",base+"physio/"+stem+"_HRfeatures.csv")):
                    path=Path(tmp)/Path(relative).name
                    source=fetch_verified(a.checkout,relative,path)
                    schema=inspect_npy(path) if kind=="psd" else inspect_csv(path)
                    row={"participant":sub,"context":ses,"kind":kind,"source":source,"schema":schema}
                    results.append(row);print(json.dumps(row),flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps({"evidence":"source_schema_only","dataset_doi":DOI,"metadata_commit":RELEASE,
        "complete_trial_derivative_inventory":len(SUBJECTS),"source_examples":results,
        "note":"No ratings or model outcomes inspected. Verify alignment and feature order before prediction."},indent=2)+"\n")
if __name__=="__main__":main()

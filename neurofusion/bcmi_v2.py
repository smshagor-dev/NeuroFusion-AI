"""Run frozen candidate on BCMI; exploratory development cohort only."""
import argparse
import json
import tempfile
from pathlib import Path
from neurofusion.bcmi_pilot import collect,DOI,RELEASE
from neurofusion.adaptive_v2 import evaluate

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        X,y,g,t,sources=collect(tmp)
    result=evaluate(X,y,g,32,2,4.5)
    result.update(dataset_doi=DOI,metadata_commit=RELEASE,evidence="exploratory_development_cohort",
                  participants=len(set(g)),trials=len(g),sources=sources)
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"aggregate.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:result[k] for k in ("participants","trials","cells","evidence")}))
if __name__=="__main__":main()

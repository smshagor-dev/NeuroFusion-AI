"""Derive complete editable evidence tables from seven pinned empirical archives.
No model fitting, outcome filtering, or participant-level inference.
"""
import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path
from collections import defaultdict
from statistics import mean

def write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fields);writer.writeheader();writer.writerows(rows)

def build(input_dir,output,sources):
    output.mkdir(parents=True,exist_ok=False)
    metrics,contrasts,protocols,selection,coverage,controls=[],[],[],[],[],[]
    for s in sources:
        exp=s["experiment"];aid=s["artifact_id"]
        path=input_dir/f"github-actions-artifact-{aid}.zip"
        if hashlib.sha256(path.read_bytes()).hexdigest()!=s["sha256"]:
            raise ValueError(f"source archive digest mismatch {aid}")
        with zipfile.ZipFile(path) as z:d=json.loads(z.read("aggregate.json"))
        for part,count in s["parts"]:
            a=d[part] if part else d
            protocol=part or ("subject_disjoint" if exp=="case" else "development")
            info={"experiment":exp,"protocol":protocol,"artifact_id":aid}
            rows=[]
            for key,v in a["results"].items():
                if not isinstance(v,dict):continue
                if "brier" in v:
                    names=key.split("/")
                    task,scenario,method=names if len(names)==3 else (names[0],"clean:0:r0",names[1])
                    rows.append(dict(info,task=task,scenario=scenario,method=method,**{k:x for k,x in v.items() if not isinstance(x,(dict,list))}))
                elif key.endswith("/matched_coverage"):
                    for scenario,pairs in v.items():
                        for row in pairs:coverage.append(dict(info,task=key.split("/")[0],scenario=scenario,**row))
                elif key.endswith("/clean_controls"):
                    for method,row in v.items():controls.append(dict(info,task=key.split("/")[0],method=method,**row))
            if len(rows)!=count:raise ValueError(f"cell count mismatch {exp}/{protocol}")
            metrics.extend(rows)
            cr=a.get("contrasts",a.get("exploratory_contrasts",[]))
            for row in cr:
                c=dict(row);ci=c.pop("ci95",None)
                c["ci95_low"],c["ci95_high"]=ci if ci else (None,None)
                if "candidate" not in c:c["candidate"]="ramf_raw"
                contrasts.append(dict(info,**c))
            for task,folds in a.get("selection",{}).items():
                for row in folds:
                    sel=row.get("selected")
                    if isinstance(sel,dict):
                        for method,item in sel.items():selection.append(dict(info,task=task,fold=row["fold"],heldout_run=row.get("heldout_run"),method=method,C=item.get("C"),inner_brier=json.dumps(item.get("inner_brier"))))
                    elif isinstance(sel,str):selection.append(dict(info,task=task,fold=row["fold"],heldout_run=row.get("heldout_run"),method=sel,C=row["inner_candidates"][sel]["C"],inner_brier=json.dumps(row["inner_candidates"][sel]["inner_brier"])))
            protocols.append(dict(info,participants=d["participants"],source_trials_or_windows=d.get("trials",d.get("windows")),metric_cells=count,paired_contrasts=len(cr),scope=d.get("evidence")))
    if len(metrics)!=3464 or len(contrasts)!=150 or len(protocols)!=12:
        raise ValueError("unexpected evidence count")
    clean=[r for r in metrics if r["scenario"].startswith("clean:")]
    grouped=defaultdict(list)
    for r in metrics:
        if "_dropout:" in r["scenario"]:
            family,level,rep=r["scenario"].split(":")
            grouped[(r["experiment"],r["protocol"],r["task"],r["method"],family,level)].append(r["brier"])
    dropout=[dict(zip(("experiment","protocol","task","method","family","level"),k),mean_brier=mean(v),repeats=len(v)) for k,v in sorted(grouped.items())]
    for name,rows in [("01_protocols",protocols),("02_all_metrics",metrics),("03_clean_metrics",clean),("04_dropout_severity",dropout),("05_paired_contrasts",contrasts),("06_nested_selection",selection),("07_matched_coverage",coverage),("08_clean_controls",controls)]:
        write(output/(name+".csv"),rows)
    manifest={"source_archives":sources,"metric_cells":len(metrics),"paired_contrasts":len(contrasts),"protocols":len(protocols),
        "derived_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.glob("*.csv"))},
        "scope":"aggregate-only; intervals and original p-values transcribed; repeated cells not independent"}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({k:manifest[k] for k in ("metric_cells","paired_contrasts","protocols")}),flush=True)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--sources",type=Path,default=Path("manuscript/evidence/archive-sources.json"))
    a=p.parse_args()
    build(a.input,a.output,json.loads(a.sources.read_text()))

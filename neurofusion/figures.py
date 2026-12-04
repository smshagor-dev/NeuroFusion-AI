"""Export aggregate research figures from a verified statistics report."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from neurofusion.baselines import digest

LABELS={"dropout_brier":"Dropout / Brier vs equal",
        "dropout_balanced_accuracy":"Dropout / balanced accuracy vs equal",
        "dropout_vs_quality":"Dropout / Brier vs quality",
        "dropout_vs_global":"Dropout / Brier vs global reliability",
        "noise_shift_brier":"Noise + shift / Brier vs equal",
        "clean_calibration_brier":"Clean / calibration Brier"}
METHOD_LABELS={"equal_raw":"Equal","quality_raw":"Quality only",
               "global_reliability_raw":"Global reliability","ramf_raw":"RAMF",
               "equal_calibrated":"Equal calibrated","ramf_calibrated":"RAMF calibrated"}


def save(fig,path):
    fig.savefig(path.with_suffix(".svg"),bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"),dpi=300,bbox_inches="tight")
    plt.close(fig)


def render(source,output):
    source,output=Path(source),Path(output)
    report=json.loads((source/"statistics.json").read_text())
    if report.get("schema_version")!=1 or report.get("evidence") not in ("development_only","retrospective_unverified"):
        raise ValueError("unsupported statistics report")
    for filename,key in (("contrasts.csv","contrasts_sha256"),("descriptive.csv","descriptive_sha256")):
        if digest(source/filename)!=report[key]:
            raise ValueError("statistics artifact hash mismatch")
    with (source/"descriptive.csv").open(newline="",encoding="utf-8") as handle:
        rows=list(csv.DictReader(handle))
    contrasts=report["contrasts"]
    if len(contrasts)!=12 or len(rows)!=report["cells"]:
        raise ValueError("incomplete aggregate report")
    output.mkdir(parents=True,exist_ok=False)
    note=("DEVELOPMENT ONLY — not empirical evidence" if report["evidence"]=="development_only"
          else "Retrospective results — source authenticity not independently verified")
    fig,axes=plt.subplots(1,2,figsize=(12,5.2),sharey=True,layout="constrained")
    for ax,task in zip(axes,("valence","arousal")):
        items=[r for r in contrasts if r["task"]==task]
        for i,r in enumerate(items):
            value,ci=r["mean_difference"],r["ci95"]
            if value is not None and ci is not None:
                ax.hlines(i,ci[0],ci[1],color="#305c85",linewidth=1.5)
                ax.plot(value,i,"o",color="#305c85")
            else:
                ax.text(.02,i,"Undefined",transform=ax.get_yaxis_transform(),va="center",fontsize=8)
        ax.axvline(0,color="0.5",linestyle="--",linewidth=1)
        ax.set_yticks(range(len(items)),[LABELS[r["contrast"]] for r in items])
        ax.set_title(task.capitalize())
        ax.set_xlabel("Mean paired difference (positive favors candidate)")
        ax.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("Participant-level contrasts · marginal 95% bootstrap intervals\n"+note,fontsize=11)
    save(fig,output/"paired-contrasts")
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,layout="constrained")
    for i,task in enumerate(("valence","arousal")):
        for j,family in enumerate(("eeg_dropout","peripheral_dropout")):
            ax=axes[i,j]
            for method in METHOD_LABELS:
                subset=[r for r in rows if r["task"]==task and r["family"]==family and r["method"]==method]
                levels=sorted({float(r["level"]) for r in subset})
                if levels:
                    means=[np.mean([float(r["brier"]) for r in subset if float(r["level"])==level]) for level in levels]
                    ax.plot(np.asarray(levels)*100,means,marker="o",label=METHOD_LABELS[method])
            ax.set_title(task.capitalize()+" / "+family.replace("_"," "))
            ax.set_xlabel("Channel dropout probability (%)")
            ax.set_ylabel("Pooled Brier score")
            ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8,frameon=False)
    fig.suptitle("Dropout sensitivity · mean over corruption repeats\n"+note,fontsize=11)
    save(fig,output/"dropout-brier")
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    for ax,task in zip(axes,("valence","arousal")):
        for method in ("equal_calibrated","ramf_calibrated"):
            subset=[r for r in rows if r["task"]==task and r["method"]==method and r["selective_risk"]!=""]
            ax.scatter([float(r["coverage"]) for r in subset],[float(r["selective_risk"]) for r in subset],
                       s=18,alpha=.65,label=METHOD_LABELS[method])
        ax.set(xlim=(0,1.02),ylim=(0,1.02),xlabel="Accepted coverage",ylabel="Selective error rate",title=task.capitalize())
        ax.legend(fontsize=8,frameon=False)
        ax.grid(alpha=.2)
    fig.suptitle("Frozen-gate scenario outcomes (not matched-coverage curves)\n"+note,fontsize=11)
    save(fig,output/"coverage-risk")
    files={p.name:digest(p) for p in sorted(output.iterdir())}
    result={"schema_version":1,"evidence":report["evidence"],
            "statistics_sha256":digest(source/"statistics.json"),"files":files}
    (output/"figure-manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    render(args.statistics,args.output)


if __name__=="__main__":
    main()

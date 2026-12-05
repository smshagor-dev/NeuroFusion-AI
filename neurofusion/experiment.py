"""Run the complete authorized retrospective experiment locally; fail closed."""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from neurofusion.baselines import digest,load_inputs


def git_info():
    def git(*args):
        return subprocess.check_output(["git",*args],text=True,stderr=subprocess.DEVNULL).strip()
    try:
        return {"commit":git("rev-parse","HEAD"),
                "tracked_changes":bool(git("status","--porcelain","--untracked-files=no"))}
    except (OSError,subprocess.CalledProcessError):
        return {"commit":None,"tracked_changes":None}


def run(features,splits,output,seed=42):
    features,splits,output=(Path(p).resolve() for p in (features,splits,output))
    # No partial or synthetic shortcut in this entrypoint.
    _,_,groups,_,folds,manifest=load_inputs(features,splits)
    if set(folds)!=set(range(5)):
        raise ValueError("full experiment requires five outer folds")
    if seed!=42:
        raise ValueError("prospective experiment uses fixed seed 42")
    source=git_info()
    output.mkdir(parents=True,exist_ok=False)
    env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    common=["--features",str(features),"--splits",str(splits)]
    timings={}
    def invoke(module,args,key):
        start=time.perf_counter()
        result=subprocess.run([sys.executable,"-m","neurofusion."+module,*map(str,args)],
                              check=True,env=env,capture_output=True,text=True)
        timings[key]=round(time.perf_counter()-start,6)
        return result.stdout.strip()
    for module in ("baselines","fusion","uncertainty","robustness"):
        invoke(module,[*common,"--output",output/module,"--seed",seed],module)
    invoke("statistics",[*common,"--robustness",output/"robustness","--output",output/"statistics"],"statistics")
    invoke("sensitivity",[*common,"--robustness",output/"robustness","--output",output/"sensitivity"],"sensitivity")
    invoke("figures",["--statistics",output/"statistics","--output",output/"figures"],"figures")
    benchmarks={}
    for task in ("valence","arousal"):
        log=invoke("runtime",[*common,"--output",output/"models"/(task+".json"),
                               "--task",task,"--holdout","0"],"runtime_"+task)
        benchmarks[task]=json.loads(log.splitlines()[-1])
    files={str(p.relative_to(output)):digest(p) for p in sorted(output.rglob("*")) if p.is_file()}
    result={"schema_version":1,"status":"completed","evidence":"retrospective_unverified",
            "source_authenticity_independently_verified":False,
            "participants":len(set(groups)),"trials":len(groups),"outer_folds":5,
            "seed":seed,"git_start":source,"git_end":git_info(),
            "feature_manifest_sha256":digest(features/"manifest.json"),"split_sha256":digest(splits),
            "python":platform.python_version(),"platform":platform.platform(),
            "processor":platform.processor(),"logical_cpu_count":os.cpu_count(),
            "thread_limits":{"OPENBLAS_NUM_THREADS":1,"OMP_NUM_THREADS":1,"MKL_NUM_THREADS":1},
            "stage_seconds":timings,"feature_inference_benchmarks":benchmarks,"files":files}
    (output/"experiment-manifest.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("features","splits","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    r=run(args.features,args.splits,args.output)
    print(json.dumps({k:r[k] for k in ("status","participants","trials","evidence")}))


if __name__=="__main__":
    main()

"""Loopback-only WebSocket gateway. No persistence or affect inference from gaze."""
import argparse
import asyncio
import json
import math
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from neurofusion.runtime import validate, predict

ORIGINS={"http://127.0.0.1:5173","http://localhost:5173"}
MAX_FRAME=16384
SOURCES={"replay","external_unverified"}
app=FastAPI(title="NeuroFusion local research gateway")
app.state.bundle=None
# Latest external samples only, bounded by event type; no history.
app.state.latest={}


def number(v,lo,hi):
    if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:
        raise ValueError("invalid numeric field")
    return float(v)


def handle(frame,bundle=None):
    if not isinstance(frame,dict) or frame.get("source") not in SOURCES:
        raise ValueError("invalid source")
    kind=frame.get("kind")
    seq=frame.get("seq")
    if type(seq) is not int or not 0<=seq<=2**53-1:
        raise ValueError("invalid sequence")
    out={"kind":kind,"seq":seq,"source":frame["source"]}
    if kind=="gaze":
        out.update(x_px=number(frame.get("x_px"),0,16384),y_px=number(frame.get("y_px"),0,16384))
        for key in ("left_mm","right_mm"):
            v=frame.get(key)
            out[key]=None if v is None else number(v,0,20)
        out["prediction"]=None
    elif kind=="eeg":
        samples=frame.get("samples")
        if not isinstance(samples,list) or not 1<=len(samples)<=32:
            raise ValueError("invalid EEG sample count")
        out["samples"]=[number(v,-1e9,1e9) for v in samples]
        out["prediction"]=None
    elif kind=="trial_features":
        if frame.get("contract")!="deap_63s_128hz_v1":
            raise ValueError("incompatible feature contract")
        values=frame.get("features")
        if not isinstance(values,list) or len(values)!=152:
            raise ValueError("expected 152 trial features")
        X=np.array([[np.nan if v is None else number(v,-1e12,1e12) for v in values]])
        out["prediction"]=None
        out["status"]="model_unavailable"
        if bundle is not None:
            out["prediction"]=predict(bundle,X)[0]
            out["status"]="trial_estimate_only"
    else:
        raise ValueError("unsupported event")
    return out


@app.get("/health")
def health():
    return {"status":"ok","model_loaded":app.state.bundle is not None,
            "scope":"local research only"}


@app.websocket("/ws")
async def ws(socket:WebSocket):
    if socket.headers.get("origin") not in ORIGINS:
        await socket.close(code=1008)
        return
    await socket.accept()
    last=-1
    try:
        while True:
            try:
                raw=await asyncio.wait_for(socket.receive_text(),timeout=30)
            except asyncio.TimeoutError:
                await socket.close(code=1000)
                return
            try:
                if len(raw.encode("utf-8"))>MAX_FRAME:
                    await socket.close(code=1009)
                    return
                frame=json.loads(raw)
                if isinstance(frame,dict) and frame.get("kind")=="snapshot":
                    now=time.monotonic()
                    fresh={k:v for k,(stamp,v) in app.state.latest.items() if now-stamp<=2.0}
                    await socket.send_json({"kind":"snapshot","events":fresh})
                    continue
                result=handle(frame,app.state.bundle)
                if result["seq"]<=last:
                    raise ValueError("sequence not increasing")
                last=result["seq"]
                if result["source"]=="external_unverified":
                    app.state.latest[result["kind"]]=(time.monotonic(),result)
                await socket.send_json(result)
            except (ValueError,TypeError,KeyError,OverflowError):
                await socket.send_json({"kind":"error","message":"Rejected invalid sensor frame"})
    except WebSocketDisconnect:
        return


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path)
    args=parser.parse_args()
    if args.model:
        if args.model.stat().st_size>1_000_000:
            parser.error("model bundle too large")
        app.state.bundle=validate(json.loads(args.model.read_text()))
    import uvicorn
    uvicorn.run(app,host="127.0.0.1",port=8765,ws_max_size=MAX_FRAME,ws_max_queue=8)


if __name__=="__main__":
    main()

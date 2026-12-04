"""Configurable loopback OSC bridge; no assertion of native vendor path compatibility."""
import argparse
import json
import queue
import threading
import time

from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import BlockingOSCUDPServer
from websockets.sync.client import connect

from neurofusion.stream import handle


def frame(kind,args,seq):
    base={"source":"external_unverified","seq":seq,"kind":kind}
    if kind=="gaze":
        if len(args) not in (2,4):
            raise ValueError("gaze expects x_px,y_px[,left_mm,right_mm]")
        base.update(x_px=args[0],y_px=args[1])
        if len(args)==4:
            base.update(left_mm=args[2],right_mm=args[3])
    elif kind=="eeg":
        base["samples"]=list(args)
    else:
        raise ValueError("unsupported OSC mapping")
    handle(base)
    return base


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=9000)
    parser.add_argument("--gaze-path",default="/neurofusion/gaze")
    parser.add_argument("--eeg-path",default="/neurofusion/eeg")
    args=parser.parse_args()
    if not 1024<=args.port<=65535 or args.gaze_path==args.eeg_path or any(
        not p.startswith("/") or any(c in p for c in "*?[]{}") for p in (args.gaze_path,args.eeg_path)):
        parser.error("distinct literal OSC addresses and valid port required")
    pending=queue.Queue(maxsize=32)
    dispatcher=Dispatcher()
    def callback(kind):
        def receive(address,*values):
            try:
                event=frame(kind,values,0)
                pending.put_nowait((time.monotonic(),event))
            except (ValueError,TypeError,OverflowError,queue.Full):
                pass
        return receive
    dispatcher.map(args.gaze_path,callback("gaze"))
    dispatcher.map(args.eeg_path,callback("eeg"))
    server=BlockingOSCUDPServer(("127.0.0.1",args.port),dispatcher)
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        while True:
            try:
                with connect("ws://127.0.0.1:8765/ws",origin="http://localhost:5173",
                             open_timeout=3,close_timeout=1,max_size=16384) as socket:
                    seq=0
                    while True:
                        try:
                            stamp,event=pending.get(timeout=1)
                        except queue.Empty:
                            # Keep gateway session alive without publishing a sensor event.
                            socket.send('{"kind":"snapshot"}')
                            socket.recv(timeout=3)
                            continue
                        if time.monotonic()-stamp>2:
                            continue
                        event["seq"]=seq
                        seq+=1
                        socket.send(json.dumps(event,allow_nan=False))
                        socket.recv(timeout=3)
            except (OSError,TimeoutError,ConnectionError):
                time.sleep(2)
            except Exception as exc:
                from websockets.exceptions import WebSocketException
                if not isinstance(exc,WebSocketException):
                    raise
                time.sleep(2)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


if __name__=="__main__":
    main()

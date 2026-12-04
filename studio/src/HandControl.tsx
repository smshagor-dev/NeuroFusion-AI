import {useEffect,useRef,useState} from "react";
import {FilesetResolver,HandLandmarker} from "@mediapipe/tasks-vision";
import {pinch,movement,type Motion} from "./gesture";

export function HandControl({onMotion}:{onMotion:(m:Motion)=>void}){
 const video=useRef<HTMLVideoElement>(null),[active,setActive]=useState(false),[status,setStatus]=useState("Camera off");
 useEffect(()=>{
  if(!active)return;
  let cancelled=false,stream:MediaStream|undefined,detector:HandLandmarker|undefined,frame=0,last=0;
  let previous:ReturnType<typeof pinch>=null;
  const dispose=()=>{cancelAnimationFrame(frame);stream?.getTracks().forEach(t=>t.stop());detector?.close();detector=undefined;if(video.current)video.current.srcObject=null;};
  async function start(){
   try{
    setStatus("Loading local hand model");
    const files=await FilesetResolver.forVisionTasks("/models/wasm");
    if(cancelled)return;
    const d=await HandLandmarker.createFromOptions(files,{baseOptions:{modelAssetPath:"/models/hand_landmarker.task",delegate:"CPU"},runningMode:"VIDEO",numHands:1});
    if(cancelled){d.close();return;}detector=d;
    stream=await navigator.mediaDevices.getUserMedia({video:{width:640,height:480},audio:false});
    if(cancelled){stream.getTracks().forEach(t=>t.stop());return;}
    const v=video.current;if(!v)throw Error("Video unavailable");
    v.srcObject=stream;await v.play();
    if(cancelled)return;
    setStatus("Camera on — pinch and move to rotate");
    const loop=(now:number)=>{
     if(cancelled)return;
     try{
      if(now-last>=67&&v.readyState>=2&&detector){
       last=now;const r=detector.detectForVideo(v,now);
       const next=pinch(r.landmarks[0]??[]),delta=movement(previous,next);
       if(delta)onMotion(delta);previous=next;
      }
      frame=requestAnimationFrame(loop);
     }catch(e){setStatus(e instanceof Error?e.message:"Tracking failed");setActive(false);}
    };
    frame=requestAnimationFrame(loop);
   }catch(e){if(!cancelled){setStatus(e instanceof Error?e.message:"Camera/model unavailable");setActive(false);}}
  }
  void start();
  return ()=>{cancelled=true;dispose();};
 },[active,onMotion]);
 return <section><div className="actions"><button onClick={()=>{if(active)setStatus("Camera off");setActive(!active);}}>{active?"Stop camera":"Enable local hand control"}</button></div><p role="status">{status}</p>
 <video ref={video} muted playsInline style={{display:active?"block":"none",maxWidth:180,width:"100%",borderRadius:8}}/>
 <p className="source">Local model files required. No camera frames transmitted or recorded. Gesture movement controls anatomy only.</p></section>;
}

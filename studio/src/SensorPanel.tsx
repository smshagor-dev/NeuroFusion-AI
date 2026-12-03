import {useEffect,useRef,useState} from "react";
type Event={kind:string;source?:string;x_px?:number;y_px?:number;left_mm?:number|null;right_mm?:number|null;samples?:number[];status?:string;prediction?:{task:string;probability:number|null;accepted:boolean;entropy:number|null;weights:number[];evidence:string}|null};
export function SensorPanel(){
 const [enabled,setEnabled]=useState(false),[state,setState]=useState("Disconnected"),[events,setEvents]=useState<Record<string,Event>>({});
 const socket=useRef<WebSocket|null>(null),seq=useRef(0);
 useEffect(()=>{
  if(!enabled)return;
  let stopped=false,retry=0,poll=0,ws:WebSocket|null=null;
  function connect(){
   if(stopped)return;
   setState("Connecting");
   ws=new WebSocket("ws://127.0.0.1:8765/ws");socket.current=ws;seq.current=0;
   ws.onopen=()=>{if(stopped)return;setState("Connected");poll=window.setInterval(()=>{if(ws?.readyState===WebSocket.OPEN)ws.send(JSON.stringify({kind:"snapshot"}));},1000);};
   ws.onmessage=e=>{try{const data=JSON.parse(e.data);if(data.kind==="snapshot"){setEvents(old=>{const replay=Object.fromEntries(Object.entries(old).filter(([,v])=>v.source==="replay"));return {...replay,...data.events};});}else if(["gaze","eeg","trial_features"].includes(data.kind)){setEvents(old=>({...old,[data.kind]:data}));}else if(data.kind==="error")setState("Frame rejected");}catch{setState("Invalid response");}};
   ws.onerror=()=>ws?.close();
   ws.onclose=()=>{window.clearInterval(poll);socket.current=null;if(!stopped){setEvents({});setState("Disconnected — reconnecting");retry=window.setTimeout(connect,2000);}};
  }
  connect();
  return ()=>{stopped=true;window.clearTimeout(retry);window.clearInterval(poll);ws?.close();socket.current=null;};
 },[enabled]);
 function replay(kind:"gaze"|"eeg"|"trial_features"){
  if(socket.current?.readyState!==WebSocket.OPEN)return;
  const base={kind,source:"replay",seq:seq.current++};
  const frame=kind==="gaze"?{...base,x_px:320,y_px:240,left_mm:3.1,right_mm:3.2}:kind==="eeg"?{...base,samples:[.1,-.2,.3,.4]}:{...base,contract:"deap_63s_128hz_v1",features:Array(152).fill(null)};
  socket.current.send(JSON.stringify(frame));
 }
 const g=events.gaze,e=events.eeg,t=events.trial_features,p=t?.prediction;
 const source=(v:Event|undefined)=>v?v.source==="replay"?"SYNTHETIC REPLAY":"EXTERNAL · UNVERIFIED":"NO FRESH DATA";
 return <section className="panel slice-panel"><header><div><div className="eyebrow">04 / SENSOR GATEWAY</div><h2>Local stream monitor</h2></div><span className="tag">{state}</span></header>
 <p>External sensor values are unverified. Gaze and raw EEG events do not produce affect predictions. Trial estimates require compatible 63-second features and a local model.</p>
 <div className="actions"><button onClick={()=>{if(enabled){setEvents({});setState("Disconnected");}setEnabled(!enabled);}}>{enabled?"Disconnect":"Connect local gateway"}</button>
 {(["gaze","eeg","trial_features"] as const).map(k=><button key={k} disabled={state!=="Connected"} onClick={()=>replay(k)}>Replay {k}</button>)}</div>
 <div className="slices"><section className="slice"><b>Gaze</b><p>{source(g)}</p><p>{g?String(g.x_px)+", "+String(g.y_px)+" px":"—"}</p><p>Pupil L/R: {g?.left_mm??"—"} / {g?.right_mm??"—"} mm</p></section>
 <section className="slice"><b>EEG sample</b><p>{source(e)}</p><p>{e?.samples?.map(x=>x.toFixed(3)).join(", ")??"—"}</p><p>Device-specific units; no anatomical inference.</p></section>
 <section className="slice"><b>Trial estimate</b><p>{source(t)}</p><p>{p?(p.accepted&&p.probability!==null?p.task+" · "+Math.round(p.probability*100)+"% high-rating probability":"Abstained"):(t?.status??"—")}</p>{p&&<p>Model evidence: {p.evidence}</p>}</section></div>
 </section>;
}

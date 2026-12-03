import React,{useState} from "react";
import {createRoot} from "react-dom/client";
import {Brain} from "./Brain";
import {SensorPanel} from "./SensorPanel";
import {HandControl} from "./HandControl";
import type {Motion} from "./gesture";
import {Slices} from "./Slices";
import {demoVolume,parseVolume,readPredictions,type Volume,type Prediction,type Vec3} from "./data";
import "./style.css";

const demo:Prediction={task:"valence",method:"ramf_calibrated",probability:.73,available:true,accepted:true,
 entropy:.841,eeg:.64,peripheral:.36,eegDelta:.17,peripheralDelta:.04};
const mid=(v:Volume)=>v.shape.map(n=>Math.floor(n/2)) as Vec3;
const pct=(x:number)=>Math.round(x*100)+"%";
function App(){
 const [volume,setVolume]=useState(demoVolume),[selected,setSelected]=useState(0);
 const [position,setPosition]=useState<Vec3>(()=>mid(volume));
 const [predictions,setPredictions]=useState<Prediction[]>([]),[row,setRow]=useState(0);
 const [error,setError]=useState("");
 const [motion,setMotion]=useState<Motion|null>(null);
 const p=predictions[row]??demo;
 function reset(v:Volume){setVolume(v);setPosition(mid(v));setSelected(0);}
 async function read(file:File|undefined,kind:"volume"|"prediction"){
  if(!file)return;setError("");
  try{
   if(file.size>20*1024*1024)throw Error("File exceeds 20 MB limit");
   const text=await file.text();
   if(kind==="volume")reset(parseVolume(JSON.parse(text)));
   else{setPredictions(readPredictions(text));setRow(0);}
  }catch(e){setError(e instanceof Error?e.message:"Import failed");}
 }
 return <main><header className="top"><div><div className="eyebrow">NEUROFUSION / RESEARCH WORKSPACE</div><h1>Brain Studio</h1><p>Explore anatomy and inspect affect-estimation evidence separately.</p></div><div className="tag">LOCAL · RESEARCH ONLY</div></header>
 <div className="notice">Not a clinical tool. Atlas labels are anatomy, not measured activation. Prediction is an estimate of a self-reported rating, not a reading of thoughts or individual brain activity.</div>
 {error&&<p role="alert" className="error">{error}</p>}
 <div className="layout"><section className="panel anatomy"><header><div><div className="eyebrow">01 / ANATOMY</div><h2>3D atlas explorer</h2></div><span className="tag">{volume.evidence==="synthetic"?"SYNTHETIC PHANTOM":"IMPORTED · NOT INDEPENDENTLY VERIFIED"}</span></header>
 <p className="source">{volume.source}</p><div className="actions"><label className="file">Import atlas JSON<input type="file" accept=".json,application/json" onChange={e=>{void read(e.target.files?.[0],"volume");e.target.value="";}}/></label><button onClick={()=>reset(demoVolume())}>Reset phantom</button></div>
 <Brain volume={volume} selected={selected} motion={motion}/><HandControl onMotion={setMotion}/>
 <label className="field">Region selection<select value={selected} onChange={e=>setSelected(Number(e.target.value))}><option value={0}>All outer surfaces</option>{volume.regions.map(r=><option key={r.id} value={r.id}>{r.name}</option>)}</select></label>
 <div className="legend">{volume.regions.map(r=><button key={r.id} aria-pressed={selected===r.id} onClick={()=>setSelected(selected===r.id?0:r.id)}><i style={{background:r.color}}/>{r.name}</button>)}</div>
 </section><section className="panel prediction"><header><div><div className="eyebrow">02 / MODEL OUTPUT</div><h2>RAMF evidence</h2></div><span className="tag">{predictions.length?"IMPORTED · LOCAL":"ILLUSTRATIVE DEMO"}</span></header>
 <p>Separate from anatomy. No spatial activation inference.</p><div className="actions"><label className="file">Import Phase 5 predictions.csv<input type="file" accept=".csv,text/csv" onChange={e=>{void read(e.target.files?.[0],"prediction");e.target.value="";}}/></label><button onClick={()=>{setPredictions([]);setRow(0);}}>Reset demo</button></div>
 {predictions.length>0&&<label className="field">Prediction row ({predictions.length})<input type="number" min={1} max={predictions.length} value={row+1} onChange={e=>setRow(Math.min(predictions.length-1,Math.max(0,(Math.trunc(Number(e.target.value))||1)-1)))}/></label>}
 <div className="decision"><span>{p.task.toUpperCase()} / {p.method}</span><strong>{!p.available?"No usable modality":!p.accepted?"Abstained":pct(p.probability)+" high-rating probability"}</strong><small>{p.accepted?"Accepted by exported confidence gate":"No accepted inference"}</small></div>
 <div className="stat"><span>Predictive entropy</span><b>{p.entropy===null?"N/A":p.entropy.toFixed(3)+" bits"}</b></div>
 <div className="stat"><span>EEG weight</span><b>{pct(p.eeg)}</b></div><div className="bar"><i style={{width:pct(p.eeg),background:"#79a7ff"}}/></div>
 <div className="stat"><span>Peripheral weight</span><b>{pct(p.peripheral)}</b></div><div className="bar"><i style={{width:pct(p.peripheral),background:"#66cfbd"}}/></div>
 <div className="stat"><span>EEG raw probability delta</span><b>{p.eegDelta.toFixed(3)}</b></div><div className="stat"><span>Peripheral raw probability delta</span><b>{p.peripheralDelta.toFixed(3)}</b></div>
 <p className="source">Raw deltas do not explain nonlinear calibrated output. Imported rows are not independently authenticated; no participant identifiers are displayed or sent to a server.</p></section>
 <section className="panel slice-panel"><header><div><div className="eyebrow">03 / STRUCTURAL VOLUME</div><h2>{volume.evidence==="synthetic"?"Phantom slices":"Imported MRI slices"}</h2></div><span className="tag">RAS+ AXES</span></header>
 <p>Click a labeled voxel to select a region. Colors identify anatomical labels only.</p><Slices volume={volume} selected={selected} position={position} setPosition={setPosition} onSelect={setSelected}/></section><SensorPanel/></div>
 <footer>Local-only viewer · No remote data upload · Research prototype · <a href="https://doi.org/10.1038/s41597-020-0557-9" target="_blank" rel="noreferrer">CerebrA reference</a></footer></main>
}
createRoot(document.getElementById("root")!).render(<React.StrictMode><App/></React.StrictMode>);

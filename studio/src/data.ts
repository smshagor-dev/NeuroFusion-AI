export type Vec3 = [number, number, number];
export type Region = {id:number; name:string; color:string};
export type Volume = {source:string; evidence:"synthetic"|"user_imported_atlas"; shape:Vec3;
  spacing:Vec3; origin:Vec3; intensity:Uint8Array; labels:Uint16Array; regions:Region[]};
export type Prediction = {task:string; method:string; probability:number; available:boolean;
  accepted:boolean; entropy:number|null; eeg:number; peripheral:number; eegDelta:number; peripheralDelta:number};
export const MAX_VOXELS = 96**3;
const object = (v:unknown): Record<string,unknown> => {
  if (!v || typeof v !== "object" || Array.isArray(v)) throw Error("Expected object");
  return v as Record<string,unknown>;
};
const vec = (v:unknown, check:(n:number)=>boolean):Vec3 => {
  if (!Array.isArray(v)||v.length!==3||!v.every(n=>typeof n==="number"&&Number.isFinite(n)&&check(n))) throw Error("Invalid volume geometry");
  return v as Vec3;
};
function bytes(value:unknown, size:number):Uint8Array {
  if(typeof value!=="string"||value.length!==4*Math.ceil(size/3)) throw Error("Invalid encoded volume size");
  const raw=atob(value);
  if(raw.length!==size) throw Error("Incorrect decoded volume size");
  return Uint8Array.from(raw,c=>c.charCodeAt(0));
}
export function parseVolume(value:unknown):Volume {
  const x=object(value);
  if(x.schema_version!==1||x.axis_order!=="RAS_xyz_x_fastest"||
     typeof x.source!=="string"||!x.source.trim()||x.source.length>500) throw Error("Unsupported volume schema or missing provenance");
  const shape=vec(x.shape,n=>Number.isInteger(n)&&n>=2&&n<=96);
  const spacing=vec(x.spacing_mm,n=>n>0&&n<=100);
  const origin=vec(x.origin_mm,()=>true);
  const n=shape.reduce((a,b)=>a*b,1);
  if(n>MAX_VOXELS) throw Error("Volume exceeds browser limit");
  const intensity=bytes(x.intensity_base64,n), raw=bytes(x.labels_u16le_base64,n*2);
  const labels=new Uint16Array(n), view=new DataView(raw.buffer,raw.byteOffset,raw.byteLength);
  if(!Array.isArray(x.regions)||!x.regions.length||x.regions.length>512) throw Error("Invalid region table");
  const regions=x.regions.map(r=>{
    const v=object(r);
    if(typeof v.id!=="number"||!Number.isInteger(v.id)||v.id<1||v.id>65535||
       typeof v.name!=="string"||!v.name.trim()||v.name.length>150||
       typeof v.color!=="string"||!/^#[0-9a-f]{6}$/i.test(v.color)) throw Error("Invalid region entry");
    return {id:v.id,name:v.name,color:v.color};
  });
  const ids=new Set(regions.map(r=>r.id));
  if(ids.size!==regions.length) throw Error("Duplicate region label");
  let nonzero=0;
  for(let i=0;i<n;i++){labels[i]=view.getUint16(i*2,true); if(labels[i]){nonzero++;if(!ids.has(labels[i]))throw Error("Unknown anatomical label");}}
  if(!nonzero) throw Error("No labeled voxels");
  return {source:x.source,evidence:"user_imported_atlas",shape,spacing,origin,intensity,labels,regions};
}
export function index(shape:Vec3,x:number,y:number,z:number){return x+shape[0]*(y+shape[1]*z);}
export function demoVolume():Volume {
  const shape:Vec3=[48,56,44],n=shape.reduce((a,b)=>a*b,1);
  const labels=new Uint16Array(n),intensity=new Uint8Array(n);
  const regions=[{id:1,name:"Demo left anterior",color:"#79a7ff"},{id:2,name:"Demo right anterior",color:"#66cfbd"},
    {id:3,name:"Demo left posterior",color:"#c49bf5"},{id:4,name:"Demo right posterior",color:"#edb775"},
    {id:5,name:"Demo lower region",color:"#ed8f9b"}];
  for(let z=0;z<shape[2];z++)for(let y=0;y<shape[1];y++)for(let x=0;x<shape[0];x++){
    const a=(x-23.5)/21,b=(y-27)/24,c=(z-23)/18;
    const r=a*a+b*b+c*c, i=index(shape,x,y,z);
    if(r<1&&Math.abs(a)>.035){labels[i]=c<-.53?5:(a<0?1:2)+(b<0?2:0);
      intensity[i]=Math.round(75+130*(1-r)+15*Math.sin(x*.65)*Math.cos(y*.55));}
  }
  return {source:"Procedural phantom — not a human atlas or MRI",evidence:"synthetic",
    shape,spacing:[1,1,1],origin:[0,0,0],intensity,labels,regions};
}
export function plane(shape:Vec3,axis:0|1|2){return axis===0?[shape[1],shape[2]]:axis===1?[shape[0],shape[2]]:[shape[0],shape[1]];}
export function sliceIndex(shape:Vec3,axis:0|1|2,s:number,u:number,v:number){
  const [,h]=plane(shape,axis);const up=h-1-v;
  return axis===0?index(shape,s,u,up):axis===1?index(shape,u,s,up):index(shape,u,up,s);
}
export function readPredictions(text:string):Prediction[]{
  // Phase 5 exporter writes simple unquoted scalar fields. Fail closed on other CSV dialects.
  const lines=text.replace(/^\uFEFF/,"").trim().split(/\r?\n/);
  const expected="task,method,participant_id,trial_id,outer_fold,target,probability,available,accepted,entropy_bits,eeg_weight,peripheral_weight,eeg_raw_delta,peripheral_raw_delta";
  if(lines.shift()!==expected||!lines.length||lines.length>100000)throw Error("Expected Phase 5 predictions.csv");
  const num=(s:string)=>{if(!s.trim()||!Number.isFinite(Number(s)))throw Error("Invalid numeric field");return Number(s)};
  const bool=(s:string)=>{if(s!=="True"&&s!=="False")throw Error("Invalid boolean field");return s==="True"};
  return lines.map(line=>{
    const v=line.split(",");
    if(v.length!==14||!["valence","arousal"].includes(v[0])||!["equal_raw","equal_calibrated","ramf_raw","ramf_calibrated"].includes(v[1]))throw Error("Invalid prediction row");
    const probability=num(v[6]),available=bool(v[7]),accepted=bool(v[8]),entropy=v[9]===""?null:num(v[9]),
      eeg=num(v[10]),peripheral=num(v[11]),eegDelta=num(v[12]),peripheralDelta=num(v[13]);
    if([probability,eeg,peripheral].some(x=>x<0||x>1)||[eegDelta,peripheralDelta].some(x=>Math.abs(x)>1)||
       Math.abs(eeg+peripheral-Number(available))>1e-6||(accepted&&!available)||
       (available?(entropy===null||entropy<0||entropy>1+1e-6):entropy!==null))throw Error("Inconsistent prediction evidence");
    return {task:v[0],method:v[1],probability,available,accepted,entropy,eeg,peripheral,eegDelta,peripheralDelta};
  });
}

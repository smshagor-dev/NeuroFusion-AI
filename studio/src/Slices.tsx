import {useEffect,useRef} from "react";
import {plane,sliceIndex,type Volume,type Vec3} from "./data";

const names=["Sagittal","Coronal","Axial"], axes=["R","A","S"];
export function Slices({volume,selected,position,setPosition,onSelect}:{volume:Volume;selected:number;
  position:Vec3;setPosition:(v:Vec3)=>void;onSelect:(n:number)=>void}){
  return <div className="slices">{([0,1,2] as const).map(axis=><Slice key={axis} volume={volume} axis={axis}
    selected={selected} position={position} setPosition={setPosition} onSelect={onSelect}/>)}</div>;
}
function Slice({volume:v,axis,selected,position,setPosition,onSelect}:{volume:Volume;axis:0|1|2;selected:number;
  position:Vec3;setPosition:(v:Vec3)=>void;onSelect:(n:number)=>void}){
  const ref=useRef<HTMLCanvasElement>(null),[w,h]=plane(v.shape,axis),s=position[axis];
  useEffect(()=>{
    const c=ref.current?.getContext("2d");if(!c)return;
    const img=c.createImageData(w,h);
    const colors=new Map(v.regions.map(r=>[r.id,[1,3,5].map(i=>parseInt(r.color.slice(i,i+2),16))]));
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){
      const i=sliceIndex(v.shape,axis,s,x,y),g=v.intensity[i],id=v.labels[i],color=colors.get(id);
      const a=color?(selected===id?.65:selected===0?.30:.10):0;
      for(let k=0;k<3;k++)img.data[(x+y*w)*4+k]=Math.round(g*(1-a)+(color?.[k]??0)*a);
      img.data[(x+y*w)*4+3]=255;
    }
    c.putImageData(img,0,0);
  },[v,axis,s,selected,w,h]);
  const uAxis=axis===0?1:0, vAxis=axis===2?1:2;
  return <section className="slice"><header><b>{names[axis]}</b><span>{axes[axis]} {Math.round((v.origin[axis]+s*v.spacing[axis])*10)/10} mm</span></header>
    <canvas ref={ref} width={w} height={h} style={{aspectRatio:(w*v.spacing[uAxis])+"/"+(h*v.spacing[vAxis])}}
      aria-label={names[axis]+" slice; click a label to select"} onClick={e=>{
        const r=e.currentTarget.getBoundingClientRect();
        const x=Math.min(w-1,Math.max(0,Math.floor((e.clientX-r.left)/r.width*w)));
        const y=Math.min(h-1,Math.max(0,Math.floor((e.clientY-r.top)/r.height*h)));
        onSelect(v.labels[sliceIndex(v.shape,axis,s,x,y)]);
      }}/>
    <label>Slice {s+1}/{v.shape[axis]}<input aria-label={names[axis]+" slice index"} type="range" min={0} max={v.shape[axis]-1} value={s}
      onChange={e=>{const p=[...position] as Vec3;p[axis]=Number(e.target.value);setPosition(p);}}/></label>
  </section>;
}

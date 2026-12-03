import {index, type Volume, type Vec3} from "./data";
const FACE_LIMIT=250000;
const faces:{d:Vec3; corners:Vec3[]}[]=[
  {d:[1,0,0],corners:[[1,0,0],[1,1,0],[1,1,1],[1,0,1]]},
  {d:[-1,0,0],corners:[[0,0,0],[0,0,1],[0,1,1],[0,1,0]]},
  {d:[0,1,0],corners:[[0,1,0],[0,1,1],[1,1,1],[1,1,0]]},
  {d:[0,-1,0],corners:[[0,0,0],[1,0,0],[1,0,1],[0,0,1]]},
  {d:[0,0,1],corners:[[0,0,1],[1,0,1],[1,1,1],[0,1,1]]},
  {d:[0,0,-1],corners:[[0,0,0],[0,1,0],[1,1,0],[1,0,0]]}];
export function surface(v:Volume,selected:number){
  const positions:number[]=[], colors:number[]=[];
  const palette=new Map(v.regions.map(r=>[r.id,[1,3,5].map(i=>{const c=parseInt(r.color.slice(i,i+2),16)/255;return c<=.04045?c/12.92:((c+.055)/1.055)**2.4;})]));
  const [nx,ny,nz]=v.shape, max=Math.max(...v.shape.map((n,i)=>n*v.spacing[i]));
  const included=(x:number,y:number,z:number)=>{
    if(x<0||y<0||z<0||x>=nx||y>=ny||z>=nz)return false;
    const id=v.labels[index(v.shape,x,y,z)];
    return selected?id===selected:id!==0;
  };
  let count=0;
  for(let z=0;z<nz;z++)for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){
    if(!included(x,y,z))continue;
    const color=palette.get(v.labels[index(v.shape,x,y,z)])!;
    for(const f of faces){
      if(included(x+f.d[0],y+f.d[1],z+f.d[2]))continue;
      if(++count>FACE_LIMIT)throw Error("Surface exceeds rendering limit. Export a coarser volume.");
      for(const k of [0,1,2,0,2,3]){
        const c=f.corners[k];const xyz=[x,y,z];
        const p=xyz.map((a,i)=>(a+c[i]-v.shape[i]/2)*v.spacing[i]/max*2);
        positions.push(p[0],p[2],-p[1]);colors.push(...color);
      }
    }
  }
  return {positions:new Float32Array(positions),colors:new Float32Array(colors),faces:count};
}

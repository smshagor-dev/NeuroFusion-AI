export type Point={x:number;y:number;z?:number};
export type Motion={yaw:number;pitch:number;zoom:number};
export function pinch(points:Point[]):{x:number;y:number;ratio:number}|null{
  if(points.length!==21||points.some(p=>!Number.isFinite(p.x)||!Number.isFinite(p.y)))return null;
  const d=(a:Point,b:Point)=>Math.hypot(a.x-b.x,a.y-b.y);
  const scale=d(points[0],points[9]);
  if(scale<.025)return null;
  const ratio=d(points[4],points[8])/scale;
  if(ratio>.45)return null;
  return {x:(points[4].x+points[8].x)/2,y:(points[4].y+points[8].y)/2,ratio};
}
export function movement(previous:ReturnType<typeof pinch>,next:ReturnType<typeof pinch>):Motion|null{
  if(!previous||!next)return null;
  const clamp=(n:number,a:number,b:number)=>Math.max(a,Math.min(b,n));
  return {yaw:clamp((next.x-previous.x)*4,-.16,.16),
    pitch:clamp((next.y-previous.y)*4,-.16,.16),
    zoom:clamp(Math.exp((previous.ratio-next.ratio)*.65),.9,1.1)};
}

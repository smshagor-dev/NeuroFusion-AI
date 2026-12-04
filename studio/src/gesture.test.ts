import {describe,it,expect} from "vitest";
import {pinch,movement} from "./gesture";
const hand=()=>Array.from({length:21},(_,i)=>({x:i===9?.3:.1,y:0}));
describe("gesture control",()=>{
 it("requires a complete hand and pinch",()=>{expect(pinch([])).toBeNull();const h=hand();h[8]={x:.8,y:0};expect(pinch(h)).toBeNull();});
 it("recognizes a pinch",()=>{expect(pinch(hand())?.ratio).toBe(0);});
 it("clamps motion and resets on tracking loss",()=>{expect(movement(null,pinch(hand()))).toBeNull();const m=movement({x:0,y:0,ratio:0},{x:1,y:-1,ratio:.4});expect(m?.yaw).toBe(.16);expect(m?.pitch).toBe(-.16);expect(m?.zoom).toBe(.9);});
});

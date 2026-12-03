import {describe,it,expect} from "vitest";
import {demoVolume,parseVolume,index,sliceIndex,readPredictions} from "./data";
import {surface} from "./surface";
function encoded(){const labels=new Uint8Array(16);labels[0]=1;return {schema_version:1,axis_order:"RAS_xyz_x_fastest",source:"fixture",shape:[2,2,2],spacing_mm:[1,1,1],origin_mm:[0,0,0],intensity_base64:btoa("\0".repeat(8)),labels_u16le_base64:btoa(String.fromCharCode(...labels)),regions:[{id:1,name:"Fixture",color:"#ff0000"}]};}
describe("studio contracts",()=>{
 it("decodes a local label volume and extracts a cube",()=>{const v=parseVolume(encoded());expect(v.labels[0]).toBe(1);const s=surface(v,1);expect(s.faces).toBe(6);expect(s.positions.length).toBe(108);});
 it("rejects unknown label and bad axis",()=>{expect(()=>parseVolume({...encoded(),regions:[{id:2,name:"Other",color:"#ff0000"}]})).toThrow();expect(()=>parseVolume({...encoded(),axis_order:"unknown"})).toThrow();});
 it("rejects wrong buffer length and oversized geometry",()=>{expect(()=>parseVolume({...encoded(),intensity_base64:"AA=="})).toThrow();expect(()=>parseVolume({...encoded(),shape:[97,2,2]})).toThrow();});
 it("keeps x-fastest indexing and slice orientation",()=>{expect(index([2,3,4],1,2,3)).toBe(23);expect(sliceIndex([2,3,4],0,1,2,0)).toBe(23);expect(sliceIndex([2,3,4],2,3,1,0)).toBe(23);});
 it("labels the demo as synthetic",()=>{const v=demoVolume();expect(v.evidence).toBe("synthetic");expect(surface(v,0).faces).toBeGreaterThan(0);expect(surface(v,5).faces).toBeGreaterThan(0);});
 const header="task,method,participant_id,trial_id,outer_fold,target,probability,available,accepted,entropy_bits,eeg_weight,peripheral_weight,eeg_raw_delta,peripheral_raw_delta\n";
 it("loads phase five predictions without identifiers",()=>{const [p]=readPredictions(header+"valence,ramf_calibrated,s01,01,0,1,0.8,True,True,0.72,0.6,0.4,0.15,0.05");expect(p.probability).toBe(.8);expect(p).not.toHaveProperty("participant_id");});
 it("rejects inconsistent abstention or weights",()=>{expect(()=>readPredictions(header+"valence,ramf_raw,s01,01,0,1,0.5,False,True,,0,0,0,0")).toThrow();expect(()=>readPredictions(header+"valence,ramf_raw,s01,01,0,1,0.5,True,False,1,0.2,0.2,0,0")).toThrow();});
});

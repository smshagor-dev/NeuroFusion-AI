import {useEffect,useRef,useState} from "react";
import * as THREE from "three";
import {OrbitControls} from "three/addons/controls/OrbitControls.js";
import type {Volume} from "./data";
import {surface} from "./surface";
import type {Motion} from "./gesture";

export function Brain({volume,selected,motion}:{volume:Volume;selected:number;motion:Motion|null}){
  const host=useRef<HTMLDivElement>(null);
  const [error,setError]=useState("");
  const apply=useRef<(m:Motion)=>void>(()=>{});
  useEffect(()=>{if(motion)apply.current(motion);},[motion]);
  useEffect(()=>{
    const node=host.current;if(!node)return;
    let renderer:THREE.WebGLRenderer|undefined,geometry:THREE.BufferGeometry|undefined,
      material:THREE.MeshStandardMaterial|undefined,controls:OrbitControls|undefined,
      observer:ResizeObserver|undefined,frame=0;
    setError("");
    const cleanup=()=>{apply.current=()=>{};cancelAnimationFrame(frame);observer?.disconnect();controls?.dispose();geometry?.dispose();material?.dispose();renderer?.dispose();renderer?.domElement.remove();};
    try{
      const data=surface(volume,selected);
      if(!data.faces)throw Error("Selected label is absent from this sampled volume.");
      renderer=new THREE.WebGLRenderer({antialias:true,alpha:true});
      renderer.setPixelRatio(Math.min(window.devicePixelRatio,2));
      node.appendChild(renderer.domElement);
      const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(42,1,.01,100);
      camera.position.set(3.2,2.2,3.8);
      controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=true;
      controls.minDistance=1.3;controls.maxDistance=9;
      apply.current=(m)=>{const s=new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls!.target));s.theta+=m.yaw;s.phi=THREE.MathUtils.clamp(s.phi+m.pitch,.15,Math.PI-.15);s.radius=THREE.MathUtils.clamp(s.radius*m.zoom,1.3,9);camera.position.copy(controls!.target).add(new THREE.Vector3().setFromSpherical(s));controls!.update();};
      geometry=new THREE.BufferGeometry();
      geometry.setAttribute("position",new THREE.BufferAttribute(data.positions,3));
      geometry.setAttribute("color",new THREE.BufferAttribute(data.colors,3));
      geometry.computeVertexNormals();
      material=new THREE.MeshStandardMaterial({vertexColors:true,roughness:.8,side:THREE.DoubleSide});
      scene.add(new THREE.Mesh(geometry,material),new THREE.HemisphereLight(0xdce9ff,0x243047,2));
      const key=new THREE.DirectionalLight(0xffffff,2);key.position.set(3,5,4);scene.add(key);
      const resize=()=>{const w=Math.max(1,node.clientWidth),h=Math.max(1,node.clientHeight);
        renderer!.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix();};
      observer=new ResizeObserver(resize);observer.observe(node);resize();
      const loop=()=>{controls!.update();renderer!.render(scene,camera);frame=requestAnimationFrame(loop);};loop();
    }catch(e){cleanup();setError(e instanceof Error?e.message:"3D rendering unavailable");}
    return cleanup;
  },[volume,selected]);
  return <div className="brain-wrap"><div className="brain" ref={host}/>{error&&<p className="error">{error} Slice viewer remains available.</p>}<span className="hint">Drag to rotate · scroll to zoom</span></div>;
}

import {useEffect,useRef,useState} from 'react'
import {Pause,Play} from 'lucide-react'
import './brain.css'

// Procedural illustration only. Coordinates are unrelated to patient scans.
const vertex = `#version 300 es
uniform vec2 scale;
uniform float angle;
uniform int part;
out vec3 point;
out vec3 surface;
out float shade;

float sq(float v){return v*v;}
void main(){
 float u=float(gl_VertexID%289)*6.2831853/288.;
 float v=float(gl_VertexID/289)*3.14159265/176.;
 vec3 n=vec3(cos(u)*sin(v),cos(v),sin(u)*sin(v));
 float side=part%2==0?1.:-1.;
 vec3 p;
 float depth=0.;
 if(part<2){
   // Flatten the medial faces and taper the temporal and occipital poles.
   float x=n.x,y=n.y,z=n.z*side;
   float warp=sin(8.*x+3.*y)+.6*sin(11.*y-4.*z)+.28*sin(15.*x+8.*z);
   float a=10.*x+2.8*y+1.05*warp+2.*sin(5.*z-3.*y);
   float b=9.*y+4.*z+1.35*sin(7.*x-3.*z)+sin(9.*z+2.*y);
   float fold=sin(a)+.68*cos(b)+.35*sin(10.*z+5.*x+warp);
   float fissure=y+.31-.32*x+.055*sin(6.*x);
   float lateral=exp(-sq(18.*fissure))*smoothstep(-.68,-.28,x)*(1.-smoothstep(.35,.67,x));
   depth=max(exp(-sq(1.85*fold)),lateral);
   p=vec3(1.12*x,.75*y+.18-.09*x,.43*z+.45*side);
   p.y+=.17*smoothstep(.4,1.,x)*max(-y,0.);
   p.z*=1.-.14*x*x;
   p-=.061*depth*n;
 }else if(part<4){
   depth=.5+.5*cos(42.*n.y+3.*sin(4.*n.x));
   p=vec3(.50,-.46,.25*side)+n*(vec3(.44,.30,.30)-.024*depth);
 }else{
   p=vec3(.13-.075*n.y,-.64,0.)+n*vec3(.14,.37,.18);
 }
 point=p;
 shade=1.-depth*.56;
 float c=cos(angle),s=sin(angle);
 p.xz=mat2(c,s,-s,c)*p.xz;
 p.yz=mat2(.961,.276,-.276,.961)*p.yz;
 surface=p;
 gl_Position=vec4(p.xy*scale,-p.z*.5,1.);
}`

const fragment = `#version 300 es
precision highp float;
in vec3 surface;
in vec3 point;
in float shade;
out vec4 color;
void main(){
 vec3 n=normalize(cross(dFdx(surface),dFdy(surface)));
 float light=max(0.,dot(n,normalize(vec3(-.45,.8,.6))));
 float rim=pow(1.-abs(n.z),2.);
 vec3 pigment=mix(vec3(.025,.29,.57),vec3(.06,.87,.78),.50+.43*point.x);
 vec3 rgb=pigment*(.48+.69*light)+vec3(.36,.53,.62)*pow(light,5.);
 rgb=rgb*shade+vec3(.32,.83,.94)*rim*.85;
 color=vec4(rgb,1.);
}`

function renderer(canvas:HTMLCanvasElement){
 const gl=canvas.getContext('webgl2',{alpha:true,antialias:true,powerPreference:'low-power'})
 if(!gl)return null
 const program=gl.createProgram()
 if(!program)return null
 for(const [kind,code] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]] as const){
  const shader=gl.createShader(kind)
  if(!shader){gl.deleteProgram(program);return null}
  gl.shaderSource(shader,code)
  gl.compileShader(shader)
  gl.attachShader(program,shader)
  gl.deleteShader(shader)
 }
 gl.linkProgram(program)
 if(!gl.getProgramParameter(program,gl.LINK_STATUS)){gl.deleteProgram(program);return null}
 const buffer=gl.createBuffer()
 if(!buffer){gl.deleteProgram(program);return null}
 // Use a finer grid for the two folded hemispheres only.
 const fine=288*176*6
 const indices=new Uint16Array(fine+144*88*6)
 let k=0
 for(const step of [1,2]){
  for(let y=0;y<176;y+=step)for(let x=0;x<288;x+=step){
   const i=y*289+x,j=i+289*step
   indices[k++]=i;indices[k++]=i+step;indices[k++]=j
   indices[k++]=i+step;indices[k++]=j+step;indices[k++]=j
  }
 }
 gl.useProgram(program)
 gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,buffer)
 gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,indices,gl.STATIC_DRAW)
 gl.enable(gl.DEPTH_TEST)
 const angle=gl.getUniformLocation(program,'angle'),scale=gl.getUniformLocation(program,'scale'),part=gl.getUniformLocation(program,'part')
 return {
  draw(yaw:number){
   const dpr=Math.min(1.6,window.devicePixelRatio)
   const w=Math.round(canvas.clientWidth*dpr),h=Math.round(canvas.clientHeight*dpr)
   if(!w||!h)return
   if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
   gl.viewport(0,0,w,h)
   gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT)
   const size=Math.min(w*.78,h*.88)
   gl.uniform2f(scale,size/w,size/h)
   gl.uniform1f(angle,yaw)
   for(let i=0;i<5;i++){
    gl.uniform1i(part,i)
    gl.drawElements(gl.TRIANGLES,i<2?fine:indices.length-fine,gl.UNSIGNED_SHORT,i<2?0:fine*2)
   }
  },
  dispose(){gl.deleteBuffer(buffer);gl.deleteProgram(program)}
 }
}

export default function Brain(){
 const canvas=useRef<HTMLCanvasElement>(null)
 const yaw=useRef(.38)
 const [ready,setReady]=useState(false)
 const [paused,pause]=useState(()=>matchMedia('(prefers-reduced-motion: reduce)').matches)
 const [visible,show]=useState(false)
 const [version,reset]=useState(0)
 const dragging=useRef(false)
 const scene=useRef<ReturnType<typeof renderer>>(null)
 useEffect(()=>{
  const el=canvas.current
  const media=matchMedia('(min-width: 701px)')
  let intersects=false
  const update=()=>show(media.matches&&intersects&&!document.hidden)
  const observer=new IntersectionObserver(([entry])=>{intersects=entry.isIntersecting;update()})
  observer.observe(el)
  document.addEventListener('visibilitychange',update)
  media.addEventListener('change',update)
  const lost=(e:Event)=>{e.preventDefault();setReady(false)}
  const restore=()=>reset(v=>v+1)
  el.addEventListener('webglcontextlost',lost)
  el.addEventListener('webglcontextrestored',restore)
  return()=>{
   observer.disconnect()
   media.removeEventListener('change',update)
   document.removeEventListener('visibilitychange',update)
   el.removeEventListener('webglcontextlost',lost)
   el.removeEventListener('webglcontextrestored',restore)
  }
 },[])
 useEffect(()=>{
  if(!visible)return
  const view=renderer(canvas.current)
  if(!view)return
  scene.current=view
  view.draw(yaw.current)
  setReady(true)
  const resize=new ResizeObserver(()=>view.draw(yaw.current))
  resize.observe(canvas.current)
  return()=>{resize.disconnect();view.dispose();scene.current=null;setReady(false)}
 },[visible,version])
 useEffect(()=>{
  if(!ready||paused||!visible)return
  let last=0,frame=0
  function animate(now:number){
   if(!dragging.current&&now-last>=49){
    yaw.current+=Math.min(now-last,100)*.00021
    scene.current?.draw(yaw.current)
    last=now
   }
   frame=requestAnimationFrame(animate)
  }
  frame=requestAnimationFrame(animate)
  return()=>cancelAnimationFrame(frame)
 },[ready,paused,visible])
 return <div className={'brainScene'+(ready?' rendered':'')}>
  <canvas ref={canvas} role="img" aria-label="Minh họa não 3D, kéo để xoay"
   onPointerDown={e=>{dragging.current=true;e.currentTarget.setPointerCapture(e.pointerId);pause(true)}}
   onLostPointerCapture={()=>{dragging.current=false}}
   onPointerMove={e=>{
    if(!e.currentTarget.hasPointerCapture(e.pointerId))return
    yaw.current+=e.movementX*.015
    scene.current?.draw(yaw.current)
   }}/>
  {ready&&<button type="button" aria-label={paused?'Xoay mô hình não':'Tạm dừng xoay'} onClick={()=>pause(!paused)}>{paused?<Play/>:<Pause/>}</button>}
 </div>
}

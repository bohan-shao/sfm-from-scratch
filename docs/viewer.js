'use strict';
const $ = id => document.getElementById(id);
const many = selector => document.querySelectorAll(selector);
const color = ['#60eadc', '#83b5ff', '#ce9afa'], selectedInk = '#ffca65';
let scene = 'hydrant', layer = 'dense', meta, cloud, index = 0, generation = 0;
let yaw, pitch, scale, ox, oy, zoom, width, height, ratio, right, down, toward;
let hit = [], timer = 0, pending = 0, dirty = true, stageDirty = true;
const dot = (v, p) => v[0]*p[0] + v[1]*p[1] + v[2]*p[2];
const project = p => [ox + scale*dot(right,p), oy + scale*dot(down,p)];
const count = n => n.toLocaleString('en-US');
const state = (type, value) => many('[data-'+type+']').forEach(b =>
  b.setAttribute('aria-pressed', b.dataset[type] === value));
function slider(el) {
  el.style.setProperty('--pct', (100*(+el.value-el.min)/(el.max-el.min))+'%');
}

// Reuse colour and depth buffers. A software z-buffer also works on devices
// with WebGL disabled. Camera playback only redraws the small perspective view.
function raster(canvas, w, h, a, b, d, x0, y0, sx, sy, size, center) {
  const ctx = canvas.getContext('2d');
  if (!canvas.frame || canvas.width !== w || canvas.height !== h) {
    canvas.width = w; canvas.height = h;
    canvas.frame = ctx.createImageData(w,h);
    canvas.pixels = new Uint32Array(canvas.frame.data.buffer);
    canvas.depth = new Float32Array(w*h);
  }
  const pix = canvas.pixels, depth = canvas.depth;
  pix.fill(0); depth.fill(Infinity);
  const {points, colors} = cloud;
  const px = center ? center[0] : 0, py = center ? center[1] : 0, pz = center ? center[2] : 0;
  const radius = (size-1)/2;
  for (let i=0,j=0; j<colors.length; i+=3,j++) {
    const x=points[i]-px, y=points[i+1]-py, z=points[i+2]-pz;
    const t=d[0]*x+d[1]*y+d[2]*z;
    if (center && t<=0.01) continue;
    const k = center ? 1/t : 1;
    const u = Math.round(x0+sx*k*(a[0]*x+a[1]*y+a[2]*z)-radius);
    const v = Math.round(y0+sy*k*(b[0]*x+b[1]*y+b[2]*z)-radius);
    if (u<0 || u>w-size || v<0 || v>h-size) continue;
    for (let dy=0; dy<size; dy++) {
      const start = (v+dy)*w+u;
      for (let l=start; l<start+size; l++) {
        if (t<depth[l]) { depth[l]=t; pix[l]=colors[j]; }
      }
    }
  }
  ctx.putImageData(canvas.frame,0,0);
}

function preview() {
  const {c,r,fov} = meta.poses[index];
  const h=440, w=Math.round(h*fov[0]/fov[1]);
  raster($('pov'),w,h,...r,w/2,h/2,w/(2*fov[0]),h/(2*fov[1]),layer==='dense'?2:3,c);
}

function setupCanvas(id) {
  const canvas=$(id), w=Math.round(width*ratio), h=Math.round(height*ratio);
  if (canvas.width!==w || canvas.height!==h) {canvas.width=w; canvas.height=h;}
  const ctx=canvas.getContext('2d');
  ctx.setTransform(ratio,0,0,ratio,0,0);
  ctx.clearRect(0,0,width,height);
  ctx.lineJoin=ctx.lineCap='round';
  return ctx;
}
function line(ctx, pts, stroke, weight=1) {
  ctx.beginPath();
  for (const p of pts) ctx.lineTo(p[0],p[1]);
  ctx.strokeStyle=stroke; ctx.lineWidth=weight; ctx.stroke();
}
function circle(ctx,p,r,fill) {
  ctx.beginPath(); ctx.arc(...p,r,0,2*Math.PI); ctx.fillStyle=fill; ctx.fill();
}
function ground() {
  const ctx=setupCanvas('ground');
  if (!$('grid').checked) return;
  const gradient=ctx.createRadialGradient(ox,oy,0,ox,oy,scale*2);
  gradient.addColorStop(0,'#87afc43f'); gradient.addColorStop(1,'#87afc400');
  const z=meta.floor-.04;
  for(let i=-16;i<=16;i++) {
    const u=i/8;
    line(ctx,[project([u,-2,z]),project([u,2,z])],gradient,.8);
    line(ctx,[project([-2,u,z]),project([2,u,z])],gradient,.8);
  }
}
function frustum(ctx, pose, ink, selected, outline=0) {
  const origin=project(pose.c);
  const length=selected ? .18 : (scene==='tables' ? .049 : .074);
  const corners=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([x,y]) =>
    project(pose.c.map((v,i)=>v+length*(pose.r[2][i]+
      pose.r[0][i]*x*pose.fov[0]+pose.r[1][i]*y*pose.fov[1]))));
  for(const p of corners) line(ctx,[origin,p],ink,selected?1.65+outline:1);
  line(ctx,[...corners,corners[0]],ink,selected?1.8+outline:1);
}
function overlay() {
  const ctx=setupCanvas('overlay');
  const path=$('path').checked, frusta=$('frusta').checked;
  hit=meta.poses.map(p=>project(p.c));
  if (comparing()) {
    for (const [name,track] of Object.entries(meta.tracks)) {
      if (!$('track-'+name).checked) continue;
      const ink=inks[name];
      track.forEach((v,i)=>{
        const pos=project(v.c), prev=track[i-1];
        if(prev && v.i===prev.i+1 && !meta.cuts.includes(v.i))
          line(ctx,[project(prev.c),pos],ink,name==='p3p'?4:1.4);
        marker(ctx,pos,name,ink);
      });
    }
    circle(ctx,hit[index],7,'#fff');
    circle(ctx,hit[index],5,'#111');
    circle(ctx,hit[index],2,selectedInk);
  } else if(path || frusta) {
    meta.poses.forEach((p,i)=>{
      const ink=color[p.group];
      if(path && i && p.group===meta.poses[i-1].group) {
        line(ctx,[hit[i-1],hit[i]],'#000000b0',3);
        line(ctx,[hit[i-1],hit[i]],ink,1.5);
      }
      if(frusta && i!==index) frustum(ctx,p,ink+'ad',false);
      if(path) circle(ctx,hit[i],2.1,ink);
    });
    const p=hit[index];
    if(frusta) {
      frustum(ctx,meta.poses[index],'#000',true,2.4);
      frustum(ctx,meta.poses[index],selectedInk,true);
    }
    circle(ctx,p,10,'#ffbc412e'); circle(ctx,p,5,'#101010'); circle(ctx,p,3.6,selectedInk);
  } else hit=[];
  const origin=width>600?[52,height-52]:[32,height-35];
  const r=width>600?23:14;
  ctx.font='10px monospace'; ctx.textAlign='center';
  ['X','Y','Z'].forEach((label,i)=>{
    const ink=['#fa8e83','#75dec0','#88b9ff'][i];
    const at=k=>[origin[0]+right[i]*k,origin[1]+down[i]*k];
    if(Math.hypot(right[i],down[i])<.2) return;
    line(ctx,[origin,at(r)],ink,1.5);
    ctx.fillStyle='#fff'; ctx.fillText(label,...at(r+9).map((v,j)=>v+j*3));
  });
}
let panX=0,panY=0;
function draw() {
  pending=0;
  if (!cloud) return;
  if (stageDirty) {
    stageDirty=false;
    width=$('stage').clientWidth; height=$('stage').clientHeight;
    ratio=Math.min(2,Math.max(1,window.devicePixelRatio),2000/width,1600/height);
    const c=Math.cos(yaw),s=Math.sin(yaw),u=Math.cos(pitch),v=Math.sin(pitch);
    right=[c,s,0]; down=[s*v,-c*v,-u]; toward=[-s*u,c*u,-v];
    const tilt=Math.abs(Math.sin(pitch));
    scale=Math.min(width/(scene==='tables'?2.98:2.72),height/(2.48+.48*tilt**4))*zoom;
    ox=width/2+panX; oy=height*(.5+(scene==='tables' ? .08 : .01)*u)+panY;
    ground();
    const size=Math.max(1,Math.round(ratio*(layer==='dense'?1.65:2.25)*$('size').value*
      Math.sqrt(zoom)*Math.min(1.35,Math.max(.62,scale/250))));
    raster($('cloud'),Math.round(width*ratio),Math.round(height*ratio),
      right,down,toward,ox*ratio,oy*ratio,scale*ratio,scale*ratio,Math.min(size,8));
  }
  overlay();
  if (dirty) {dirty=false; preview();}
}
function request(stage=false,pov=false) {
  stageDirty ||= stage; dirty ||= pov;
  if(!pending) pending=requestAnimationFrame(draw);
}
function preset(name='Orbit') {
  zoom=scene==='room' ? 1.32 : 1; panX=panY=0;
  yaw=name==='Orbit' ? (scene==='room' ? 2.42 : scene==='tables' ? -0.45 : 1.88) : 0;
  pitch={Orbit:scene==='room' ? .55 : scene==='tables' ? .36 : .19,Top:Math.PI/2,Side:0}[name];
  state('view',name); request(true);
}
function choose(i) {
  if (!cloud) return;
  index=(i+meta.poses.length)%meta.poses.length;
  $('time').value=index; slider($('time'));
  $('counter').textContent=(index+1)+' / '+meta.poses.length;
  $('pose').textContent='#'+String(index+1).padStart(3,'0');
  const group=meta.poses[index].group;
  $('track').textContent=scene==='tables' ? ['Low','Middle','High'][group]+' · P3P' : 'Camera trajectory';
  $('track').style.setProperty('--track-ink',color[group]);
  request(false,true);
}
function stop() {
  clearInterval(timer); timer=0;
  $('play').querySelector('path').setAttribute('d','M5 2.5 18 10 5 17.5Z');
  $('play').setAttribute('aria-label',$('play').title='Play trajectory');
}
function play() {
  if (!cloud) return;
  stop();
  if (!$('path').checked && !$('frusta').checked) $('path').checked=true;
  $('play').querySelector('path').setAttribute('d','M4 3h4v14H4z M12 3h4v14h-4z');
  $('play').setAttribute('aria-label',$('play').title='Pause trajectory');
  timer=setInterval(()=>choose(index+1),180/parseFloat($('speed').value));
}
async function load(next,mode) {
  const id=++generation;
  stop();
  stopSpin();
  const changed = next!==scene || !meta;
  if (changed) {
    index=0; scene=next; preset();
    for(const id of ['ground','cloud','overlay','pov']) $(id).width=1;
    for(const id of ['views','error','total','sample','counter','pose','track']) $(id).textContent='—';
  }
  layer=mode; cloud=null; hit=[];
  state('scene',scene); state('layer',layer);
  $('status').hidden=false; $('status').textContent='Loading point cloud…';
  for (const el of many('#workspace button, #workspace input')) el.disabled=true;
  try {
    const base='scenes/'+scene;
    const get=async url=>{
      const response=await fetch(url);
      if(!response.ok) throw new Error(response.status+' '+url);
      return response;
    };
    const [data,buf]=await Promise.all([get(base+'.json?v=2').then(r=>r.json()),
      get(base+'.'+layer+'.bin').then(r=>r.arrayBuffer())]);
    if (id!==generation) return;
    const n=data[layer].shown;
    if(n*9!==buf.byteLength) throw new Error('Incomplete point cloud');
    const points=new Float32Array(n*3), colors=new Uint32Array(n);
    const xyz=new DataView(buf), rgb=new Uint8Array(buf,6*n);
    for(let i=0;i<points.length;i++) points[i]=xyz.getInt16(2*i,true)/20000;
    const bytes=new Uint8Array(colors.buffer);
    for(let i=0;i<n;i++) {
      bytes[4*i]=rgb[3*i]; bytes[4*i+1]=rgb[3*i+1];
      bytes[4*i+2]=rgb[3*i+2]; bytes[4*i+3]=255;
    }
    cloud={points,colors}; meta=data;
    if(changed) setupTracks();
    $('views').textContent=data.poses.length+' / '+data.images;
    $('error').textContent=data.error.toFixed(3)+' px';
    $('total').textContent=count(data[layer].total);
    $('sample').textContent=count(n)+' points in preview';
    $('time').max=data.poses.length-1;
    $('status').hidden=true;
    for (const el of many('#workspace button, #workspace input')) el.disabled=false;
    choose(index); request(true,true);
  } catch(e) {
    if (id!==generation) return;
    console.error(e); $('status').textContent='Could not load scene. Select a scene to retry.';
  }
}

many('[data-scene]').forEach(b=>b.onclick=()=>load(b.dataset.scene,layer));
many('[data-layer]').forEach(b=>b.onclick=()=>load(scene,b.dataset.layer));
many('[data-view]').forEach(b=>b.onclick=()=>preset(b.dataset.view));
$('play').onclick=()=>timer?stop():play();
$('speed').onchange=()=>{if(timer)play();};
$('prev').onclick=()=>{stop();choose(index-1);};
$('next').onclick=()=>{stop();choose(index+1);};
$('time').oninput=e=>{stop();choose(+e.target.value);};
$('size').oninput=e=>{slider(e.target);request(true);};
slider($('size'));
for(const id of ['path','frusta','grid']) $(id).onchange=()=>request(id==='grid');
function magnify(k) {zoom=Math.min(5,Math.max(.4,zoom*k)); request(true);}
function rotate(dx,dy) {
  yaw-=dx*.008;
  pitch=Math.max(-1.56,Math.min(Math.PI/2,pitch+dy*.008));
  state('view','Orbit'); request(true);
}
$('plus').onclick=()=>magnify(1.22);
$('minus').onclick=()=>magnify(1/1.22);
$('reset').onclick=()=>preset();
const surface=$('overlay'), touches=new Map();
let start=null;
surface.onwheel=e=>{e.preventDefault();magnify(Math.exp(-e.deltaY*.0014));};
surface.oncontextmenu=e=>e.preventDefault();
surface.onpointerdown=e=>{
  surface.setPointerCapture(e.pointerId);
  touches.set(e.pointerId,[e.clientX,e.clientY]);
  start=touches.size===1?[e.clientX,e.clientY]:null;
};
const span=()=>{const [a,b]=touches.values();return Math.hypot(a[0]-b[0],a[1]-b[1]);};
function closest(e) {
  const rect=surface.getBoundingClientRect();
  let best=-1, radius=e.pointerType==='touch'?19:10;
  hit.forEach(([x,y],i)=>{
    const d=Math.hypot(x+rect.left-e.clientX,y+rect.top-e.clientY);
    if(d<radius){radius=d;best=i;}
  });
  return best;
}
surface.onpointermove=e=>{
  const prev=touches.get(e.pointerId);
  if(!prev){surface.style.cursor=closest(e)>=0?'pointer':'grab';return;}
  const distance=touches.size===2?span():0;
  touches.set(e.pointerId,[e.clientX,e.clientY]);
  if(distance>0){magnify(span()/distance);return;}
  const dx=e.clientX-prev[0],dy=e.clientY-prev[1];
  if(e.shiftKey || e.buttons===2) {panX+=dx;panY+=dy;request(true);}
  else rotate(dx,dy);
};
surface.onpointerup=e=>{
  touches.delete(e.pointerId);
  if(start && Math.hypot(e.clientX-start[0],e.clientY-start[1])<5) {
    const i=closest(e);
    if(i>=0){stop();choose(i);}
  }
  start=null;
};
surface.onpointercancel=e=>{touches.delete(e.pointerId);start=null;};
surface.onkeydown=e=>{
  const fn={ArrowLeft:()=>rotate(-10,0),ArrowRight:()=>rotate(10,0),
    ArrowUp:()=>rotate(0,10),ArrowDown:()=>rotate(0,-10),
    Home:()=>preset(),'+':()=>magnify(1.2),'-':()=>magnify(1/1.2),' ':()=>timer?stop():play()}[e.key];
  if(fn){e.preventDefault();fn();}
};
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
new ResizeObserver(()=>request(true)).observe($('stage'));
const inks={p3p:'#4cdbc9',dlt:'#ff796e',epnp:'#bf9aff',gt:'#ffd68f'};
const symbols={p3p:'●',dlt:'▲',epnp:'■',gt:'◆'};
function marker(ctx,pos,name,ink){
  const [x,y]=pos;
  ctx.beginPath();
  if(name==='p3p') ctx.arc(x,y,3.4,0,2*Math.PI);
  else if(name==='dlt'){ctx.moveTo(x,y-4);ctx.lineTo(x+4,y+3);ctx.lineTo(x-4,y+3);}
  else if(name==='gt'){ctx.moveTo(x,y-4);ctx.lineTo(x+4,y);ctx.lineTo(x,y+4);ctx.lineTo(x-4,y);}
  else ctx.rect(x-2.8,y-2.8,5.6,5.6);
  ctx.closePath();ctx.fillStyle=ink;ctx.fill();
  ctx.strokeStyle='#111';ctx.lineWidth=1;ctx.stroke();
}
const trackLabels={p3p:'P3P',dlt:'DLT',epnp:'EPnP',gt:'Ground truth'};
function comparing(){return meta.tracks && $('showTracks').checked;}
function setupTracks(){
  for (const key of ['path','frusta']) $(key).disabled=false;
  $('switch').hidden=!meta.tracks;
  $('showTracks').checked=false;
  $('compare').hidden=true;
  $('tracks').replaceChildren();
  if(!meta.tracks) return;
  for (const [name,track] of Object.entries(meta.tracks)) {
    const label=document.createElement('label'), box=document.createElement('input');
    box.type='checkbox'; box.id='track-'+name;
    box.checked=name!=='epnp'; box.onchange=()=>request();
    const symbol=document.createElement('span');
    symbol.className='symbol';
    symbol.setAttribute('aria-hidden','true');
    symbol.style.color=inks[name];
    symbol.textContent=symbols[name];
    label.append(box,symbol,trackLabels[name]+' '+track.length+'/'+meta.images);
    $('tracks').append(label);
  }
  $('trackNote').textContent=scene==='room' ? 'Aligned poses · mean position error 0.0014 scene units' :
    'Aligned on shared cameras · gaps mark missing views or clip boundaries';
}
$('showTracks').onchange=()=>{
  $('compare').hidden=!comparing();
  if (comparing()) {preset('Top'); stopSpin();}
  for (const key of ['path','frusta']) $(key).disabled=!!comparing();
  request();
};
let spin=0, previous=0;
function stopSpin(){
  cancelAnimationFrame(spin);spin=0;
  $('spin').setAttribute('aria-pressed','false');
}
$('spin').onclick=()=>{
  if(spin) return stopSpin();
  $('spin').setAttribute('aria-pressed','true');
  previous=performance.now();
  function tick(t){yaw+=Math.min(60,t-previous)*.00038;previous=t;request(true);spin=requestAnimationFrame(tick);}
  spin=requestAnimationFrame(tick);
};
for (const el of [surface,$('reset'),...many('[data-view]')]) el.addEventListener('pointerdown',stopSpin);
$('full').onclick=async()=>{
  if(document.fullscreenElement) return document.exitFullscreen();
  if ($('workspace').requestFullscreen) {
    try {await $('workspace').requestFullscreen();return;} catch {}
  }
  $('workspace').classList.toggle('expanded');
};
document.addEventListener('visibilitychange',()=>{if(document.hidden)stopSpin();});
load(scene,layer);

import * as T from 'three';
import {OrbitControls} from './orbit.js';

const $=id=>document.getElementById('cad'+id);
const fmt=n=>n.toLocaleString('ru-RU');
const palette=[0x88bad3,0x8996a6,0xc0cbd3,0x769fc1,0x55aca1,0xe1b56c,0xa0cfe4,0xd18d67];
async function read(name,type='json'){
 const r=await fetch('./cad/'+name,{method:'POST',headers:{'X-Track':'2'},body:'1'});
 if(!r.ok)throw Error('Каталог недоступен. Проверьте папку build/customer-dwg/catalogue.');
 return r[type]();
}

function geometry(data,buffer,layer){
 let vertices=0,triangles=0;
 for(const [,l,,nv,nf] of data.items)if(!layer||data.layers[l]===layer){vertices+=nv;triangles+=nf}
 const points=new Float32Array(vertices*3),faces=new Uint32Array(triangles*3);
 let pos=0,n=0,k=0;
 const ranges=[];
 for(const item of data.items){
  const [,l,,nv,nf]=item;
  if(!layer||data.layers[l]===layer){
   points.set(new Float32Array(buffer,pos,nv*3),3*n);
   const inds=new Uint32Array(buffer,pos+12*nv,nf*3);
   for(let j=0;j<inds.length;j++)faces[k++]=inds[j]+n;
   n+=nv;
   ranges.push({item,end:k/3});
  }
  pos+=12*(nv+nf);
 }
 if(!n)return;
 const geo=new T.BufferGeometry();
 geo.setAttribute('position',new T.BufferAttribute(points.subarray(0,n*3),3));
 geo.setIndex(new T.BufferAttribute(faces.subarray(0,k),1));
 geo.computeBoundingBox();
 return {geo,ranges};
}

function project(models,layer){
 const elements=[];
 for(const {row,data} of models){
  for(const a of data.axes){
   if(layer&&layer!==a.layer)continue;
   const dwg='DWG '+row.number+' · '+row.title+' #'+a.handle;
   elements.push({...a,dwg,source:dwg,z:a.level,r:0,edited:[],manual:false,
     floor:Math.floor(a.level/3000)*3000,origins:{kind:'геометрия DWG'}});
  }
 }
 return {elements,roles:{},scale:1,scaleSource:'DWG · мм',skipped:{},
         floors:[...new Set(elements.map(e=>e.floor))].sort((a,b)=>a-b)};
}

function paperView(canvas){
 const ctx=canvas.getContext('2d');
 let data,layer=-1,zoom,x,y,drag,frame;
 const inLayer=i=>layer<0||layer===i;
 const visible=(u,v)=>u*zoom+x>=0&&u*zoom+x<=canvas.width&&y-v*zoom>=0&&y-v*zoom<=canvas.height;
 function draw(){
  if(!data)return;
  ctx.fillStyle='#f8fafc';ctx.fillRect(0,0,canvas.width,canvas.height);
  ctx.strokeStyle='#253b56';ctx.lineWidth=1.1;
  let batch=0;
  ctx.beginPath();
  for(const p of data.paths){
   if(!inLayer(p[0]))continue;
   ctx.moveTo(x+p[2]*zoom,y-p[3]*zoom);
   for(let i=4;i<p.length;i+=2)ctx.lineTo(x+p[i]*zoom,y-p[i+1]*zoom);
   if(++batch%2000===0){ctx.stroke();ctx.beginPath()}
  }
  ctx.stroke();ctx.fillStyle='#175885';
  for(const [i,,u,v,h,a,t] of data.texts){
   if(!inLayer(i)||h*zoom<3||!visible(u,v))continue;
   ctx.save();ctx.translate(x+u*zoom,y-v*zoom);ctx.rotate(-a*Math.PI/180);
   ctx.font=Math.min(h*zoom,300)+'px Arial';ctx.fillText(t,0,0);ctx.restore();
  }
 }
 function redraw(){cancelAnimationFrame(frame);frame=requestAnimationFrame(draw)}
 function fit(full=false){
  if(!data)return;
  canvas.width=canvas.clientWidth*devicePixelRatio;canvas.height=canvas.clientHeight*devicePixelRatio;
  const xs=[],ys=[];
  for(const p of data.paths)if(inLayer(p[0])){
   for(let i=2;i<p.length;i+=2){xs.push(p[i]);ys.push(p[i+1])}
  }
  if(!xs.length)return;
  // Some civil sheets have stray entities at 10^12. Keep a separate all-extents view.
  function limits(arr){
   const sorted=new Float64Array(arr).sort();
   const n=sorted.length-1,k=Math.floor(n*.005);
   const span=sorted[n-k]-sorted[k];
   return full||!span||sorted[n]-sorted[0]<span*4?[sorted[0],sorted[n]]:[sorted[k],sorted[n-k]];
  }
  const [l,r]=limits(xs),[b,t]=limits(ys);
  zoom=.92*Math.min(canvas.width/Math.max(r-l,1e-8),canvas.height/Math.max(t-b,1e-8));
  x=(canvas.width-(l+r)*zoom)/2;y=(canvas.height+(b+t)*zoom)/2;
  redraw();
 }
 canvas.onwheel=e=>{
  e.preventDefault();
  const factor=Math.exp(Math.max(-1,Math.min(1,-e.deltaY*.002)));
  x=x*factor+e.offsetX*devicePixelRatio*(1-factor);
  y=y*factor+e.offsetY*devicePixelRatio*(1-factor);
  zoom*=factor;redraw();
 };
 canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY,x,y];canvas.setPointerCapture(e.pointerId)};
 canvas.onlostpointercapture=()=>drag=null;
 canvas.onpointermove=e=>{
  if(!drag)return;
  x=drag[2]+(e.clientX-drag[0])*devicePixelRatio;
  y=drag[3]+(e.clientY-drag[1])*devicePixelRatio;redraw();
 };
 return {
  fit,show(sheet,filter){data=sheet;layer=data?.layers.indexOf(filter)??-1;if(data)fit()},
  plan(row){
   const elements=[],notes=[];
   for(const p of data.paths){
    if(!inLayer(p[0]))continue;
    for(let j=4;j<p.length;j+=2){
     const a=p.slice(j-2,j),b=p.slice(j,j+2);
     if(!visible(...a)||!visible(...b)||a[0]===b[0]&&a[1]===b[1])continue;
     elements.push({layer:data.layers[p[0]],dwg:'DWG '+row.number+' #'+p[1],a,b,r:0,z:0,kind:''});
     if(elements.length>5000)throw Error('В окне больше 5 000 отрезков. Приблизьте участок или выберите слой.');
    }
   }
   for(const [i,,u,v,h,,text] of data.texts){
    if(inLayer(i)&&visible(u,v))notes.push({p:[u,v],h,text});
   }
   if(!elements.length)throw Error('В окне нет полных отрезков.');
   return {elements,notes,scale:null,skipped:{}};
  }
 };
}

function modelView(view){
 const scene=new T.Scene(),group=new T.Group();
 scene.add(group,new T.HemisphereLight(0xe4f1ff,0xa6b2c9,1.7));
 const sun=new T.DirectionalLight(0xfff6df,2.1);
 sun.position.set(3,-4,6);scene.add(sun);
 const renderer=new T.WebGLRenderer({alpha:true,antialias:true});
 renderer.setPixelRatio(Math.min(1.5,devicePixelRatio));
 const camera=new T.OrthographicCamera(-1,1,1,-1,1,2000000);
 camera.up.set(0,0,1);
 const canvas=renderer.domElement;
 view.prepend(canvas);
 const controls=new OrbitControls(camera,canvas);
 let span=50000,highlight,start;
 function render(){if(!canvas.hidden)renderer.render(scene,camera)}
 controls.addEventListener('change',render);
 function resize(){
  const w=view.clientWidth,h=view.clientHeight;
  if(!w||!h||canvas.hidden)return;
  renderer.setSize(w,h,false);
  camera.left=-span*w/h;camera.right=-camera.left;camera.top=span;camera.bottom=-span;
  camera.updateProjectionMatrix();render();
 }
 function fit(){
  const bounds=new T.Box3().setFromObject(group);
  if(bounds.isEmpty())return;
  const center=bounds.getCenter(new T.Vector3());
  span=bounds.getSize(new T.Vector3()).length()*.495*Math.max(1,view.clientHeight/view.clientWidth);
  camera.position.copy(center).add(new T.Vector3(1,-1,.72).setLength(400000));
  camera.zoom=1;controls.target.copy(center);controls.update();resize();
 }
 function deselect(){
  if(highlight){scene.remove(highlight);highlight.geometry.dispose();highlight.material.dispose();highlight=null}
 }
 function clear(){
  deselect();
  for(const obj of group.children){obj.geometry.dispose();obj.material.dispose()}
  group.clear();render();
 }
 canvas.addEventListener('pointerdown',e=>start=[e.clientX,e.clientY]);
 canvas.addEventListener('pointerup',e=>{
  if(!start||Math.hypot(start[0]-e.clientX,start[1]-e.clientY)>4)return;
  const ray=new T.Raycaster();
  ray.setFromCamera({x:2*e.offsetX/canvas.clientWidth-1,y:1-2*e.offsetY/canvas.clientHeight},camera);
  const hit=ray.intersectObjects(group.children)[0];
  deselect();
  if(hit){
   const {ranges,row,data}=hit.object.userData;
   const i=ranges.findIndex(r=>r.end>hit.faceIndex);
   const [handle,idx,label]=ranges[i].item;
   const geo=new T.BufferGeometry();
   const src=hit.object.geometry,begin=i?ranges[i-1].end:0;
   const indices=src.index.array.subarray(begin*3,ranges[i].end*3);
   const pos=new Float32Array(indices.length*3);
   indices.forEach((v,j)=>pos.set(src.attributes.position.array.subarray(v*3,v*3+3),j*3));
   geo.setAttribute('position',new T.BufferAttribute(pos,3));
   highlight=new T.Mesh(geo,new T.MeshBasicMaterial({color:0xff9f35,side:T.DoubleSide,polygonOffset:true,polygonOffsetFactor:-2,polygonOffsetUnits:-2}));
   scene.add(highlight);
   const a=data.axes.find(axis=>axis.handle===handle);
   const desc=a?.diameter?'Ø '+a.diameter:a?[a.width,a.depth,a.web,a.flange].join(' × '):'';
   $('Hint').textContent=[row.title,'#'+handle,label,data.layers[idx],desc&&desc+' мм','XYZ '+hit.point.toArray().map(Math.round).join(' / ')+' мм'].filter(Boolean).join(' · ');
  }
  render();
 });
 return {canvas,fit,clear,resize,add(row,data,buffer,layer){
  const result=geometry(data,buffer,layer);
  if(!result)return 0;
  const mesh=new T.Mesh(result.geo,new T.MeshStandardMaterial({color:palette[(row.number-1)%8],
   roughness:.74,flatShading:true,side:T.DoubleSide}));
  mesh.userData={row,data,ranges:result.ranges};group.add(mesh);
  return result.ranges.length;
 }};
}

export function customerCatalogue(importPlan,save){
 const dialog=$(''),paper=paperView($('Paper')),chosen=new Set();
 let viewer,rows,models=[],sheet,row,isPaper=false,revision=0;
 const status=text=>$('Status').textContent=text;
 const error=e=>status(e.message);
 function layers(names){
  $('Layer').replaceChildren(new Option('Все слои',''));
  for(const name of [...new Set(names)].sort())$('Layer').add(new Option(name,name));
 }
 function summary(){
  const layer=$('Layer').value;
  if(isPaper){
   paper.show(sheet,layer);
   $('Use').textContent='Отрезки в окне →';
   $('Use').disabled=false;
   status(fmt(row.paths)+' контуров · '+fmt(row.texts)+' подписей · для переноса приблизьте участок до 5 000 отрезков');
  }else{
   const count=project(models,layer).elements.length;
   $('Use').disabled=!count||count>6000;
   $('Use').textContent=count>6000?'Выберите слой или раздел':'Оси в проект · '+fmt(count);
   const bodies=models.reduce((sum,m)=>sum+m.visible,0);
   const skipped=models.reduce((sum,m)=>sum+m.row.missing,0);
   status(fmt(bodies)+' объектов на экране · '+fmt(skipped)+' без поверхностей в разделах · '+fmt(count)+' осей');
   viewer.fit();
  }
 }
 async function display(filter=false){
  const token=++revision;
  $('Use').disabled=$('Layer').disabled=true;
  $('Hint').textContent='';
  models=[];sheet=null;paper.show(null,'');
  viewer?.clear();
  $('Paper').hidden=!isPaper;
  if(viewer)viewer.canvas.hidden=isPaper;
  if(!filter)layers([]);
  try{
   if(isPaper){
    status('Чтение листа…');
    const data=await read((row.duplicateOf||row.number)+'.gz');
    if(token!==revision)return;
    sheet=data;
    layers(data.layers);
    $('Details').textContent=[row.archive,row.name,row.duplicateOf?'Дубль № '+row.duplicateOf:'',
      'Без отображения — '+Object.keys(row.skipped).join(', ')].filter(Boolean).join(' · ');
    $('Hint').textContent='Колесо — масштаб · перетаскивание — сдвиг · проверьте масштаб по размеру';
   }else{
    viewer??=modelView($('View'));
    const selected=rows.filter(r=>chosen.has(r.number));
    if(!selected.length){$('Details').textContent='';status('Выберите один или несколько разделов.');return}
    const layer=$('Layer').value;
    $('Details').textContent='Координаты из DWG, мм. ТМ и КМ расположены раздельно. Общая привязка не подтверждена. В IFC сохраняются все восемь разделов по отдельности.';
    for(const row of selected){
     status('Загрузка '+row.title+' · '+fmt(row.bodies)+' объектов…');
     const key=row.duplicateOf||row.number;
     const data=await read(key+'.json');
     if(token!==revision)return;
     if(layer&&!data.layers.includes(layer)){models.push({row,data,visible:0});continue}
     const buffer=await read(key+'.bin','arrayBuffer');
     if(token!==revision)return;
     models.push({row,data,visible:viewer.add(row,data,buffer,layer)});
    }
    if(!filter)layers(models.flatMap(m=>m.data.layers));
    $('Hint').textContent='Исходные поверхности DWG · нажмите на объект для сведений';
   }
   $('Layer').disabled=false;
   summary();
  }catch(e){if(token===revision)error(e)}
 }
 function list(){
  $('List').replaceChildren();
  const search=$('Search').value.toLowerCase();
  for(const r of rows){
   if(isPaper!==!!r.archive||isPaper&&!(r.name+' '+r.archive).toLowerCase().includes(search))continue;
   const box=document.createElement('div'),b=document.createElement('button'),sub=document.createElement('small');
   b.title=r.name;
   b.textContent=r.number+' · '+(isPaper?r.name.split('/').pop():r.title);
   sub.textContent=isPaper?(r.duplicateOf?'Дубль № '+r.duplicateOf:r.name.split('/').slice(-2,-1).join('')||'Монтаж') : fmt(r.bodies)+' объектов · '+fmt(r.axes)+' осей';
   b.append(sub);
   b.classList.toggle('active',isPaper?r===row:chosen.has(r.number));
   b.onclick=()=>{if(isPaper)row=r;else{chosen.clear();chosen.add(r.number)}list();display()};
   if(!isPaper){
    const cb=document.createElement('input');cb.type='checkbox';cb.checked=chosen.has(r.number);
    cb.setAttribute('aria-label',r.title);cb.onchange=()=>{if(cb.checked)chosen.add(r.number);else chosen.delete(r.number);list();display()};
    box.append(cb);
   }
   box.append(b);$('List').append(box);
  }
 }
 function mode(value){
  isPaper=value;
  $('Models').classList.toggle('active',!value);$('Sheets').classList.toggle('active',value);
  $('Search').hidden=$('Full').hidden=!value;$('Sets').hidden=value;
  list();display();
 }
 function chooseAll(frame){
  chosen.clear();
  for(const r of rows)if(!r.archive&&(!frame||!r.title.startsWith('ТМ')))chosen.add(r.number);
  mode(false);
 }
 $('Models').onclick=()=>mode(false);$('Sheets').onclick=()=>mode(true);
 $('Search').oninput=list;
 $('Frame').onclick=()=>chooseAll(true);$('All').onclick=()=>chooseAll(false);
 $('Fit').onclick=()=>isPaper?paper.fit():viewer?.fit();
 $('Full').onclick=()=>paper.fit(true);
 $('Layer').onchange=()=>isPaper?summary():display(true);
 $('Use').onclick=()=>{
  try{
   const data=isPaper?paper.plan(row):project(models,$('Layer').value);
   if(!isPaper&&models.some(m=>m.visible&&m.row.title.startsWith('ТМ'))&&models.some(m=>m.visible&&m.row.title.startsWith('КМ'))){
    data.separate=true;
   }
   const title=isPaper?row.name:'DWG · '+models.filter(m=>m.visible).map(m=>m.row.title).join(' + ');
   if(importPlan(title,data))dialog.close();
  }catch(e){error(e)}
 };
 $('IFC').onclick=async()=>{
  $('IFC').disabled=true;
  try{save(await read('reference.zip','blob'),'DWG-IFC4.zip')}catch(e){error(e)}
  finally{$('IFC').disabled=false}
 };
 $('Close').onclick=()=>dialog.close();
 dialog.onclose=()=>{revision++;viewer?.clear();models=[];sheet=null;paper.show(null,'')};
 new ResizeObserver(()=>{if(dialog.open){if(isPaper)paper.fit();else viewer?.resize()}}).observe($('View'));
 document.getElementById('customer').onclick=async()=>{
  $('Layer').disabled=$('Use').disabled=true;
  $('Models').disabled=$('Sheets').disabled=$('All').disabled=$('Frame').disabled=true;
  dialog.showModal();
  status('Чтение локального каталога…');
  try{
   rows=await read('index.json');
   if(!dialog.open)return;
   $('Count').textContent=rows.length+' файлов · '+rows.filter(r=>!r.duplicateOf).length+' уникальных';
   $('Models').disabled=$('Sheets').disabled=$('All').disabled=$('Frame').disabled=false;
   row=rows.find(r=>r.archive);
   chooseAll(true);
  }catch(e){error(e)}
 };
}

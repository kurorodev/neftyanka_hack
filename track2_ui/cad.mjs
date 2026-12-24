import * as T from 'three';
import {OrbitControls} from './orbit.js';

const css=`
#liveCad{margin:0;padding:0;max-width:none;max-height:none;width:100vw;height:100dvh;background:#1e252f;color:#e8eef5;font:14px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;border:0;border-radius:0}
#liveCad[open]{display:grid;grid-template-columns:1fr 298px;grid-template-rows:auto minmax(0,1fr) auto}
#liveCad *{box-sizing:border-box}
#liveCad .toolbar,#liveCad .foot{grid-column:1/-1;background:#181e26;padding:10px 15px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
#liveCad .foot{font-size:13px;color:#c3d0de}
#liveCad b{font-size:16px;flex:1;min-width:100px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#liveCad button,#liveCad select,#liveCad input{background:#303a47;border:1px solid #495564;border-radius:4px;color:#eef4f9;font:inherit;padding:7px;cursor:pointer}
#liveCad button:hover{background:#465467}
#liveCad .accent{background:#ffb354;color:#151c26;border-color:#ffb354}
#liveCad .side{overflow:auto;padding:16px;background:#272e38;border-left:1px solid #3c4653}
#liveCad .viewport{min-width:0;min-height:0;position:relative}
#liveCad canvas{display:block;width:100%;height:100%;touch-action:none}
#liveCad label{display:flex;align-items:center;gap:7px;margin:9px 0;cursor:pointer}
#liveCad label span{flex:1}
#liveCad input{accent-color:#ffb354;margin:0;max-width:100%}
#liveCad h3{margin:0 0 12px;color:#fff;font-size:15px}
#liveCad .rule{padding-top:16px;border-top:1px solid #465160;margin-top:18px}
#liveCad .readout{white-space:pre-line;line-height:1.55;color:#c6d3e2}
#liveCad .offsets{display:flex;gap:4px}
#liveCad .offsets input{width:32%;min-width:0}
#liveCad [hidden]{display:none!important}
@media(max-width:850px){#liveCad[open]{grid-template-columns:1fr 220px}}
`;
function unpack(s,Type){
 const binary=atob(s),bytes=new Uint8Array(binary.length);
 for(let i=0;i<bytes.length;i++)bytes[i]=binary.charCodeAt(i);
 return new Type(bytes.buffer);
}
function tint(layer){
 if(/Свая|Перекрытие|Стена|Фундамент/i.test(layer))return 0xb5b8bc;
 if(/Огражд|Стремянк/i.test(layer))return 0xf3a646;
 if(/Лестниц|Лист|Сборк/i.test(layer))return 0xacc4d5;
 if(/Труб/i.test(layer))return 0xd9e1df;
 return 0x699dc6;
}
export function showCad(data,name,download,scan,align){
 const el=document.createElement('dialog');el.id='liveCad';
 el.innerHTML='<style>'+css+'</style>'+ `
 <div class="toolbar"><b></b><button id="resetView">Вписать</button>
 <select aria-label="Ракурс" id="angle"><option>Изометрия</option><option>Сверху</option><option>Спереди</option><option>Слева</option><option>Сзади</option></select>
 <button id="edges">Каркас</button><button id="saveCad" class="accent">IFC4 и ведомость ↓</button><button id="endCad">Закрыть</button></div>
 <div class="viewport"></div><div class="side"><h3 id="totalCad"></h3><div id="sizeCad" class="readout"></div>
 <div id="sectionsCad" hidden><h3 class="rule">Разделы проекта</h3></div>
 <h3 class="rule">Горизонтальный разрез</h3><input type="range" id="sliceCad" style="width:100%" min="0" max="1000" value="1000"><div id="cutLevel"></div>
 <details class="rule" id="layersPanel"><summary style="cursor:pointer">Слои DWG</summary><div id="layersCad"></div></details>
 <div id="detailCad" class="rule readout"></div>
 <div id="overlayCad" class="rule"><h3>Облако точек</h3><button id="alignCad">Найти варианты привязки</button><select id="optionsCad" style="width:100%" hidden></select><div id="qualityCad" class="readout"></div><p>Поправка XYZ, м</p><div class="offsets"></div><label><input id="cloudCad" type="checkbox">Показать точки</label><div class="readout">Для визуальной сверки задайте привязку XYZ к чертежу.</div></div>
 <div id="omittedCad" class="rule readout"></div></div>
 <div class="foot"></div>`;
 document.body.append(el);el.showModal();
 const $=q=>el.querySelector(q),host=$('.viewport'),info=$('.foot');
 $('b').textContent=name;
 info.textContent='DWG · Вращение левой кнопкой, сдвиг правой, масштаб колесом. Щелчок по детали показывает её размеры.';
 const scene=new T.Scene(),camera=new T.OrthographicCamera(-1,1,1,-1,.1,1e8);
 camera.up.set(0,0,1);
 const renderer=new T.WebGLRenderer({antialias:true});
 renderer.setPixelRatio(Math.min(2,devicePixelRatio));renderer.setClearColor(0x1e252f);
 host.append(renderer.domElement);
 const controls=new OrbitControls(camera,renderer.domElement);
 const draw=()=>renderer.render(scene,camera);
 const light=new T.DirectionalLight(0xfffaf3,2.1);light.position.set(1,-2,4);
 scene.add(light,new T.HemisphereLight(0xe9f3ff,0xaab9c5,1.7));
 const bounds=new T.Box3(),groups=new Map(),meshes=[];
 const fmt=n=>n.toLocaleString('ru-RU',{maximumFractionDigits:2});
 for(const part of data.parts){
  const geom=new T.BufferGeometry();
  geom.setAttribute('position',new T.BufferAttribute(unpack(part.xyz,Float32Array),3));
  geom.setIndex(new T.BufferAttribute(unpack(part.faces,Uint32Array),1));
  geom.computeBoundingBox();bounds.union(geom.boundingBox);
  const m=new T.Mesh(geom,new T.MeshStandardMaterial({color:tint(part.layer),flatShading:true,side:T.DoubleSide,roughness:.7}));
  m.userData={id:part.id,layer:part.layer,section:part.section,also:part.also};scene.add(m);meshes.push(m);
  if(!groups.has(part.layer))groups.set(part.layer,[]);
  groups.get(part.layer).push(m);
 }
 const dim=b=>b.getSize(new T.Vector3()).toArray().map(fmt).join(' × ')+' мм';
 const count=()=>$('#totalCad').textContent='Объекты · '+meshes.filter(m=>m.visible).length+' из '+meshes.length;
 count();$('#sizeCad').textContent='Габариты по X, Y, Z\n'+dim(bounds);
 $('#omittedCad').textContent='Поверхности из DWG. Без оболочек: '+data.skipped+'. Пропущено сложных оболочек: '+data.omitted+'.'+(download?' Экспорт включает все слои без отсечения.':'');
 const sections=new Map(),disabledLayers=new Set();
 function visibility(){
  const visible=ref=>!disabledLayers.has(ref.layer)&&sections.get(ref.section)?.checked!==false;
  for(const m of meshes)m.visible=visible(m.userData)||!!m.userData.also?.some(visible);
  count();select(null);
 }
 const panel=$('#sectionsCad');
 const titles={'КМ':'Основной каркас','КМ1':'Металлоконструкции','КМ2':'Площадки и лестницы','КЖ':'Основания','КЖ1':'Перекрытия','АС':'Строительная часть'};
 for(const part of data.parts){
  const key=part.section;
  if(!key||sections.has(key))continue;
  const label=document.createElement('label'),tick=document.createElement('input'),title=document.createElement('span');
  tick.type='checkbox';tick.checked=true;tick.onchange=visibility;
  title.textContent=key+(titles[key]?' · '+titles[key]:'');
  label.append(tick,title);panel.append(label);sections.set(key,tick);
 }
 panel.hidden=!sections.size;$('#layersPanel').open=!sections.size;
 if(sections.size){
  for(const [text,only] of [['Все разделы',null],['Только КМ2','КМ2']]){
   if(only&&!sections.has(only))continue;
   const button=document.createElement('button');button.textContent=text;
   button.onclick=()=>{
    for(const [key,tick] of sections)tick.checked=!only||key===only;
    for(const tick of $('#layersCad').querySelectorAll('input'))tick.checked=true;
    disabledLayers.clear();visibility();
   };
   panel.append(button);
  }
  $('#omittedCad').textContent+=' Точных повторов исключено: '+data.duplicates+'.';
 }
 for(const [layer,items] of [...groups].sort((a,b)=>b[1].length-a[1].length)){
  const label=document.createElement('label'),tick=document.createElement('input'),title=document.createElement('span');
  tick.type='checkbox';tick.checked=true;title.textContent=layer.replace(/^3D_([^_]*)_/,'')||layer;
  label.title=layer;label.append(tick,title,String(items.length));$('#layersCad').append(label);
  tick.onchange=()=>{if(tick.checked)disabledLayers.delete(layer);else disabledLayers.add(layer);visibility()};
 }
 const center=bounds.getCenter(new T.Vector3()),radius=bounds.getSize(new T.Vector3()).length()/2;
 const resize=()=>{
  const w=host.clientWidth,h=host.clientHeight;if(!w||!h)return;
  const half=radius*1.01*Math.max(1,h/w);
  renderer.setSize(w,h,false);camera.left=-half*w/h;camera.right=-camera.left;camera.top=half;camera.bottom=-half;camera.updateProjectionMatrix();draw();
 };
 function fit(){
  const direction=[[1,-1.45,.88],[0,-.00001,1],[0,-1,0],[-1,0,0],[0,1,0]][$('#angle').selectedIndex];
  camera.position.copy(center).addScaledVector(new T.Vector3(...direction).normalize(),radius*4);
  controls.target.copy(center);camera.zoom=1.13;controls.update();resize();
 }
 $('#angle').onchange=$('#resetView').onclick=fit;
 const observer=new ResizeObserver(resize);observer.observe(host);
 controls.addEventListener('change',draw);fit();
 let selected;
 function select(m){
  if(selected)selected.material.emissive.set(0);
  selected=m;
  if(m)m.material.emissive.set(0xef6512);
  const extra=m?.userData.also?.map(ref=>'\n'+ref.section+' #'+ref.id).join('')||'';
  $('#detailCad').textContent=m?(m.userData.section||'DWG')+' #'+m.userData.id+extra+'\n'+m.userData.layer+'\nГабариты XYZ\n'+dim(m.geometry.boundingBox):'Выберите элемент в модели';
  draw();
 }
 select(null);
 let start;
 host.onpointerdown=e=>{start=[e.clientX,e.clientY]};
 host.onpointerup=e=>{
  if(!start||Math.hypot(e.clientX-start[0],e.clientY-start[1])>4)return;
  const r=host.getBoundingClientRect(),ray=new T.Raycaster();
  ray.setFromCamera({x:2*(e.clientX-r.left)/r.width-1,y:1-2*(e.clientY-r.top)/r.height},camera);
  select(ray.intersectObjects(meshes.filter(m=>m.visible),false).find(h=>!renderer.clippingPlanes.length||h.point.z<=renderer.clippingPlanes[0].constant)?.object);
 };
 $('#edges').onclick=()=>{
  const on=!meshes[0].material.wireframe;
  for(const m of meshes)m.material.wireframe=on;
  $('#edges').textContent=on?'Тонирование':'Каркас';draw();
 };
 const slice=$('#sliceCad');
 slice.oninput=()=>{
  const z=T.MathUtils.lerp(bounds.min.z,bounds.max.z,+slice.value/1000);
  renderer.clippingPlanes=+slice.value===1000?[]:[new T.Plane(new T.Vector3(0,0,-1),z)];
  $('#cutLevel').textContent=+slice.value===1000?'Вся высота':'Z = '+fmt(z+data.origin[2])+' мм';draw();
 };slice.oninput();
 let cloud;
 $('#overlayCad').hidden=!scan?.points?.length;
 if(scan?.points?.length){
  const offsets=[...'XYZ'].map(axis=>{
   const input=document.createElement('input');input.type='number';input.placeholder=axis;input.title='Δ'+axis+' (м)';input.step='.01';
   $('.offsets').append(input);input.onchange=overlay;return input;
  });
  let options=[];
  const choice=$('#optionsCad'),find=$('#alignCad');
  find.disabled=!scan.options&&(!align||!scan.basis);
  find.onclick=async()=>{
   try{
    find.disabled=true;info.textContent='Поиск совпадений по осям и поверхностям…';
    const sample=[],stride=Math.ceil(scan.points.length/3/50000);
    for(let i=0;i<scan.points.length;i+=stride*3)sample.push([scan.points[i],scan.points[i+1],scan.points[i+2]]);
    options=scan.options||await align({key:data.key,basis:scan.basis,points:sample});
    if(!el.open)return;
    choice.replaceChildren(new Option('Исходные координаты',''));
    options.forEach((v,i)=>choice.add(new Option('Вариант '+(i+1)+' · '+fmt(v.coverage)+' %',i)));
    choice.hidden=false;choice.value='0';choice.onchange();
    $('#qualityCad').textContent='Доля контрольной выборки в 100 мм от точек модели до ручных поправок. Привязка не подтверждена.';
   }catch(e){info.textContent=e.message}finally{find.disabled=false}
  };
  choice.onchange=()=>{
   offsets.forEach(input=>input.value='');
   $('#cloudCad').checked=true;overlay();
  };
  function overlay(){
   if(!cloud){
    const points=[],step=Math.max(1,Math.ceil(scan.points.length/3/150000));
    for(let i=0;i<scan.points.length;i+=3*step)points.push(scan.points[i]*1000,scan.points[i+1]*1000,scan.points[i+2]*1000);
    const geo=new T.BufferGeometry();geo.setAttribute('position',new T.Float32BufferAttribute(points,3));
    cloud=new T.Points(geo,new T.PointsMaterial({color:0x5fffd7,size:2,sizeAttenuation:false}));scene.add(cloud);
   }
   const option=choice.value===''?null:options[+choice.value];
   cloud.quaternion.identity();
   if(option){
    const rotation=new T.Matrix3().set(...option.rotation.flat()).transpose();
    cloud.quaternion.setFromRotationMatrix(new T.Matrix4().setFromMatrix3(rotation));
   }
   cloud.position.fromArray(offsets.map((o,i)=>((option?.offset||scan.origin)[i]+Number(o.value))*1000-data.origin[i]));
   cloud.visible=$('#cloudCad').checked;draw();
   info.textContent=cloud.visible&&option?'Пробная привязка. Сопоставьте колонны и ярусы. Исходная геометрия не изменена.':cloud.visible?'Скан наложен по заданному сдвигу. Если точек не видно, проверьте общую систему координат.':'Скан скрыт';
  }
  $('#cloudCad').onchange=overlay;
 }
 const save=$('#saveCad');save.hidden=!download;
 save.onclick=async()=>{
  save.disabled=true;info.textContent='Сохранение геометрии и ведомости…';
  try{await download();info.textContent='Архив IFC4 и CSV подготовлен.'}catch(e){info.textContent=e.message}finally{save.disabled=false}
 };
 $('#endCad').onclick=()=>el.close();
 el.onclose=()=>{
  observer.disconnect();controls.dispose();
  scene.traverse(m=>{m.geometry?.dispose();m.material?.dispose()});renderer.dispose();renderer.forceContextLoss();el.remove();
 };
}

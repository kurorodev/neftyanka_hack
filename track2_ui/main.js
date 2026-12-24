import {customerCatalogue} from './customer.js';
import {sampleScan,scanMembers} from './station.mjs';
import {audit,dimensionChecks,matchElevation,pipeEnds,projectPoint,snapOrigin,changedFrame} from './review.mjs';
import * as T from 'three';
import {OrbitControls} from './orbit.js';

const $=id=>document.getElementById(id);
const station=window.parent!==window&&location.pathname==='/drawing/'?window.parent.station:null;
if(station){
 document.body.classList.add('workstation');
 $('backScan').hidden=$('linked').hidden=$('autoScan').hidden=$('fuseScan').hidden=false;
 $('trackLabel').hidden=true;
 $('backScan').onclick=()=>station.close();
}
const names={pipe:'Труба',beam:'Балка',column:'Колонна'};
const colors={deck:'#92a8be',landing:'#adbbc9',base:'#748492',post:'#e59b29',rail:'#efa626',brace:'#7495ab',saddle:'#7490a4',stringer:'#497594',tread:'#b6c8d6',column:'#a2b9cb',beam:'#669ae3',pipe:'#e6ab55'};
let platform=false,focusDim=null,elevation=null;
let doc, sourceFile, selected=-1, mode='select', first, base, box, calibration, report, history=[], busy=false;
const status=(text,error=false)=>{ $('status').textContent=text; $('status').classList.toggle('error',error) };
async function request(path,data){
 const r=await fetch("."+path,{method:'POST',headers:{'X-Track':'2'},body:data});
 if(!r.ok)throw Error((await r.json()).error||'Ошибка сервера');
 return ['/export','/cad-export'].includes(path)?r.blob():r.json();
}
async function run(action){
 if(busy)return;
 busy=true;
 document.querySelector('main').inert=true;
 document.querySelector('header').inert=true;
 try{await action()}catch(e){status(e.message,true)}
 finally{busy=false;document.querySelector('main').inert=false;document.querySelector('header').inert=false}
}
function save(blob,name){
 const link=document.createElement('a');
 link.href=URL.createObjectURL(blob);link.download=name;link.click();
 setTimeout(()=>URL.revokeObjectURL(link.href),30000);
}
function payload(){
 if(!doc?.scale)throw Error('Сначала задайте масштаб.');
 const shift=p=>p&&p.map((v,i)=>v-doc.zero[i]);
 return {scale:doc.scale,elements:doc.zero?doc.elements.map(e=>({...e,a:shift(e.a),b:shift(e.b)})):doc.elements};
}
const paramNames={web:'Стенка',flange:'Полка',kind:'Тип',rise:'Перепад',level:'Z',height:'Высота',depth:'Профиль',width:'Ширина',diameter:'Ø'};
function updateSources(){
 for(const e of doc.elements){
  const stated=[];
  const assumed=[];e.provenance={};
  const modelKind=e.origins?.kind||(e.drawn?'обводка вручную':e.bulk?'назначено по слою':e.floor!==undefined?'план DXF':'слой DXF');
  e.provenance.kind=modelKind;
  e.provenance.xy=e.dwg|| (e.trimmed?'торцы по контуру PDF':e.vector?'вектор PDF':e.drawn?'обводка вручную':'DXF');
  if(e.drawn)stated.push(e.trimmed?'Торцы по контуру PDF':e.vector?'Линия PDF':'Обводка вручную');
  if(e.bulk)stated.push('Применено по слою');
  if(e.dwg)stated.push(e.dwg);
  else if(e.cadHandle){
   e.provenance.xy='Сетка колонн · '+e.cadHandle;
   stated.push('КМ · #'+e.cadHandle+' · план '+levelLabel(e.floor));
  }else if(e.floor!==undefined&&!e.drawn)stated.push('DXF · план '+levelLabel(e.floor)+' · слой');
  if(e.origins?.kind)stated.push('Тип — '+e.origins.kind);
  for(const key of fields(e)){
   const label=paramNames[key];
   let origin;
   if(e.edited.includes(key))origin='вручную';
   else if(e.origins?.[key])origin=e.origins[key];
   else if(e.dwg&&e.floor!==undefined)origin='геометрия DWG';
   else if(e.cadHandle){origin='шаблон';assumed.push(label)}
   else if(e.floor!==undefined&&!e.drawn)origin='слой DXF';
   else if(key==='level'&&(e.z||e.dz)&&doc.scale&&!e.manual)origin='координаты DXF';
   else if(key==='diameter'&&e.fromLayer)origin='слой DXF';
   else if(key==='rise')origin=e.drawn?'горизонталь по умолчанию':'координаты DXF';
   else {origin='шаблон';assumed.push(label)}
   e.provenance[key]=origin;
   if(origin.endsWith(' · шаблон'))assumed.push(label);
   if(origin!=='шаблон'&&!(e.floor!==undefined&&origin==='слой DXF'))stated.push(label+' — '+origin);
  }
  if(e.projection&&changedFrame(e,doc))stated.push('Перепроверьте привязку проекции');
  e.assumed=assumed;
  if(assumed.length)stated.push('По шаблону — '+assumed.join(', '));
  e.source=stated.join(' · ');
 }
}
function activate(tab){
 for(const b of document.querySelectorAll('[data-tab]')){
  $(b.dataset.tab).hidden=b.dataset.tab!==tab;b.classList.toggle('active',b.dataset.tab===tab);
 }
}
for(const b of document.querySelectorAll('[data-tab]'))b.onclick=()=>activate(b.dataset.tab);
function parameters(e,kind){
 e.kind=kind;delete e.removed;delete e.projection;e.origins={};
 e.rise=(e.dz||0)*(doc.scale||1);
 e.level=(e.z||e.dz) && doc.scale ? e.z*doc.scale : {column:0,beam:3000,pipe:3400}[kind]??0;
 e.height=3150;e.depth=300;e.width=200;
 e.diameter=e.diameter||219;
 e.edited=[];e.bulk=false;
 e.manual=false;
}
const levelLabel=z=>(z>=0?'+':'')+(z/1000).toFixed(3);
function layout(mode){
 $('workspace').dataset.layout=mode;
 for(const btn of document.querySelectorAll('[data-layout]'))btn.classList.toggle('active',btn.dataset.layout===mode);
 if(doc)requestAnimationFrame(()=>{resize();if(mode!=='paper')fit();if(mode!=='model')paint()});
}
for(const btn of document.querySelectorAll('[data-layout]'))btn.onclick=()=>layout(btn.dataset.layout);
$('floor').onchange=()=>{
 selected=-1;setMode('select');refresh(true);
 if(!$('isolate').checked&&$('workspace').dataset.layout==='model')layout('both');
};
$('isolate').onchange=()=>{selected=-1;refresh(true)};
customerCatalogue((title,data)=>{
 if(busy||!confirmReset())return false;
 run(()=>load({name:title},0,true,0,data));
 return true;
},save);
async function load(file,page=0,large=true,rotation=0,prepared=null){
 status('Чтение чертежа…');
 const sample=!file;
 const raw=file||await (await fetch(large?'./KU02.dxf':'./rack.dxf')).blob();
 const dwg=/\.dwg$/i.test(file?.name);
 if(dwg&&raw.size>384*1024**2)throw Error('DWG больше 384 МиБ.');
 if(!dwg&&raw.size>16777216)throw Error('Файл больше 16 МиБ.');
 const pdf=file?.name.toLowerCase().endsWith('.pdf');
 if(!prepared&&file&&!pdf&&!dwg&&!/\.dxf$/i.test(file.name))throw Error('Нужен DWG, DXF или PDF.');
 if(dwg)status('Чтение DWG · извлечение геометрии и слоёв. Большой файл может занять минуту…');
 const parsed=prepared||await request(dwg?'/dwg':pdf?'/pdf?page='+page+'&rotate='+rotation:'/dxf',raw);
 if(parsed.cad){
  const {showCad}=await import('./cad.mjs');
  showCad(parsed.cad,file.name,async()=>save(await request('/cad-export',parsed.cad.key),'DWG-IFC4.zip'),station?.scan(),params=>request('/cad-align',JSON.stringify(params)));
  status('Просмотр DWG закрыт.');return;
 }
 document.body.classList.remove('noPlan');
 elevation=null;$('alignment').hidden=true;$('elevation').open=false;focusDim=null;doc=parsed;doc.page=page;doc.rotation=rotation;sourceFile=file;history=[];report=null;
 platform=sample&&large;
 $('fuseDemo').hidden=$('offsetDemo').hidden=$('demoHint').hidden=!platform;
 $('exampleLink').href=platform?'./KU02.xyz':'./rack.xyz';
 $('sheets').hidden=$('set').hidden=!platform;
 $('projection').value='iso';
 $('floor').replaceChildren();$('isolate').checked=false;
 $('isolator').hidden=$('floor').hidden=!doc.floors;
 $('factor').disabled=!!doc.floors;
 document.querySelector('[data-mode=scale]').disabled=!!doc.floors;
 if(doc.floors){
  Object.assign(names,doc.roles);
  for(const z of doc.floors)$('floor').add(new Option(prepared?levelLabel(z)+' … '+levelLabel(z+3000)+' м':'Отм. '+levelLabel(z),z));
  for(const [role,label] of Object.entries(doc.roles))if(![...$('kind').options].some(o=>o.value===role))$('kind').add(new Option(label,role));
 }else for(const e of doc.elements){e.fromLayer=!!e.diameter;parameters(e,e.kind)}
 selected=doc.elements.findIndex(e=>e.kind);
 if(selected<0&&doc.elements.length)selected=0;
 if(doc.floors)selected=-1;
 $('name').textContent=file?.name||(large?'КУ-02 · Учебный макет 16,8 × 9 м':'Учебная эстакада · 12 × 4 м');
 $('example').disabled=!sample;$('exampleLink').hidden=!sample;
 $('origin').textContent=pdf?'Лист PDF · обведите оси после калибровки':(sample?'Учебный DXF':'DXF · пространство модели')+
  (doc.scale?' · масштаб из единиц файла':' · единицы не определены');
 $('pages').replaceChildren();$('pages').hidden=!(doc.pages>1);
 for(let i=0;i<doc.pages;i++)$('pages').add(new Option('Лист '+(i+1),i,false,i===page));
 $('noteToggle').hidden=!doc.notes?.length&&!doc.pdfLabels?.length;
 $('vectorToggle').hidden=!doc.vectorLines?.length;
 $('vectorMode').checked=false;
 $('pdfTools').hidden=!doc.image;$('pdfTools').replaceChildren();
 if(doc.image){
  const summary=document.createElement('p');
  summary.textContent='Линий '+doc.vectorLines.length+' · подписей с размерами '+doc.pdfLabels.length+(doc.partial?' · разбор неполный':'');
  $('pdfTools').append(summary);
  if(doc.underlay){
   $('origin').textContent='Линейная подложка CAD · только линии и окружности';
   summary.textContent='Для привязки доступны '+doc.vectorLines.length+' отрезков. Тексты и блоки скрыты.';
  }
  if(doc.raster){
   $('origin').textContent='Скан PDF · проверьте масштаб по известному размеру';
   summary.textContent='Длинных штрихов для обводки: '+doc.vectorLines.length+'. Проверьте, где проходит ось.';
   scanTools(file,page,rotation);
  }
  for(const ratio of doc.ratios){
   const b=document.createElement('button');
   b.textContent='Масштаб 1∶'+ratio;
   b.onclick=()=>{
    if(confirm('Масштаб 1∶'+ratio+' найден в тексте. Применить ко всему листу? Проверьте его по известному размеру.'))
      changeScale(doc.mmPerPoint*ratio,'PDF 1:'+ratio);
   };
   $('pdfTools').append(b);
  }
 }
 if(pdf||(prepared&&!doc.floors)){
  $('pdfTools').hidden=false;
  const zero=document.createElement('button');zero.textContent='Указать ноль XY';zero.id='zero';
  zero.onclick=()=>{setMode('zero');if($('workspace').dataset.layout==='model')layout('paper');paint()};
  $('pdfTools').append(zero);
  if(doc.pdfLabels?.length){
   const hint=document.createElement('p');
   hint.textContent='Чтобы перенести размер, выберите элемент и нажмите на выделенную подпись на плане.';
   $('pdfTools').append(hint);
  }
 }

 $('notice').textContent=Object.entries(doc.skipped).filter(([k])=>k!=='DIMENSION'||!doc.notes?.some(n=>n.a)).map(([k,n])=>'Пропущено '+k+' × '+n).join(' · ');
 if(doc.image)base=[0,0,doc.width,doc.height];
 else{
  const pts=doc.elements.flatMap(e=>e.b?[e.a,e.b]:[e.a]);
  const x=pts.map(p=>p[0]),y=pts.map(p=>-p[1]);
  const w=Math.max(...x)-Math.min(...x),h=Math.max(...y)-Math.min(...y);
  const gap=Math.max(w,h,1)*.09+Math.max(...doc.elements.map(e=>e.r||0));
  base=[Math.min(...x)-gap,Math.min(...y)-gap,w+2*gap,h+2*gap];
 }
 if(doc.framing){
  $('origin').textContent='КМ · '+doc.floors.length+' планов по сетке колонн. '+(doc.framing.assumeMM?'Принято 1 ед. = 1 мм. Проверьте размер.':'Единицы чертежа — мм.');
  $('notice').textContent=doc.framing.assumptions;
 }else if(doc.floors)$('origin').textContent='Поэтажные планы DXF · '+doc.floors.length+' отметки · мм';
 box=[...base];layout(doc.floors?'model':'both');activate('props');setMode(doc.scale?'select':'scale');refresh(true);
 if(prepared){
  $('origin').textContent=doc.floors?'DWG · оси по поверхностям, мм':'DWG · фрагмент листа без калибровки';
  if(doc.floors)activate('check');
  status(doc.separate?'ТМ и КМ в исходных координатах. Общая привязка разделов не подтверждена.':doc.floors?'Оси из DWG · '+doc.elements.length+'. Перед сверкой проверьте координаты скана.':'Задайте масштаб по известному размеру и назначьте типы осей. Контуры не считаются конструкциями.');
  return;
 }
 status(doc.framing?'Предварительная модель · планы с неоднозначной отметкой исключены':doc.floors?'Поэтажный DXF · исходные отметки и сечения из имён слоёв. Учебный комплект, не для строительства.':sample?'Учебный проект · размеры профилей и высоты по шаблону':'Проверьте масштаб, типы и отметки перед экспортом.');
}
function scanTools(file,page,rotation){
 const panel=$('pdfTools');
 const button=(label,fn)=>{const b=document.createElement('button');b.textContent=label;b.onclick=fn;panel.append(b);return b};
 button('Повернуть ↻',()=>{if(confirmReset())run(()=>load(file,page,true,(rotation+90)%360))});
 const read=button('Найти текст',()=>run(async()=>{
  status('Распознавание на устройстве…');
  const hits=await request('/ocr?page='+page+'&rotate='+rotation,file);
  status('Найдено надписей: '+hits.length+'. Сверьте результат с оригиналом.');
  if(!hits.length)return;
  read.hidden=true;
  const search=document.createElement('input'),list=document.createElement('div');
  search.placeholder='Надпись или размер';search.type='search';search.style.width='100%';
  list.className='findings';list.style.maxHeight='145px';panel.append(search,list);
  search.oninput=()=>{
   list.replaceChildren();
   for(const hit of hits.filter(h=>h.text.toLowerCase().includes(search.value.toLowerCase())).slice(0,100)){
    const row=document.createElement('button');row.textContent=hit.text;
    row.onclick=()=>{
     const [a,b,c,d]=hit.box,w=doc.width,h=doc.height;
     const span=Math.max(.16*w,2.4*w*(c-a),3*h*(d-b));
     box=[(a+c)*w/2-span/2,(1-(b+d)/2)*h-span/2,span,span];
     layout('paper');paint();
     svg('rect',{x:a*w,y:(1-d)*h,width:(c-a)*w,height:(d-b)*h,fill:'#fdb739','fill-opacity':.25,stroke:'#e87915','pointer-events':'none'});
    };list.append(row);
   }
  };search.oninput();
 }));
}
function confirmReset(){return !history.length||confirm('Заменить текущий план? Несохранённые изменения будут потеряны.')}
$('simple').onclick=()=>{if(confirmReset())run(()=>load(null,0,false))};
$('demo').onclick=()=>{if(confirmReset())run(()=>load())};
$('chooseDrawing').onclick=$('open').onclick=()=>$('drawing').click();
$('drawing').onchange=e=>{const f=e.target.files[0];e.target.value='';if(f&&confirmReset())run(()=>load(f))};
$('pages').onchange=e=>{
 const index=+e.target.value;
 if(confirmReset())run(()=>load(sourceFile,index));else e.target.value=doc.page;
};
function remember(){
 history.push({elements:structuredClone(doc.elements),scale:doc.scale,scaleSource:doc.scaleSource,zero:doc.zero,selected});
 if(history.length>20)history.shift();
 report=null;
}
$('undo').onclick=()=>{
 if(!history.length)return;
 const old=history.pop();doc.elements=old.elements;doc.scale=old.scale;doc.scaleSource=old.scaleSource;doc.zero=old.zero;selected=old.selected;
 if(doc.floors&&selected>=0)$('floor').value=doc.elements[selected].floor;
 report=null;setMode('select');refresh(true);status('Изменение отменено');
};
function changeScale(factor,source='вручную'){
 if(!(factor>=1e-8&&factor<=1e7)){status('Недопустимый масштаб',true);$('factor').value=doc.scale;return}
 remember();doc.scale=factor;doc.scaleSource=source;
 for(const e of doc.elements){
  if((e.z||e.dz)&&!e.manual&&!e.origins?.level)e.level=e.z*factor;
  if(e.dz&&!e.edited.includes('rise')&&!e.origins?.rise)e.rise=e.dz*factor;
 }
 setMode('select');refresh(true);status('Масштаб обновлён. Проверьте отметки.');
}
$('factor').onchange=e=>changeScale(+e.target.value);
function fields(e){
 if(e.floor!==undefined&&e.kind){
  const dims=e.kind==='pipe'?['diameter']:['width','depth'];
  return ['level',...dims,...(e.web?['web','flange']:[]),...(!e.b?['height']:['rise'])];
 }
 return e.kind==='column'?['level','height','width','depth']:e.kind==='beam'?['level','width','depth','rise']:e.kind==='pipe'?['level','diameter','rise']:[];
}
function inspect(){
 const e=doc.elements[selected];
 $('factor').value=doc.scale??'';
 $('selection').textContent=e?(names[e.kind]||'Контур')+' № '+(selected+1):'Нет выбора';
 $('source').textContent=e?e.layer+(e.kind?' · '+e.source:''):'Выберите линию или добавьте элемент на плане.';
 if(e?.b&&doc.scale){
  const length=Math.hypot((e.b[0]-e.a[0])*doc.scale,(e.b[1]-e.a[1])*doc.scale,e.rise||0);
  $('source').textContent+=' · длина '+length.toFixed(1)+' мм';
 }
 showSuggestion(e);
 $('coords').replaceChildren();
 if(e?.kind&&doc.scale){
  for(const [label,p,z] of [['Начало',e.a,e.level],['Конец',e.b||e.a,e.level+(e.b?e.rise:e.height)]]){
   const row=document.createElement('div');
   row.textContent=label+' · '+[...projectPoint(doc,p),z].map((v,j)=>'XYZ'[j]+' '+Number(v.toFixed(2))).join('  ')+' мм';
   $('coords').append(row);
  }
 }
 $('fields').replaceChildren();$('kind').disabled=!e;$('kind').value=e?.kind||'';
 for(const option of $('kind').options)option.disabled=!!(option.value&&e&&(!['column','beam','pipe'].includes(option.value)||((option.value==='column')===!!e.b)));
 $('kind').disabled=!e||e.floor!==undefined;
 $('layer').disabled=!e||e.floor!==undefined;
 $('info').hidden=!!doc.floors;
 $('layers').previousElementSibling.textContent=doc.floors?'Состав модели':'Слои плана';
 $('remove').disabled=!e?.kind&&!e?.removed;
 $('remove').textContent=e?.removed?'Вернуть':'Исключить';
 const labels={web:'Стенка, мм',flange:'Полка, мм',rise:'Перепад, мм',level:!e?.b?'Низ, мм':'Ось Z, мм',height:'Высота, мм',width:'Ширина, мм',depth:'Высота профиля, мм',diameter:'Наружный Ø, мм'};
 if(e)for(const key of fields(e)){
  const label=document.createElement('label'),input=document.createElement('input');
  label.textContent=labels[key];input.type='number';input.step='any';input.value=e[key];input.id=key;
  input.onchange=()=>{
   const value=input.valueAsNumber;
   const section={...e,[key]:value};
   if((e.web&&(section.web<.1||section.flange<.1||section.web>=section.width||section.flange*2>=section.depth))||
      !Number.isFinite(value)||value<({rise:-1e6,width:30,depth:30,height:1,diameter:2}[key]??-1e7)||value>({rise:1e6,width:5000,depth:5000,height:1e6,diameter:10000}[key]??1e7)){
    status('Недопустимый размер или отметка',true);input.value=e[key];return
   }
   remember();e[key]=value;if(e.origins)delete e.origins[key];if(key==='level')e.manual=true;
   if(!e.edited.includes(key))e.edited.push(key);
   refresh();status('Размер обновлён');
  };
  label.append(input);$('fields').append(label);
 }
 $('info').textContent=e?.kind==='pipe'?'Показан наружный габарит без толщины стенки.':e?.kind?'Условный двутавр · стенка и полки 10 мм.':'Линия — ось балки или трубы. Точка или центр окружности — колонна.';
 const groups=new Map();
 doc.elements.forEach((v,i)=>{
  if(doc.floors&&$('isolate').checked&&v.floor!==+$('floor').value)return;
  const key=doc.floors?(names[v.kind]||'Исключено'):v.layer;
  if(!groups.has(key))groups.set(key,[]);groups.get(key).push(i)
 });
 $('layers').replaceChildren();
 for(const [name,ids] of groups){
  const b=document.createElement('button');b.textContent=name;b.classList.toggle('active',ids.includes(selected));
  const n=document.createElement('span');n.textContent=ids.filter(i=>doc.elements[i].kind).length+' / '+ids.length;b.append(n);
  b.onclick=()=>select(ids[(ids.indexOf(selected)+1)%ids.length]);$('layers').append(b);
 }
}
$('kind').onchange=()=>{
 const e=doc.elements[selected];remember();parameters(e,$('kind').value);e.origins.kind='вручную';refresh(true);
};
$('remove').onclick=()=>{
 const e=doc.elements[selected];remember();
 if(e.removed){e.kind=e.removed;delete e.removed}
 else{e.removed=e.kind;e.kind=''}
 refresh();
};
$('layer').onclick=()=>{
 const e=doc.elements[selected],matches=doc.elements.filter(v=>v.layer===e.layer&&!!v.b===!!e.b);
 if(!confirm('Перенести тип и размеры на '+matches.length+' элементов слоя '+e.layer+'? Неизменённые отметки и перепады сохранятся.'))return;
 remember();
 for(const v of matches){
  if(v.kind!==e.kind){
   const {level,rise,edited,manual}=v;
   parameters(v,e.kind);
   if(manual)v.level=level;
   Object.assign(v,{manual,rise,edited});
  }
  delete v.removed;v.bulk=true;
  for(const key of fields(e)){
   if(['level','rise'].includes(key)&&!e.edited.includes(key))continue;
   if(key==='level')v.manual=true;
   v[key]=e[key];
   if(v!==e){
    v.edited=v.edited.filter(k=>k!==key);v.origins??={};
    v.origins[key]='слой по № '+(selected+1)+(e.provenance[key]==='шаблон'?' · шаблон':'');
   }
  }
 }
 refresh(true);
};
function select(i){
 if(report)report.focus=null;
 selected=i;
 if(doc.floors)$('floor').value=doc.elements[i].floor;
 inspect();paint();renderModel(false)
}
const plan=$('plan');
function setMode(m){
 first=null;mode=m;
 for(const b of document.querySelectorAll('[data-mode]'))b.classList.toggle('active',m===b.dataset.mode);
 $('hint').textContent=({select:'Выберите элемент · колесо — масштаб · перетаскивание — сдвиг',column:'Укажите центр колонны · Esc — выход',scale:'Укажите два конца отрезка известной длины · Esc — отмена'})[m]||'Укажите начало и конец оси · Esc — выход';
 if(m==='zero')$('hint').textContent='Укажите начало XY · привязка к пересечению · Alt без привязки';
 if(vectorMode())$('hint').textContent='Щёлкните по оси PDF · проверьте, что это не контур';
 plan.style.cursor=m==='select'?'default':'crosshair';
}
for(const b of document.querySelectorAll('[data-mode]'))b.onclick=()=>{setMode(b.dataset.mode);paint()};
document.addEventListener('keydown',e=>{
 if(!doc||busy||$('cal').open||$('cad').open||$('liveCad'))return;
 if(e.key==='Escape'){setMode('select');paint()}
 if((e.ctrlKey||e.metaKey)&&!e.shiftKey&&e.key.toLowerCase()==='z'&&!e.target.matches('input,select')){
  e.preventDefault();$('undo').click();
 }
});
function svg(tag,attrs){
 const node=document.createElementNS(plan.namespaceURI,tag);
 for(const [key,value] of Object.entries(attrs))node.setAttribute(key,value);
 plan.append(node);return node;
}
function color(i){
 const e=doc.elements[i],row=report?.byId.get(i+1);
 if(report?.fusion&&report.accepted.has(i+1))return '#2496ed';
 if(report?.fusion&&!row)return '#687a8f';
 if(row)return !row.valid?'#87929e':row.mm>+$('tolerance').value?'#df4935':'#19a785';
 return colors[e.kind]||'#b7c3ca';
}
function paint(){
 if(!doc||!box||!plan.clientWidth)return;
 plan.setAttribute('viewBox',box.join(' '));plan.replaceChildren();
 const unit=1/(plan.getScreenCTM()?.a||1);
 if(doc.image)svg('image',{preserveAspectRatio:'none',href:'data:image/png;base64,'+doc.image,x:0,y:0,width:doc.width,height:doc.height});
 const order=doc.elements.map((e,i)=>i).sort((a,b)=>Number(!!doc.elements[a].kind)-Number(!!doc.elements[b].kind)||Number(!!doc.elements[b].b)-Number(!!doc.elements[a].b));
 if(doc.floors){
  const rank=i=>({deck:0,landing:0,beam:1,tread:2,rail:3,column:5,post:5}[doc.elements[i].kind]??4);
  order.sort((a,b)=>rank(a)-rank(b));
 }
 for(const i of order){
  if(doc.floors&&doc.elements[i].floor!==+$('floor').value)continue;
  const e=doc.elements[i],sel=i===selected, ink=sel?'#0472ed':color(i);
  if(e.b){
   const attrs={x1:e.a[0],y1:-e.a[1],x2:e.b[0],y2:-e.b[1],'data-id':i};
   if(doc.floors&&e.kind){
    const w=e.kind==='pipe'?e.diameter:e.width;
    svg('line',{...attrs,stroke:ink,'stroke-width':Math.max(1.2*unit,w),'stroke-opacity':['deck','landing'].includes(e.kind)?.23:.95});
    continue;
   }
   svg('line',{...attrs,stroke:ink,'stroke-width':unit*(sel?4:e.kind?2.4:1),'stroke-dasharray':e.kind?'none':unit*5});
   svg('line',{...attrs,stroke:'transparent','stroke-width':unit*10});
  }else svg('circle',{cx:e.a[0],cy:-e.a[1],r:doc.floors?Math.max(unit*1.6,(e.kind==='pipe'?e.diameter:e.width)/2):Math.max(e.r||0,unit*5),fill:e.kind?ink:'white',stroke:sel?'#003c87':'#435b74','stroke-width':unit*1.5,'data-id':i});
 }
 if(doc.floors&&!doc.framing){
  const cols=doc.elements.filter(e=>e.kind==='column');
  for(const [k,axis] of [[0,'X'],[1,'Y']]){
   const coords=[...new Set(cols.map(e=>e.a[k]))].sort((a,b)=>a-b);
   for(const [i,p] of coords.entries()){
    const x=k?base[0]+unit*14:p,y=k?-p:base[1]+base[3]-unit*8;
    const label=svg('text',{x,y,fill:'#425975','font-size':unit*12,'text-anchor':'middle'});
    label.textContent=(k?String.fromCharCode(1040+i):i+1)+' · '+p;
   }
  }
 }
 if(!sourceFile&&!doc.floors){
  const note=(x,y,text,anchor='middle')=>{
   const t=svg('text',{x,y,'text-anchor':anchor,fill:'#425975','font-size':unit*12,'pointer-events':'none'});
   t.textContent=text;
  };
  if(box[2]<=base[2]*1.3 && plan.clientWidth>680){
   for(let j=0;j<4;j++)note(j*4000,-4900,String(j+1));
   for(let j=0;j<3;j++)note(j*4000+2000,980,String(Math.round(4000*doc.scale))+' мм');
   note(-1170,-3900,'Б');note(-1170,100,'А');
   for(const [i,e] of doc.elements.entries())if(e.kind==='pipe'&&e.layer.startsWith('PIPE_'))
    note(13000,-e.a[1]+unit*4,'№ '+(i+1)+'   Ø'+e.diameter+'   Z '+e.level,'start');
  }
 }
 if($('showNotes').checked)for(const n of doc.notes||[]){
  if(!n.p){
   if(n===focusDim){
    svg('line',{x1:n.a[0],y1:-n.a[1],x2:n.b[0],y2:-n.b[1],stroke:'#b83812','stroke-width':unit*3,'pointer-events':'none'});
    for(const p of [n.a,n.b])svg('circle',{cx:p[0],cy:-p[1],r:unit*6,stroke:'#b83812',fill:'white','stroke-width':unit*2,'pointer-events':'none'});
   }
   continue;
  }
  const label=svg('text',{x:n.p[0],y:-n.p[1],fill:'#425975','pointer-events':'none','font-size':Math.max(n.h,unit*10)});
  label.textContent=n.text;
 }
 if($('showNotes').checked&&mode==='select')doc.pdfLabels?.forEach(({a,b,text},i)=>{
  const marker=svg('rect',{x:Math.min(a[0],b[0])-unit,y:-Math.max(a[1],b[1])-unit,
   width:Math.abs(b[0]-a[0])+2*unit,height:Math.abs(b[1]-a[1])+2*unit,
   fill:'#09ac8e','fill-opacity':.2,stroke:'#118d77','stroke-width':unit*.8,'data-pdf':i});
  const title=document.createElementNS(plan.namespaceURI,'title');title.textContent=text;marker.append(title);
 });
 if(doc.zero){
  const [x,y]=[doc.zero[0],-doc.zero[1]],r=9*unit;
  svg('path',{d:'M'+(x-r)+' '+y+'h'+(2*r)+' M'+x+' '+(y-r)+'v'+(2*r),stroke:'#a6301a','stroke-width':unit*2,'pointer-events':'none'});
  svg('text',{x:x+r,y:y-r,fill:'#a6301a','font-size':unit*12,'pointer-events':'none'}).textContent='0, 0';
 }
 if(first)svg('circle',{cx:first[0],cy:-first[1],r:unit*5,fill:'#ec5323'});
}
function local(e){
 const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(plan.getScreenCTM().inverse());
 return [p.x,-p.y];
}
function anchor(event){
 const raw=local(event);
 if(mode==='select'||!$('snap').checked||event.altKey)return raw;
 let nearest=raw,limit=9/plan.getScreenCTM().a;
 if(mode==='zero'){
  nearest=snapOrigin(raw,doc.vectorLines||[],limit);
  if(nearest!==raw)limit=Math.hypot(raw[0]-nearest[0],raw[1]-nearest[1]);
 }
 for(const e of doc.elements){
  if(doc.floors&&e.floor!==+$('floor').value)continue;
  for(const p of [e.a,e.b]){
   if(!p)continue;
   const distance=Math.hypot(raw[0]-p[0],raw[1]-p[1]);
   if(distance<limit){nearest=p;limit=distance}
  }
 }
 if(nearest!==raw){
  const r=5/plan.getScreenCTM().a;
  svg('rect',{id:'snapMark',x:nearest[0]-r,y:-nearest[1]-r,width:r*2,height:r*2,fill:'none',stroke:'#07834d','stroke-width':r/2,'pointer-events':'none'});
 }
 return nearest;
}
function applyPdfLabel(i){
 const e=doc.elements[selected],label=doc.pdfLabels[i];
 if(!e?.kind){status('Сначала выберите элемент модели.',true);return}
 const values=Object.entries(label.values).filter(([k])=>fields(e).includes(k));
 if(!values.length){status('Для выбранного типа нет подходящих размеров в этой подписи.',true);return}
 const summary=values.map(([k,v])=>paramNames[k]+' '+e[k]+' → '+v+' мм').join(', ');
 if(!confirm('Перенести «'+label.text+'» в элемент № '+(selected+1)+'? '+summary))return;
 remember();
 e.pdfEvidence??={};
 for(const [k,v] of values){
  e[k]=v;e.origins[k]='PDF · лист '+(doc.page+1);e.pdfEvidence[k]=label.text;
  e.edited=e.edited.filter(key=>key!==k);
 }
 refresh(true);status('Размеры перенесены из подписи PDF. Проверьте принадлежность к оси.');
}
function vectorMode(){return $('vectorMode').checked&&['beam','pipe'].includes(mode)}
function nearestLine(event){
 const [x,y]=local(event);
 let winner,limit=6/plan.getScreenCTM().a;
 for(const line of doc.vectorLines){
  const [[ax,ay],[bx,by]]=line,dx=bx-ax,dy=by-ay;
  const t=Math.max(0,Math.min(1,((x-ax)*dx+(y-ay)*dy)/(dx*dx+dy*dy)));
  const d=Math.hypot(ax+dx*t-x,ay+dy*t-y);
  if(d<limit){winner=line;limit=d}
 }
 if(winner){
  const [a,b]=winner;
  svg('line',{id:'snapMark',x1:a[0],x2:b[0],y1:-a[1],y2:-b[1],stroke:'#00a986','stroke-width':3/plan.getScreenCTM().a,'pointer-events':'none'});
 }
 return winner;
}
$('vectorMode').onchange=()=>{setMode(mode);paint()};
let down;
plan.onpointerleave=()=>$('snapMark')?.remove();
plan.onpointerdown=e=>{
 if(e.button!==0)return;
 $('snapMark')?.remove();
 down={p:vectorMode()?local(e):anchor(e),vector:vectorMode()?nearestLine(e):null,pdf:e.target.dataset.pdf,i:e.target.dataset.id,x:e.clientX,y:e.clientY,box:[...box]};
 plan.setPointerCapture(e.pointerId);
};
plan.onpointermove=e=>{
 $('snapMark')?.remove();
 if(!down){if(vectorMode())nearestLine(e);else if(mode!=='select')anchor(e);return}
 const dx=e.clientX-down.x,dy=e.clientY-down.y;
 if(Math.hypot(dx,dy)>4)down.drag=true;
 if(down.drag){
  const k=plan.getScreenCTM().a;
  box[0]=down.box[0]-dx/k;box[1]=down.box[1]-dy/k;plan.setAttribute('viewBox',box.join(' '));
 }
};
plan.onpointercancel=()=>down=null;
plan.onpointerup=()=>{
 const d=down;down=null;if(!d||d.drag)return;
 if(mode==='zero'){
  remember();doc.zero=[...d.p];setMode('select');refresh();
  status('Установлен проектный ноль XY. Проверьте координаты перед экспортом.');return;
 }
 if(mode==='select'){if(d.pdf!==undefined)applyPdfLabel(+d.pdf);else if(d.i!==undefined)select(+d.i);return}
 if(vectorMode()){
  if(!d.vector){status('Не найдена прямая линия PDF. Приблизьте план или отключите «По линии PDF».',true);return}
  if(doc.elements.some(e=>e.kind&&e.vector&&JSON.stringify(e.vector)===JSON.stringify(d.vector))){
   status('Эта линия уже использована.',true);return;
  }
  [first,d.p]=d.vector;
 }
 if(mode!=='column'&&!first){first=d.p;$('hint').textContent='Теперь укажите вторую точку';paint();return}
 if(first){
  const length=Math.hypot(d.p[0]-first[0],d.p[1]-first[1]);if(!length)return;
  if(mode==='scale'){calibration=length;$('cal').showModal();$('distance').focus();return}
 }
 if(doc.elements.length>=6000){status('Достигнут лимит в 6000 элементов.',true);return}
 remember();
 const e={a:first||d.p,b:first?d.p:null,layer:(d.vector?'PDF · ':'Вручную · ')+names[mode],z:0};
 parameters(e,mode);e.drawn=true;if(d.vector)e.vector=d.vector;
 if(doc.floors){e.floor=+$('floor').value;e.level=e.floor+(mode==='pipe'?1200:mode==='beam'?-210:0);e.rise=0;e.edited=['level']}
 doc.elements.push(e);selected=doc.elements.length-1;
 setMode(mode);activate('props');refresh(true);
};
$('cancel').onclick=()=>$('cal').close();
$('cal').onclose=()=>{setMode('select');paint()};
$('calForm').onsubmit=e=>{e.preventDefault();changeScale(+$('distance').value/calibration);$('cal').close()};
$('fit').onclick=()=>{focusDim=null;box=[...base];paint()};
plan.onwheel=e=>{
 e.preventDefault();const [x,y]=local(e),k=e.deltaY>0?1.18:1/1.18;
 if(box[2]*k<base[2]/250||box[2]*k>base[2]*4)return;
 box=[x+(box[0]-x)*k,-y+(box[1]+y)*k,box[2]*k,box[3]*k];paint();
};
const scene=new T.Scene(),camera=new T.OrthographicCamera(-1,1,1,-1,.01,1e8);
camera.up.set(0,0,1);
const renderer=new T.WebGLRenderer({antialias:true,alpha:true});
renderer.setPixelRatio(Math.min(2,devicePixelRatio));$('view').append(renderer.domElement);
const controls=new OrbitControls(camera,renderer.domElement);
const group=new T.Group(),sun=new T.DirectionalLight(0xfffaf0,2.4);
sun.position.set(-5,-4,9);scene.add(group,sun,new T.HemisphereLight(0xe4f1ff,0xa0b0c5,1.8));
const draw=()=>renderer.render(scene,camera);
controls.addEventListener('change',draw);
let span=5000;
function resize(){
 const w=$('view').clientWidth,h=$('view').clientHeight;
 if(!w||!h)return;
 renderer.setSize(w,h,false);camera.left=-span*w/h;camera.right=-camera.left;camera.top=span;camera.bottom=-span;camera.updateProjectionMatrix();draw();
}
new ResizeObserver(()=>{resize();if(box)paint()}).observe($('view'));
const directions={iso:[.62,-1,.49],reverse:[-.62,1,.49],front:[0,-1,0],back:[0,1,0],
 left:[-1,0,0],right:[1,0,0],top:[0,-.000001,1],bottom:[0,-.000001,-1]};
function fit(){
 const view=$('projection').value;
 const bounds=new T.Box3();
 for(const child of group.children)if(child.isMesh||child.isPoints)bounds.expandByObject(child);
 if(bounds.isEmpty()){draw();return}
 const center=bounds.getCenter(new T.Vector3()),size=bounds.getSize(new T.Vector3());
 if(!$('view').clientWidth)return;
 const aspect=$('view').clientWidth/Math.max(1,$('view').clientHeight);
 span=Math.max(size.x/Math.max(.5,aspect),size.y,size.z,1)*.92;
 camera.zoom=1;
 camera.position.copy(center).add(new T.Vector3(...directions[view]).normalize().multiplyScalar(size.length()*3));
 controls.target.copy(center);controls.update();
 camera.updateMatrixWorld();
 const projected=new T.Box3();
 for(const child of group.children)if(child.isMesh||child.isPoints){
  const m=new T.Matrix4().multiplyMatrices(camera.matrixWorldInverse,child.matrixWorld);
  projected.union(child.geometry.boundingBox.clone().applyMatrix4(m));
 }
 const ext=projected.getSize(new T.Vector3()),shift=projected.getCenter(new T.Vector3());
 shift.z=0;shift.applyQuaternion(camera.quaternion);camera.position.add(shift);controls.target.add(shift);
 span=Math.max(ext.x/aspect,ext.y,1)*.63;
 controls.update();resize();
}
$('iso').onclick=()=>fit();$('projection').onchange=()=>fit();
function renderModel(reset){
 group.traverse(o=>{if(o.geometry)o.geometry.dispose();if(o.material)o.material.dispose()});
 group.clear();
 let count=0,length=0;
 const scale=doc.scale;
 const origin=doc.elements[0]?.a||[0,0];
 if(scale)doc.elements.forEach((e,i)=>{
  if(!e.kind||($('isolate').checked&&e.floor!==+$('floor').value))return;
  count++;
  const point=p=>new T.Vector3((p[0]-origin[0])*scale,(p[1]-origin[1])*scale,e.level);
  const a=point(e.a),b=e.b?point(e.b):a.clone().add(new T.Vector3(0,0,e.height));
  if(e.b)b.z+=e.rise||0;
  const axis=b.clone().sub(a),len=axis.length(),mid=a.clone().lerp(b,.5);
  if(report?.accepted.has(i+1))mid.add(new T.Vector3(...report.byId.get(i+1).shift));
  const ink=i===selected?'#42ceff':e.kind==='pipe'&&!report?'#edf1f5':color(i);
  const add=geometry=>{
   const mesh=new T.Mesh(geometry,new T.MeshStandardMaterial({color:ink,roughness:.65,metalness:.18}));
   mesh.userData.index=i;mesh.position.copy(mid);group.add(mesh);return mesh;
  };
  if(e.kind==='pipe'){
   length+=len;
   add(new T.CylinderGeometry(e.diameter/2,e.diameter/2,len,36)).quaternion.setFromUnitVectors(new T.Vector3(0,1,0),axis.normalize());
  }else if(!['column','beam'].includes(e.kind)){
   const mesh=add(new T.BoxGeometry(e.width,e.depth,len));
   if(e.b){
    const v=axis.clone().normalize(),u=new T.Vector3(-v.y,v.x,0).normalize();
    mesh.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(u,new T.Vector3().crossVectors(v,u),v));
   }
   if(['deck','tread','landing','base','stringer'].includes(e.kind)){
    const lines=new T.LineSegments(new T.EdgesGeometry(mesh.geometry),new T.LineBasicMaterial({color:0x41586c}));
    lines.raycast=()=>{};mesh.add(lines);
   }
   if(['deck','landing'].includes(e.kind)){
    const vertices=[];
    for(let z=-len/2+90;z<len/2;z+=90)vertices.push(-e.width/2,e.depth/2+1,z,e.width/2,e.depth/2+1,z);
    const geo=new T.BufferGeometry();geo.setAttribute('position',new T.Float32BufferAttribute(vertices,3));
    const grate=new T.LineSegments(geo,new T.LineBasicMaterial({color:0x52667c,transparent:true,opacity:.32}));
    grate.raycast=()=>{};mesh.add(grate)
   }
  }else{
   // Same local section axes as the IFC extrusion, including inclined beams.
   const v=axis.clone().normalize(),u=e.b?new T.Vector3(-v.y,v.x,0).normalize():new T.Vector3(1,0,0);
   const normal=new T.Vector3().crossVectors(v,u);
   const basis=new T.Matrix4().makeBasis(u,normal,v);
   const t=e.flange||10;
   for(const [w,h,dy] of [[e.width,t,(e.depth-t)/2],[e.width,t,-(e.depth-t)/2],[e.web||10,e.depth-2*t,0]]){
    const mesh=add(new T.BoxGeometry(w,h,len));
    mesh.quaternion.setFromRotationMatrix(basis);mesh.position.addScaledVector(normal,dy);
   }
  }
 });
 const world=([x,y,z])=>new T.Vector3(x*1000-(origin[0]-(doc.zero?.[0]||0))*scale,y*1000-(origin[1]-(doc.zero?.[1]||0))*scale,z*1000);
 $('newLegend').hidden=!report?.candidates?.length;
 if(report?.fusion&&!$('isolate').checked)for(const o of report.candidates){
  const added=report.additions.has(o.id),active=report.focus===o.id;
  const mesh=geometry=>{
   const material=new T.MeshStandardMaterial({color:active?0x42ceff:0xfca829,
     transparent:!added,opacity:added?1:.6,wireframe:!added&&!active});
   const item=new T.Mesh(geometry,material);
   item.position.copy(world(o.center));item.userData.candidate=o.id;group.add(item);return item;
  };
  if(o.type==='pipe'){
   mesh(new T.CylinderGeometry(o.radius*1000,o.radius*1000,o.length*1000,24))
    .quaternion.setFromUnitVectors(new T.Vector3(0,1,0),new T.Vector3(...o.axis));
  }else{
   const [u,v,w]=[0,1,2].map(i=>new T.Vector3(...o.basis.map(row=>row[i])));
   const basis=new T.Matrix4().makeBasis(u,v,w);
   const [width,spacing,len]=o.size.map(x=>x*1000);
   for(const [a,b,y] of [[width,10,spacing/2],[width,10,-spacing/2],[10,spacing-10,0]]){
    const part=mesh(new T.BoxGeometry(a,b,len));
    part.quaternion.setFromRotationMatrix(basis);part.position.addScaledVector(v,y);
   }
  }
  if(added){count++;if(o.type==='pipe')length+=o.length*1000}
 }
 if(report?.showPoints){
  const vertices=report.points.map(world);
  const geometry=new T.BufferGeometry().setFromPoints(vertices);
  const cloud=new T.Points(geometry,new T.PointsMaterial({color:0xffffff,size:1.6,sizeAttenuation:false,transparent:true,opacity:.65}));
  cloud.raycast=()=>{};group.add(cloud);
 }
 $('fusionLegend').hidden=!report?.fusion;
 $('typeLegend').hidden=!!report?.fusion;
 document.querySelector('.overlay strong').textContent=report?.fusion?'3D · Проект + скан':report?.accepted.size?'3D · С поправками':'3D · Проект';
 $('counts').textContent=scale?(doc.framing?count+' эл. · ярусов '+($('isolate').checked?1:doc.floors.length):count+' эл. · трубы '+(length/1000).toFixed(2)+' м'):'Укажите масштаб';
 document.querySelector('.legend span:last-child').textContent=doc.framing?'Поручни':'Трубы';
 document.querySelector('.legend').classList.toggle('steel',!!doc.framing);
 const total=doc.elements.filter(e=>e.kind).length;
 $('export').disabled=!scale||!total;
 $('export').textContent=$('isolate').checked?'Экспорт всех ярусов ↓':'Экспорт проекта ↓';
 if(reset&&count)fit();else draw();
}
let start;
renderer.domElement.addEventListener('pointerdown',e=>start=[e.clientX,e.clientY]);
renderer.domElement.addEventListener('pointerup',e=>{
 if(!start||Math.hypot(start[0]-e.clientX,start[1]-e.clientY)>4)return;
 const rect=renderer.domElement.getBoundingClientRect(),ray=new T.Raycaster();
 ray.setFromCamera({x:2*(e.clientX-rect.x)/rect.width-1,y:1-2*(e.clientY-rect.y)/rect.height},camera);
 const hit=ray.intersectObjects(group.children)[0];if(hit?.object.userData.candidate)focusCandidate(hit.object.userData.candidate);
 else if(hit)select(hit.object.userData.index);
});
$('showNotes').onchange=paint;
$('reviewLink').onclick=()=>activate('review');
function proposed(e){
 if(!e||e.removed||!e.suggestions)return [];
 const kind=e.kind||e.suggestions.kind?.value;
 if(!kind)return [];
 const allowed=fields({...e,kind});
 return Object.entries(e.suggestions).filter(([k,s])=>{
  if(e.edited.includes(k)||e.origins?.[k]||e.conflicts?.[k])return false;
  if(k==='kind')return !e.kind;
  if(k==='level'&&(e.z||e.dz))return false;
  if(k==='diameter'&&e.fromLayer)return false;
  return allowed.includes(k);
 });
}
function applyNotes(items){
 remember();
 for(const e of items){
  const values=proposed(e);
  for(const [key,s] of values.sort(([a],[b])=>Number(b==="kind")-Number(a==="kind"))){
   if(key==='kind')parameters(e,s.value);
   e[key]=s.value;e.origins??={};e.origins[key]='подпись DXF';
  }
 }
 refresh(true);status('Применены подписи DXF · элементов '+items.length+'. Проверьте результат.');
}
function describe(values){
 return values.map(([k,s])=>paramNames[k]+' '+(k==='kind'?names[s.value]:s.value+' мм')).join(' · ');
}
function showSuggestion(e){
 const section=$('suggest');section.replaceChildren();
 if(e?.vector){
  const ends=pipeEnds(e,doc.vectorLines,doc.scale);
  if(ends){
   const b=document.createElement('button');
   b.textContent='По торцам контура · '+ends.length.toFixed(1)+' мм';
   b.onclick=()=>{
    remember();e.a=ends.a;e.b=ends.b;e.trimmed=true;
    refresh(true);status('Ось укорочена по двум границам трубы. Проверьте торцы.');
   };
   section.append('Осевая линия выступает за контур. ',b);
  }
  if(e.trimmed){
   const b=document.createElement('button');b.textContent='Вернуть полную ось PDF';
   b.onclick=()=>{remember();[e.a,e.b]=e.vector;e.trimmed=false;refresh(true)};section.append(b);
  }
 }
 const values=proposed(e);
 if(e?.conflicts)for(const [k,v] of Object.entries(e.conflicts)){
  const line=document.createElement('div');line.className='bad';
  line.textContent='Расхождение · '+paramNames[k]+' '+v.map(x=>names[x]||x).join(' / ');section.append(line);
 }
 if(!values.length)return;
 const text=document.createElement('div'),button=document.createElement('button');
 text.textContent='Подпись «'+[...new Set(values.map(([,s])=>s.text))].join('», «')+'»';
 button.textContent='Принять · '+describe(values);button.onclick=()=>applyNotes([e]);section.append(text,button);
}
function issue(container,i,title,detail){
 const button=document.createElement('button'),small=document.createElement('small');
 button.textContent='№ '+(i+1)+' · '+title;small.textContent=detail;button.append(small);
 button.onclick=()=>{
  activate('props');select(i);
  if(!doc.elements[i].kind&&$('workspace').dataset.layout==='model')layout('both');
  $('selection').scrollIntoView({block:'nearest'});
 };
 container.append(button);
}
function notesPanel(){
 const list=$('noteList');list.replaceChildren();
 const ready=[],ambiguous=doc.unresolved||[];
 let conflicts=0;
 doc.elements.forEach((e,i)=>{
  const values=proposed(e);
  if(e.conflicts){
   conflicts++;issue(list,i,'Расхождение',Object.entries(e.conflicts).map(([k,v])=>paramNames[k]+' '+v.join(' / ')).join(' · '));
  }
  if(values.length){
   if(!e.conflicts)ready.push(e);
   issue(list,i,describe(values),[...new Set(values.map(([,s])=>s.text))].join(' · '));
  }
 });
 const total=ready.length+conflicts+ambiguous.length;
 $('reviewLink').hidden=!total;$('reviewLink').textContent='Разобрать подписи DXF · '+total;
 $('recognized').textContent=total?'Предложений без конфликта '+ready.length+' · расхождений '+conflicts+' · без привязки '+ambiguous.length:'Нет новых предложений по подписям.';
 for(const text of ambiguous){
  const item=document.createElement('p');item.textContent='Без привязки · '+text;list.append(item);
 }
 $('acceptNotes').hidden=!ready.length;
 $('acceptNotes').onclick=()=>{
  if(confirm('Применить значения из подписей к '+ready.length+' элементам? Проверьте привязки по чертежу.'))applyNotes(ready);
 };
}
function auditPanel(){
 const panel=$('auditBlock');panel.replaceChildren();panel.className='findings';
 const label=document.createElement('h3');label.textContent='Геометрия · весь проект';panel.append(label);
 const msg=document.createElement('p');panel.append(msg);
 if(!doc.scale){msg.textContent='Задайте масштаб, чтобы проверить размеры.';return}
 const groups=audit(doc);
 const dims=dimensionChecks(doc.notes,doc.scale);
 if(dims.length){
  const details=document.createElement('details'),head=document.createElement('summary');
  head.textContent='Размеры DXF · '+dims.length;details.append(head);panel.append(details);
  for(const d of dims.sort((a,b)=>Number(b.conflict)-Number(a.conflict))){
   const row=document.createElement('button');
   row.onclick=()=>{
    const [a,b]=[d.note.a,d.note.b],gap=Math.max(Math.hypot(b[0]-a[0],b[1]-a[1])*.16,1e-4);
    box=[Math.min(a[0],b[0])-gap,-Math.max(a[1],b[1])-gap,Math.abs(b[0]-a[0])+gap*2,Math.abs(b[1]-a[1])+gap*2];
    $('showNotes').checked=true;focusDim=d.note;
    layout('paper');status('Показаны точки привязки размера. «Вписать» вернёт общий вид.');
   };
   row.textContent='По точкам '+d.mm+' мм'+(d.text?' · надпись «'+d.text+'»':'');
   if(d.conflict){row.className='bad';details.open=true}
   details.append(row);
  }
 }
 const count=dims.filter(d=>d.conflict).length;
 msg.textContent='Расхождений размеров от 0,5 мм · '+count+'. Проверяются наложения осей, стыки труб, зазоры до 25 мм и наличие опор горизонтальных труб. Возможные замечания требуют проверки.';
 if(!doc.elements.some(e=>e.kind)){msg.textContent+=' Нет элементов 3D.';return}
 for(const [key,group] of groups){
  const details=document.createElement('details'),head=document.createElement('summary');
  head.textContent=key+' · '+group.count;details.append(head);panel.append(details);
  for(const item of group.items)issue(details,item.i,names[doc.elements[item.i].kind],item.message);
  if(group.count>group.items.length)details.append('Показаны первые 100.');
 }
 if(!groups.size&&!count)msg.textContent+=' Замечаний по этим правилам нет.';
}
$('openElevation').onclick=()=>$('elevationFile').click();
$('elevationFile').onchange=event=>{
 const file=event.target.files[0];event.target.value='';
 if(!file)return;
 run(async()=>{
  if(!/\.dxf$/i.test(file.name)||file.size>16777216)throw Error('Выберите DXF до 16 МиБ.');
  const result=await request('/dxf',file);
  if(result.floors||!result.elements.some(e=>e.b))throw Error('Требуется отдельная проекция с линиями в плоскости XY.');
  elevation=result;
  $('elevationName').textContent=file.name;
  $('viewScale').value=result.scale??'';$('mapping').open=!result.scale;
  $('direction').value='X';
  $('datum').value=$('offset').value=0;
  $('alignment').hidden=false;
  previewElevation();matchPanel();
  status('Проверьте начало координат и ось проекции перед применением.');
 });
};
for(const id of ['viewScale','offset','datum','direction','matchTol'])$(id).oninput=matchPanel;
function previewElevation(){
 const svg=$('elevationPreview');svg.replaceChildren();
 const lines=elevation.elements.filter(e=>e.b);
 const pts=lines.flatMap(e=>[e.a,e.b]);
 const xs=pts.map(p=>p[0]),ys=pts.map(p=>-p[1]);
 const x=Math.min(...xs),y=Math.min(...ys);
 const w=Math.max(...xs)-x,h=Math.max(...ys)-y;
 const span=Math.max(w/258,h/128,1e-10);
 svg.setAttribute('viewBox',[x-(280*span-w)/2,y-(150*span-h)/2,280*span,150*span].join(' '));
 elevation.elements.forEach((e,j)=>{
  if(!e.b)return;
  const line=document.createElementNS(svg.namespaceURI,'line');
  for(const [key,value] of Object.entries({x1:e.a[0],x2:e.b[0],y1:-e.a[1],y2:-e.b[1],'data-line':j,'stroke-width':1.8*span,stroke:'#b9cddf'}))line.setAttribute(key,value);
  svg.append(line);
 });
}
function applyElevation(rows){
 const label=$('elevationName').textContent;
 if(!confirm('Перенести высоты из «'+label+'»? Элементов: '+rows.length+'. Проверьте сдвиги и соответствие осей.'))return;
 remember();
 for(const row of rows){
  const e=doc.elements[row.i];
  e.origins??={};
  for(const [key,value] of Object.entries(row.values)){
   e[key]=value;e.origins[key]='проекция '+$('direction').value+' № '+(row.j+1);
   e.edited=e.edited.filter(k=>k!==key);
  }
  e.manual=true;
  e.projection={file:label,zero:doc.zero,planScale:doc.scale,axis:$('direction').value,id:row.j+1,scale:+$('viewScale').value,
                offset:+$('offset').value,datum:+$('datum').value,tolerance:+$('matchTol').value};
 }
 refresh(true);status('Высоты обновлены · '+rows.length+'. Отмена доступна по Ctrl+Z или Cmd+Z.');
}
function matchPanel(){
 if(!elevation)return;
 const list=$('matches'),summary=$('matchSummary'),button=$('applyElevation');
 list.replaceChildren();button.hidden=true;
 const direction=$('direction').value;
 let rows;
 try{
  const scale=$('viewScale').valueAsNumber;
  if(!(scale>=1e-8&&scale<=1e7))throw Error('Укажите масштаб второй проекции.');
  rows=matchElevation(doc,{...elevation,scale},{axis:direction.endsWith('Y')?1:0,sign:direction.startsWith('-')?-1:1,
   offset:$('offset').valueAsNumber,datum:$('datum').valueAsNumber,tolerance:$('matchTol').valueAsNumber});
 }catch(e){summary.textContent=e.message;return}
 const ready=rows.filter(r=>r.state==='ready');
 button.hidden=!ready.length;button.onclick=()=>applyElevation(ready);
 const states={ready:'Предложено',conflict:'Расхождение',ambiguous:'Неоднозначно',missing:'Нет пары',invalid:'Вне диапазона',same:'Совпадает'};
 summary.textContent=Object.entries(states).map(([k,label])=>[label,rows.filter(r=>r.state===k).length])
  .filter(([,n])=>n).map(([label,n])=>label+' '+n).join(' · ')||'Нет подходящих осей. Сначала назначьте типы на плане.';
 for(const row of rows){
  const e=doc.elements[row.i];
  const matched=['ready','conflict','same'].includes(row.state);
  const title=document.createElement('button');
  title.textContent='№ '+(row.i+1)+' · '+names[e.kind]+' · '+states[row.state];
  if(matched){
   const text=document.createElement('small');
   text.textContent=Object.entries(row.values).map(([k,v])=>paramNames[k]+' '+e[k]+' → '+v+' мм').join(' · ');
   title.append(text);
  }
  title.onclick=()=>{
   select(row.i);
   for(const node of list.children)node.classList.toggle('chosen',node===title);
   for(const line of $('elevationPreview').children)line.setAttribute('stroke',matched&&+line.dataset.line===row.j?'#ffac34':'#b9cddf');
  };
  list.append(title);
  if(row.state==='ready'||row.state==='conflict'){
   const action=document.createElement('button');
   action.textContent=row.state==='ready'?'Принять № '+(row.i+1):'Заменить высоты № '+(row.i+1);
   action.className=row.state==='ready'?'accept':'bad';action.onclick=()=>applyElevation([row]);list.append(action);
  }
 }
}
function refresh(reset=false){
 updateSources();notesPanel();auditPanel();matchPanel();
 $('undo').disabled=!history.length;
 inspect();paint();renderModel(reset);showReport();
}
$('export').onclick=()=>run(async()=>{
 status('Проверка IFC4 и формирование ведомости…');
 const data=payload();
 data.review={framing:doc.framing,rotation:doc.rotation,zero:doc.zero||[0,0],scaleSource:doc.scaleSource||(doc.image?'не указан':'DXF'),input:sourceFile?.name||$('name').textContent,page:doc.pages?doc.page+1:null,
  dimensions:dimensionChecks(doc.notes,doc.scale),unresolved:doc.unresolved||[],
  checks:Object.fromEntries(audit(doc))};
 if(report?.linked)data.review.scan={...report.linked,comparison:!report.overlayOnly,toleranceMM:+$('tolerance').value,rows:report.rows};
 if(report?.fusion){
  data.fusion={...report.options,additions:[...report.additions],xyz:report.xyz,name:report.name,toleranceMM:+$('tolerance').value,accepted:[...report.accepted]};
  data.review.scan={...report.linked,name:report.name,comparison:true,toleranceMM:data.fusion.toleranceMM,
                    rows:report.rows,accepted:data.fusion.accepted,alignment:report.alignment,
                    candidates:report.candidates,additions:data.fusion.additions};
 }else if(report)data.changes=Object.fromEntries([...report.accepted].map(id=>[id,report.byId.get(id).shift]));
 const body=JSON.stringify(data);
 if(new Blob([body]).size>16777216)throw Error('Для экспорта выберите меньший участок. Проект и отчёт превышают 16 МиБ.');
 const archive=await request('/export',body);
 save(archive,'Track2-Design.zip');status(report?.fusion?'ZIP · design.ifc и fusion.ifc с отметками сверки, CSV и JSON':report?.accepted.size?'ZIP · исходный и уточнённый IFC, исходная ведомость и JSON':'ZIP · проектная модель IFC4, CSV, геометрия и контроль JSON');
});
let linkedId=null;
function syncStation(){
 if(!station)return;
 const scan=station.scan();
 if(linkedId!==scan?.id){
  if(report?.linked){report=null;if(doc)refresh(true)}
  for(const key of ['dx','dy','dz','yaw'])$(key).value=0;
  linkedId=scan?.id;
 }
 $('linkedName').textContent=scan?scan.name+' · '+(scan.points.length/3).toLocaleString('ru-RU')+' точек в сцене':'Откройте скан в рабочей станции и дождитесь обработки.';
 $('pivot').textContent=scan?'Начало сцены, м · '+scan.origin.join(' / '):'';
 $('autoScan').disabled=$('fuseScan').disabled=$('overlayScan').disabled=$('inspectScan').disabled=!scan;
}
function offsets(){return ['dx','dy','dz'].map(id=>$(id).valueAsNumber)}
function overlay(){
 payload();
 const scan=station.scan();
 const {points,source}=sampleScan(scan,offsets(),120000,$('yaw').valueAsNumber);
 report={rows:[],points,showPoints:true,accepted:new Set(),byId:new Map(),name:scan.name,linked:source,overlayOnly:true};
 layout('model');refresh(true);status('Скан наложен на проект. Проверьте совмещение по общим ориентирам.');
}
$('overlayScan').onclick=()=>run(overlay);
$('inspectScan').onclick=()=>run(()=>checkStation(false));
$('fuseScan').onclick=()=>run(()=>checkStation(true));
$('autoScan').onclick=()=>run(()=>checkStation(true,true));
async function checkStation(fusion,auto=false){
 const pipes=payload().elements.filter(e=>e.kind==='pipe');
 const n=pipes.filter(e=>e.b&&!e.rise).length;
 if(!fusion&&!n)throw Error('Сверка доступна для прямых горизонтальных труб.');
 const limit=fusion?200000:Math.min(200000,Math.floor(30000000/pipes.length));
 const scan=station.scan();
 const {points,source}=sampleScan(scan,auto?[0,0,0]:offsets(),limit,auto?0:$('yaw').valueAsNumber);
 const xyz=points.map(row=>row.map(v=>v.toFixed(6)).join(' ')).join('\n');
 const file=new File([xyz],source.name);
 await compare(file,source,fusion,fusion?{auto,pivot:source.origin,seeds:scanMembers(scan,source)}:{});
 layout('model');
}
for(const key of ['dx','dy','dz','yaw'])$(key).oninput=()=>{
 if(report?.linked){report=null;refresh(true);status('Привязка изменена. Повторите наложение или сверку.')}
};
window.addEventListener('stationchange',syncStation);
syncStation();
$('fuseFile').onclick=()=>$('fusionFile').click();
$('fusionFile').onchange=e=>{
 const file=e.target.files[0];e.target.value='';
 if(file)run(()=>compare(file,null,true,{auto:$('autoFile').checked}));
};
$('offsetDemo').onclick=()=>run(async()=>{
 const response=await fetch('./KU02-offset.xyz');
 if(!response.ok)throw Error('Не удалось открыть учебное облако.');
 await compare(new File([await response.blob()],'КУ-02 · повёрнутый учебный скан.xyz'),null,true,{auto:true});
});
$('fuseDemo').onclick=()=>run(async()=>{
 const response=await fetch('./KU02-frame.xyz');
 if(!response.ok)throw Error('Не удалось открыть учебное облако.');
 await compare(new File([await response.blob()],'КУ-02 · синтетический скан.xyz'),null,true);
});
$('fusionFilter').onchange=()=>showReport();
$('resetFusion').onclick=()=>{report=null;selected=-1;refresh(true);status('Исходная геометрия проекта восстановлена')};
async function compare(file,linked=null,fusion=false,options={}){
 const data={...payload(),...options};
 if(file.size>15000000)throw Error('Для сверки выберите XYZ до 15 МБ.');
 status(options.auto?'Поиск общей системы координат по измеренным осям…':'Сверка поперечных сечений…');
 data.xyz=await file.text();
 const body=JSON.stringify(data);
 if(new Blob([body]).size>16777216)throw Error('План и точки превышают 16 МиБ. Выберите меньший участок.');
 const {rows,points,alignment,candidates=[]}=await request(fusion?'/fusion':'/compare',body);
 if(linked&&station.scan()?.id!==linked.id)throw Error('Скан изменился. Повторите сверку.');
 if(linked&&alignment){
  $('yaw').value=alignment.yawDegrees.toFixed(6);
  ['dx','dy','dz'].forEach((id,i)=>$(id).value=alignment.offsetMM[i].toFixed(3));
  $('translation').open=true;
  linked={...linked,...alignment};
 }
 report={linked,fusion,alignment,options,candidates,additions:new Set(),xyz:fusion?data.xyz:null,rows,points,showPoints:true,accepted:new Set(),byId:new Map(rows.map(x=>[x.id,x])),name:file.name||'Учебный скан'};
 selected=-1;$('fusionFilter').value='all';
 if(fusion){layout('model');$('isolate').checked=false}
 refresh();status('Сверка завершена · выберите строку для подсветки элемента');
 if(fusion)$('fusionPanel').scrollIntoView({block:'center'});
}
$('example').onclick=()=>run(async()=>compare(await (await fetch($('exampleLink').href)).blob()));
$('scan').onclick=()=>$('cloud').click();
$('cloud').onchange=e=>{const f=e.target.files[0];e.target.value='';if(f)run(()=>compare(f))};
$('tolerance').onchange=()=>{
 if(!Number.isFinite($('tolerance').valueAsNumber)||$('tolerance').valueAsNumber<0){$('tolerance').value=20;status('Установлен учебный допуск 20 мм',true)}
 if(report)refresh();
};
function focusCandidate(id){
 report.focus=id;selected=-1;activate('check');$('isolate').checked=false;
 renderModel(false);paint();
 $('newMembers').scrollIntoView({block:'center'});
}
function showCandidates(){
 const panel=$('newMembers'),pose=report.alignment;
 $('poseInfo').hidden=!pose;
 if(pose)$('poseInfo').textContent=(pose.method==='surface'?'По поверхностям':'По осям')+' · совпадений '+pose.matches.length+' · поворот '+pose.yawDegrees.toFixed(3)+
  '° · медиана отклонений '+pose.medianMM.toFixed(1)+' мм. Проверьте наложение.';
 panel.hidden=!report.candidates.length;panel.replaceChildren();
 if(panel.hidden)return;
 const title=document.createElement('strong');
 title.textContent='Вне проекта · '+report.candidates.length+' / добавлено · '+report.additions.size;
 panel.append(title);
 for(const o of report.candidates){
  const button=document.createElement('button'),label=document.createElement('label'),tick=document.createElement('input');
  button.textContent=names[o.type]+' '+o.id+(o.type==='pipe'?' · Ø'+Math.round(o.radius*2000):'')+
   ' · '+o.length.toFixed(2)+' м · '+o.support+' точек';
  button.onclick=()=>focusCandidate(o.id);
  tick.type='checkbox';tick.checked=report.additions.has(o.id);
  tick.onchange=()=>{
   if(tick.checked)report.additions.add(o.id);else report.additions.delete(o.id);
   report.focus=null;refresh();status('Из скана в fusion.ifc · '+report.additions.size);
  };
  label.append('Добавить в fusion.ifc',tick);panel.append(button,label);
 }
}
function showReport(){
 const container=$('report');container.replaceChildren();
 $('linkedStatus').textContent=report?.linked?'Использовано '+report.linked.used.toLocaleString('ru-RU')+' из '+report.linked.total.toLocaleString('ru-RU')+' точек сцены. Сдвиг XYZ, мм · '+report.linked.offsetMM.join(' / '):'';
 $('fusionPanel').hidden=!report?.fusion;
 if(!report)return;
 const tol=+$('tolerance').value;
 if(report.fusion){
  showCandidates();
  const valid=report.rows.filter(r=>r.valid);
  const bad=valid.filter(r=>r.mm>tol).length;
  const design=doc.elements.filter(e=>e.kind).length-report.rows.length;
  const counts={'В допуске':valid.length-bad,'Превышения':bad,'Нет оценки':report.rows.length-valid.length,
                'По проекту':design,'Принято':report.accepted.size};
  $('fusionCounts').replaceChildren(...Object.entries(counts).map(([key,value])=>{
   const cell=document.createElement('span'),number=document.createElement('b');
   number.textContent=value;cell.append(key,number);return cell;
  }));
 }else if(report.linked&&!report.overlayOnly){
  const valid=report.rows.filter(r=>r.valid);
  const count=valid.filter(r=>r.mm>tol).length;
  $('linkedStatus').textContent='Оценено труб '+valid.length+' из '+report.rows.length+' · превышений '+count+'. '+$('linkedStatus').textContent;
 }
 const intro=document.createElement('p');
 intro.textContent=report.fusion?report.name+' · отклонения от проекта до поправок. Синим показаны принятые смещения.':report.name+' · поперечное смещение оси. Зелёный — в допуске, красный — превышение, серый — нет оценки. Выбранная труба выделена голубым.';
 const toggle=document.createElement('button');
 toggle.textContent=report.showPoints?'Скрыть облако':'Показать облако';
 toggle.onclick=()=>{report.showPoints=!report.showPoints;refresh(true)};
 if(report.overlayOnly){container.append(toggle);return}
 container.append(toggle,intro);
 const csv=[['Элемент','ΔX, мм','ΔY, мм','ΔZ, мм','Смещение, мм','Допуск, мм','Точки','Медиана невязки, мм','Результат','Поправка принята']];
 const rows=report.fusion?[...report.rows].sort((a,b)=>(b.mm??-1)-(a.mm??-1)):report.rows;
 for(const r of rows){
  const filter=$('fusionFilter').value;
  const visible=!report.fusion||filter==='all'||(filter==='bad'&&r.valid&&r.mm>tol)||
   (filter==='accepted'&&report.accepted.has(r.id))||(filter==='unknown'&&!r.valid);
  const title=(names[r.kind]||'Труба')+' № '+r.id;
  const button=document.createElement('button'),small=document.createElement('small');
  const label=r.reason==='shared-points'?'Общие точки нескольких осей':!r.valid?'Недостаточно данных':r.mm>tol?'Превышение':'В допуске';
  button.className='result '+(!r.valid?'':r.mm>tol?'bad':'good');
  button.textContent=title+' · '+label+(r.valid?' · '+r.mm.toFixed(1)+' мм':'');
  if(r.valid){
   small.textContent='ΔXYZ '+r.shift.map(x=>Number(x.toFixed(1))).join(' / ')+' мм · точек '+r.count+' · невязка '+r.residual.toFixed(1)+' мм';
   button.append(small);
  }
  button.onclick=()=>select(r.id-1);
  if(visible)container.append(button);
  if(visible&&r.valid){
   const label=document.createElement('label'),tick=document.createElement('input');
   tick.type='checkbox';tick.checked=report.accepted.has(r.id);
   tick.onchange=()=>{
    if(tick.checked)report.accepted.add(r.id);else report.accepted.delete(r.id);
    refresh();status('Поправок принято · '+report.accepted.size+(report.fusion?' · изменения попадут в fusion.ifc':' · экспорт сохранит исходный проект'));
   };
   label.textContent='Принять смещение № '+r.id;label.append(tick);container.append(label);
  }
  csv.push([title,...(r.valid?r.shift.map(x=>x.toFixed(2)):['','','']),r.mm?.toFixed(2)??'',tol,r.count,r.residual?.toFixed(2)??'',label,report.accepted.has(r.id)?'Да':'Нет']);
 }
 const saveReport=document.createElement('button');saveReport.textContent='Акт сверки · CSV ↓';
 saveReport.onclick=()=>save(new Blob(['\ufeff'+csv.map(row=>row.join(';')).join('\r\n')],{type:'text/csv'}),'Track2-Check.csv');
 container.append(saveReport);
}
const demoName=station?.assembly?'Сборная модель':'Демо КМ2';
async function openKm2(){
 const button=$('km2');
 button.textContent='Загрузка…';
 status('Загрузка модели · '+demoName+'…');
 try{
  const [response,{showCad}]=await Promise.all([fetch(station.assembly?'./Assembly.scene':'./KM2.scene',{method:'POST',headers:{'X-Track':'2'},body:'1'}),import('./cad.mjs')]);
  if(!response.ok)throw Error('Не удалось открыть демо.');
  showCad(await response.json(),station.assembly?'Секция 3000 · Сборная модель из 6 DWG':'КМ2 · Металлоконструкции · Демо DWG');
  status('Демо закрыто. Исходный план сохранён в окне.');
 }finally{button.textContent=demoName}
}
if(station?.km2||station?.assembly){
 $('km2').textContent=demoName;
 $('km2').hidden=false;
 $('km2').onclick=()=>run(openKm2);

}

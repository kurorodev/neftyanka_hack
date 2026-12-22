// Coordinates in mm. DXF labels are advisory. A discrepancy never moves an axis.
const rounded=x=>Number(x.toFixed(3));
const distance=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]));
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const minus=(a,b)=>a.map((v,i)=>v-b[i]);
const at=(a,v,t)=>a.map((x,i)=>x+t*v[i]);
const clamp=t=>Math.max(0,Math.min(1,t));
function segment(e,i,scale){
 const a=[e.a[0]*scale,e.a[1]*scale,e.level];
 const b=e.b?[e.b[0]*scale,e.b[1]*scale,e.level+e.rise]:[a[0],a[1],a[2]+e.height];
 return {a,b,i,e,v:minus(b,a)};
}
function pointDistance(p,s){
 return distance(p,at(s.a,s.v,clamp(dot(minus(p,s.a),s.v)/dot(s.v,s.v))));
}
function separation(s,t){
 // Closest pair on finite segments: endpoint projections or an interior stationary point.
 const u=s.v,v=t.v,w=minus(s.a,t.a);
 const a=dot(u,u),b=dot(u,v),c=dot(v,v),d=dot(u,w),e=dot(v,w),det=a*c-b*b;
 if(det>1e-12*a*c){
  const x=(b*e-c*d)/det,y=(a*e-b*d)/det;
  if(x>=0&&x<=1&&y>=0&&y<=1)return distance(at(s.a,u,x),at(t.a,v,y));
 }
 return Math.min(pointDistance(s.a,t),pointDistance(s.b,t),pointDistance(t.a,s),pointDistance(t.b,s));
}
function overlap(s,t){
 const length=Math.hypot(...s.v);
 const values=[];
 for(const point of [t.a,t.b]){
  const f=dot(minus(point,s.a),s.v)/(length*length);
  if(distance(at(s.a,s.v,f),point)>.01)return 0;
  values.push(f*length);
 }
 return Math.min(length,Math.max(...values))-Math.max(0,Math.min(...values));
}
export function dimensionChecks(notes,scale){
 return (notes||[]).filter(n=>n.a).map(n=>{
  const mm=n.value*scale;
  const text=n.override.replace(',','.').trim();
  const match=text.match(/^(\d+(?:\.\d+)?)\s*(мм|м)?$/i);
  const stated=match?Number(match[1])*(match[2]?.toLowerCase()==='м'?1000:1):null;
  return {note:n,mm:rounded(mm),text,stated,conflict:stated!==null&&Math.abs(stated-mm)>.5};
 });
}
export function audit(doc){
 const groups=new Map();
 function add(key,i,message){
  if(!groups.has(key))groups.set(key,{count:0,items:[]});
  const group=groups.get(key);group.count++;
  if(group.items.length<100)group.items.push({i,message});
 }
 if(!doc.scale)return groups;
 const axes=[];
 doc.elements.forEach((e,i)=>{
  if(!e.kind)return;
  const s=segment(e,i,doc.scale);
  if(!(Math.hypot(...s.v)>=1)){add('Некорректная длина',i,'Ось короче 1 мм');return}
  if(e.assumed?.length)add('Размеры по шаблону',i,e.assumed.join(' · '));
  if(['beam','column','pipe','saddle'].includes(e.kind))axes.push(s);
 });
 const pipes=axes.filter(s=>s.e.kind==='pipe');
 const supports=axes.filter(s=>['beam','saddle'].includes(s.e.kind));
 // Sweep X intervals; include pipe radius and the search distance for near misses.
 for(const s of axes){
  const margin=s.e.kind==='pipe'?s.e.diameter/2+25:0;
  s.min=Math.min(s.a[0],s.b[0])-margin;
  s.max=Math.max(s.a[0],s.b[0])+margin;
 }
 axes.sort((s,t)=>s.min-t.min);
 let checks=0;
 outer:for(let j=0;j<axes.length;j++){
  const s=axes[j];
  for(let k=j+1;k<axes.length&&axes[k].min<=s.max;k++){
   const t=axes[k];
   if(t.e.kind!==s.e.kind)continue;
   if(++checks>250000){add('Проверка неполная',s.i,'Слишком много пар. Выделите меньший участок DXF.');break outer}
   const shared=overlap(s,t);
   if(shared>.5){
    add('Наложение осей',s.i,'С № '+(t.i+1)+' · '+rounded(shared)+' мм');continue;
   }
   if(s.e.kind!=='pipe')continue;
   const gap=Math.min(...[s.a,s.b].flatMap(a=>[t.a,t.b].map(b=>distance(a,b))));
   if(gap<=.5)continue;
   const sd=separation(s,t);
   const aligned=Math.abs(dot(s.v,t.v))/(Math.hypot(...s.v)*Math.hypot(...t.v))>.99999;
   if(aligned&&Math.abs(sd-gap)<.01){
    const lateral=distance(t.a,at(s.a,s.v,dot(minus(t.a,s.a),s.v)/dot(s.v,s.v)));
    if(lateral<.5){
     if(gap<=25)add('Возможный разрыв трубы',s.i,'До № '+(t.i+1)+' · '+rounded(gap)+' мм');
     continue;
    }
   }
   const clearance=sd-(s.e.diameter+t.e.diameter)/2;
   if(clearance<-.5)add('Проверить стык труб',s.i,'С № '+(t.i+1)+' · расстояние осей '+rounded(sd)+' мм');
  }
 }
 if(pipes.length*supports.length>250000){
  add('Проверка неполная',pipes[0].i,'Слишком много опор для поиска. Выделите меньший участок DXF.');
 }else for(const p of pipes){
  if(p.e.rise)continue;
  const bottom=p.a[2]-p.e.diameter/2;
  const supported=supports.some(s=>{
   if(s.e.kind==='saddle'){
    return Math.abs(s.b[2]-bottom)<=2&&pointDistance([s.a[0],s.a[1],p.a[2]],p)<=s.e.width/2;
   }
   if(s.e.rise||Math.abs(s.a[2]+s.e.depth/2-bottom)>2)return false;
   return separation(p,{...s,a:[s.a[0],s.a[1],p.a[2]],b:[s.b[0],s.b[1],p.a[2]]})<=s.e.width/2;
  });
  if(!supported)add('Не найдена опора',p.i,'Нет контакта с балкой или стойкой трубы в пределах 2 мм');
 }
 return groups;
}

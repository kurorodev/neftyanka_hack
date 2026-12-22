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
  if(e.projection&&changedFrame(e,doc))add('Изменена привязка плана',i,'Перепроверьте сопоставление с проекцией');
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

// Input ordinate from plan X/Y, elevation model space (horizontal, vertical).
// Mapping and tolerances are explicit. Do not assign a single line to multiple objects.
export function matchElevation(plan,view,{axis=0,offset=0,datum=0,sign=1,tolerance=2}={}){
 if(!plan.scale||!view.scale||![0,1].includes(axis)||![-1,1].includes(sign)||
    ![offset,datum,tolerance].every(Number.isFinite)||tolerance<=0||tolerance>100)
  throw Error('Проверьте единицы чертежей, начало координат и допуск 0–100 мм.');
 if(view.floors)throw Error('Для фасада нужен отдельный DXF с осями в плоскости листа.');
 const xy=p=>[sign*p[0]*view.scale+offset,p[1]*view.scale+datum];
 const lines=[];
 view.elements.forEach((v,j)=>{
  if(!v.b||v.dz||v.conflicts?.kind)return;
  const a=xy(v.a),b=xy(v.b);
  const kind=v.kind||v.suggestions?.kind?.value||'';
  const vertical=Math.abs(a[0]-b[0])<=tolerance&&Math.abs(a[1]-b[1])>tolerance;
  if(vertical&&kind&&kind!=='column')return;
  lines.push({a,b,j,kind,vertical,lo:Math.min(a[0],b[0]),hi:Math.max(a[0],b[0])});
 });
 if(!lines.length)throw Error('Не найдены оси разреза в плоскости XY.');
 const uses=new Map(),rows=[];
 lines.sort((a,b)=>a.lo-b.lo);
 let checks=0;
 plan.elements.forEach((e,i)=>{
  if(!['beam','column','pipe'].includes(e.kind))return;
  const x=projectPoint(plan,e.a)[axis],y=projectPoint(plan,e.b||e.a)[axis];
  const lo=Math.min(x,y),hi=Math.max(x,y);
  if(e.b&&hi-lo<=tolerance)return;
  const row={i,matches:0};
  rows.push(row);
  let l=0,r=lines.length;
  while(l<r){
   const m=(l+r)>>1;
   if(lines[m].lo<lo-tolerance)l=m+1;else r=m;
  }
  for(let k=l;k<lines.length&&lines[k].lo<=lo+tolerance;k++){
   if(++checks>1000000)throw Error('Слишком много совпадающих осей. Выделите один пролёт.');
   const v=lines[k];
   if(v.kind&&v.kind!==e.kind||v.vertical!==!e.b||Math.abs(hi-v.hi)>tolerance)continue;
   row.matches++;uses.set(v.j,(uses.get(v.j)||0)+1);
   if(row.matches!==1)continue;
   const [a,b]=e.b?((y>x)===(v.b[0]>v.a[0])?[v.a,v.b]:[v.b,v.a])
                     :(v.a[1]<=v.b[1]?[v.a,v.b]:[v.b,v.a]);
   row.j=v.j;
   row.values={level:rounded(a[1]),[e.b?'rise':'height']:rounded(b[1]-a[1])};
  }
 });
 for(const row of rows){
  const e=plan.elements[row.i];
  if(!row.matches)row.state='missing';
  else if(row.matches>1||uses.get(row.j)>1)row.state='ambiguous';
  else if(Math.abs(row.values.level)>1e7||Math.abs(row.values.rise||0)>1e6||
          row.values.height>1e6||row.values.height<1)row.state='invalid';
  else{
   const changes=Object.keys(row.values).filter(k=>Math.abs(row.values[k]-e[k])>.0001);
   const known=k=>e.edited?.includes(k)||e.origins?.[k]||e.floor!==undefined||e.bulk||
        (k==='level'&&(e.z||e.dz))||(k==='rise'&&e.dz);
   const conflict=changes.some(k=>known(k));
   row.state=conflict?'conflict':changes.length||!known('level')||(e.projection&&changedFrame(e,plan))?'ready':'same';
  }
 }
 return rows;
}

// Drafting centre lines can extend past both ends. Require a symmetric pair
// of finite sides and a known outside diameter, and leave the choice to the user.
export function pipeEnds(e,lines,scale){
 if(!e.vector||e.kind!=='pipe'||!scale||!e.origins?.diameter&&!e.edited.includes('diameter'))return;
 const [a,b]=e.vector;
 const length=distance(a,b),u=minus(b,a).map(v=>v/length),n=[-u[1],u[0]];
 const tolerance=Math.max(.02,.5/scale);
 const radii=[[],[]];
 for(const [p,q] of lines){
  const v=minus(p,a),w=minus(q,a),d=dot(v,n);
  if(Math.abs(Math.abs(d)-e.diameter/(2*scale))>tolerance||Math.abs(dot(w,n)-d)>tolerance)continue;
  const [lo,hi]=[dot(v,u),dot(w,u)].sort((x,y)=>x-y);
  if(lo< -tolerance||hi>length+tolerance||hi-lo<length*.75||length-hi+lo<2*tolerance)continue;
  const side=radii[Number(d>0)];
  side.push([lo,hi]);
  if(side.length>1)return;
 }
 if(radii.some(side=>side.length!==1))return;
 const [[left],[right]]=radii;
 if(distance(left,right)>tolerance)return;
 const [start,end]=left.map((v,i)=>(v+right[i])/2);
 const p=at(a,u,start),q=at(a,u,end);
 if(distance(p,e.a)<tolerance&&distance(q,e.b)<tolerance)return;
 return {a:p,b:q,length:rounded((end-start)*scale)};
}

export function projectPoint(plan,p){
 return p.map((v,k)=>(v-(plan.zero?.[k]||0))*plan.scale);
}
export function snapOrigin(raw,lines,limit){
 // Intersections of finite lines only. Ignore distant segments before pair testing.
 const nearby=[];
 let best=raw;
 for(const [a,b] of lines){
  const v=minus(b,a);
  if(pointDistance(raw,{a,b,v})>limit)continue;
  for(const p of [a,b]){
   const d=distance(raw,p);
   if(d<limit){best=p;limit=d}
  }
  if(nearby.length<80)nearby.push({a,v});
 }
 const cross=(a,b)=>a[0]*b[1]-a[1]*b[0];
 for(let i=0;i<nearby.length;i++){
  const {a,v}=nearby[i];
  for(let j=0;j<i;j++){
   const {a:b,v:w}=nearby[j],den=cross(v,w);
   if(Math.abs(den)<1e-10)continue;
   const delta=minus(b,a),s=cross(delta,w)/den,t=cross(delta,v)/den;
   if(s<0||s>1||t<0||t>1)continue;
   const p=at(a,v,s),d=distance(raw,p);
   if(d<limit){best=p;limit=d}
  }
 }
 return best;
}

export function changedFrame(e,plan){
 return e.projection.planScale!==plan.scale||distance(e.projection.zero||[0,0],plan.zero||[0,0])>1e-6;
}

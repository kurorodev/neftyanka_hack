// The scanner stores float32 points relative to a metre origin. Restore the
// global position before applying the user's project offset, in millimetres.
export function sampleScan(scan,offset,limit,yaw=0){
 if(!scan||!scan.points.length||scan.points.length%3||scan.origin?.length!==3)
  throw Error('Сначала откройте скан и дождитесь завершения импорта.');
 if(offset.length!==3||!offset.every(Number.isFinite)||!scan.origin.every(Number.isFinite))
  throw Error('Проверьте сдвиги по трём осям.');
 if(!Number.isFinite(yaw))throw Error('Проверьте угол поворота скана.');
 const angle=yaw*Math.PI/180,c=Math.cos(angle),s=Math.sin(angle);
 const total=scan.points.length/3,used=Math.min(total,limit);
 const origin=scan.origin.map((x,k)=>x+offset[k]/1000);
 const points=[];
 for(let n=0;n<used;n++){
  const i=3*Math.floor(n*total/used);
  const x=scan.points[i],y=scan.points[i+1];
  const p=[origin[0]+c*x-s*y,origin[1]+s*x+c*y,origin[2]+scan.points[i+2]];
  if(!p.every(Number.isFinite))throw Error('В скане есть некорректные координаты.');
  points.push(p);
 }
 return {points,source:{name:scan.name,id:scan.id,origin:scan.origin,offsetMM:offset,yawDegrees:yaw,total,used}};
}

// Keep only measured members, in the same frame as the points sent to the server.
export function scanMembers(scan,source){
 const a=source.yawDegrees*Math.PI/180,c=Math.cos(a),s=Math.sin(a);
 const rotate=([x,y,z])=>[c*x-s*y,s*x+c*y,z];
 const members=[];
 for(const o of scan.objects||[]){
  if(!['pipe','beam','column'].includes(o.type)||o.inferred||
     ['frame-inference','steel-gap','scan-link'].includes(o.method))continue;
  const center=rotate(o.center).map((v,i)=>v+source.origin[i]+source.offsetMM[i]/1000);
  const item={id:o.id,type:o.type,center,axis:rotate(o.axis),length:o.length};
  if(o.type==='pipe')item.radius=o.radius;
  else{
   if(o.profile!=='I'||!o.basis)continue;
   item.size=o.size;
   const columns=[0,1,2].map(j=>rotate(o.basis.map(row=>row[j])));
   item.basis=[0,1,2].map(i=>columns.map(col=>col[i]));
  }
  members.push(item);
 }
 return members.sort((a,b)=>b.length-a.length).slice(0,300);
}

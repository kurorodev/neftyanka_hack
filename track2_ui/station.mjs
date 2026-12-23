// The scanner stores float32 points relative to a metre origin. Restore the
// global position before applying the user's project offset, in millimetres.
export function sampleScan(scan,offset,limit){
 if(!scan||!scan.points.length||scan.points.length%3||scan.origin?.length!==3)
  throw Error('Сначала откройте скан и дождитесь завершения импорта.');
 if(offset.length!==3||!offset.every(Number.isFinite)||!scan.origin.every(Number.isFinite))
  throw Error('Проверьте сдвиги по трём осям.');
 const total=scan.points.length/3,used=Math.min(total,limit);
 const origin=scan.origin.map((x,k)=>x+offset[k]/1000);
 const points=[];
 for(let n=0;n<used;n++){
  const i=3*Math.floor(n*total/used);
  const p=[origin[0]+scan.points[i],origin[1]+scan.points[i+1],origin[2]+scan.points[i+2]];
  if(!p.every(Number.isFinite))throw Error('В скане есть некорректные координаты.');
  points.push(p);
 }
 return {points,source:{name:scan.name,id:scan.id,origin:scan.origin,offsetMM:offset,total,used}};
}

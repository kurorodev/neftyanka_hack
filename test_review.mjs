import assert from 'node:assert/strict';
import test from 'node:test';
import {audit,dimensionChecks} from './track2_ui/review.mjs';
function pipe(a,b,level=200){
 return {a,b,kind:'pipe',level,rise:0,diameter:200};
}
const check=(...elements)=>audit({scale:1,elements});
test('Do not mark butt joints, overpasses, separated segments or supported pipes',()=>{
 const a=pipe([0,0],[1000,0]);
 const b=pipe([1000,0],[2000,0]);
 const base={a:[1000,0],b:null,kind:'saddle',level:0,height:100,width:120};
 assert.equal(check(a,b,base).size,0);
 assert.equal(check(a,pipe([500,-500],[500,500],500)).size,1);
 assert.equal(check(a,pipe([1050,0],[2000,0])).size,1);
});
test('Detect overlap, crossing, axial gap and missing support',()=>{
 const a=pipe([0,0],[1000,0]);
 assert.equal(check(a,pipe([1500,0],[500,0])).get('Наложение осей').count,1);
 assert.equal(check(a,pipe([500,-500],[500,500])).get('Проверить стык труб').count,1);
 assert.equal(check(a,pipe([1010,0],[1500,0])).get('Возможный разрыв трубы').count,1);
 assert.equal(check(a).get('Не найдена опора').count,1);
});
test('Compare numeric override with dimension, preserve unknown text',()=>{
 const notes=['6 м','6000','5950','по месту'].map(override=>({value:6,a:[0,0],override}));
 assert.deepEqual(dimensionChecks(notes,1000).map(d=>d.conflict),[false,false,true,false]);
});

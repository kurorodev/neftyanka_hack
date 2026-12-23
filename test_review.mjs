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

import {matchElevation} from './track2_ui/review.mjs';
const col={kind:'column',a:[2000,0],b:null,level:0,height:3150};
const beam={kind:'beam',a:[2000,0],b:[6000,0],level:3000,rise:0};
const drawing=(...elements)=>({scale:1,elements});
test('Reversed elevation slope, metres, insertion offset, lower column datum',()=>{
 const view={scale:1000,elements:[{a:[7,5],b:[3,4]},{a:[3,4],b:[3,.5]}]};
 const rows=matchElevation(drawing(col,beam),view,{offset:-1000,datum:-1000});
 assert.deepEqual(rows.map(r=>r.values),[{level:-500,height:3500},{level:3000,rise:1000}]);
 assert.deepEqual(rows.map(r=>r.state),['ready','ready']);
});
test('Many-to-one and one-to-many cannot be bulk applied',()=>{
 const l={a:[2000,4000],b:[6000,4000]};
 assert.deepEqual(matchElevation(drawing(beam,beam),drawing(l)).map(r=>r.state),['ambiguous','ambiguous']);
 assert.equal(matchElevation(drawing(beam),drawing(l,l))[0].state,'ambiguous');
 assert.equal(matchElevation(drawing({...beam,edited:['level']}),drawing(l))[0].state,'conflict');
 assert.equal(matchElevation(drawing(beam),drawing({...l,kind:'pipe'}))[0].state,'missing');
});
test('Side projection, mirroring and tolerance',()=>{
 const p=drawing({...beam,a:[0,2000],b:[0,6000]});
 const v=drawing({a:[-6001,5000],b:[-2000,4000]});
 const opts={axis:1,sign:-1};
 assert.deepEqual(matchElevation(p,v,opts)[0].values,{level:4000,rise:1000});
 assert.equal(matchElevation(p,v,{...opts,tolerance:.5})[0].state,'missing');
 assert.throws(()=>matchElevation(p,v,{tolerance:0}));
});

import {pipeEnds} from './track2_ui/review.mjs';
test('Two finite boundaries, reversed direction, asymmetric or missing sides',()=>{
 const e={...pipe([0,0],[1200,0]),origins:{diameter:'PDF'},vector:[[0,0],[1200,0]]};
 const a=[[100,100],[1100,100]],b=[[1100,-100],[100,-100]];
 assert.deepEqual(pipeEnds(e,[a,b],1),{a:[100,0],b:[1100,0],length:1000});
 assert.equal(pipeEnds(e,[a],1),undefined);
 assert.equal(pipeEnds(e,[a,[[90,-100],[1100,-100]]],1),undefined);
 assert.equal(pipeEnds({...e,diameter:220},[a,b],1),undefined);
});

import {projectPoint,snapOrigin} from './track2_ui/review.mjs';
test('Project zero from crossing on a PDF and elevation alignment',()=>{
 const lines=[[[10,-100],[10,0]],[[0,-20],[100,-20]]];
 const zero=snapOrigin([11,-21],lines,4);
 assert.deepEqual(zero,[10,-20]);
 assert.deepEqual(snapOrigin([10,8],lines,3),[10,8]);
 const plan={scale:100,zero,elements:[{...beam,a:[30,-20],b:[70,-20]}]};
 assert.deepEqual(projectPoint(plan,[30,-20]),[2000,0]);
 assert.equal(matchElevation(plan,drawing({a:[2000,4000],b:[6000,4000]}))[0].state,'ready');
});

import {sampleScan,scanMembers} from './track2_ui/station.mjs';
test('Workstation restores global metres once, preserves input and bounds the sample',()=>{
 const scan={name:'test',id:1,origin:[12,-10,5],points:new Float32Array([1,2,3,4,5,6,7,8,9,10,11,12])};
 const {points,source}=sampleScan(scan,[500,-250,0],2);
 assert.deepEqual(points,[[13.5,-8.25,8],[19.5,-2.25,14]]);
 assert.equal(source.total,4);
 assert.equal(source.used,2);
 assert.equal(scan.points[0],1);
 assert.throws(()=>sampleScan(scan,[NaN,0,0],4));
});

test('Rotation around the scan origin precedes project translation',()=>{
 const scan={origin:[100,200,30],points:new Float32Array([1,0,2])};
 const {points,source}=sampleScan(scan,[-100000,-200000,500],10,90);
 assert.ok(Math.abs(points[0][0])<1e-10);
 assert.deepEqual(points[0].slice(1),[1,32.5]);
 assert.equal(source.yawDegrees,90);
 assert.throws(()=>sampleScan(scan,[0,0,0],10,NaN));
});

test('Measured members and points share a transform, inferred links are ignored',()=>{
 const scan={origin:[100,200,30],points:new Float32Array([1,0,2]),objects:[
  {type:'beam',id:1,profile:'I',basis:[[1,0,0],[0,1,0],[0,0,1]],axis:[0,0,1],center:[1,0,2],length:2,size:[.2,.3,2]},
  {type:'pipe',id:2,method:'scan-link'},{type:'column',id:3,inferred:true}
 ]};
 const {points,source}=sampleScan(scan,[500,0,0],10,90);
 const members=scanMembers(scan,source);
 assert.equal(members.length,1);
 assert.deepEqual(members[0].center,points[0]);
 assert.ok(Math.abs(members[0].basis[1][0]-1)<1e-8);
});

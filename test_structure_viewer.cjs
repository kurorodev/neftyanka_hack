// Optional desktop integration check using a local raw scan with a known connected assembly.
const {chromium}=require("playwright-core"),assert=require("node:assert/strict")
;(async()=>{
 const b=await chromium.launch({executablePath:process.env.CHROMIUM_PATH,args:['--enable-unsafe-swiftshader']})
 try{
 const p=await b.newPage({viewport:{width:1440,height:875}})
 const err=[]
 p.on('pageerror',e=>{err.push(e.message);console.error(e.message)})
 await p.goto(process.env.STATION_URL+'/?import=1')
 await p.selectOption('#reconstructionMode','structure')
 await p.setInputFiles('#fileIn',process.env.STRUCTURE_XYZ||'build/track2/KU2-check-1.6/KU2-200k.xyz')
 await p.waitForFunction(()=>['Готово','Ошибка'].includes($('jobState').textContent)||$('fileError').textContent,null,{timeout:150000})
 const check=await p.evaluate(()=>({status:$('jobStatus').innerText,parts:data?.structure?.parts?.length,selected:layers.structure,gl:gl.getError()}))
 console.log(check)
 assert.equal(check.gl,0)
 assert.ok(check.parts>0 && check.selected)
 if(process.env.STRUCTURE_SCREENSHOT)await p.screenshot({path:process.env.STRUCTURE_SCREENSHOT})
 for(const view of ['layout','contours','model','structure']){
   await p.evaluate(view=>document.querySelector('[data-view="'+view+'"]').click(),view)
   assert.equal(await p.evaluate(()=>gl.getError()),0)
 }
 for(const v of ['copper','neutral','normal'])await p.evaluate(v=>execute('palette-'+v),v)
 assert.deepEqual(err,[])
 }finally{await b.close()}
})().catch(err=>{console.error(err);process.exitCode=1})

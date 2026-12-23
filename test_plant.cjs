// Optional integration test with the local KU-2 survey and desktop service.
const {chromium}=require('playwright-core')
const assert=require('node:assert/strict')
const fs=require('node:fs/promises')
async function test(){
 const manifest=JSON.parse(await fs.readFile('build/plant/source.json','utf8'))
 const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH,args:['--enable-unsafe-swiftshader']})
 try{
  const p=await browser.newPage({viewport:{width:1440,height:900}})
  const errors=[]
  p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)})
  p.setDefaultTimeout(60000)
  await p.goto(process.env.STATION_URL+'/?import=1&plant')
  assert(await p.evaluate(()=>!document.getElementById('plant').hidden))
  await p.waitForFunction(()=>['Готово','Ошибка'].includes(document.getElementById('jobState').textContent)||document.getElementById('fileError').textContent)
  const info=await p.evaluate(()=>({state:$('jobState').textContent,err:$('fileError').textContent||$('jobStatus').textContent,points:data?.records,ifc:ifcIds.size,elements:data?.objects?.length,triangles:data?.surface?.triangles,mesh:layers.surface,blocks:$('tileSelect').options.length-1,stations:data?.stations?.length,canBuild:!$('plantBuild').hidden}))
  console.log(info)
  assert(await p.isVisible('#view'))
  assert(!await p.evaluate(()=>document.body.classList.contains('empty')))
  await p.waitForFunction(()=>document.querySelector('#view').clientWidth>400)
  await p.screenshot({path:'build/plant/qa.png'})
  assert.equal(info.state,'Готово')
  assert.equal(info.points,manifest.records)
  assert.equal(info.stations,Object.keys(manifest.stations).length)
  assert(info.ifc>0 && info.ifc===info.elements && info.triangles>0 && info.blocks>1 && info.mesh)
  for(const mode of ['model','points','overview']){
   const visible=await p.evaluate(mode=>{
    document.querySelector('[data-view="'+mode+'"]').click()
    return [layers.surface,layers.cloud,layers.pipe]
   },mode)
   assert.deepEqual(visible,[mode==='overview',mode==='points',mode!=='points'])
  }
  await p.evaluate(()=>document.querySelector('[data-view="network"]').click())
  assert(await p.evaluate(()=>layers.pipe&&layers.column&&!layers.horizontal&&!layers.surface))
  await p.evaluate(()=>document.querySelector('[data-view="relief"]').click())
  assert(await p.evaluate(()=>!layers.pipe&&!layers.column&&layers.horizontal&&!layers.surface))
  await p.evaluate(()=>{
   document.querySelector('[data-view="model"]').click()
   const o=data.objects.find(o=>o.method==='survey-grid')
   if(data.tiling?.completion){
    if(!o||objectVertices(o).length!==o.footprint.occupied*24)throw Error('Missing grid')
    select(o.id)
    if(!document.getElementById('info').textContent.includes('В IFC · поверхность'))throw Error('Missing grid info')
    select(null)
   }
  })
  await p.screenshot({path:'build/plant/ifc.png'})
  await p.click('#plantNode')
  assert(await p.evaluate(()=>!!$('tileSelect').value&&span<homeSpan))
  await p.screenshot({path:'build/plant/node.png'})
  await p.click('#plantAll')
  assert(await p.evaluate(()=>!$('tileSelect').value&&span===homeSpan))
  await p.selectOption('#tileSelect',{index:1},{force:true})
  const archive=await p.evaluate(async()=>{
    const blob=await (await plantAsset('archive')).arrayBuffer()
    return Array.from(new Uint8Array(blob,0,4))
  })
  assert.deepEqual(archive,[80,75,3,4])
  assert.deepEqual(errors,[])
 }finally{await browser.close()}
}
test().catch(err=>{console.error(err);process.exitCode=1})

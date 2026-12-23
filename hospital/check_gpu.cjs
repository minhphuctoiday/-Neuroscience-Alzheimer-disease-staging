// Exercise the production bundle with synthetic accounts and no patient data.
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
;(async()=>{
 const url='http://127.0.0.1:8765/'
 const browser=await chromium.launch({channel:'msedge',headless:true,args:['--disable-webgl']})
 try{
  const page=await browser.newPage({viewport:{width:1440,height:980},reducedMotion:'reduce'})
  page.setDefaultTimeout(8000)
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  const state={user:{name:'Demo',role:'doctor'},patients:[],studies:[],logs:[],users:[],
   settings:{model:'attn_mil',fold:0},counts:{patients:0,total:0,pending:0}}
  const monitor={daily:[],counts:[],analysis:{accepted:0,rejected:0,failed:0},db:{bytes:0,images:0,sessions:1},
   backups:[],free:0,uptime:1,cpu:3,ram:48,gpus:[{name:'Test NVIDIA',load:0,total:4096,used:256,temp:40,watts:null}]}
  await page.route('**/api/**',route=>{
   const path=new URL(route.request().url()).pathname
   if(path==='/api/state')return route.fulfill({json:state})
   if(path==='/api/monitor')return route.fulfill({json:monitor})
   errors.push(path)
   return route.abort()
  })
  await page.goto(url)
  await page.locator('.welcome').waitFor()
  assert.equal(await page.locator('.welcome canvas').count(),0)
  state.user.role='admin'
  await page.reload()
  const scene=page.locator('.welcome canvas')
  const panel=page.locator('.gpuCard')
  assert.match(await panel.innerText(),/Test NVIDIA/)
  assert.match(await panel.innerText(),/0%/)
  assert.match(await panel.innerText(),/—/)
  assert.equal(await panel.locator('progress').count(),2)
  await page.setViewportSize({width:390,height:844})
  await scene.waitFor({state:'hidden'})
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth),0)
  monitor.gpus=[]
  await page.addInitScript(()=>{HTMLCanvasElement.prototype.getContext=()=>null})
  await page.setViewportSize({width:1280,height:920})
  await page.reload()
  assert.match(await panel.innerText(),/Chưa đọc/)
  assert.equal(await scene.count(),0)
  assert.notEqual(await page.locator('.welcome').evaluate(el=>getComputedStyle(el,'::after').backgroundImage),'none')
  assert.deepEqual(errors,[])
  console.log('Static dashboard, mobile, GPU readings and fallbacks OK')
 }finally{await browser.close()}
})()

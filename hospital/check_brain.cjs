// Exercise the production bundle with synthetic accounts and no patient data.
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
;(async()=>{
 const url='http://127.0.0.1:8765/'
 const browser=await chromium.launch({channel:'msedge',headless:true,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']})
 try{
  const page=await browser.newPage({viewport:{width:1440,height:980},reducedMotion:'reduce'})
  page.setDefaultTimeout(8000)
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  const state={user:{name:'Demo',role:'doctor'},patients:[],studies:[],logs:[],users:[],
   settings:{model:'attn_mil',fold:0},counts:{patients:0,total:0,pending:0}}
  const monitor={daily:[],counts:[],screening:{accepted:0,rejected:0,failed:0},db:{bytes:0,images:0,sessions:1},
   backups:[],free:0,uptime:1,cpu:3,ram:48,gpus:[{name:'Test NVIDIA',load:0,total:4096,used:256,temp:40,watts:null}]}
  await page.route('**/api/**',route=>{
   const path=new URL(route.request().url()).pathname
   if(path==='/api/state')return route.fulfill({json:state})
   if(path==='/api/monitor')return route.fulfill({json:monitor})
   errors.push(path)
   return route.abort()
  })
  // Count real draw calls. PNG bytes can vary between compositor captures.
  await page.addInitScript(()=>{
   const gl=WebGL2RenderingContext.prototype
   const draw=gl.drawElements
   window.brainDraws=0
   gl.drawElements=function(...args){
    if(this.canvas.closest('.brainScene'))window.brainDraws++
    return draw.apply(this,args)
   }
  })
  const draws=()=>page.evaluate(()=>window.brainDraws)
  await page.goto(url)
  const scene=page.locator('.brainScene.rendered'), canvas=scene.locator('canvas')
  await scene.waitFor()
  const play=page.getByRole('button',{name:'Xoay mô hình não'})
  await play.waitFor()
  const capture=()=>canvas.screenshot()
  const first=await capture()
  if(process.env.BRAIN_CAPTURE)await page.locator('.welcome').screenshot({path:process.env.BRAIN_CAPTURE})
  const initial=await draws()
  assert(initial>0)
  await page.waitForTimeout(300)
  assert.equal(await draws(),initial,'reduced motion')
  await play.click()
  await page.getByRole('button',{name:'Tạm dừng xoay'}).waitFor()
  await page.waitForFunction(n=>window.brainDraws>n+10,initial)
  assert(!(await capture()).equals(first),'3D rotation')
  const box=await canvas.boundingBox()
  await page.mouse.move(box.x+80,box.y+80)
  await page.mouse.down()
  await page.mouse.move(box.x+150,box.y+80,{steps:4})
  await page.mouse.up()
  await play.waitFor()
  // Wait for the last pointer event to reach the headless GPU compositor.
  await page.waitForTimeout(600)
  const still=await draws()
  await page.waitForTimeout(350)
  assert.equal(await draws(),still,'paused')
  state.user.role='admin'
  await page.reload()
  await scene.waitFor()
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
  console.log('WebGL rotation, pause, reduced motion, drag, mobile, GPU readings and fallbacks OK')
 }finally{await browser.close()}
})()

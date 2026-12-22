// Run on the built localhost app with Playwright and Edge. All API responses are isolated.
const {chromium}=require('playwright')
const fs=require('fs')
const assert=require('node:assert/strict')
;(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true})
 try{
  const page=await browser.newPage({viewport:{width:1440,height:990}})
  page.setDefaultTimeout(5000)
  const url='http://127.0.0.1:8765/'
  const fixture=process.env.READER_FIXTURE
  const result=fixture?JSON.parse(fs.readFileSync(fixture+'/result.json','utf8')):
   {key:'attn_mil',fold:0,score:.7,threshold:.5,positive:true,attention:[.03,.1,.2,.17,.04,.35,.06,.05]}
  const study={id:9,patient:1,stage:0,version:0,note:'',sample:-1,net:0,total:8,created:new Date().toISOString(),result}
  const person={id:1,name:'Hồ sơ thử nghiệm',year:1957,sex:'Nữ'}
  const state={user:{name:'Bác sĩ thử nghiệm',id:1,role:'doctor'},patients:[person],settings:{model:'attn_mil',fold:0},counts:{patients:1,total:1,pending:1},studies:[study]}
  const top=result.attention.map((w,i)=>i).sort((a,b)=>result.attention[b]-result.attention[a]).slice(0,5)
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  await page.route('**/api/**',route=>{
   const req=route.request(),path=new URL(req.url()).pathname
   if(path==='/api/state')return route.fulfill({json:state})
   if(path.startsWith('/api/images/9/')){
    const idx=Number(path.split('/').pop())
    if(idx<0||idx>23)errors.push(path)
    return route.fulfill({path:fixture?fixture+'/'+idx+'.png':'public/logo.png'})
   }
   if(path==='/api/reviews/9'){
    const {note,slices,finish}=req.postDataJSON()
    Object.assign(study,{note,version:study.version+1,stage:finish?2:1,updated:new Date().toISOString(),
     snapshot:{...person,reviewer:state.user.name,slices}})
    return route.fulfill({json:true})
   }
   errors.push(path)
   return route.abort()
  })
  const btn=name=>page.getByRole('button',{name,exact:true})
  const capture=async name=>{if(fixture)await page.screenshot({path:fixture+'/'+name+'.png',fullPage:true})}
  const pages=async()=>{
   await page.evaluate(async()=>{
    await document.fonts.ready
    await Promise.all(Array.from(document.images).map(im=>im.decode()))
    await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)))
   })
   const pdf=await page.pdf({format:'A4',printBackground:true})
   return pdf.toString('latin1').match(/\/Type\s*\/Page\b/g).length
  }
  await page.goto(url)
  await page.locator('.trends').waitFor()
  assert.equal(await page.locator('a[href="#xai"]').count(),0)
  await page.locator('.trends select').selectOption('30')
  assert.equal(await page.locator('.trend i').count(),30)
  await page.locator('.railSwitch').click()
  assert(await page.locator('body.compact').count())
  await page.locator('.railSwitch').click()
  await page.locator('a[href="#history/pending"]').click()
  assert.equal(await page.locator('#view select').inputValue(),'pending')
  await page.keyboard.press('Control+k')
  await page.locator('.quick input').fill('MRI-9')
  await page.keyboard.press('Enter')
  await page.waitForURL('**/#reader/9')
  await page.locator('.bars').waitFor()
  assert.equal(await page.locator('.bars button').count(),8)
  assert.equal(await page.locator('.sliceNav input').inputValue(),String(top[0]))
  await btn('Trình chiếu').click()
  assert(!(await page.locator('aside').isVisible()))
  assert(!(await page.locator('body').innerText()).includes(person.name))
  assert.equal(await page.locator('textarea').count(),0)
  await page.locator('.filmstrip button').first().click()
  await page.waitForFunction(i=>document.querySelector('.sliceNav input').value!==i,String(top[0]))
  await page.keyboard.press('Escape')
  await page.locator('.filmstrip button').first().filter({hasText:'Phát'}).waitFor()
  await page.locator('.bars button').nth(top[0]).click()
  await btn('Kéo so sánh').click()
  await page.locator('.wipeHandle').fill('35')
  await page.locator('.mapTools select').selectOption('2')
  assert.equal(await page.locator('.pan img').last().getAttribute('src'),'/api/images/9/'+(16+top[0]))
  await capture('reader')
  await btn('Dùng 5 lát này cho phiếu').click()
  await page.locator('.chosen').nth(1).getByText('Đặt chính').click()
  const selected=[top[1],top[0],...top.slice(2)]
  await page.locator('textarea').fill('Đã xem lại các lát cắt.')
  await btn('Xem trước phiếu').click()
  await page.locator('.mriReport').waitFor()
  assert.equal(await page.locator('.reportSlice').count(),5)
  await btn('Tiếp tục đọc phim').click()
  await btn('Lưu nháp').click()
  await page.waitForURL('**/#history')
  assert.deepEqual(study.snapshot.slices,selected)
  await page.goto(url+'#reader/9')
  assert.equal(await page.locator('.sliceNav input').inputValue(),String(selected[0]))
  page.once('dialog',d=>d.accept())
  await btn('Hoàn tất').click()
  await page.waitForURL('**/#sheet/9')
  await page.locator('.mrQR').waitFor()
  assert.equal(await page.locator('.reportSlice img').first().getAttribute('src'),'/api/images/9/'+selected[0])
  assert.equal(await pages(),3)
  console.log('A4 five slices: 3 pages')
  await capture('report')
  const mode=page.locator('.reportActions select')
  for(const key of ['codes','summary']){
   await mode.selectOption(key)
   for(const media of ['screen','print'])if(process.env.DECODE_QR){
    await page.emulateMedia({media})
    const png=require('pngjs').PNG.sync.read(await page.locator('.mrQR svg').screenshot())
    const text=require('jsqr')(png.data,png.width,png.height)?.data
    assert(text?.includes('BN-1')&&text.includes('MRI-9')&&!text.includes(person.name))
    assert.equal(text.includes('Mô hình'),key==='summary')
    console.log('QR',key,media,'OK')
    await page.emulateMedia({media:null})
   }
  }
  await mode.selectOption('off')
  assert.equal(await page.locator('.mrQR').count(),0)
  for(const view of ['reader','sheet']){
   await page.setViewportSize({width:390,height:844})
   await page.goto(url+'#'+view+'/9')
   await page.locator(view==='reader'?'.monitor':'.mriReport').waitFor()
   await capture(view+'-mobile')
   assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth),0)
  }
  await page.setViewportSize({width:1440,height:990})
  delete study.snapshot.slices
  await page.reload()
  await page.locator('.mriReport').waitFor()
  assert.equal(await page.locator('.reportSlice img').first().getAttribute('src'),'/api/images/9/0')
  assert.equal(await pages(),1)
  await mode.selectOption('summary')
  assert.equal(await pages(),1)
  console.log('A4 legacy: 1 page with codes or summary')
  study.note='Nhận xét dài. '.repeat(270)
  await page.reload()
  await page.locator('.mriReport').waitFor()
  assert(await pages()>1)
  study.result={key:'xgb',fold:0,score:.3,threshold:.5,positive:false,attention:null}
  await page.goto(url+'#reader/9')
  await page.reload()
  await page.locator('.monitor').waitFor()
  assert.equal(await page.locator('.mapTools,.bars').count(),0)
  state.studies.push({...study,id:10,result:null,sample:0,total:1,snapshot:null})
  await page.goto(url+'#profile/1')
  await page.reload()
  await page.locator('.visit input').first().check()
  await page.locator('.visit input').last().check()
  assert.equal(await page.locator('.pair>div').count(),2)
  await page.goto(url+'#research')
  await page.locator('.metrics select').first().selectOption('xgb')
  await page.locator('.metrics select').last().selectOption('1')
  await page.locator('.metrics summary').click()
  assert.equal(await page.locator('.metrics tbody td').count(),6)
  const tools=page.frameLocator('iframe').locator('#tools select')
  await tools.waitFor()
  assert.equal(await tools.locator('option[value=mri]').count(),0)
  await page.setViewportSize({width:390,height:844})
  for(const [hash,selector] of [['research','.metrics'],['desk','.trend'],['reader/9','.monitor'],['profile/1','.visit']]){
   await page.goto(url+'#'+hash)
   await page.locator(selector).first().waitFor()
   assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth),0,hash)
  }
  assert.deepEqual(errors,[])
  console.log('Reader, preview, save, lock, QR modes, legacy and XGB OK')
 }finally{await browser.close()}
})()

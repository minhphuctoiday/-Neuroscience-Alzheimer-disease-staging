// Run with Playwright against the built localhost app. Intercept every API call.
const {chromium}=require('playwright')
const fs=require('fs')
const assert=require('node:assert/strict')
;(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true})
 try{
  const page=await browser.newPage()
  page.setDefaultTimeout(5000)
  const url='http://127.0.0.1:8765/'
  const state={user:{name:'Demo',id:1,role:'doctor'},patients:[{id:1,name:'Test A'},{id:2,name:'Test B'}],
   settings:{model:'attn_mil',fold:0},counts:{patients:2,total:1,pending:1},
   studies:[{id:9,patient:1,stage:0,version:0,note:'',sample:0,net:0,total:1,created:new Date().toISOString()}]}
  const unexpected=[]
  let saved
  await page.route('**/api/**',route=>{
   const req=route.request()
   const path=new URL(req.url()).pathname
   if(path==='/api/state')return route.fulfill({json:state})
   if(path==='/api/reviews/9'){
    saved=req.postDataJSON()
    Object.assign(state.studies[0],{...saved,version:1,stage:1})
    return route.fulfill({json:true})
   }
   unexpected.push(path)
   return route.abort()
  })
  await page.goto(url+'#create')
  const file=page.locator('input[type=file]')
  const submit=page.locator('button.wide')
  const invalid={name:'wrong.txt',mimeType:'text/plain',buffer:Buffer.from('bad')}
  const valid={name:'valid.jpg',mimeType:'image/jpeg',buffer:fs.readFileSync('../demo_mri/OAS1_0034/OAS1_0034_MR1_mpr-1_100.jpg')}
  await file.setInputFiles(invalid)
  await page.locator('button.error').waitFor()
  assert(await submit.isDisabled())
  await file.setInputFiles(valid)
  assert(await submit.isEnabled())
  await file.setInputFiles(invalid)
  await page.locator('button.error').waitFor()
  assert(await submit.isDisabled())
  assert.equal(await page.locator('.casepic img').count(),0)
  await file.setInputFiles(valid)
  await page.locator('select[aria-label="Bệnh nhân"]').selectOption('2')
  assert(await submit.isDisabled())
  console.log('OK invalid files and patient change clear selection')
  const textarea=page.locator('textarea')
  await page.goto(url+'#reader/9')
  await textarea.fill('Bản tạm thử nghiệm')
  await page.goto(url+'#history')
  await page.locator('table').waitFor()
  await page.goto(url+'#reader/9')
  assert.equal(await textarea.inputValue(),'Bản tạm thử nghiệm')
  page.once('dialog',d=>d.dismiss())
  await page.locator('header button[title="Đăng xuất"]').click()
  assert.equal(await textarea.inputValue(),'Bản tạm thử nghiệm')
  await page.getByRole('button',{name:'Lưu nháp'}).click()
  await page.waitForURL('**/#history')
  assert.equal(saved.note,'Bản tạm thử nghiệm')
  await page.goto(url+'#reader/9')
  await textarea.waitFor()
  assert.equal(await page.locator('[role=status]').count(),0)
  assert.deepEqual(unexpected,[])
  console.log('OK draft navigation, cancelled logout and explicit save')
 }finally{await browser.close()}
})()

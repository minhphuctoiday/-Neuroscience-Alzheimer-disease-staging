const {chromium}=require('playwright'), fs=require('fs')
;(async()=>{
const b=await chromium.launch({channel:'msedge',headless:true})
try{
const p=await b.newPage({viewport:{width:1366,height:850}});p.setDefaultTimeout(4000)
p.on('pageerror',e=>console.log('error',e.message))
const url='http://127.0.0.1:8765/'
await p.goto(url);await p.locator('form').waitFor()
await p.screenshot({path:'private/login.png'})
const [email,password]=fs.readFileSync('private/tai-khoan.txt','utf8').split(/\r?\n/).find(l=>l.startsWith('doctor@')).split(/\s+/)
await p.fill('[name=email]',email);await p.fill('[name=password]',password);await p.locator('form button[type=submit]').click();await p.locator('aside').waitFor()
await p.goto(url+'#research')
const frame=p.frameLocator('iframe')
for(const v of ['compare','train','cv','age','source','past','mri','research']){
await frame.locator('#tools select').selectOption(v);await p.waitForTimeout(120);console.log(v,(await frame.locator('#view').innerText()).slice(0,35))
}
await p.goto(url+'#sheet/6');await p.locator('.paper').waitFor()
await p.pdf({path:'private/print-test.pdf',format:'A4',printBackground:true})
await p.locator('header [title="Đăng xuất"]').click();await p.locator('form').waitFor();console.log('OK')
}finally{await b.close()}
})()

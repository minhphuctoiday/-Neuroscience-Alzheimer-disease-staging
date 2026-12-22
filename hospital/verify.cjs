const {chromium}=require('playwright'), fs=require('fs');
(async()=>{
 const b=await chromium.launch({channel:'msedge',headless:true});
 try{
 for(const role of ['doctor','admin']){
 const p=await b.newPage({viewport:{width:1440,height:960}})
 p.setDefaultTimeout(5000)
 p.on('pageerror',e=>console.log('pageerror',e.message))
 p.on('response',r=>{if(r.status()>=400) console.log(r.status(),r.url())})
 const url='http://127.0.0.1:8765/'
 await p.goto(url,{timeout:10000})
 const [email,password]=fs.readFileSync('private/tai-khoan.txt','utf8').split(/\r?\n/).find(l=>l.startsWith(role+'@')).split(/\s+/)
 await p.fill('[name=email]',email);await p.fill('[name=password]',password);await p.locator('form button[type=submit]').click()
 await p.locator('aside').waitFor()
 const get=async hash=>{await p.goto(url+'#'+hash); await p.waitForTimeout(260);console.log(hash,await p.locator('h1').innerText(),await p.locator('.error').count())}
 await p.screenshot({path:'private/'+role+'.png'})
 if(role==='doctor'){
  for(const page of ['patients','reports','create','history','oasis','xai','research','reader/1'])await get(page)
  await p.screenshot({path:'private/reader.png'})
  await get('create')
  await p.locator('input[type=file]').setInputFiles('private/input.png')
  await p.getByText('Chạy phân tích AI').click()
  await p.locator('.station').waitFor({timeout:85000})
  console.log('result',await p.locator('.reading').innerText(),await p.locator('.pan img').count())
  await p.locator('textarea').fill('Kiểm thử kỹ thuật bằng ảnh tổng hợp, không sử dụng làm kết quả nghiên cứu.')
  p.on('dialog',d=>d.accept())
  await p.locator('.findings .btn').click()
  await p.locator('.paper').waitFor()
  await p.reload();await p.locator('.paper').waitFor()
  console.log('report persisted')
 }else{
  for(const page of ['users','models','access','logs'])await get(page)
  const response=await p.request.get(url+'api/images/1/0'); console.log('Admin image access',response.status())
 }
 await p.locator('header [title="Đăng xuất"]').click();await p.locator('form').waitFor();await p.close()
 }
 }finally{await b.close()}
})()

import React,{useEffect,useRef,useState} from 'react'
import {ArrowRight,Eye,EyeOff,Lock,Mail,ScanLine,ShieldCheck,LoaderCircle,AlertCircle} from 'lucide-react'

const emailKey='hospital.remembered-email'
function savedEmail(){
 try{return localStorage.getItem(emailKey)||''}catch{return ''}
}

export default function Login({signIn,initialError,clearError}){
 const [help,toggleHelp]=useState(false)
 const email=useRef<HTMLInputElement>(null),password=useRef<HTMLInputElement>(null)
 const [saved]=useState(savedEmail),[remember,keep]=useState(!!saved)
 const [visible,reveal]=useState(false),[caps,setCaps]=useState(false)
 const [pending,wait]=useState(false),[error,report]=useState(''),[field,mark]=useState('')
 const [retry,setRetry]=useState({email:'',until:0}),[now,tick]=useState(Date.now)
 const [account,identify]=useState(saved)
 const seconds=Math.max(0,Math.ceil((retry.until-now)/1000))
 const cooldown=seconds>0&&account.trim().toLowerCase()===retry.email
 const message=cooldown?'Bạn đã thử quá nhiều lần. Vui lòng thử lại sau '+seconds+' giây.':error||initialError
 useEffect(()=>{
  if(!retry.until)return
  const timer=setInterval(()=>{
   const current=Date.now()
   tick(current)
   if(current>=retry.until)clearInterval(timer)
  },500)
  return()=>clearInterval(timer)
 },[retry.until])
 function clear(){
  report('');mark('');clearError()
 }
 function checkCaps(e:React.KeyboardEvent<HTMLInputElement>){
  setCaps(e.getModifierState('CapsLock'))
 }
 async function submit(e:React.FormEvent<HTMLFormElement>){
  e.preventDefault()
  if(pending||cooldown)return
  clear()
  const user=email.current!,pass=password.current!
  const normalized=user.value.trim().toLowerCase()
  if(!normalized||!user.validity.valid){
   mark('email');report(normalized?'Kiểm tra lại định dạng email.':'Vui lòng nhập email.');user.focus();return
  }
  if(!pass.value){
   mark('password');report('Vui lòng nhập mật khẩu.');pass.focus();return
  }
  wait(true);reveal(false);setCaps(false)
  try{
   await signIn({email:normalized,password:pass.value})
   try{if(remember)localStorage.setItem(emailKey,normalized);else localStorage.removeItem(emailKey)}catch{}
  }catch(e){
   if(e.retryAfter){
    const current=Date.now()
    tick(current);setRetry({email:normalized,until:current+1000*e.retryAfter})
   }else{
    report(e.message)
    if(e.status===401){
     pass.value=''
     mark('credentials')
     requestAnimationFrame(()=>password.current?.focus())
    }
   }
  }finally{wait(false)}
 }
 return <main className="loginPage">
  <div className="accessPanel">
   <section className="loginArt" aria-label="Giới thiệu hệ thống">
    <div className="researchLabel"><ScanLine/>CHẨN ĐOÁN HÌNH ẢNH</div>
    <div className="brainArt" aria-hidden="true"/>
    <div className="loginIntro"><h2>Phân tích MRI não</h2><p>Hỗ trợ nghiên cứu bệnh Alzheimer qua ảnh cộng hưởng từ và bản đồ giải thích của mô hình AI.</p></div>
   </section>
   <article className="auth">
    <img src="/logo.png?v=uppercase" className="hospitalLogo" alt="BỆNH VIỆN ĐẠI HỌC QUỐC GIA"/>
    <div className="loginHeading"><h1>Đăng nhập</h1><p>Dành cho bác sĩ và quản trị viên.</p></div>
    <form noValidate aria-busy={pending} onSubmit={submit} onInput={clear}>
     <div className="loginField">
      <label htmlFor="loginEmail">Email</label>
      <div className="loginInput"><Mail/><input id="loginEmail" ref={email} type="email" name="email" placeholder="Email tài khoản" defaultValue={saved} onChange={e=>identify(e.target.value)} autoComplete="username" autoCapitalize="none" spellCheck={false} required maxLength={150} disabled={pending} aria-invalid={field==='email'||field==='credentials'} aria-describedby="loginFeedback"/></div>
     </div>
     <div className="loginField">
      <label htmlFor="loginPass">Mật khẩu</label>
      <div className="loginInput"><Lock/><input id="loginPass" ref={password} name="password" type={visible?'text':'password'} placeholder="Nhập mật khẩu" autoComplete="current-password" required maxLength={128} disabled={pending} onKeyDown={checkCaps} onKeyUp={checkCaps} onBlur={()=>setCaps(false)} aria-invalid={field==='password'||field==='credentials'} aria-describedby="loginFeedback"/>
       <button type="button" className="loginEye" aria-label={visible?'Ẩn mật khẩu':'Hiện mật khẩu'} aria-controls="loginPass" onClick={()=>reveal(!visible)} disabled={pending}>{visible?<EyeOff/>:<Eye/>}</button>
      </div>
      {caps&&<small role="status">Caps Lock đang bật.</small>}
     </div>
     <div className="loginOptions">
      <label><input type="checkbox" checked={remember} disabled={pending} onChange={e=>{keep(e.target.checked);if(!e.target.checked)try{localStorage.removeItem(emailKey)}catch{}}}/>Ghi nhớ email</label>
      <button className="loginHelpLink" type="button" aria-controls="loginHelp" aria-expanded={help} onClick={()=>toggleHelp(!help)}>Quên mật khẩu?</button>
     </div>
     <p id="loginHelp" hidden={!help}>Liên hệ quản trị viên để kiểm tra tài khoản hoặc đặt lại mật khẩu. Nếu dùng máy chung, hãy bỏ chọn ghi nhớ email và đăng xuất sau khi làm việc.</p>
     <div id="loginFeedback" role="alert">{message&&<><AlertCircle/>{message}</>}</div>
     <button className="btn loginSubmit" type="submit" disabled={pending||cooldown}>
      {pending?<><LoaderCircle/>Đang đăng nhập…</>:<>Đăng nhập <ArrowRight/></>}
     </button>
    </form>
   </article>
  </div>
  <div className="loginFoot"><ShieldCheck/>Chỉ dùng dữ liệu đã ẩn danh cho mục đích nghiên cứu.</div>
 </main>
}

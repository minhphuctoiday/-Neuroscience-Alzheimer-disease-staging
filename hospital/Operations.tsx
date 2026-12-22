import GpuPanel from './GpuPanel'
import React,{useState,useEffect} from 'react'
import {Activity,Database,ShieldCheck,RotateCw,HardDrive,Clock,Check} from 'lucide-react'

const size=(v:number)=> v>=1073741824?(v/1073741824).toFixed(1)+' GB':(v/1048576).toFixed(2)+' MB'
const ratio=(a,b)=>b?Math.round(100*a/b):0

function Meter({label,value}){
 return <div className="opsMeter"><div><b>{label}</b><strong>{value}%</strong></div><progress max="100" value={value}/></div>
}

export default function Operations({api,backups=false,models}){
 const [data,set]=useState<any>(null),[error,fail]=useState(''),[task,run]=useState('')
 const [verified,select]=useState<any>(null),[message,say]=useState('')
 const [at,stamp]=useState('')
 async function refresh(){
  try{
   const fresh=await api('monitor')
   set(fresh);stamp(new Date().toLocaleTimeString('vi-VN'));fail('')
  }catch(e){fail(e.message);set(null)}
 }
 useEffect(()=>{
  refresh()
  if(backups)return
  const timer=setInterval(()=>{if(!document.hidden)refresh()},15000)
  return()=>clearInterval(timer)
 },[backups])
 async function perform(path,body={}){
  if(task)return
  run(path);fail('');say('')
  try{
   const result=await api(path,body)
   if(path.endsWith('/restore')){
    alert('Đã khôi phục. Bản trước khôi phục '+result.previous+'. Đăng nhập lại bằng tài khoản trong bản đã khôi phục.')
    location.replace(location.pathname)
    return
   }
   if(path.endsWith('/verify'))select({id:path.split('/')[1],...result})
   else{select(null);say('Đã sao lưu · '+result.id)}
   await refresh()
  }catch(e){fail(e.message)}finally{run('')}
 }
 const status=<div className="opsState"><small>{task?'Đang xử lý…':at?'Cập nhật '+at:'Đang kết nối…'}</small>
  <button className="link" disabled={!!task} onClick={refresh}><RotateCw/>Làm mới</button></div>
 const alertBox=error&&<p role="alert" className="opsError">{error}</p>
 if(!data)return <article>{status}{alertBox}</article>
 if(backups)return <>
  <article><div className="head"><h2>Sao lưu dữ liệu</h2>{status}</div>
   <p>Gồm tài khoản, hồ sơ, ca chụp, ảnh, cấu hình và nhật ký. Không gồm phiên đăng nhập, trọng số AI hoặc mã nguồn.</p>
   <div className="opsNotice">Bản sao chứa dữ liệu nhạy cảm, được ký kiểm tra toàn vẹn nhưng không mã hóa. Giữ kín thư mục private/backups và tệp backup.key.</div>
   <button className="btn" disabled={!!task} onClick={()=>perform('backups')}><Database/>Tạo bản sao ngay</button>
   {message&&<p role="status" className="opsGood">{message}</p>}{alertBox}
  </article>
  <article><div className="head"><h2>Bản sao trên máy</h2><b>{data.backups.length} bản</b></div>
   {!data.backups.length&&<p>Chưa có bản sao lưu.</p>}
   {data.backups.map(item=><div className="backupItem" key={item.id}>
    <div><b>{new Date(item.created*1000).toLocaleString('vi-VN')}</b><small>{item.id} · {size(item.size)}</small></div>
    <button className="sec" disabled={!!task} onClick={()=>{select(null);perform('backups/'+item.id+'/verify')}}><ShieldCheck/>Kiểm tra bản sao</button>
   </div>)}
  </article>
  {verified&&<article key={verified.id}><div className="head"><h2>Khôi phục có xác nhận</h2><span className="tag green"><Check/>Đã kiểm tra</span></div>
   <p>{verified.patients} hồ sơ · {verified.studies} ca · {verified.images} ảnh · {verified.users} tài khoản</p>
   <div className="opsDanger">Toàn bộ dữ liệu hiện tại sẽ được thay bằng bản đã chọn. Mọi phiên đăng nhập sẽ hết hiệu lực. Hệ thống tạo bản dự phòng trước khi khôi phục.</div>
   <form className="opsRestore" onSubmit={e=>{
    e.preventDefault()
    if(!confirm('Thay dữ liệu hiện tại bằng bản '+verified.id+' và kết thúc tất cả phiên đăng nhập?'))return
    const payload=Object.fromEntries(new FormData(e.currentTarget))
    e.currentTarget.reset()
    perform('backups/'+verified.id+'/restore',payload)
   }}>
    <label>Nhập mã {verified.id}<input name="confirm" required autoComplete="off" pattern={verified.id}/></label>
    <label>Mật khẩu Admin hiện tại<input type="password" name="password" required autoComplete="current-password"/></label>
    <div className="flex wrap"><button disabled={!!task} type="button" className="sec" onClick={()=>select(null)}>Hủy</button><button disabled={!!task} className="btn restoreBtn">Khôi phục dữ liệu</button></div>
   </form>
  </article>}
 </>
 const peak=Math.max(1,...data.daily.map(v=>v.total))
 const total=data.counts.reduce((n,v)=>n+v.total,0),done=data.counts.reduce((n,v)=>n+v.done,0)
 const sc=data.screening,model=data.four
 return <>
  <div className="opsGrid">
   <article><div className="head"><h2>Ca tiếp nhận trong 7 ngày</h2><b>{data.daily.reduce((a,v)=>a+v.total,0)} ca</b></div>
    <div className="opsBars">{data.daily.map(v=><div key={v.day}><b>{v.total}</b><div style={{height:Math.max(2,108*v.total/peak)}}><span style={{height:ratio(v.done,v.total)+'%'}}/></div><small>{v.day.slice(8)}/{v.day.slice(5,7)}</small></div>)}</div>
    <div className="opsLegend"><span>Đã hoàn tất</span><span>Đang xử lý</span></div>
    <Meter label={'Hoàn tất toàn bộ · '+done+'/'+total} value={ratio(done,total)}/>
   </article>
   <article><div className="head"><h2>Giám sát máy chủ</h2>{status}</div>
    <Meter label="CPU" value={data.cpu}/><Meter label="RAM" value={data.ram}/>
    <GpuPanel devices={data.gpus}/>
    <div className="opsRows">
     <div><span><Database/>PostgreSQL</span><b>{size(data.db.bytes)} · {data.db.images} ảnh</b></div>
     <div><span><HardDrive/>Ổ đĩa trống</span><b>{size(data.free)}</b></div>
     <div><span><Clock/>Thời gian chạy</span><b>{Math.floor(data.uptime/3600)} giờ {Math.floor(data.uptime/60)%60} phút</b></div>
     <div><span><Activity/>API · {data.db.sessions} phiên</span><b>{data.busy?'Đang phân tích':'Sẵn sàng'}</b></div>
    </div>
   </article>
   <article><div className="head"><h2>Hoạt động mô hình</h2><a className="link" href="#models">Cấu hình</a></div>
    <div className="opsRows">{data.counts.map(v=><div key={v.model}><span>{models[v.model]||'Ca mẫu có sẵn'}</span><b>{v.total} ca</b></div>)}</div>
    <div className="opsNotice">Từ khi khởi động · {sc.accepted} lượt phân tích thành công · {sc.rejected} bị từ chối · {sc.failed} lỗi<br/>Lần thành công gần nhất · {sc.last_ms==null?'Chưa có':(sc.last_ms/1000).toFixed(2)+' giây'}</div>
    <small>Bộ lọc MRI · {data.validator?'Có tệp':'Thiếu tệp'} / OASIS · {data.weights?'Có tệp':'Thiếu tệp'}</small>
   </article>
   <article><div className="head"><h2>Nghiên cứu bốn mức</h2><span className="tag blue">{model?.version||'Chưa có'}</span></div>
    {model&&<><p>{model.source} · {model.train} ảnh huấn luyện · {model.test} ảnh kiểm thử</p>
    <div className="opsScores"><div><strong>{(model.accuracy*100).toFixed(2)}%</strong>Accuracy</div><div><strong>{model.macro_f1.toFixed(3)}</strong>Macro-F1</div></div>
    {model.screened&&<p>Qua bộ lọc {model.screened.accepted}/{model.screened.total} ảnh. Phân loại đúng {model.screened.correct}/{model.screened.accepted} ảnh được nhận.</p>}
    <small>Đánh giá theo ảnh. Chưa xác minh tách tập theo bệnh nhân.</small></>}
   </article>
  </div>
  <article className="head opsLink"><div><h2>Sao lưu và khôi phục</h2><small>{data.backups.length?'Bản gần nhất · '+new Date(data.backups[0].created*1000).toLocaleString('vi-VN'):'Chưa có bản sao trên máy'}</small></div><a className="sec" href="#backups">Quản lý bản sao</a></article>
 </>
}

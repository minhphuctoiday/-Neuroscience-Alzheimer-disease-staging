import React,{useEffect,useState} from 'react'
import {Search,ScanLine,ChevronRight} from 'lucide-react'
import data from './data.js'

export function SearchPanel({routes,close}){
 const [query,set]=useState('')
 const matches=routes.filter(([_,label])=>label.toLowerCase().includes(query.trim().toLowerCase())).slice(0,8)
 return <div className="quick" onKeyDown={e=>{if(e.key==='Escape')close()}}>
  <h2>Tìm nhanh</h2>
  <input autoFocus type="search" placeholder="Tên mục, mã ca hoặc tên bệnh nhân" value={query} onChange={e=>set(e.target.value)}
    onKeyDown={e=>{if(e.key==='Enter'&&matches.length){location.hash=matches[0][0];close()}}}/>
  {matches.map(([path,label])=><a key={path} href={'#'+path} onClick={close}><Search/>{label}<ChevronRight/></a>)}
  {!matches.length&&<p>Không có kết quả phù hợp.</p>}
 </div>
}

export function ActivityPanel({studies}){
 const [days,change]=useState(7)
 const months=days===365,now=new Date()
 const bins=Array.from({length:months?12:days},(_,i)=>{
  const start=new Date(now.getFullYear(),now.getMonth()+(months?i-11:0),months?1:now.getDate()+i-days+1)
  const end=new Date(start)
  if(months)end.setMonth(start.getMonth()+1)
  else end.setDate(start.getDate()+1)
  const label=months?(start.getMonth()+1)+'/'+start.getFullYear():start.getDate()+'/'+(start.getMonth()+1)
  return {label,list:studies.filter(s=>new Date(s.created)>=start&&new Date(s.created)<end)}
 })
 const max=Math.max(1,...bins.map(b=>b.list.length)),all=bins.flatMap(b=>b.list)
 const binary=all.filter(s=>typeof s.result?.positive==='boolean'&&s.result.key!=='stage4')
 const pos=binary.filter(s=>s.result.positive).length
 const ratio=binary.length?100*pos/binary.length:0
 return <div className="dash trends">
  <article><div className="head"><h2>Ca tiếp nhận · {all.length}</h2><select aria-label="Khoảng thống kê" value={days} onChange={e=>change(+e.target.value)}>
   <option value={7}>7 ngày</option><option value={30}>30 ngày</option><option value={365}>12 tháng</option>
  </select></div>
  <div className="trend">{bins.map(({label,list},i)=><div key={label} title={label+' · '+list.length+' ca'}>
   <i style={{height:Math.max(2,list.length/max*70)+'%',opacity:list.length?1:.18}}>{list.length>0&&<b>{list.length}</b>}</i>
   <small>{days===7||i%(months?3:6)===0?label:''}</small>
  </div>)}</div></article>
  <article><h2>Dự đoán nhị phân</h2><div className="distribution">
   <div className="ring" style={{background:binary.length?'conic-gradient(#008c95 '+ratio+'%,#87a6c6 0)':'#dfe9ee'}}><b>{binary.length}</b></div>
   <div><p>Nhóm có sa sút · <b>{pos}</b></p><p>Nhóm không sa sút · <b>{binary.length-pos}</b></p></div>
  </div><small>Chỉ tính ca dùng mô hình OASIS trong kỳ.</small></article>
 </div>
}

export function Metrics({names,settings}){
 const [key,choose]=useState(settings.model),[fold,setFold]=useState(-1)
 const model=data[key],t=fold<0?model.pooled:model.folds[fold].test
 const {tp,tn,fp,fn}=t.confusion
 const pct=n=>Number.isFinite(n)?(100*n).toFixed(1)+'%':'—'
 return <article className="metrics">
  <div className="head"><h2>OASIS-1 · {t.n} người kiểm thử</h2>
   <select aria-label="Mô hình đánh giá" value={key} onChange={e=>choose(e.target.value)}>{Object.keys(names).map(k=><option key={k} value={k}>{names[k]}</option>)}</select>
   <select aria-label="Tập đánh giá" value={fold} onChange={e=>setFold(+e.target.value)}><option value={-1}>Gộp 5 fold</option>
   {model.folds.map((_,i)=><option key={i} value={i}>Fold {i}</option>)}</select>
  </div>
  <div className="metricRow">{[['Accuracy',pct(t.accuracy)],['Precision',pct(tp/(tp+fp))],['Recall',pct(t.sensitivity)],['F1-score',pct(t.f1)],['ROC-AUC',t.roc_auc.toFixed(3)]].map(([label,value])=><div key={label}><small>{label}</small><strong>{value}</strong></div>)}</div>
  <details><summary>Đúng {tn+tp} · Sai {fp+fn} — Xem ma trận nhầm lẫn</summary>
   <table><thead><tr><th>Nhãn thực</th><th>Dự đoán âm</th><th>Dự đoán dương</th></tr></thead>
   <tbody><tr><td>Âm</td><td>{tn}</td><td>{fp}</td></tr><tr><td>Dương</td><td>{fn}</td><td>{tp}</td></tr></tbody></table>
  </details>
 </article>
}

export function Progress({job,api}){
 const [seconds,set]=useState(0),[step,update]=useState(0)
 useEffect(()=>{
  const start=performance.now()
  let alive=true,timer
  const tick=setInterval(()=>set(Math.floor((performance.now()-start)/1000)),1000)
  async function poll(){
   try{
    const {phase}=await api('progress/'+job)
    if(alive&&phase)update(phase)
   }catch{/* The upload request is authoritative. */}
   if(alive)timer=setTimeout(poll,650)
  }
  timer=setTimeout(poll,400)
  return()=>{alive=false;clearInterval(tick);clearTimeout(timer)}
 },[job])
 return <article className="pipeline" role="status"><ScanLine/><h2>Đang phân tích MRI · {seconds}s</h2>
  {['Gửi dữ liệu','Đọc và chuẩn hóa ảnh','Kiểm tra MRI · OpenCV + MobileNetV3','Chạy mô hình và tạo kết quả'].map((label,i)=>
   <p key={i} className={i===step?'current':''}>{i<step?'✓ ':i===step?'● ':'○ '}{label}</p>)}
 </article>
}

export function Timeline({list,Photo,model,resultText,when}){
 const [choice,select]=useState<number[]>([])
 return <article><h2>Ca MRI tôi đã tạo</h2>
  {!list.length&&<p>Chưa có ca MRI.</p>}
  {list.length>1&&<small>Chọn hai lần chụp để đối chiếu.</small>}
  {list.map(s=><div className="visit" key={s.id}>
   {list.length>1&&<input type="checkbox" aria-label={'So sánh MRI-'+s.id} checked={choice.includes(s.id)} disabled={choice.length===2&&!choice.includes(s.id)}
    onChange={e=>select(e.target.checked?[...choice,s.id]:choice.filter(i=>i!==s.id))}/>}
   <a href={'#reader/'+s.id}>MRI-{s.id}</a><span>{when(s.created)}</span>
   <b>{model(s)}</b>{s.stage===2&&<a href={'#sheet/'+s.id}>Phiếu kết quả</a>}
  </div>)}
  {choice.length===2&&<><div className="pair">{choice.map(id=><Visit key={id} s={list.find(s=>s.id===id)} {...{Photo,model,resultText,when}}/>)}</div>
  <p>Hai ảnh chưa được căn chỉnh giải phẫu. Không suy ra tiến triển bệnh từ chênh lệch dự đoán.</p></>}
 </article>
}
function Visit({s,Photo,model,resultText,when}){
 const [i,set]=useState(s.snapshot?.slices?.[0]??0)
 return <div><b>MRI-{s.id} · {when(s.created)}</b><Photo s={s} idx={i}/>
  {s.total>1&&<label>Lát {i+1}/{s.total}<input type="range" min={0} max={s.total-1} value={i} onChange={e=>set(+e.target.value)}/></label>}
  <small>{model(s)} · {s.result?.input?.format||'Ảnh'} · {s.total} lát</small><p>{resultText(s)}</p>
 </div>
}

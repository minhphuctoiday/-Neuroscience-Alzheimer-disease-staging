import React,{useEffect,useState} from 'react'
import {Search,ScanLine,ChevronRight} from 'lucide-react'
import data from './metrics3.json'
const labels=['Không sa sút','Rất nhẹ','Nhẹ đến trung bình']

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
 const v3=all.filter(s=>s.result?.version==='cdr3')
 const counts=labels.map((_,i)=>v3.filter(s=>s.result.level===i).length)
 return <div className="dash trends">
  <article><div className="head"><h2>Ca tiếp nhận · {all.length}</h2><select aria-label="Khoảng thống kê" value={days} onChange={e=>change(+e.target.value)}>
   <option value={7}>7 ngày</option><option value={30}>30 ngày</option><option value={365}>12 tháng</option>
  </select></div>
  <div className="trend">{bins.map(({label,list},i)=><div key={label} title={label+' · '+list.length+' ca'}>
   <i style={{height:Math.max(2,list.length/max*70)+'%',opacity:list.length?1:.18}}>{list.length>0&&<b>{list.length}</b>}</i>
   <small>{days===7||i%(months?3:6)===0?label:''}</small>
  </div>)}</div></article>
  <article><h2>Phân tầng CDR · {v3.length} ca V3</h2>
   <div className="cdrBars" aria-hidden="true">{counts.map((n,i)=><i key={i} style={{width:100*n/(v3.length||1)+'%'}}/>)}</div>
   {labels.map((l,i)=><div key={l} className="cdrRow"><i className="cdrDot"/>{l}<b>{counts[i]} ca</b><small>{v3.length?Math.round(100*counts[i]/v3.length)+'%':'—'}</small></div>)}
   <small>Dự đoán trong kỳ · Loại trừ hồ sơ phiên bản trước.</small></article>
 </div>
}

export function Metrics({names,settings}){
 const [key,choose]=useState(settings.model)
 const models={...names,age:'Chỉ dùng tuổi (tham chiếu)'}
 const t=data[key]
 const pct=n=>(100*n).toFixed(1)+'%'
 return <><article><h2>V2 · Attention MIL · Sàng lọc CDR &gt; 0</h2>
 <p>OASIS-1 · 225 người · 5 fold · Ngưỡng riêng theo fold</p>
 <div className="dualBox"><b>Độ nhạy 80,25% · Độ đặc hiệu 68,75%</b>
 <span>Phát hiện 43/58 ca CDR 0,5 và 22/23 ca CDR ≥ 1. Cảnh báo nhầm 45/144 ca CDR 0.</span>
 <small>Kết quả Kaggle theo người. Ứng dụng phân tích từng chuỗi ảnh.</small></div></article>
 <article className="metrics">
  <div className="head"><h2>Result V3 · OASIS-1 · {t.n} người</h2>
   <select aria-label="Mô hình đánh giá" value={key} onChange={e=>choose(e.target.value)}>{Object.keys(models).map(k=><option key={k} value={k}>{models[k]}</option>)}</select>
  </div>
  <p>Dự đoán ngoài mẫu gộp 5 fold, mỗi người tính một lần. App phân tích từng chuỗi riêng.</p>
  <div className="metricRow">{[['Accuracy',pct(t.accuracy)],['Balanced accuracy',pct(t.balanced_accuracy)],['Macro-F1',t.macro_f1.toFixed(3)],['QWK',t.qwk.toFixed(3)],['AUC có sa sút',t.auc_any.toFixed(3)]].map(([label,v])=><div key={label}><small>{label}</small><strong>{v}</strong></div>)}</div>
  <p>Khoảng tin cậy 95% của balanced accuracy · {t.ci.map(pct).join(' – ')}</p>
  <details open><summary>Ma trận nhầm lẫn · Hàng là nhãn thực, cột là dự đoán</summary>
   <div className="scroll"><table><thead><tr><th>Nhãn thực</th>{labels.map(l=><th key={l}>{l}</th>)}<th>Recall</th></tr></thead>
   <tbody>{labels.map((l,i)=><tr key={l}><td>{l}</td>{t.confusion[i].map((n,j)=><td key={j}>{n}</td>)}<td>{pct(t.recall_per_class[i])}</td></tr>)}</tbody></table></div>
  </details>
  <p>Recall nhóm rất nhẹ · {pct(t.recall_per_class[1])}. Kết quả nghiên cứu không xác nhận chẩn đoán Alzheimer.</p>
 </article><article><h2>Đối chiếu mô hình</h2><div className="scroll"><table><thead><tr><th>Mô hình</th><th>Balanced accuracy</th><th>Macro-F1</th><th>QWK</th></tr></thead>
 <tbody>{Object.keys(models).map(k=><tr key={k}><td><button className="link" onClick={()=>choose(k)}>{models[k]}</button></td><td>{pct(data[k].balanced_accuracy)}</td><td>{data[k].macro_f1.toFixed(3)}</td><td>{data[k].qwk.toFixed(3)}</td></tr>)}</tbody></table></div>
 <h2>{models[key]} · Balanced accuracy từng fold</h2><div className="stageScores">{Object.keys(t.folds).map(i=><div key={i}><span>Fold {i}</span><progress value={t.folds[i].balanced_accuracy} max={1}/><b>{pct(t.folds[i].balanced_accuracy)}</b></div>)}</div></article></>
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
  {['Gửi dữ liệu','Đọc và chuẩn hóa ảnh','Kiểm tra chất lượng chuỗi ảnh','Sàng lọc V2 và phân tầng V3'].map((label,i)=>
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

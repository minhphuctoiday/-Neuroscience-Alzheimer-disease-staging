import './gpu.css'
import Login from './Login'
import Operations from './Operations'
import {QRCodeSVG} from 'qrcode.react'
import React,{useState as use,useEffect,createContext,useContext} from 'react'
import {createRoot} from 'react-dom/client'
import {HardDrive,LayoutGrid,Users,ScanLine,History,FileText,Database,PanelLeft,Search,Presentation,ChartColumn,Layers,ShieldCheck,LogOut,Activity,Menu,Plus,Maximize,Clock,Check,ArrowLeft,FileDown,UploadCloud,ArrowRight,CalendarDays,Lock,BookOpen,ChevronRight} from 'lucide-react'
import metrics from './metrics3.json'
const cdr=['Không sa sút','Rất nhẹ','Nhẹ đến trung bình']
import './style.css'
import './studio.css'
import './app.css'
import './clinical.css'
import './cdr.css'
import {SearchPanel,ActivityPanel,Metrics,Progress,Timeline} from './Clinical'

const titles={backups:'Sao lưu và khôi phục',desk:'Tổng quan',patients:'Bệnh nhân',create:'Phân tích MRI',history:'Lịch sử đọc phim',reports:'Báo cáo',reader:'Phòng đọc MRI',sheet:'Phiếu kết quả',profile:'Hồ sơ bệnh nhân',admin:'Tổng quan',users:'Tài khoản',models:'Quản lý mô hình',access:'Phân quyền',logs:'Nhật ký hệ thống',research:'Hiệu suất mô hình'}
const icons={backups:HardDrive,desk:LayoutGrid,patients:Users,create:ScanLine,history:History,reports:FileText,admin:LayoutGrid,users:Users,models:Layers,access:ShieldCheck,logs:Clock,research:ChartColumn}
const names={attn_mil:'Attention MIL',mean_mil:'Mean MIL',attention_ms:'AttentionMS-Net',xgb:'ResNet50 + XGB'}
const modelNames={...names,stage4:'MobileNetV3 · 4 mức (lưu trữ)'}
const hasCam=s=>!['xgb','stage4'].includes(s.result?.key)
const ids=[122,383,557,546,44,38,93,89],levels=['Không sa sút','Rất nhẹ','Nhẹ','Trung bình'],pred=[[0,1,1,1,2,1,3,3],[0,2,1,2,2,2,3,3]],nets=['ResNet50','VGG16']
const fmt=(n:number)=>n.toLocaleString('vi-VN',{maximumSignificantDigits:4})
const when=t=>new Date(t).toLocaleString('vi-VN',{hour:'2-digit',minute:'2-digit',day:'2-digit',month:'2-digit',year:'numeric'})
const roleTitle=u=>u.role==='admin'?'Quản trị viên':'Bác sĩ'
const sign=(p)=>p.name.split(/\s+/).slice(-2).map(x=>x[0]).join('').toUpperCase()
const C=createContext<any>(null),ctx=()=>useContext(C)
function Tag({s}){return <span className={'tag '+['amber','blue','green'][s]}>{['Chờ đọc','Bản nháp','Hoàn tất'][s]}</span>}
function Who({p}){return <span className="who"><span className={'av a'+p.id%5}>{sign(p)}</span><span><b>{p.name}</b><small>BN-{p.id}</small></span></span>}
const Logo=()=> <img className="hospitalLogo" src="/logo.png?v=uppercase" alt="BỆNH VIỆN ĐẠI HỌC QUỐC GIA"/>
const Back=({to})=><a className="link" href={'#'+to}><ArrowLeft/>{titles[to]}</a>
const Note=({children})=><div className="hint">{children}</div>
const Table=({cols,rows})=><div className="scroll"><table><thead><tr>{cols.map((h,i)=><th key={i}>{h}</th>)}</tr></thead><tbody>{rows.map((r,i)=><tr key={i}>{r.map((v,j)=><td key={j}>{v}</td>)}</tr>)}</tbody></table>{!rows.length&&<p className="p-5 text-center">Chưa có dữ liệu phù hợp.</p>}</div>
function Photo({s,col=0,idx=0}){
 if(s.result)return <img src={'/api/images/'+s.id+'/'+(s.total*col+idx)} alt="Ảnh MRI"/>
 const x=[11,278,545,812,1080][col?col+2*s.net:0],y=[86,369,653,936,1220,1503,1787,2070][s.sample]
 return <svg className="scan" viewBox={x+' '+y+' 243 243'} overflow="hidden"><image href="/grid.png" width="1333" height="2325"/></svg>
}
const ViewImg=({s,idx=0})=><div className="miniFilm"><Photo s={s} idx={idx}/>{hasCam(s)&&<Photo s={s} idx={idx} col={1}/>}</div>
async function api(path,body?:any){
 let res:Response
 try{res=await fetch('/api/'+path,{method:body?'POST':'GET',headers:{'X-BV':'1',...(body instanceof FormData?{}:{'Content-Type':'application/json'})},body:body instanceof FormData?body:JSON.stringify(body)})}
 catch{throw new Error('Không kết nối được máy chủ. Hãy kiểm tra ứng dụng localhost rồi thử lại.')}
 if(!res.ok){let msg=(await res.json().catch(()=>({}))).detail;throw Object.assign(new Error(typeof msg==='string'?msg:'Không thể xử lý. Kiểm tra dữ liệu và kết nối máy chủ.'),{status:res.status,retryAfter:Number(res.headers.get('Retry-After'))})}
 return res.json()
}
function App(){
 const [compact,collapse]=use(false),[job,setJob]=use('')
 const drafts=React.useRef(new Map<number,{note:string,net:number,slices:number[],version:number}>()).current
 useEffect(()=>{
  const warn=(e:BeforeUnloadEvent)=>{if(drafts.size){e.preventDefault();e.returnValue=true}}
  window.addEventListener('beforeunload',warn)
  return()=>window.removeEventListener('beforeunload',warn)
 },[drafts])
 const [d,set]=use<any>(),[hash,route]=use(location.hash),[error,err]=use(''),[busy,wait]=use<false|'analyzing'|'working'>(false),[menu,show]=use(false),[dialog,dialogSet]=use<any>(null)
 useEffect(()=>{api('state').then(set).catch(e=>{set(null);if(e.message!=='Vui lòng đăng nhập.')err(e.message)})
 const nav=()=>{route(location.hash);show(false);err('');dialogSet(null);scrollTo(0,0)}
 window.addEventListener('hashchange',nav);return()=>window.removeEventListener('hashchange',nav)},[])
 async function send(path,body,after?:any){
 if(busy)return
 if(path==='logout'&&drafts.size&&!confirm('Bạn còn nhận xét chưa lưu. Đăng xuất sẽ xóa các bản tạm. Tiếp tục?'))return
 if(path==='studies'&&body instanceof FormData&&body.has('files')){
  const id=crypto.randomUUID()
  body.set('job',id);setJob(id)
 }
 wait(path==='studies' && body instanceof FormData && body.has('files') ? 'analyzing' : 'working');err('')
 try{const x=await api(path,body)
 if(path==='logout'){drafts.clear();set(null);location.hash='';return}
 set(await api('state'));dialogSet(null);if(after)after(x)
 }catch(e){if(e.message==='Vui lòng đăng nhập.'){drafts.clear();set(null)};err(e.message)}finally{wait(false)}
 }
 const [key,num]=hash.slice(1).split('/'),admin=d?.user.role==='admin',main=admin?['admin','users','models','access','backups','logs',...(d.settings.viewpatients?['patients']:[])]:['desk','patients','create','history','reports'],more=['research']
 const active=[...main,...more,...(!admin?['reader','profile','sheet']:[])].includes(key)?key:main[0]
 React.useLayoutEffect(()=>{document.body.className=(active==='reader'&&d?'dark ':'')+(compact&&d?'compact ':'')+(menu?'open ':'')+(!d?'login':'')},[active,menu,d,compact])
 const navItems=all=>all.map(k=>{const I=icons[k];return <a key={k} title={titles[k]} href={'#'+k} onClick={()=>show(false)} className={'nav '+(k===active?'on':'')}><I/>{titles[k]}</a>})
 const page={backups:BackupPage,desk:Desk,admin:Admin,patients:Patients,profile:Profile,create:Create,history:Queue,reports:Queue,reader:Reader,sheet:Sheet,research:Research,users:Accounts,models:Models,logs:Logs,access:Access}[active]
 const Page=page,u=d?.user
 function search(){
  if(!d||busy||dialog||document.querySelector('.presenting'))return
  show(false)
  const routes=[...main,...more].map(k=>[k,titles[k]])
  if(!admin){
   for(const s of d.studies)routes.push(['reader/'+s.id,'MRI-'+s.id+' · '+d.patients.find(p=>p.id===s.patient)?.name])
   for(const p of d.patients)routes.push(['profile/'+p.id,'BN-'+p.id+' · '+p.name])
  }
  dialogSet(<SearchPanel routes={routes} close={()=>dialogSet(null)}/>)
 }
 useEffect(()=>{
  function open(e:KeyboardEvent){
   if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'&&d){e.preventDefault();search()}
  }
  window.addEventListener('keydown',open)
  return()=>window.removeEventListener('keydown',open)
 },[d,busy,dialog])
 return <C.Provider value={{d,active,id:Number(num),send,dialogSet,err,busy,admin,drafts}}>
 {d===undefined?<div className="p-10">Đang kết nối…</div>:!d?<Login initialError={error} clearError={()=>err('')} signIn={async credentials=>{
   await api('login',credentials)
   const next=await api('state')
   set(next);err('');dialogSet(null)
 }}/>:
 <><div className="shade" onClick={()=>show(false)}/><aside id="side"><Logo/><nav><label>{admin?'Quản trị':'Không gian bác sĩ'}</label>{navItems(main)}<label>Nghiên cứu</label>{navItems(more)}</nav><div className="spacer"/>
 <button className="nav" onClick={()=>{show(false);dialogSet(<Help/>)}}><BookOpen/>Hướng dẫn</button><div className="identity flex"><span className="av">{sign(u)}</span><div><b>{u.name}</b><br/><small>{roleTitle(u)}</small></div><button className="icon" title="Đăng xuất" onClick={()=>send('logout',{})}><LogOut/></button></div></aside>
 <main><header><button className="icon railSwitch" aria-label="Thu gọn menu" aria-pressed={compact} onClick={()=>collapse(!compact)}><PanelLeft/></button><button id="menu" aria-label="Menu" className="icon" onClick={()=>show(true)}><Menu/></button><h1>{titles[active]}</h1><button className="quickTrigger" onClick={search} aria-label="Tìm nhanh"><Search/><span>Tìm nhanh　 Ctrl K</span></button><button className="icon hideSmall" title="Toàn màn hình" onClick={()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()}><Maximize/></button><button className="icon" title="Đăng xuất" onClick={()=>send('logout',{})}><LogOut/></button></header>
 <div id="view"><div className="stack"><Page key={hash}/></div><div className="bottom">BỆNH VIỆN ĐẠI HỌC QUỐC GIA · Bản nghiên cứu trên localhost · Không sử dụng để chẩn đoán</div></div></main></>}
 {dialog&&d&&<div className="veil"><article className="pop"><button type="button" className="exit" aria-label="Đóng" onClick={()=>dialogSet(null)}>×</button>{dialog}</article></div>}
 {busy&&<div className="veil">{busy==='analyzing'?<Progress job={job} api={api}/>:<article role="status">Đang xử lý…</article>}</div>}{d&&error&&<button className="error" onClick={()=>err('')}>{error} ×</button>}</C.Provider>
}
function Help(){return <><h2>Hướng dẫn sử dụng</h2><p>Bác sĩ chỉ đọc phim và lập phiếu cho ca do mình tạo. Chọn bệnh nhân, mở Phân tích MRI và chọn một bộ lát cắt của cùng một lần chụp. Ảnh từ máy được gửi tới FastAPI trên localhost. V2 sàng lọc CDR &gt; 0 và V3 phân tầng độc lập trên cùng chuỗi. Đọc cả hai kết quả, đặc biệt khi chúng khác nhau. Bác sĩ cần xác nhận đầu vào là MRI não. Bản đồ nhiệt ước lượng vùng ảnh hưởng tới dự đoán, không xác định tổn thương.</p><p>Trong phòng đọc, dùng phím ← → để đổi lát, kéo vạch để so sánh ảnh và chọn tối đa 5 lát cho phiếu. Lát đầu là ảnh chính. Bản tạm được giữ khi chuyển màn hình trong cùng tab. Lưu nháp trước khi đóng tab hoặc đăng xuất. Hoàn tất sẽ khóa phiếu. Quản trị viên quản lý tài khoản, mô hình và quyền xem hồ sơ cơ bản.</p></>}
function Cards({items,links=[]}){return <div className="kpis">{items.map(([I,t,n,l],i)=><article className="kpi" key={t}>{links[i]&&<a className="kpiLink" aria-label={t} href={links[i]}/>}<div className={'tile t'+i}><I/></div><span className="label">{t}</span><strong>{n}</strong><small>{l}</small></article>)}</div>}
function Desk(){
 const {d,dialogSet}=ctx(),c=d.counts,s=d.studies.find(v=>v.stage<2)||d.studies[0]
 return <><div className="hero welcome"><div className="intro"><div className="eyebrow"><CalendarDays/>{new Date().toLocaleDateString('vi-VN',{dateStyle:'full'})}</div><h2>Xin chào, bác sĩ {d.user.name.split(' ').pop()}</h2><p>MRI não · Sàng lọc V2 và phân tầng V3<br/>Có <b>{c.pending} ca MRI</b> cần xem lại hoặc hoàn tất báo cáo.</p>
 <div className="flex wrap"><a href="#create" className="btn"><Plus/>Phân tích MRI</a><button className="sec" onClick={()=>dialogSet(<PatientForm/>)}><Users/>Thêm bệnh nhân</button></div></div></div>
 <Cards links={['#patients','#history','#history/pending','#reports']} items={[[Users,'Bệnh nhân',c.patients,'Tổng số hồ sơ'],[ScanLine,'Ca MRI',c.total,'Đã tiếp nhận'],[Clock,'Cần xử lý',c.pending,'Chờ đọc hoặc bản nháp'],[Check,'Đã hoàn tất',c.total-c.pending,'Báo cáo có thể in']]}/>
 <ActivityPanel studies={d.studies}/><div className="dash"><article><div className="head"><h2>Ca MRI của tôi</h2><a href="#history" className="link">Xem tất cả <ArrowRight/></a></div><StudyTable list={[...d.studies].sort((a,b)=>Number(a.stage===2)-Number(b.stage===2)).slice(0,5)}/></article>
 {s&&<article className="featured"><div className="head"><h2>{s.stage===2?'Vừa hoàn tất':'Tiếp tục đọc phim'}</h2><Tag s={s.stage}/></div><Who p={d.patients.find(p=>p.id===s.patient)}/><ViewImg s={s}/><div className="caption">{s.result?modelNames[s.result.key]:'Ảnh mẫu · MRI gốc và Grad-CAM'}</div><a href={'#reader/'+s.id} className="wide sec"><ScanLine/>Mở phòng đọc</a></article>}</div></>
}
function StudyTable({list}){
 const {d}=ctx()
 return <Table cols={['Bệnh nhân','Tiếp nhận','Trạng thái','']} rows={list.map(s=>{const href='#'+(s.stage===2?'sheet':'reader')+'/'+s.id;return [<a href={href}><Who p={d.patients.find(p=>p.id===s.patient)}/></a>,<><b>MRI-{s.id}</b><small className="block">{when(s.created)}</small><span className="cdrStudy">{s.result?.version==='cdr3'?(screened(s.result)?'V2 '+binaryLabel(s.result.screening)+(s.result.agreement?' · ':' · Cần xem lại · ')+'V3 ':'')+cdrCode[s.result.level]+' · '+resultText(s):s.result?'Hồ sơ cũ':'Ca mẫu'}</span></>,<Tag s={s.stage}/>,<a href={href} aria-label="Mở ca"><ChevronRight/></a>]})}/>
}
function Queue(){
 const {active,d}=ctx(),[q,Q]=use(''),[filter,F]=use(active==='reports'?'2':location.hash==='#history/pending'?'pending':'')
 return <article><div className="head"><input className="search" placeholder="Tên bệnh nhân hoặc mã ca" value={q} onChange={e=>Q(e.target.value)}/>{active!=='reports'&&<select value={filter} onChange={e=>F(e.target.value)}><option value="">Tất cả</option><option value="pending">Cần xử lý</option><option value="0">Chờ đọc</option><option value="1">Bản nháp</option><option value="2">Hoàn tất</option></select>}</div>
 <StudyTable list={d.studies.filter(s=>(filter===''||s.stage==filter||filter==='pending'&&s.stage<2)&&('MRI-'+s.id+' '+d.patients.find(a=>a.id===s.patient)?.name).toLowerCase().includes(q.toLowerCase()))}/></article>
}
function PatientForm({p=null}:any){
 const {send}=ctx()
 return <form onSubmit={e=>{e.preventDefault();send('patients/'+(p?.id||0),Object.fromEntries(new FormData(e.currentTarget)),n=>location.hash='profile/'+n)}}><h2>{p?'Sửa hồ sơ':'Thêm bệnh nhân'}</h2><small>Dùng mã giả danh, không nhập thông tin nhận dạng thật.</small><label>Tên hiển thị<input name="name" required maxLength={90} defaultValue={p?.name}/></label><label>Năm sinh<input name="year" required min={1900} max={new Date().getFullYear()} type="number" defaultValue={p?.year}/></label><label>Giới tính<select name="sex" defaultValue={p?.sex}><option>Nam</option><option>Nữ</option><option>Khác</option></select></label><label>Ghi chú<textarea name="note" maxLength={2000} defaultValue={p?.note}/></label><button className="btn">Lưu hồ sơ</button></form>
}
function Patients(){
 const {d,dialogSet,admin}=ctx(),[q,Q]=use('')
 return <article><div className="head"><input className="search" type="search" placeholder="Tìm theo tên hoặc mã hồ sơ" value={q} onChange={e=>Q(e.target.value)}/>{!admin&&<button className="btn" onClick={()=>dialogSet(<PatientForm/>)}><Plus/>Thêm bệnh nhân</button>}</div>
 <Table cols={['Hồ sơ','Giới tính','Năm sinh','']} rows={d.patients.filter(p=>('BN-'+p.id+' '+p.name).toLowerCase().includes(q.toLowerCase())).map(p=>[<Who p={p}/>,p.sex,p.year,admin?'Chỉ xem':<a className="link" href={'#profile/'+p.id}>Xem hồ sơ <ChevronRight/></a>])}/></article>
}
function Profile(){
 const {d,id,dialogSet}=ctx(),p=d.patients.find(p=>p.id===id)
 if(!p)return <Back to="patients"/>
 return <><Back to="patients"/><article><div className="head"><Who p={p}/><div className="flex wrap"><button className="sec" onClick={()=>dialogSet(<PatientForm p={p}/>)}>Chỉnh sửa</button><a className="btn" href={'#create/'+id}>Phân tích MRI</a></div></div><p>{p.sex} · {p.year}</p><p>{p.note}</p></article><Timeline list={d.studies.filter(s=>s.patient===id)} Photo={Photo} model={s=>s.result?modelNames[s.result.key]+(s.result.version==='cdr3'?' · V3':' · Cũ')+(s.result.fold!=null?' · Fold '+s.result.fold:''):nets[s.net]+' · Mẫu'} {...{when,resultText}}/></>
}
function ModelsInput({m,M,f,F}){return <div className="flex wrap"><select aria-label="Mô hình" value={m} onChange={e=>M(e.target.value)}>{Object.keys(names).map(k=><option key={k} value={k}>{names[k]}</option>)}</select><select aria-label="Fold" value={f} onChange={e=>F(+e.target.value)}>{[0,1,2,3,4].map(i=><option key={i} value={i}>Fold {i}</option>)}</select></div>}
const cdrCode=['CDR 0','CDR 0,5','CDR ≥ 1']
function CdrIntro(){
 return <section className="cdrIntro">
  <div><div className="cdrKicker">OASIS-1 · V2 + V3</div><h2>Sàng lọc và phân tầng CDR</h2><p>Nghiên cứu chẩn đoán sớm Alzheimer từ MRI não</p></div>
  <div className="cdrLegend">{cdr.map((l,i)=><div key={l}><b>{cdrCode[i]}</b>{l}</div>)}</div>
 </section>
}
function StudyModel({m,M,f}){
 const explanation={attn_mil:'Attention theo lát · Grad-CAM',mean_mil:'Gộp trung bình · Grad-CAM',attention_ms:'Đa tỉ lệ · Grad-CAM',xgb:'Đặc trưng ResNet50 · Không bản đồ nhiệt'}
 return <>
  <div className="modelChoices" role="group" aria-label="Chọn mô hình">{Object.keys(names).map(k=>
   <button key={k} aria-pressed={k===m} onClick={()=>M(k)}><b>{names[k]}</b><small>{explanation[k]}</small></button>)}</div>
  <div className="cdrMeta"><span>V3 · Fold {f}</span>Thiết bị tự động · Ưu tiên GPU</div>
 </>
}
const screened=r=>r?.screening?.version==='v2'
const binaryLabel=v=>v.positive?'CDR > 0':'CDR 0'
const agreementText=r=>r.agreement?'Đồng thuận về nhóm CDR 0 hoặc CDR > 0':'Hai nhánh khác nhau · Bác sĩ cần xem lại'
function Screening({r}){
 if(!screened(r))return null
 const v=r.screening
 return <section className={'dualBox'+(r.agreement?'':' reviewPair')}>
  <b>V2 · Sàng lọc sớm · {binaryLabel(v)}</b>
  <span>{names[v.key]} · Fold {v.fold} · CPU</span>
  <span>Điểm {percent(v.score)} {v.positive?'≥':'<'} ngưỡng {percent(v.threshold)}</span>
  <small>Điểm mô hình, không phải nguy cơ mắc Alzheimer.</small>
  <strong>{agreementText(r)}</strong>
 </section>
}
function StageScores({r}){
 return <div className="stageScores">{(r.version==='cdr3'?cdr:levels).map((label,i)=><div key={label} className={i===r.level?'winning':''}><span>{r.version==='cdr3'&&cdrCode[i]+' · '}{label}</span><progress aria-label={label} value={r.scores[i]} max={1}/><b>{percent(r.scores[i])}</b></div>)}<small>{r.version==='cdr3'?'Xác suất theo chuỗi ảnh. Chọn nhóm có giá trị cao nhất.':'Điểm mô hình trên một lát cắt, chưa hiệu chuẩn thành nguy cơ bệnh.'}</small></div>
}
function sourceLabel(r){
 const src=r.input
 return src?src.format+(src.first?' · Lát '+src.first+'–'+(src.first+src.count-1)+' trên '+src.depth:''):''
}
function kind(file){
 const name=file?.name.toLowerCase()||''
 if(name.endsWith('.nii')||name.endsWith('.nii.gz'))return 'NIfTI'
 if(name.endsWith('.dcm')||name.endsWith('.dicom'))return 'DICOM'
 return ['image/jpeg','image/png'].includes(file?.type)?'Ảnh':''
}
function Create(){
 const [start,A]=use(''),[count,C]=use('')
 const {d,id,send,err}=ctx(),[pid,P]=use(d.patients.find(p=>p.id===id)?.id??(id?0:d.patients[0]?.id)),[files,set]=use<File[]>([]),[m,M]=use(d.settings.model),f=d.settings.fold,[src,preview]=use('')
 const format=kind(files[0]),volume=format==='NIfTI'
 useEffect(()=>{if(format==='Ảnh'){const url=URL.createObjectURL(files[0]);preview(url);return()=>URL.revokeObjectURL(url)}},[files])
 function clearSelection(){A('');C('');set([]);preview('');err('')}
 function choose(list){
  const a=Array.from<File>(list)
  clearSelection()
  if(!a.length)return
  if(a.length>128||a.reduce((n,x)=>n+x.size,0)>99*1024**2||a.some(x=>!kind(x)||kind(x)!==kind(a[0])))return err('Chọn cùng định dạng JPG/PNG, DICOM hoặc NIfTI. Tối đa 128 tệp và 99 MB.')
  if(kind(a[0])==='NIfTI'&&a.length!==1)return err('Chỉ chọn một thể tích NIfTI.')
  set(a)
 }
 const ready=!!pid&&(!volume||((!start||(+start>=1&&+start<=2048&&Number.isInteger(+start)))&&(!count||(+count>=1&&+count<=128&&Number.isInteger(+count)))))&&(files.length>0)
 function submit(){if(!ready)return;const form=new FormData();form.set('patient',pid);form.set('model',m);if(volume){form.set('start',start||'0');form.set('count',count||'0')};form.set('fold',String(f));files.forEach(x=>form.append('files',x));send('studies',form,n=>location.hash='reader/'+n)}
 return <><CdrIntro/><article><div className="flex wrap"><h2>1. Chọn hồ sơ</h2><select aria-label="Bệnh nhân" value={pid||''} onChange={e=>{clearSelection();P(+e.target.value)}}>{!pid&&<option value="">Chọn hồ sơ</option>}{d.patients.map(p=><option key={p.id} value={p.id}>BN-{p.id} · {p.name}</option>)}</select><a className="link" href="#patients">Quản lý hồ sơ</a></div></article>
 <div className="two"><article><h2>2. Chuẩn bị ảnh MRI</h2><p className="my-3">Chọn các lát cắt liên tiếp cùng kích thước, cùng hướng và cùng một lần chụp đã loại bỏ thông tin nhận dạng.</p>
 <label className="upload cursor-pointer" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();choose(e.dataTransfer.files)}}><UploadCloud/><b>Chọn hoặc thả ảnh MRI vào đây</b><small>JPG, PNG, DICOM (.dcm) hoặc NIfTI (.nii, .nii.gz) · tối đa 99 MB</small><input type="file" hidden multiple accept="image/png,image/jpeg,.dcm,.dicom,.nii,.nii.gz" onChange={e=>{choose(e.target.files);e.target.value=''}}/></label>
<div className="casepic my-4">{files.length?(format==='Ảnh'?(src&&<img src={src} alt="Ảnh đầu tiên"/>):<div className="volumeInfo"><Layers/><b>{format} · {files.length} tệp</b><span>Xem các lát trong phòng đọc sau khi phân tích.</span></div>):<span className="text-white">Chưa có ảnh xem trước</span>}</div>
 {files.length?<><details className="my-3"><summary>Danh sách {files.length} ảnh đã chọn</summary><ol className="max-h-48 overflow-auto">{files.map((file,i)=><li key={i}>{i+1}. {file.name}</li>)}</ol></details><button className="link" onClick={clearSelection}>Bỏ bộ ảnh</button>

 {volume&&<><div className="volumeControls"><label>Lát bắt đầu<input aria-label="Lát bắt đầu" type="number" min="1" max="2048" placeholder="Giữa thể tích" value={start} onChange={e=>A(e.target.value)}/></label><label>Số lát<input aria-label="Số lát" type="number" min="1" max="128" placeholder="Tối đa 15" value={count} onChange={e=>C(e.target.value)}/></label></div><small>Lát ngang từ 1 sau khi quy về RAS. Để trống để lấy vùng giữa. Chỉ NIfTI-1 3D.</small></>}
 {format==='DICOM'&&<p className="my-3">DICOM MR đơn khung, không nén. Các lát được sắp theo tọa độ. Dùng ảnh đã ẩn danh.</p>}
 </>:null}</article>
 <article><h2>3. Phân tích song song</h2>
 <div className="dualBox"><b>V2 · Sàng lọc sớm</b><span>Attention MIL · Fold {d.settings.screen_fold} · CPU</span><small>Phân biệt CDR 0 và CDR &gt; 0</small></div>
 <h3>V3 · Chọn mô hình phân tầng</h3>
 <StudyModel {...{m,M,f}}/>
 <button className="btn wide disabled:opacity-50 disabled:cursor-not-allowed" disabled={!ready} onClick={submit}><ScanLine/>{files.length?'Phân tích MRI · V2 + V3':!pid?'Chưa chọn hồ sơ':'Chưa chọn ảnh'}</button></article></div>
 <Note>Chỉ tải MRI não của cùng một lần chụp. Hệ thống kiểm tra chất lượng kỹ thuật, không xác minh loại ảnh. Một lát đơn lẻ không đại diện cho toàn bộ lần chụp.</Note></>
}
const resultText=s=>s.result?.version==='cdr3'?cdr[s.result.level]:s.result?.key==='stage4'?levels[s.result.level]:s.result?(s.result.positive?'Nhóm có sa sút trí tuệ':'Nhóm không sa sút trí tuệ'):levels[pred[s.net][s.sample]]
function weightsFor(s):number[]|null{
 const values=s?.result?.attention
 if(!Array.isArray(values)||values.length!==s.total||!values.every(x=>Number.isFinite(x)&&x>=0))return null
 return Math.abs(values.reduce((a,b)=>a+b,0)-1)<0.001?values:null
}
const percent=(v:number)=>v.toLocaleString('vi-VN',{style:'percent',maximumFractionDigits:2})
const rankSlices=(w:number[])=>w.map((_,i)=>i).sort((a,b)=>w[b]-w[a]||a-b).slice(0,5)
function SliceChart({weights,current,go}){
 const max=Math.max(...weights)
 return <div className="sliceChart">
  <div className="sliceLine"><b>Attention theo lát cắt</b><span>Lát {current+1} · {percent(weights[current])}</span></div>
  <div className="bars" role="group" aria-label="Trọng số Attention">{weights.map((w,i)=>
   <button key={i} aria-pressed={i===current} title={'Lát '+(i+1)+' · '+percent(w)} onPointerEnter={e=>{if(e.pointerType==='mouse'&&!e.buttons&&e.shiftKey)go(i)}} onClick={()=>go(i)}><span style={{height:Math.max(4,w/max*100)+'%'}}/></button>)}</div>
  <div className="sliceLine"><small>1</small><small>Chọn cột để xem ảnh</small><small>{weights.length}</small></div>
  <small>Giữ Shift và rê chuột để xem lát. Chiều cao cột theo trọng số tương đối. Attention không phải xác suất bệnh hay mức độ tổn thương.</small>
 </div>
}
function Reader(){
 const {d,id,send,drafts}=ctx(),v=d.studies.find(s=>s.id===id)
 const temp=v?.stage!==2?drafts.get(id):undefined
 const weights=weightsFor(v),top=weights?rankSlices(weights):[]
 const initial:number[]=v?.snapshot?.slices??[v?.stage===0&&top.length?top[0]:0]
 const [slices,pick]=use<number[]>(temp?.slices??initial)
 const [net,N]=use(temp?.net??v?.net),[note,T]=use(temp?.note??v?.note??''),[idx,I]=use(slices[0])
 const [zoom,Z]=use(100),[light,L]=use(100),[opacity,O]=use(100),[col,B]=use(1)
 const [playing,play]=use(false),[present,presentMode]=use(false),[contrast,adjust]=use(100)
 const [wipe,W]=use(false),[split,move]=use(50),[preview,showPreview]=use(false)
 useEffect(()=>{
  if(!playing||!v||preview)return
  const timer=setInterval(()=>I(i=>(i+1)%v.total),550)
  return()=>clearInterval(timer)
 },[playing,v,preview])
 useEffect(()=>{
  function keys(e:KeyboardEvent){
   if(e.key==='Escape'){presentMode(false);play(false)}
   if(!v||preview||e.altKey||e.ctrlKey||e.metaKey||e.target instanceof HTMLElement&&e.target.closest('input,textarea,select,[contenteditable]'))return
   if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
    e.preventDefault()
    play(false);I(i=>Math.min(v.total-1,Math.max(0,i+(e.key==='ArrowLeft'?-1:1))))
   }
  }
  window.addEventListener('keydown',keys)
  return()=>window.removeEventListener('keydown',keys)
 },[v,preview])
 if(!v)return <Back to="history"/>
 const s={...v,net},r=s.result,cam=hasCam(s),done=s.stage===2
 const patient=d.patients.find(p=>p.id===s.patient)
 function edit(text,model,chosen=slices){
  if(done)return
  T(text);N(model);pick(chosen)
  if(text===v.note&&model===v.net&&chosen.join()===initial.join())drafts.delete(id)
  else drafts.set(id,{note:text,net:model,slices:chosen,version:temp?.version??v.version})
 }
 const save=finish=>send('reviews/'+id,{net,note,slices,finish,version:temp?.version??v.version},()=>{
  drafts.delete(id)
  location.hash=finish?'sheet/'+id:'history'
 })
 if(preview)return <><div className="head actions"><button className="sec" onClick={()=>showPreview(false)}><ArrowLeft/>Tiếp tục đọc phim</button><b>Xem trước · Chưa khóa phiếu</b></div>
  <Report s={{...s,note,snapshot:{...patient,reviewer:d.user.name,slices}}} mode="off" draft/></>
 const slider=(t,n,set,min=0,max=100)=><label>{t}<input type="range" min={min} max={max} value={n} onChange={e=>set(+e.target.value)}/>{n}%</label>
 const map=col===1?'Grad-CAM':'Grad-CAM++'
 const pane=overlay=><div className="pane"><div className="canvas">
  <div className="pan relative" key={idx} style={{width:zoom+'%'}}>
   <div style={{filter:'brightness('+light+'%) contrast('+contrast+'%)'}}>
    <Photo s={s} idx={idx}/>
    {overlay&&<div key={col} className="absolute inset-0" style={{opacity:opacity/100,clipPath:wipe?'inset(0 0 0 '+split+'%)':'none'}}><Photo s={s} idx={idx} col={col}/></div>}
   </div>
   {wipe&&<><div className="wipeMark" style={{left:split+'%'}}/><input className="wipeHandle" aria-label="Vạch so sánh" type="range" value={split} onChange={e=>move(+e.target.value)}/></>}
  </div>
 </div><p>{wipe?'MRI gốc  ↔  '+map:overlay?map:'MRI gốc'} · Lát {idx+1}</p></div>
 return <><div className={'head patientHead'+(present?' presenting':'')}>
 <button className="sec" aria-pressed={present} onClick={()=>{presentMode(!present);play(false);window.scrollTo(0,0)}}><Presentation/>{present?'Thoát trình chiếu':'Trình chiếu'}</button>
 {present?<b>Chế độ nghiên cứu · Esc để thoát</b>:<><Back to="history"/><Who p={patient}/>MRI-{id}<Tag s={s.stage}/>{done&&<a className="btn" href={'#sheet/'+id}>Xem phiếu</a>}</>}</div>
 <div className="station"><article className="monitor">
 <div className="tools">{slider('Thu phóng',zoom,Z,60,260)}{slider('Độ sáng',light,L,40,180)}{slider('Tương phản',contrast,adjust,40,200)}<button className="link" onClick={()=>{Z(100);adjust(100);L(100);O(100);move(50)}}>Đặt lại</button></div>
 {cam&&<div className="mapTools"><div className="mriSwitch"><button aria-pressed={!wipe} onClick={()=>W(false)}>Song song</button><button aria-pressed={wipe} onClick={()=>W(true)}>Kéo so sánh</button></div>
 <select aria-label="Bản đồ nhiệt" value={col} onChange={e=>B(+e.target.value)}><option value={1}>Grad-CAM</option><option value={2}>Grad-CAM++</option></select></div>}
 {s.total>1&&<div className="filmstrip" aria-label="Dải lát cắt">
  <button aria-pressed={playing} onClick={()=>play(!playing)}>{playing?'Tạm dừng':'▶ Phát'}</button>
  {Array.from({length:Math.min(7,s.total)},(_,k)=>Math.min(Math.max(0,idx-3),Math.max(0,s.total-7))+k).map(i=>
   <button key={i} aria-label={'Xem lát '+(i+1)} aria-pressed={i===idx} onClick={()=>{play(false);I(i)}}><Photo s={s} idx={i}/>{i+1}</button>)}
 </div>}
 <div className={'panes '+(!cam||wipe?'single':'')}>{!wipe&&pane(false)}{cam&&pane(true)}</div>
 {cam&&<div className="tools">{slider('Độ đậm',opacity,O)}{wipe&&<span>Kéo vạch trên ảnh · {split}%</span>}</div>}
 {s.total>1&&<div className="sliceNav"><button aria-label="Lát trước" disabled={!idx} onClick={()=>{play(false);I(idx-1)}}>←</button><b>Lát {idx+1}/{s.total}</b><input aria-label="Lát đang xem" type="range" min={0} max={s.total-1} value={idx} onChange={e=>{play(false);I(+e.target.value)}}/><button aria-label="Lát tiếp" disabled={idx===s.total-1} onClick={()=>{play(false);I(idx+1)}}>→</button></div>}
 {weights&&s.total>1&&<>
  <SliceChart weights={weights} current={idx} go={i=>{play(false);I(i)}}/>
  <div className="sliceLine"><b>Trọng số cao nhất</b>{!present&&!done&&<button className="link" onClick={()=>{if(temp&&slices.join()!==initial.join()&&!confirm("Thay danh sách ảnh đã chọn bằng các lát có trọng số cao nhất?"))return;play(false);edit(note,net,top);I(top[0])}}>Dùng {top.length} lát này cho phiếu</button>}</div>
  <div className="peakRow">{top.map(i=><button key={i} aria-pressed={idx===i} onClick={()=>{play(false);I(i)}}><Photo s={s} idx={i}/><b>Lát {i+1}</b><span>{percent(weights[i])}</span></button>)}</div>
 </>}
 <small>{cam?'Màu nóng ước lượng vùng ảnh hưởng đến mô hình, không định vị tổn thương.':'Mô hình này không cung cấp bản đồ Grad-CAM.'}</small></article>
 <article className="findings"><Screening r={r}/><div className="head"><h2>{r?.version==='cdr3'?'V3 · Phân tầng CDR':'Kết quả lưu trữ'}</h2>{r?.version==='cdr3'&&<span className="versionTag">{cdrCode[r.level]}</span>}{!r&&<select value={net} disabled={done} onChange={e=>edit(note,+e.target.value)}>{nets.map((n,i)=><option key={i} value={i}>{n}</option>)}</select>}</div>
 <small>{r?.key==='stage4'?modelNames.stage4+' · '+r.source:r?names[r.key]+(r.version==='cdr3'?' · V3':' · V2')+' · OASIS-1 · Fold '+r.fold:'Ảnh mẫu 4 mức ngoài OASIS-1'}</small><h2 className="reading">{resultText(s)}</h2>
 {r?.version==='cdr3'?<p className="deviceLine">Thiết bị · {r.device==='cuda'?'GPU · '+r.gpu+(r.key==='xgb'?' (ResNet50) · XGBoost trên CPU':''):'CPU'+(r.fallback==='memory'?' · thiếu VRAM':r.fallback==='cuda_error'?' · lỗi CUDA':r.fallback==='unavailable'?' · CUDA không khả dụng':'')}</p>:null}
 {r?.input&&<small>{sourceLabel(r)} · {(r.elapsed_ms/1000).toFixed(2)} giây</small>}
 {r?.version==='cdr3'?<><StageScores r={r}/><p className="cdrHelp">Ước lượng nhóm CDR theo chuỗi ảnh, không xác định nguyên nhân Alzheimer.</p></>:r?.key==='stage4'?<StageScores r={r}/>:r?<><p>Điểm {fmt(r.score)} · Ngưỡng {fmt(r.threshold)}</p><p className="my-3">Kết quả nhị phân cho cả bộ ảnh, không xác định giai đoạn Alzheimer.</p></>:<><div className="levels">{levels.map((l,i)=><span key={i} className={l===resultText(s)?'lit':''}>{l}</span>)}</div><p>Nhãn gốc · {levels[Math.floor(s.sample/2)]}</p><p>{nets[1-net]} · {levels[pred[1-net][s.sample]]}</p></>}
 {!present&&<>{s.total>1&&<div className="sliceChoice">
  <div className="sliceLine"><b>Ảnh trên phiếu</b><span>{slices.length}/5</span></div>
  <small>Lát đầu tiên là ảnh chính. Các lát còn lại vào phụ lục.</small>
  {slices.map((i,k)=><div className="chosen" key={i}>
   <button aria-pressed={idx===i} onClick={()=>{play(false);I(i)}}>Lát {i+1}</button>
   {!k?<span>Ảnh chính</span>:!done&&<button onClick={()=>edit(note,net,[i,...slices.filter(j=>j!==i)])}>Đặt chính</button>}
   {!done&&slices.length>1&&<button aria-label={'Bỏ lát '+(i+1)} onClick={()=>edit(note,net,slices.filter(j=>j!==i))}>×</button>}
  </div>)}
  {!done&&<button className="sec wide" disabled={slices.includes(idx)||slices.length===5} onClick={()=>edit(note,net,[...slices,idx])}>{slices.includes(idx)?'Lát '+(idx+1)+' đã chọn':slices.length===5?'Bỏ một lát để chọn thêm':'+ Thêm lát '+(idx+1)}</button>}
  {!done&&slices[0]!==idx&&<button className="link" onClick={()=>edit(note,net,[idx,...slices.filter(i=>i!==idx).slice(0,4)])}>{slices.length===5&&!slices.includes(idx)?'Thay lát cuối và đặt lát '+(idx+1)+' làm ảnh chính':'Đặt lát '+(idx+1)+' làm ảnh chính'}</button>}
 </div>}
 <label className="noteLabel">Nhận xét của bác sĩ<textarea value={note} readOnly={done} maxLength={4000} placeholder="Ghi nhận xét và lưu trước khi rời trang…" onChange={e=>edit(e.target.value,net)}/></label>
 {temp&&<p role="status">Bản tạm trong tab này · Chọn Lưu nháp để lưu vào hồ sơ. <button className="link" onClick={()=>{if(confirm('Bỏ thay đổi chưa lưu?'))edit(v.note,v.net,initial)}}>Bỏ thay đổi</button></p>}
 {!done&&<div className="flex wrap"><button className="sec" onClick={()=>save(false)}>Lưu nháp</button><button className="sec" onClick={()=>{play(false);showPreview(true)}}>Xem trước phiếu</button><button className="btn" onClick={()=>{if(confirm('Hoàn tất và khóa phiếu kết quả?'))save(true)}}>Hoàn tất</button></div>}</>}</article></div></>
}
function Sheet(){
 const {d,id,err}=ctx(),s=d.studies.find(s=>s.id===id)
 const [mode,setMode]=use('codes'),[printing,wait]=use(false)
 if(s?.stage!==2)return <Back to="reports"/>
 async function print(){
  const title=document.title
  wait(true)
  try{
   const images=Array.from(document.querySelectorAll<HTMLImageElement>('.mriReport img'))
   if(!s.result){const grid=new Image();grid.src='/grid.png';images.push(grid)}
   await Promise.all(images.map(image=>image.decode()))
   await document.fonts.ready
   document.title='MRI-'+id+'-BN-'+s.patient
   window.print()
  }catch{err('Không tải được đầy đủ ảnh. Vui lòng tải lại trang trước khi in.')}
  finally{document.title=title;wait(false)}
 }
 return <><div className="head actions reportActions"><Back to="reports"/><a href={'#reader/'+id} className="sec">Xem ảnh</a>
 <label>QR <select aria-label="Nội dung QR" value={mode} onChange={e=>setMode(e.target.value)}>
 <option value="codes">Chỉ mã hồ sơ và phiếu</option><option value="summary">Kèm kết quả AI</option><option value="off">Không in QR</option></select></label>
 <button className="btn" disabled={printing} onClick={print}><FileDown/>{printing?'Đang tải ảnh…':'In / Lưu PDF'}</button></div>
 {mode==='summary'&&<div className="actions qrWarning" role="status">Ai quét mã này cũng đọc được kết quả AI. Chỉ chia sẻ phiếu với người được phép.</div>}
 <Report s={s} mode={mode} draft={false}/></>
}
function Report({s,mode,draft}){
 const id=s.id,p=s.snapshot,r=s.result,model=r?modelNames[r.key]:nets[s.net]
 const selection:number[]=p.slices??[0],weights=weightsFor(s)
 const classification=r?.version==='cdr3'?'CDR dự đoán · V3':r?.key==='stage4'?'Mức dự đoán thử nghiệm':r?'Phân nhóm AI':'Mức độ AI dự đoán (ảnh mẫu)'
 const codes=['Mã hồ sơ bệnh nhân: BN-'+s.patient,'Mã phiếu: MRI-'+id]
 const summary=mode==='summary'?[...codes,'Hoàn tất: '+when(s.updated),...(screened(r)?['V2 '+names[r.screening.key]+' · Fold '+r.screening.fold+' · '+binaryLabel(r.screening),agreementText(r)]:[]),classification+': '+resultText(s),
  'Mô hình: '+model,...(r?.version==='cdr3'?[cdrCode[r.level]+' · Fold '+r.fold]:[]),'Lát chính: '+(selection[0]+1),'Chỉ dùng cho nghiên cứu. Không thay thế chẩn đoán của bác sĩ.']:codes
 const captions=!hasCam(s)?['Ảnh MRI gốc']:['Ảnh MRI gốc','Grad-CAM','Grad-CAM++']
 const group=(i:number)=><div className="reportSlice" key={i}>
  {s.total>1&&<div className="sliceLine"><b>Lát {i+1}/{s.total}</b>{weights&&<span>Attention · {percent(weights[i])}</span>}</div>}
  <div className="mrImages">{captions.map((title,col)=><figure key={title}><Photo s={s} col={col} idx={i}/><figcaption>{title}</figcaption></figure>)}</div>
 </div>
 return <article className="mriReport">
  <div className="mrTop"><Logo/><div>Mã phiếu <strong>MRI-{id}</strong><br/>{draft?'BẢN NHÁP · CHƯA HOÀN TẤT':'Hoàn tất lúc '+when(s.updated)}</div></div>
  <h2>Phiếu kết quả phân tích MRI não</h2>
  <div className="mrDetails">
   <dl>{[
    ['Họ và tên bệnh nhân',p.name],['Mã hồ sơ bệnh nhân','BN-'+s.patient],
    ['Giới tính',p.sex],['Năm sinh',p.year],
    ['Bác sĩ đọc kết quả',p.reviewer],['Thời gian tiếp nhận',when(s.created)]
   ].map(([label,value])=><div key={label}><dt>{label}</dt><dd>{value||'Chưa ghi nhận'}</dd></div>)}</dl>
   {mode!=='off'&&<figure className={'mrQR '+mode}><QRCodeSVG value={summary.join('\n')} level="M" marginSize={4} size={184} title="Mã QR ngoại tuyến"/><figcaption>{mode==='summary'?'Quét QR xem tóm tắt':'Mã hồ sơ và mã phiếu'}</figcaption></figure>}
  </div>
  <h3>Kỹ thuật phân tích</h3>
  <div>Phân tích ảnh cộng hưởng từ (MRI) não bằng <strong>{screened(r)?'V2 '+names[r.screening.key]+' và V3 ':''}{model}</strong>. {r?.key==='stage4'?r.source+' · '+r.version+' · 1 lát cắt.':r?'OASIS-1 · Fold '+r.fold+' · '+s.total+' lát cắt.':'Ảnh mẫu #'+ids[s.sample]+' · Phân loại 4 mức độ.'}</div>
  {r?.input&&<div>Nguồn ảnh · {sourceLabel(r)}</div>}
  {r?.screening&&!screened(r)&&<div>Đã qua bộ lọc đầu vào · {r.screening.count}/{s.total} ảnh · {r.screening.method}</div>}
  <h3>Kết quả phân tích</h3><Screening r={r}/>
  <div className="mrFinding"><div>{classification} <strong>{resultText(s)}</strong></div>{r&&r.version!=='cdr3'&&r.key!=='stage4'&&<span>Điểm {fmt(r.score)} · Ngưỡng {fmt(r.threshold)}</span>}</div>
  {(r?.version==='cdr3'||r?.key==='stage4')&&<StageScores r={r}/>}
  {group(selection[0])}
  {selection.length>1&&<small>Phụ lục kèm theo {selection.length-1} lát cắt bổ sung.</small>}
  <h3>Nhận xét của bác sĩ</h3><div className="mrNote">{s.note||'Chưa có nhận xét.'}</div>
  <div className="mrEnd"><div>Phiếu dùng cho nghiên cứu. Kết quả AI không thay thế chẩn đoán của bác sĩ.</div><div>Bác sĩ đọc kết quả<strong>{p.reviewer}</strong></div></div>
  {[1,3].filter(start=>start<selection.length).map(start=><div className="mrAppendix" key={start}>
    <div className="mrTop"><b>PHỤ LỤC ẢNH MRI · {(start+1)/2}</b><div>BN-{s.patient} · <strong>MRI-{id}</strong><br/>{draft?'BẢN NHÁP':model}</div></div>
    {selection.slice(start,start+2).map(group)}
    <small>{weights?'Attention biểu thị trọng số của lát cắt trong mô hình. ':''}{captions.length>1?'Bản đồ nhiệt minh họa vùng ảnh hưởng đến dự đoán, không xác định tổn thương.':'Ảnh MRI gốc · Mô hình không hỗ trợ bản đồ nhiệt.'}</small>
  </div>)}
 </article>
}
function BackupPage(){return <Operations api={api} backups models={modelNames}/>}
function Admin(){
 const {d,dialogSet}=ctx(),s=d.settings
 return <><div className="hero welcome"><div className="intro"><div className="eyebrow"><ShieldCheck/> QUẢN TRỊ</div><h2>Quản trị sàng lọc và phân tầng</h2><p>Quản lý tài khoản, phân quyền và cấu hình mô hình.</p><div className="flex wrap"><button className="btn" onClick={()=>dialogSet(<AccountForm/>)}><Plus/>Thêm tài khoản</button><a className="sec" href="#models">Quản lý mô hình</a></div></div></div>
 <Cards links={['#users',s.viewpatients?'#patients':'#access','#logs','#models']} items={[[Users,'Tài khoản',d.users.length,d.users.filter(u=>u.active).length+' đang bật'],[Database,'Hồ sơ',d.counts.patients,'PostgreSQL'],[ScanLine,'Ca MRI',d.counts.total,d.counts.pending+' ca chưa hoàn tất'],[Layers,'Mô hình MRI',4,'OASIS-1 · CDR 3 nhóm']]}/>
 <Operations api={api} models={modelNames}/>
 <div className="dash"><article><div className="head"><h2>Gần đây</h2><a href="#logs" className="link">Xem nhật ký</a></div><LogList list={d.logs.slice(0,6)}/></article>
 <article><h2>Cấu hình hiện tại</h2><div className="result">V2 · Attention MIL · Fold {s.screen_fold}<br/>V3 mặc định<strong>{names[s.model]}</strong>Fold {s.fold}</div><p>Admin xem danh sách bệnh nhân · {s.viewpatients?'Bật':'Tắt'}</p><div className="footrow"><a className="link" href="#access">Phân quyền <ArrowRight/></a></div></article></div></>
}
function AccountForm({u=null}:any){
 const {send}=ctx()
 return <form onSubmit={e=>{e.preventDefault();const v=Object.fromEntries(new FormData(e.currentTarget));send('accounts/'+(u?.id||0),{...v,active:v.active==='on'})}}><h2>{u?'Sửa tài khoản':'Tạo tài khoản'}</h2>
 <label>Họ tên<input name="name" required readOnly={u?.role==='admin'} defaultValue={u?.name}/></label><label>Email<input name="email" type="email" required defaultValue={u?.email}/></label><label>Vai trò<select name="role" defaultValue={u?.role}><option value="doctor">Bác sĩ</option><option value="admin">Admin</option></select></label>
 <label>Mật khẩu {u?'· Để trống nếu giữ nguyên':''}<input name="password" type="password" minLength={10} maxLength={128} required={!u} placeholder="Ít nhất 10 ký tự" autoComplete="new-password"/></label><label className="check"><input type="checkbox" name="active" defaultChecked={u?.active??true}/>Cho phép đăng nhập</label><button className="btn">Lưu tài khoản</button></form>
}
function Accounts(){
 const {d,dialogSet}=ctx(),[q,Q]=use('')
 return <article><div className="head"><input className="search" type="search" placeholder="Tên hoặc email" value={q} onChange={e=>Q(e.target.value)}/><button className="btn" onClick={()=>dialogSet(<AccountForm/>)}>Tạo tài khoản</button></div><p className="mb-4">Chỉ Admin có thể sửa tên bác sĩ. Để đổi tên Admin chính (ID 1), sửa ADMIN_NAME trong hospital/api.py và khởi động lại máy chủ.</p><Table cols={['ID','Tên','Email','Quyền','Trạng thái','']} rows={d.users.filter(u=>(u.name+' '+u.email).toLowerCase().includes(q.toLowerCase())).map(u=>[u.id,u.name,u.email,roleTitle(u),<span className={'tag '+(u.active?'green':'amber')}>{u.active?'Đang bật':'Đã khóa'}</span>,u.id===d.user.id?'Bạn · ID '+u.id:<button className="link" onClick={()=>dialogSet(<AccountForm u={u}/>)}>Chỉnh sửa</button>])}/></article>
}
function Access(){
 const {d,send}=ctx(),s=d.settings
 return <article><h2 className="mb-4">Quyền theo vai trò</h2><Table cols={['Chức năng','Bác sĩ','Admin']} rows={[[ 'Xem danh sách bệnh nhân','Có',<button className="sec" onClick={()=>send('settings',{...s,viewpatients:!s.viewpatients})}>{s.viewpatients?'Đang bật · Tắt':'Đang tắt · Bật'}</button>],['Sửa hồ sơ bệnh nhân dùng chung','Có','Không'],['Đọc phim, lưu nháp và lập phiếu','Chỉ ca do mình tạo','Không'],['Xem nghiên cứu','Có','Có'],['Quản lý tài khoản, cấu hình và nhật ký','Không','Có']]}/></article>
}
function Models(){
 const {d,send}=ctx(),[m,M]=use(d.settings.model),[f,F]=use(d.settings.fold),[sf,SF]=use(d.settings.screen_fold)
 return <><article><div className="head"><h2>Cấu hình mặc định</h2></div>
 <label>V2 · Attention MIL · Sàng lọc<select aria-label="Fold V2" value={sf} onChange={e=>SF(+e.target.value)}>{[0,1,2,3,4].map(i=><option key={i} value={i}>Fold {i}</option>)}</select></label>
 <p>Hai phiên bản chia fold riêng. Khi đối chiếu Kaggle, chọn đúng fold kiểm thử của từng phiên bản.</p>
 <div className="head"><b>V3 · Phân tầng</b><ModelsInput {...{m,M,f,F}}/><button className="btn" onClick={()=>send('settings',{...d.settings,model:m,fold:f,screen_fold:sf})}>Lưu cấu hình</button></div>
 <p>Hiện tại · V2 Fold {d.settings.screen_fold} · V3 {names[d.settings.model]} · Fold {d.settings.fold}</p>
 <Table cols={['Mô hình','Fold','Balanced accuracy','QWK','AUC (có sa sút)']} rows={Object.keys(names).map(k=>{const t=metrics[k].folds[f];return [names[k],f,percent(t.balanced_accuracy),fmt(t.qwk),fmt(t.auc_any)]})}/></article><Note>V3 · Chọn lớp có xác suất cao nhất. Cấu hình chỉ áp dụng cho lần phân tích mới.</Note></>
}
const LogList=({list})=><Table cols={['Thời gian','Người dùng','Thao tác','Đối tượng']} rows={list.map(v=>[when(v.created),v.actor,v.action,v.target])}/>
function Logs(){
 const {d}=ctx(),[q,Q]=use('')
 return <article><div className="head"><h2>300 sự kiện gần nhất</h2><input type="search" className="search" placeholder="Tìm hoạt động" onChange={e=>Q(e.target.value)}/></div><LogList list={d.logs.filter(v=>(v.actor+' '+v.action+' '+v.target).toLowerCase().includes(q.toLowerCase()))}/></article>
}
function Research(){
 const {d}=ctx()
 return <><CdrIntro/><Metrics names={names} settings={d.settings}/></>
}
createRoot(document.getElementById('root')!).render(<App/>)

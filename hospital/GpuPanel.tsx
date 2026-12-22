type Device={name:string,load:number|null,used:number|null,total:number|null,temp:number|null,watts:number|null}
function value(n:number|null,unit:string){
 return n==null?'—':n.toLocaleString('vi-VN',{maximumFractionDigits:1})+unit
}

export default function GpuPanel({devices}:{devices?:Device[]}){
 if(!devices?.length)return <p className="gpuCard">GPU · Chưa đọc được thông số NVIDIA trên máy này.</p>
 return <section aria-label="Giám sát GPU">
  {devices.map((d,i)=><div key={i} className="gpuCard">
   <h3>GPU {i} · {d.name}</h3>
   <div className="sensor">Tải GPU <b>{value(d.load,'%')}</b></div>
   {d.load!=null&&<progress aria-label={'Tải GPU '+i} value={d.load} max={100}/>}
   <div className="sensor">VRAM <b>{value(d.used,'')} / {value(d.total,' MiB')}</b></div>
   {d.total>0&&d.used!=null&&<progress aria-label={'VRAM '+i} value={d.used} max={d.total}/>}
   <div className="sensor"><span>Nhiệt độ <b>{value(d.temp,' °C')}</b></span><span>Công suất <b>{value(d.watts,' W')}</b></span></div>
  </div>)}
  <small>Số liệu toàn GPU · Tự cập nhật mỗi 15 giây khi tab đang mở. Dấu — biểu thị thiếu dữ liệu.</small>
 </section>
}

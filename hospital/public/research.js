const $=id=>document.getElementById(id);
const paths={
brain:'M12 6a4 4 0 0 0-8 1 4 4 0 0 0-1 7 4 4 0 0 0 2 5 4 4 0 0 0 7-1V6a4 4 0 0 1 8 1 4 4 0 0 1 1 7 4 4 0 0 1-2 5 4 4 0 0 1-7-1M4 7q0 3 3 3M20 7q0 3-3 3M12 10q-4 1-4 5M12 10q4 1 4 5M3 14l2-1M21 14l-2-1',
grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
bars:'M3 3v18h18M8 16v-5M13 16V5M18 16V8',fold:'m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5',
pulse:'M2 12h5l3-9 4 18 3-9h5',people:'M15 21v-2a5 5 0 0 0-5-5H7a5 5 0 0 0-5 5v2M8.5 3a4 4 0 1 0 .01 8 4 4 0 0 0-.01-8M16 4a4 4 0 0 1 0 7M18 14q4 1 4 6',
scan:'M8 3H5q-2 0-2 2v3m13-5h3q2 0 2 2v3M3 16v3q0 2 2 2h3m13-5v3q0 2-2 2h-3M3 12h18M7 9q5-6 10 0M7 15q5 6 10 0',
target:'M12 2a10 10 0 1 0 .01 20A10 10 0 1 0 12 2M12 6a6 6 0 1 0 .01 12A6 6 0 1 0 12 6M12 10a2 2 0 1 0 .01 4A2 2 0 1 0 12 10',
database:'M3 6a9 3.5 0 1 0 18 0 9 3.5 0 1 0-18 0v12a9 3.5 0 1 0 18 0V6M3 12a9 3.5 0 1 0 18 0',
book:'M12 6Q7 3 2 5v15q5-2 10 1 5-3 10-1V5q-5-2-10 1v15',help:'M12 2a10 10 0 1 0 .01 20A10 10 0 1 0 12 2M9 9a3 3 0 1 1 4 3q-1 .5-1 2M12 17h.01',
arrow:'M4 12h16m-6-6 6 6-6 6',menu:'M3 6h18M3 12h18M3 18h18',info:'M12 2a10 10 0 1 0 .01 20A10 10 0 1 0 12 2M12 16v-5M12 8h.01',down:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',full:'M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5',close:'M6 6l12 12M6 18 6 6',chart:'M3 3v18h18M6 16l5-6 4 3 6-8M16 5h5v5',folder:'M3 5h7l2 3h9v12H3z',print:'M6 9V3h12v6M6 18H3V9h18v9h-3M6 14h12v7H6z',clock:'M12 2a10 10 0 1 0 .01 20A10 10 0 1 0 12 2M12 7v6l4 2'};
const icon=k=>`<svg class="ico" aria-hidden="true" viewBox="0 0 24 24"><path d="${paths[k]}"/></svg>`;
const pages={start:['scan','Phân tích MRI'],cases:['people','Ca mẫu OASIS-1'],stage:['brain','Phân tầng 4 mức'],home:['grid','Tổng quan'],compare:['bars','So sánh mô hình'],cv:['fold','Kiểm định chéo'],train:['pulse','Huấn luyện'],age:['people','Ảnh hưởng của tuổi'],mri:['scan','MRI & Grad-CAM'],source:['database','Dữ liệu nghiên cứu'],past:['clock','Kết quả trước đây']};
const names={attn_mil:'Attention MIL',mean_mil:'Mean MIL',attention_ms:'AttentionMS-Net',xgb:'ResNet50 + XGB',age:'Chỉ dùng tuổi'};
const models=Object.keys(names);
const labels={accuracy:'Accuracy',roc_auc:'ROC-AUC',sensitivity:'Độ nhạy',specificity:'Độ đặc hiệu',f1:'F1-score',balanced_accuracy:'Balanced acc.',log_loss:'Log loss',pr_auc:'PR-AUC',mcc:'MCC'};
const cols=Object.keys(labels).slice(0,6),folds=[0,1,2,3,4],foldNames=folds.map(n=>'Fold '+n);
let current='home',metric='accuracy',model='attn_mil',fold=0,scope=-1,sample=0,net=0,opacity=100,previous=0;
const f=(v,k)=>['accuracy','sensitivity','specificity','balanced_accuracy'].includes(k)?(v*100).toFixed(1).replace('.',',')+'%':v.toFixed(3).replace('.',',');
const value=(k,col=metric)=>data[k].pooled[col],avg=(k,s,j)=>data[k].avg[s][j].map(v=>f(v,j)).join(' ± ');
const pick=(name,dict,selected,change)=>`<select aria-label="${name}" onchange="${change};render()">${Object.entries(dict).map(([v,t])=>`<option value="${v}" ${String(selected)===v?'selected':''}>${t}</option>`).join('')}</select>`;
const chooseModel=(age=true)=>pick('Mô hình',age?names:Object.fromEntries(Object.entries(names).slice(0,4)),model,'model=this.value');
const chooseMetric=()=>pick('Chỉ số',Object.fromEntries(cols.map(k=>[k,labels[k]])),metric,'metric=this.value');
const chooseFold=()=>pick('Fold',foldNames,fold,'fold=+this.value');
const hint=s=>`<div class="hint">${icon('info')}<div>${s}</div></div>`;
const link=(title,page)=>`<a class="link" href="#${page}">${title}${icon('arrow')}</a>`;
const head=(title,control='',sub='')=>`<div class="head"><div><h2>${title}</h2>${sub?'<p>'+sub+'</p>':''}</div>${control}</div>`;
const table=(titles,rows)=>`<div class="scroll"><table><thead><tr>${titles.map(x=>'<th>'+x+'</th>').join('')}</tr></thead><tbody>${rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')}</tbody></table></div>`;
const kpi=(i,label,n,note,c=0)=>`<article class="kpi"><div class="tile" style="background:${['#eeeaff','#e4f1ff','#dcf8f2','#fff0df'][c]};color:${['#6845e9','#3682ea','#0f9e8b','#eb8a27'][c]}">${icon(i)}</div><span class="label">${label}</span><strong>${n}</strong><small>${note}</small></article>`;
function drawer(open){document.body.classList.toggle('open',open)}
function detailsOf(k){model=k;scope=-1;location.hash='compare'}
const bars=()=>models.slice().sort((a,b)=>value(b)-value(a)).map((k,i)=>`<button class="bar" onclick="detailsOf('${k}')" title="Xem chi tiết ${names[k]}"><span>${names[k]}</span><span class="track"><i style="width:${value(k)*100}%;background:${k==='age'?'#aeb7cf':i===0?'#6948eb':'#a99af9'}"></i></span><b>${f(value(k),metric)}</b></button>`).join('');
const overviewTable=(fn)=>table(['Mô hình',...cols.map(j=>labels[j])],models.map(k=>[names[k],...cols.map(j=>fn(k)[j]===Math.max(...models.map(a=>fn(a)[j]))?`<span class="good">${f(fn(k)[j],j)}</span>`:f(fn(k)[j],j))]));
function research(){return `<section class="hero"><div class="intro"><div class="eyebrow">OASIS-1 <i></i> 5-FOLD CROSS VALIDATION</div>
<h2>Phân loại sa sút trí tuệ qua ảnh MRI</h2><p>Đánh giá các mô hình học máy trên ảnh MRI não theo từng bệnh nhân.</p>
<a class="sec" href="#compare" style="width:fit-content">So sánh mô hình ${icon('arrow')}</a></div></section>
<div class="kpis">
${kpi('people','Bệnh nhân','225','Mỗi người kiểm thử 1 lần')}
${kpi('fold','Mô hình MRI','4','Cùng sử dụng ResNet50',1)}
${kpi('target','Accuracy cao nhất',f(value('attn_mil','accuracy'),'accuracy'),'Attention MIL',2)}
${kpi('chart','ROC-AUC cao nhất',f(value('attn_mil','roc_auc')),'Attention MIL · Gộp 5 fold',3)}</div>
<div class="pair"><article>${head('Hiệu suất mô hình',chooseMetric())}
<div class="bars">${bars()}</div><div class="footrow"><small>Kết quả gộp · 225 người</small>${link('Xem chi tiết','compare')}</div></article>
<article>${head('Phân bố dữ liệu','<span class="pill">OASIS-1</span>')}<div class="ring"><svg viewBox="0 0 120 120" aria-hidden="true"><circle r="51" cx="60" cy="60" stroke-width="15" fill="none" stroke="#694bea" pathLength="100" stroke-dasharray="63.3 36.7"/><circle r="51" cx="60" cy="60" stroke-width="15" fill="none" stroke="#22bbad" pathLength="100" stroke-dasharray="35.3 64.7" stroke-dashoffset="-64"/></svg><div><b>225</b><small>Bệnh nhân</small></div></div>
<div class="kline"><i class="dot"></i>Không sa sút trí tuệ<b>144</b><small>64%</small></div><div class="kline"><i class="dot" style="background:#22bbad"></i>Sa sút trí tuệ<b>81</b><small>36%</small></div></article></div>
<article>${head('Chỉ số kiểm thử gộp',link('Xem từng fold','cv'))}${overviewTable(k=>data[k].pooled)}</article>`}
function graph(lines,roc=false){
 const max=roc?1:Math.max(1,Math.ceil(Math.max(...lines.flatMap(l=>l.map(a=>a[1])))*10)/10);
 const n=roc?1:lines[0].length-1,X=v=>46+395*v/n,Y=v=>211-192*v/max;
 return `<svg class="chart" role="img" aria-label="${roc?'Đường ROC':'Biểu đồ theo epoch'}" viewBox="0 0 470 257" font-size="12" fill="#72768c">
 ${[0,.25,.5,.75,1].map(t=>`<path d="M46 ${Y(t*max)}H441" stroke="#e7eaf4"/><text x="37" y="${Y(t*max)+4}" text-anchor="end">${(t*max).toFixed(2)}</text>`).join('')}
 ${(roc?[0,.25,.5,.75,1]:Array.from(new Set([0,.25,.5,.75,1].map(v=>Math.round(v*n))))).map(t=>`<text text-anchor="middle" x="${X(t)}" y="232">${roc?t:t+1}</text>`).join('')}
 ${roc?'<path d="M46 211L441 19" stroke="#aaaabe" stroke-dasharray="5 5"/>':''}
 ${lines.map((line,i)=>`<polyline stroke="${i?'#16b6a4':'#6946ed'}" fill="none" stroke-linejoin="round" stroke-width="2.7" points="${line.map(([x,y])=>X(x)+','+Y(y)).join(' ')}"/>`).join('')}
 <text x="242" text-anchor="middle" y="254">${roc?'Tỷ lệ dương tính giả':'Epoch'}</text></svg>`
}
function compare(){
 const r=data[model],all=scope<0,read=k=>all?data[k].pooled:data[k].folds[scope].test,m=read(model),c=m.confusion;
 return `<div class="head" style="margin:0"><h2>${names[model]} · ${m.n} người</h2><div class="flex wrap">${chooseModel()}${pick('Phạm vi',{'-1':'Gộp 5 fold',...foldNames},scope,'scope=+this.value')}</div></div>
 <div class="kpis">${['accuracy','roc_auc','sensitivity','specificity'].map((k,i)=>kpi(['target','chart','pulse','scan'][i],labels[k],f(m[k],k),all?'KTC 95% · '+r.ci[k].map(x=>f(x,k)).join(' – '):'Tập kiểm thử · Fold '+scope,i)).join('')}</div>
 <div class="two"><article>${head('Đường cong ROC','<span class="pill">AUC '+f(m.roc_auc)+'</span>')}${graph([all?r.roc:r.folds[scope].roc],true)}<small>Trục dọc là độ nhạy. Nét đứt biểu thị kết quả đoán ngẫu nhiên.</small></article>
 <article>${head('Ma trận nhầm lẫn','<span class="pill">'+(c.tn+c.tp)+' / '+m.n+' đúng</span>')}<div class="matrix"><small>Thực tế ↓</small><span>Dự đoán −</span><span>Dự đoán +</span><span>NonDemented</span><b>${c.tn}</b><b class="err">${c.fp}</b><span>Demented</span><b class="err">${c.fn}</b><b>${c.tp}</b></div>
 <p>Mô hình phát hiện ${c.tp} trên ${m.n_positive} người thuộc nhóm Demented, bỏ sót ${c.fn} người và dự đoán dương tính nhầm ${c.fp} người.</p><br><small>${all?'Ngưỡng được chọn riêng trên tập xác thực của từng fold.':'Ngưỡng từ tập xác thực · '+m.threshold.toPrecision(5)}</small></article></div>
 <article>${head('So sánh trên cùng tập kiểm thử',link('Xem 5 fold','cv'))}${overviewTable(read)}</article>
 ${hint('Màu xanh lá đánh dấu giá trị cao nhất ở từng cột. Mốc “Chỉ dùng tuổi” giúp kiểm tra liệu thông tin từ ảnh MRI có cải thiện kết quả hay không.')}`
}
function cv(){
 return `<article>${head('Kết quả theo fold',chooseMetric(),'Báo cáo trung bình và độ lệch chuẩn trên 5 tập kiểm thử.')}
 ${table(['Mô hình',...foldNames,'Trung bình ± SD'],models.map(k=>[names[k],...data[k].folds.map(t=>f(t.test[metric],metric)),avg(k,'test',metric)]))}</article>
 <div class="two"><article>${head('Biến động của '+labels[metric],chooseModel())}
 <div class="bars">${folds.map(i=>`<button class="bar" onclick="scope=${i};location.hash='compare'">Fold ${i}<span class="track"><i style="width:${data[model].folds[i].test[metric]*100}%"></i></span><b>${f(data[model].folds[i].test[metric],metric)}</b></button>`).join('')}</div>
 <div class="footrow"><small>Chọn một fold để xem ROC và ma trận nhầm lẫn.</small></div></article>
 <article>${head('Trung bình và kết quả gộp')}${table(['Mô hình','AUC trung bình','AUC gộp'],models.map(k=>[names[k],f(data[k].avg.test.roc_auc[0]),f(value(k,'roc_auc'))]))}</article></div>
 ${hint('Mean MIL có ROC-AUC trung bình cao nhất (0,827). Attention MIL dẫn đầu khi gộp điểm dự đoán (0,789). AUC gộp tính cả các cặp người thuộc hai fold khác nhau.')}`
}
function train(){
 const r=data[model],t=r.folds[fold],p=t.params,h=t.history;
 return `<div class="head" style="margin:0"><h2>Quá trình huấn luyện</h2><div class="flex wrap">${chooseModel(false)}${chooseFold()}</div></div>
 <article>${head(names[model]+' · Fold '+fold,'<span class="pill">ResNet50</span>')}
 ${h?table(['Số tham số','Tham số huấn luyện','Epoch đã chạy','Epoch được chọn'],[[p.params.toLocaleString('vi-VN'),p.trainable_params.toLocaleString('vi-VN'),h.length,p.epoch]]):table(['max_depth','learning_rate','min_child_weight','best_iteration'],[[p.max_depth,p.learning_rate,p.min_child_weight,p.best_iteration]])}</article>
 ${h?`<div class="two"><article>${head('Hàm mất mát')}<div class="flex"><i class="dot"></i>Train loss <i class="dot" style="background:#16b6a4"></i>Validation bag loss</div>${graph([0,1].map(j=>h.map((a,i)=>[i,a[j]])))}</article><article>${head('ROC-AUC trên tập xác thực')}<div class="flex"><i class="dot"></i>Validation AUC</div>${graph([h.map((a,i)=>[i,a[2]])])}</article></div>`:hint('XGBoost sử dụng đặc trưng trích xuất từ ResNet50. Các tham số phía trên lấy từ cấu hình được chọn cho fold này.')}
 <article>${head('Đối chiếu ba tập · Fold '+fold)}${table(['Tập','Số người','Accuracy','ROC-AUC','F1-score','Log loss'],['train','val','test'].map((s,i)=>[['Huấn luyện','Xác thực','Kiểm thử'][i],t[s].n,...['accuracy','roc_auc','f1','log_loss'].map(k=>f(t[s][k],k))]))}</article>
 <article>${head('Trung bình ± độ lệch chuẩn · 5 fold') }${table(['Tập','Accuracy','ROC-AUC','F1-score','Log loss'],['train','val','test'].map((s,i)=>[['Huấn luyện','Xác thực','Kiểm thử'][i],...['accuracy','roc_auc','f1','log_loss'].map(k=>avg(model,s,k))]))}</article>`
}
function age(){
 const prob=x=>x==null?'—':x<.001?'&lt; 0,001':f(x);
 return `<article>${head('Tuổi ảnh hưởng thế nào đến kết quả?', '', 'So sánh 4 mô hình MRI với mốc chỉ dùng tuổi. Các giá trị p đã hiệu chỉnh theo phương pháp Holm.')}
 ${table(['Mô hình','AUC gộp','p gộp','AUC cùng nhóm tuổi','p cùng nhóm tuổi'],models.map(k=>[names[k],f(value(k,'roc_auc')),prob(data[k].p),f(data[k].adjusted.auc),prob(data[k].adjusted.p_holm_vs_age_only)]))}</article>
 <div class="two"><article>${head('Trên toàn bộ mẫu','<span class="pill">225 người</span>')}<p>Cả bốn mô hình có AUC gộp cao hơn mốc tuổi. Sau hiệu chỉnh Holm, chưa có chênh lệch nào đạt mức ý nghĩa 5%.</p></article>
 <article>${head('Trong cùng nhóm tuổi','<span class="pill">2.369 cặp</span>')}<p>Khi chỉ so sánh hai người khác nhãn trong cùng nhóm tuổi, cả bốn mô hình đều vượt mốc tuổi ở mức ý nghĩa 5%. Mean MIL đạt AUC cao nhất (0,705).</p></article></div>
 ${hint('Phân nhóm giúp giảm ảnh hưởng của tuổi. Người trong cùng nhóm vẫn có thể chênh nhau nhiều tuổi, nên kết quả chưa chứng minh mô hình hoàn toàn độc lập với tuổi.')}`
}
const ids=[122,383,557,546,44,38,93,89],truth=['Non','Non','Very mild','Very mild','Mild','Mild','Moderate','Moderate'];
const pred=[['Non','Very mild','Very mild','Very mild','Mild','Very mild','Moderate','Moderate'],['Non','Mild','Very mild','Mild','Mild','Mild','Moderate','Moderate']];
function scan(i,col=0){
 const x=[11,278,545,812,1080],y=[86,369,653,936,1220,1503,1787,2070][i];
 return `<svg viewBox="0 0 243 243" class="scan" aria-hidden="true" overflow="hidden"><use href="#scans" x="-11" y="-${y}"/>${col?`<use class="overlay" href="#scans" x="-${x[col]}" y="-${y}" opacity="${opacity/100}"/>`:''}</svg>`
}
function mri(){
 return `${hint('Thí nghiệm 4 mức theo ảnh · 8 mẫu kiểm thử từ bảng Grad-CAM đã lưu. Các ảnh bên dưới thuộc thí nghiệm ResNet50 và VGG16 riêng, không thuộc bộ OASIS-1.')}
 <section class="board"><div class="head"><div class="flex wrap"><h2>Ảnh #${ids[sample]}</h2><span class="pill">Nhãn thật · ${truth[sample]}</span></div>${pick('Kiến trúc',['ResNet50','VGG16'],net,'net=+this.value')}</div>
 <div class="three">${['MRI gốc','Grad-CAM','Grad-CAM++'].map((title,j)=>`<div class="frame">${scan(sample,j?j+2*net:0)}${title}</div>`).join('')}</div>
 <div class="head"><div>Dự đoán <b style="color:${truth[sample]===pred[net][sample]?'#60e2d0':'#ffbc8c'}">${pred[net][sample]} · ${truth[sample]===pred[net][sample]?'Đúng':'Sai'}</b></div><label class="flex wrap">Độ đậm bản đồ <input type="range" min="0" max="100" value="${opacity}" oninput="fade(+this.value)"><span id="amount">${opacity}%</span></label></div>
 <div class="thumbs">${ids.map((n,i)=>`<button class="${i===sample?'pick':''}" onclick="sample=${i};render()">${scan(i)}#${n}</button>`).join('')}</div></section>
 <article>${head('Cách đọc bản đồ nhiệt')}<p>Màu nóng biểu thị vùng mà phương pháp ước lượng có ảnh hưởng lớn tới dự đoán. Bản đồ không xác định vị trí tổn thương. Hãy chọn mẫu #383 để xem trường hợp cả hai mô hình đều dự đoán sai.</p></article>`
}
function fade(n){opacity=n;$('amount').textContent=n+'%';document.querySelectorAll('.overlay').forEach(e=>e.setAttribute('opacity',n/100))}
function source(){return `<article>${head('Thiết kế thí nghiệm','<span class="pill">OASIS-1</span>')}
 <p>Nhóm chọn 225 người trên 35 tuổi và chia thành 5 fold theo bệnh nhân. Các lát cắt của cùng một người luôn thuộc cùng nhóm trong mỗi lần chia. Mỗi lần huấn luyện dùng 144 người để học, 36 người để xác thực và 45 người để kiểm thử.</p>
 <br>${table(['Mô hình','Cách tổng hợp thông tin'],[['Mean MIL','Lấy trung bình đặc trưng của các lát cắt'],['Attention MIL','Học trọng số cho các lát cắt'],['AttentionMS-Net','Kết hợp đặc trưng đa tỉ lệ và CBAM'],['ResNet50 + XGB','XGBoost trên đặc trưng từ ResNet50 đóng băng'],['Chỉ dùng tuổi','Mốc tham chiếu không sử dụng ảnh']])}</article>
 <article>${head('Nguồn dữ liệu nghiên cứu')}
 <details open><summary>Kaggle · result2.zip</summary><p>Điểm dự đoán, ngưỡng của từng fold và lịch sử huấn luyện trong outputs/oasis1/cv5. Cấu hình đã chọn lấy từ tệp metadata đi kèm trọng số. Dashboard chỉ lưu kết quả tổng hợp và tọa độ đường ROC.</p></details>
 <details><summary>Thí nghiệm cũ và ảnh minh họa</summary><p>Holdout lấy từ results/v1_holdout_seed42. Bảng 4 mức lấy từ README của repo. Màn hình MRI sử dụng XAI_results/comparison_grid.png. Hình não trên trang tổng quan là minh họa tạo bằng AI.</p></details>
 <details><summary>Giới hạn sử dụng</summary><p>Các trang nghiên cứu hiển thị kết quả đã lưu. Phân tích ảnh mới trong mục Phân tích MRI dùng mô hình nhị phân OASIS-1. Kết quả chỉ dùng để trình bày nghiên cứu.</p></details>
 <a class="link" href="https://github.com/minhphuctoiday/-Neuroscience-Alzheimer-disease-staging" target="_blank" rel="noopener">Mã nguồn nghiên cứu trên GitHub ${icon('arrow')}</a></article>`}
function past(){return `<article>${head('Thí nghiệm trước khi chạy 5-fold',pick('Thí nghiệm',['OASIS-1 · Holdout','Phân loại 4 mức'],previous,'previous=+this.value'))}
 ${previous?table(['Mô hình','Accuracy','Balanced acc.','Macro-F1','QWK','MCC','ROC-AUC'],legacy):overviewTable(k=>hold[k].test)}</article>
 ${hint(previous?'640 ảnh kiểm thử. Bộ ảnh không có mã bệnh nhân, nên có thể có ảnh của cùng một người ở cả tập huấn luyện và tập kiểm thử. Không so sánh trực tiếp với kết quả OASIS-1.':'Kết quả của một lần chia theo bệnh nhân, seed 42. Tập kiểm thử chỉ gồm 45 người, trong đó 16 người thuộc nhóm Demented.')}${previous?link('Xem mẫu Grad-CAM','mri'):link('Đối chiếu kiểm định chéo','cv')}`}
function popup(title,body){
 $('modal').innerHTML=head(title,`<button class="icon" aria-label="Đóng" onclick="$('modal').close()">${icon('close')}</button>`)+body;$('modal').showModal()
}
function exportData(){popup('Xuất báo cáo',`<p>Chọn định dạng để lưu hoặc trình chiếu kết quả.</p><button class="sec" onclick="downloadCSV(false)">${icon('down')}CSV · Kết quả gộp OASIS-1</button><button class="sec" onclick="downloadCSV(true)">${icon('down')}CSV · Ba tập của từng fold</button><button class="sec" onclick="$('modal').close();window.print()">${icon('print')}In hoặc lưu PDF · Trang hiện tại</button>`)}
function downloadCSV(each){
 const lines=[['model','fold','split','n',...cols]];
 for(const k of models){
 const add=(d,i,s)=>lines.push([names[k],i,s,d.n,...cols.map(c=>d[c].toFixed(6))]);
 if(each)folds.forEach(i=>['train','val','test'].forEach(s=>add(data[k].folds[i][s],i,s)));
 else add(data[k].pooled,'pooled','test')
 }
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeff'+lines.map(t=>t.join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}));a.download='OASIS1-'+(each?'folds':'pooled')+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000);$('modal').close()
}
function researchHelp(){popup('Hướng dẫn trình bày',`<p><b>1. Tổng quan</b><br>Đổi chỉ số và chọn một thanh để xem mô hình tương ứng.</p><p><b>2. So sánh mô hình</b><br>Chọn Attention MIL. Mô hình dự đoán đúng 164/225 người, với 16 âm tính giả và 45 dương tính giả.</p><p><b>3. Kiểm định chéo</b><br>Phân biệt ROC-AUC trung bình 5 fold và ROC-AUC gộp. Mở phần ảnh hưởng tuổi để giải thích mốc tham chiếu.</p><p><b>4. MRI & Grad-CAM</b><br>Chọn mẫu #383 và đổi kiến trúc để đối chiếu hai dự đoán sai.</p><button class="btn" onclick="$('modal').close()">Đã hiểu</button>`)}
$('modal').addEventListener('click',e=>{if(e.target===$('modal')&&e.target.getBoundingClientRect().top>e.clientY)$('modal').close()});
addEventListener('keydown',e=>{if(e.key==='Escape')drawer(false)});
addEventListener('hashchange',()=>load());


const levels=['Không sa sút','Rất nhẹ','Nhẹ','Trung bình'],level=x=>levels[['Non','Very mild','Mild','Moderate'].indexOf(x)];
const label=y=>y?'Có sa sút trí tuệ':'Không sa sút trí tuệ';

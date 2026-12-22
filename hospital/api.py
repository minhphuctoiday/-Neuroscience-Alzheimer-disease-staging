from gpu_monitor import gpu_snapshot
from contextlib import asynccontextmanager
from typing import Literal,Annotated
from pathlib import Path
from hashlib import sha256
from threading import Lock
import os,io,logging,secrets,time,math
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from fastapi import FastAPI,Response,Request,HTTPException,UploadFile,Form,File,Depends
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from PIL import Image,ImageOps
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from pydantic import BaseModel,Field,ConfigDict
from launch import connection,runtime
import inference
import mri_validator, medical_files, stage4, snapshots
# Only the primary admin is renamed on startup. Other accounts keep their names.
ADMIN_NAME = "Lưu Văn Hùng"

ph=PasswordHasher()
def db():
    return psycopg.connect(**connection(),row_factory=dict_row)
def log(c,u,a,t=''):
    c.execute('insert into events(actor,action,target) values(%s,%s,%s)',(u['name'],a,str(t)))
def sync_admin_name(c):
    name = ADMIN_NAME.strip()
    if not 1 <= len(name) <= 90:
        raise ValueError("ADMIN_NAME must contain 1 to 90 characters")
    changed = c.execute(
        """update users set name=%s
           where id=1 and role='admin' and name is distinct from %s returning id""",
        (name, name),
    ).fetchone()
    if changed:
        log(c, {'name': 'System'}, 'Cập nhật tên Admin từ api.py', changed['id'])

@asynccontextmanager
async def lifespan(app):
    with db() as c:
        c.execute(Path('schema.sql').read_text(encoding='utf-8-sig'))
        if not c.execute('select 1 from users limit 1').fetchone():
            with (runtime/'tai-khoan.txt').open('w',encoding='utf8') as f:
                for role,name in [('admin',ADMIN_NAME.strip()),('doctor','Bác sĩ')]:
                    pw=secrets.token_urlsafe(12)
                    email=role+'@bv.local'
                    c.execute('insert into users(name,email,role,password) values(%s,%s,%s,%s)',(name,email,role,ph.hash(pw)))
                    f.write(email+'    '+pw+'\n')
            for i,n in enumerate(['Mẫu A','Mẫu B','Mẫu C','Mẫu D','Mẫu E']):
                p=c.execute('insert into patients(name,year,sex,note) values(%s,%s,%s,%s) returning id',(n,1956+i*3,['Nam','Nữ'][i%2],'Hồ sơ giả lập để thử giao diện')).fetchone()
                c.execute("insert into studies(patient,author,sample) values(%s,(select id from users where role='doctor'),%s)",(p['id'],i))
        sync_admin_name(c)
    yield
app=FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','testserver'])
# Single localhost ASGI process. Exclude concurrent API calls during restoration.
inflight=0
restoring=False
@app.middleware('http')
async def local(req:Request,next_call):
    if req.method!='GET' and req.headers.get('x-bv')!='1':
        return Response(status_code=403)
    if int(req.headers.get('content-length') or 0)>100*1024**2:
        return JSONResponse({'detail':'Tổng dung lượng tối đa 100 MB.'},413)
    global inflight,restoring
    is_api=req.url.path.startswith('/api/')
    exclusive=is_api and req.method=='POST' and req.url.path.rstrip('/').endswith('/restore')
    if restoring or (exclusive and inflight):
        return JSONResponse({'detail':'Máy chủ đang bận. Thử lại khi không có tác vụ khác.'},409)
    if is_api:
        inflight+=1
        if exclusive: restoring=True
    try:
        r=await next_call(req)
    finally:
        if is_api:
            inflight-=1
            if exclusive: restoring=False
    r.headers['Cache-Control']='no-store'
    r.headers['X-Content-Type-Options']='nosniff'
    r.headers['X-Frame-Options']='SAMEORIGIN'
    return r
def reject(ok,msg='Bạn không có quyền thực hiện thao tác này.',code=403):
    if not ok: raise HTTPException(code,msg)
def token(s):return sha256(s.encode()).hexdigest()
def me(request:Request):
    with db() as c:
        u=c.execute("select u.id,u.name,email,role from users u join sessions s on u.id=s.uid where token=%s and expires>now() and active",(token(request.cookies.get('sid','')),)).fetchone()
    reject(u,'Vui lòng đăng nhập.',401)
    return u
def doctor(u=Depends(me)):
    reject(u['role']=='doctor')
    return u
def admin(u=Depends(me)):
    reject(u['role']=='admin')
    return u
class Credentials(BaseModel):
    email:str=Field(max_length=150)
    password:str=Field(max_length=128)
class Account(Credentials):
    role:Literal['doctor','admin']
    name:str=Field(min_length=1,max_length=90)
    active:bool=True
class Patient(BaseModel):
    model_config=ConfigDict(str_strip_whitespace=True)
    name:str=Field(min_length=1,max_length=90)
    sex:Literal['Nam','Nữ','Khác']
    year:int=Field(ge=1900,le=time.localtime().tm_year)
    note:str=Field(max_length=2000,default='')
class Settings(BaseModel):
    fold:int=Field(ge=0,le=4)
    model:str
    viewpatients:bool
class Review(BaseModel):
    note:str=Field(max_length=4000)
    net:int=Field(ge=0,le=1)
    finish:bool
    version:int
    slices:list[int]|None=Field(default=None,min_length=1,max_length=5)
# Local single-process login throttling. Reserve an attempt before password verification.
attempts=[]
login_lock=Lock()
dummy_hash=ph.hash(secrets.token_urlsafe(32))


@app.post('/api/login')
def login(form:Credentials,response:Response):
    email=form.email.lower().strip()
    with login_lock:
        now=time.monotonic()
        attempts[:]=[a for a in attempts if a[0]>now-60]
        recent=[a for a in attempts if a[1]==email]
        limited=attempts if len(attempts)>=48 else recent if len(recent)>=12 else []
        if limited:
            seconds=max(1,math.ceil(limited[0][0]+60-now))
            raise HTTPException(429,'Vui lòng chờ trước khi thử lại.',headers={'Retry-After':str(seconds)})
        entry=(now,email,object())
        attempts.append(entry)
    failed=False
    success=False
    try:
        with db() as c:
            u=c.execute('select * from users where email=%s and active',(email,)).fetchone()
            try:
                valid=ph.verify(u['password'] if u else dummy_hash,form.password)
            except VerificationError:
                valid=False
            if not u or not valid:
                failed=True
                raise HTTPException(401,'Email hoặc mật khẩu không đúng, hoặc tài khoản bị khóa.')
            sid=secrets.token_urlsafe(36)
            c.execute('delete from sessions where expires<=now()')
            c.execute("insert into sessions values(%s,%s,now()+interval '8 hours')",(token(sid),u['id']))
            log(c,u,'Đăng nhập')
        success=True
    finally:
        if not failed:
            with login_lock:
                attempts[:]=[a for a in attempts if a[1]!=email or a[0]>now] if success else [a for a in attempts if a is not entry]
    response.set_cookie('sid',sid,max_age=28800,httponly=True,samesite='strict')
    return True

@app.post('/api/logout')
def logout(request:Request,response:Response,u=Depends(me)):
    with db() as c:
        c.execute('delete from sessions where token=%s',(token(request.cookies['sid']),))
        log(c,u,'Đăng xuất')
    response.delete_cookie('sid')
    return True
@app.get('/api/state')
def state(u=Depends(me)):
    with db() as c:
        settings=c.execute('select model,fold,viewpatients from settings').fetchone()
        doc=u['role']=='doctor'
        st=dict(user=u,settings=settings,patients=[],studies=[],users=[],logs=[])
        st['counts']=c.execute('''select (select count(*) from patients) patients,
            count(*) total, count(*) filter(where stage<2) pending
            from studies where %s or author=%s''', (not doc,u['id'])).fetchone()
        if doc:
            st['patients']=c.execute('select * from patients order by id desc').fetchall()
            st['studies']=c.execute('select s.*,u.name as doctor from studies s join users u on u.id=s.author where s.author=%s order by s.id desc',(u['id'],)).fetchall()
        else:
            if settings['viewpatients']:
                st['patients']=c.execute('select id,name,sex,year from patients order by id desc').fetchall()
            st['users']=c.execute('select id,name,email,role,active from users order by id').fetchall()
            st['logs']=c.execute('select * from events order by id desc limit 300').fetchall()
        return st
@app.post('/api/patients/{id}')
def patient(id:int,v:Patient,u=Depends(doctor)):
    with db() as c:
        sql='update patients set name=%s,year=%s,sex=%s,note=%s where id=%s' if id else 'insert into patients(name,year,sex,note) values(%s,%s,%s,%s)'
        p=c.execute(sql+' returning id',(v.name,v.year,v.sex,v.note)+((id,) if id else ())).fetchone()
        reject(p,'Không tìm thấy hồ sơ',404)
        log(c,u,'Sửa hồ sơ' if id else 'Tạo hồ sơ','BN-'+str(p['id']))
        return p['id']
@app.post('/api/accounts/{id}')
def account(id:int,v:Account,u=Depends(admin)):
    reject(id!=u['id'],'Không thể tự thay đổi tài khoản quản trị đang dùng.',400)
    reject((id and not v.password) or len(v.password)>=10,'Mật khẩu cần ít nhất 10 ký tự.',400)
    with db() as c:
        email=v.email.strip().lower()
        reject('@' in email and v.name.strip() and not c.execute('select id from users where email=%s and id<>%s',(email,id)).fetchone(),'Tên/email không hợp lệ hoặc email đã tồn tại.',400)
        args=(v.name.strip(),email,v.role,v.active,ph.hash(v.password) if v.password else None)
        if id:
            old=c.execute('select name,role from users where id=%s for update',(id,)).fetchone()
            reject(old,'Không tìm thấy tài khoản.',404)
            if old['role']=='admin' or v.role=='admin':
                reject(v.name.strip()==old['name'],'Tên Admin chỉ được thay đổi trong mã nguồn.')
            c.execute('update users set name=%s,email=%s,role=%s,active=%s,password=coalesce(%s,password) where id=%s',args+(id,))
            c.execute('delete from sessions where uid=%s',(id,))
        else:c.execute('insert into users(name,email,role,active,password) values(%s,%s,%s,%s,%s)',args)
        log(c,u,('Sửa tài khoản' if v.active else 'Khóa tài khoản') if id else 'Thêm tài khoản',email)
    return True
@app.post('/api/settings')
def settings(v:Settings,u=Depends(admin)):
    reject(v.model in inference.ARCH,'Mô hình không hợp lệ',400)
    with db() as c:
        c.execute('update settings set model=%s,fold=%s,viewpatients=%s',(v.model,v.fold,v.viewpatients))
        log(c,u,'Cập nhật cấu hình',f'{v.model} · fold {v.fold} · xem hồ sơ {v.viewpatients}')
    return True
busy=Lock()
# The inference lock permits one active study per local server.
# Keep only its owner, opaque job id and phase, never patient data.
active_progress = None

@app.get('/api/progress/{job}')
def progress(job: str, u=Depends(doctor)):
    current = active_progress
    if current and current[:2] == (u['id'], job):
        return {'phase': current[2]}
    return {'phase': None}

@app.post('/api/studies')
def study(patient:int=Form(...),sample:int=Form(-1),net:int=Form(0),model:str=Form('attn_mil'),fold:int=Form(0),files:list[UploadFile]=File(default=[]),u=Depends(doctor),start:Annotated[int,Form()]=0,count:Annotated[int,Form()]=0,job:Annotated[str,Form(max_length=64)]=''):
    global active_progress
    reject((model in inference.ARCH or model=='stage4') and 0<=fold<=4 and net in (0,1),'Chọn lại mô hình.',400)
    reject((0<=sample<8 and not files) or (sample==-1 and 0<len(files)<=128),'Chọn 1–128 ảnh hoặc một mẫu.',400)
    with db() as c:
        reject(c.execute('select id from patients where id=%s',(patient,)).fetchone(),'Không tìm thấy hồ sơ',404)
    reject(0<=start<=2048 and 0<=count<=128,'Phạm vi lát cắt không hợp lệ.',400)
    raw=[];maps=[];result=None
    if files:
        reject(busy.acquire(False),'Hệ thống đang xử lý một ca khác. Hãy thử lại sau.',409)
        tick=time.perf_counter()
        try:
            try:
                active_progress = (u['id'], job, 1)
                imported=medical_files.read(files,start,count or (1 if model=='stage4' else 0))
            except medical_files.Invalid as exc:
                raise HTTPException(422,str(exc)) from exc
            if imported:
                raw,source=imported
            else:
                pixels=0
                for position,file in enumerate(files,1):
                    try:
                        with Image.open(file.file,formats=('PNG','JPEG')) as img:
                            pixels+=img.width*img.height
                            reject(min(img.size)>=32 and max(img.size)<=2048 and pixels<=24000000,'Ảnh cần mỗi chiều 32–2048 px và tổng tối đa 24 triệu pixel.',400)
                            raw.append(inference.png(ImageOps.exif_transpose(img).convert('L')))
                    except (OSError,ValueError,Image.DecompressionBombError):
                        raise HTTPException(400,f'Ảnh số {position} không hợp lệ, chỉ nhận PNG và JPEG.')
                source=dict(format='PNG/JPEG',count=len(raw))
            reject(model!='stage4' or len(raw)==1,'Mô hình bốn mức chỉ nhận một lát cắt.',422)
            try:
                active_progress = (u['id'], job, 2)
                screening,gray,features = mri_validator.validate(
                    raw, None if imported else [file.filename for file in files], return_inputs=True)
            except mri_validator.Rejected as exc:
                raise HTTPException(422, str(exc)) from exc
            except Exception as exc:
                logging.exception('MRI input screening failed')
                raise HTTPException(503, 'Bộ lọc MRI chưa sẵn sàng. Đã dừng phân tích. Kiểm tra trọng số mri_validator.pth và nhật ký máy chủ.') from exc
            try:
                active_progress = (u['id'], job, 3)
                if model=='stage4':
                    result,maps=stage4.predict(raw,features=features)
                else:
                    result,maps=inference.analyze(raw,model,fold,gray=gray)
                del gray,features
                result['input']=source
                result['elapsed_ms']=round((time.perf_counter()-tick)*1000)
                result['screening'] = screening
            except Exception:
                logging.exception('Inference failed')
                raise HTTPException(503,'Không thể chạy mô hình. Kiểm tra cấu hình, tệp trọng số và nhật ký máy chủ.')
            observations['accepted']+=1
            observations['last_ms']=result['elapsed_ms']
        except HTTPException as exc:
            observations['rejected' if exc.status_code<500 else 'failed']+=1
            raise
        finally:
            active_progress = None
            busy.release()
    with db() as c:
        s=c.execute('insert into studies(patient,author,sample,net,total,result) values(%s,%s,%s,%s,%s,%s) returning id',(patient,u['id'],sample,net,len(raw) or 1,Jsonb(result) if result else None)).fetchone()['id']
        if raw:c.cursor().executemany('insert into images values(%s,%s,%s)',[(s,i,b) for i,b in enumerate(raw+maps)])
        log(c,u,'Phân tích '+model if raw else 'Mở mẫu 4 mức','MRI-'+str(s))
        return s
@app.get('/api/images/{study}/{idx}')
def image(study:int,idx:int,u=Depends(doctor)):
    with db() as c:
        r=c.execute('select i.content from images i join studies s on s.id=i.study where i.study=%s and i.idx=%s and s.author=%s',(study,idx,u['id'])).fetchone()
        reject(r,'Không tìm thấy ảnh',404)
        return Response(bytes(r['content']),media_type='image/png')
@app.post('/api/reviews/{id}')
def review(id:int,v:Review,u=Depends(doctor)):
    reject(not v.finish or v.note.strip(),'Cần ghi nhận xét trước khi hoàn tất.',400)
    with db() as c:
        current=c.execute('''select total,snapshot from studies
            where id=%s and author=%s and version=%s and stage<2 for update''',
            (id,u['id'],v.version)).fetchone()
        reject(current,'Ca không thuộc bạn, đã thay đổi hoặc đã hoàn tất. Hãy tải lại trang.',409)
        chosen=v.slices if v.slices is not None else (current['snapshot'] or {}).get('slices',[0])
        reject(len(set(chosen))==len(chosen) and all(0<=i<current['total'] for i in chosen),
               'Lát cắt trên phiếu bị trùng hoặc không thuộc ca này.',422)
        r=c.execute('''update studies s set note=%s,net=%s,stage=%s,version=s.version+1,updated=now(),
        snapshot=jsonb_build_object('name',p.name,'year',p.year,'sex',p.sex,'reviewer',%s::text,'slices',%s::jsonb)
        from patients p where s.patient=p.id and s.id=%s and s.version=%s and s.stage<2 and s.author=%s returning s.id''',
        (v.note,v.net,2 if v.finish else 1,u['name'],Jsonb(chosen),id,v.version,u['id'])).fetchone()
        reject(r,'Ca không thuộc bạn, đã thay đổi hoặc đã hoàn tất. Hãy tải lại trang.',409)
        log(c,u,'Hoàn tất phiếu' if v.finish else 'Lưu nháp','MRI-'+str(id))
    return True
ops_lock=Lock()
started=time.monotonic()
observations={'accepted':0,'rejected':0,'failed':0,'last_ms':None}


@app.get('/api/monitor')
def monitor(u=Depends(admin)):
    import psutil,shutil
    with db() as c:
        info=c.execute("""SELECT pg_database_size(current_database()) AS bytes,
            (SELECT count(*) FROM sessions WHERE expires>now()) AS sessions,
            (SELECT count(*) FROM images) AS images""").fetchone()
        daily=c.execute("""SELECT day::date AS day,count(s.id) AS total,
            count(s.id) FILTER(WHERE s.stage=2) AS done
            FROM generate_series(current_date-6,current_date,'1 day'::interval) day
            LEFT JOIN studies s ON s.created::date=day::date GROUP BY day ORDER BY day""").fetchall()
        counts=c.execute("""SELECT coalesce(result->>'key','sample') AS model,count(*) AS total,
             count(*) FILTER(WHERE stage=2) AS done FROM studies GROUP BY 1 ORDER BY 2 DESC""").fetchall()
    try:
        metrics=dict(stage4.load()[2])
        report=stage4.WEIGHTS.with_name('screened.json')
        if report.exists() and report.stat().st_mtime>=stage4.WEIGHTS.stat().st_mtime:
            import json
            metrics['screened']=json.loads(report.read_text(encoding='utf8'))
    except Exception:
        metrics=None
    return dict(gpus=gpu_snapshot(),cpu=psutil.cpu_percent(interval=.1),ram=psutil.virtual_memory().percent,
        free=shutil.disk_usage(runtime).free,uptime=int(time.monotonic()-started),
        busy=busy.locked(),db=info,daily=daily,counts=counts,screening=dict(observations),
        backups=snapshots.inventory(),four=metrics,
        validator=mri_validator.WEIGHTS.is_file(),weights=(inference.ROOT/'result2.zip').is_file())


class Restore(BaseModel):
    password:str=Field(min_length=1,max_length=128)
    confirm:str


@app.post('/api/backups')
def backup(u=Depends(admin)):
    reject(ops_lock.acquire(False),'Đang thực hiện một tác vụ sao lưu.',409)
    try:
        with db() as c:
            c.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ')
            name=snapshots.save(c)
            log(c,u,'Sao lưu dữ liệu',name)
        return {'id':name}
    finally:
        ops_lock.release()


@app.post('/api/backups/{name}/verify')
def verify_backup(name:str,u=Depends(admin)):
    try:
        with db() as c:
            counts=snapshots.load(c,name,temporary=True)
            c.rollback()
            log(c,u,'Kiểm tra bản sao',name)
        return counts
    except Exception as exc:
        raise HTTPException(422,'Không đọc được bản sao hoặc kiểm tra toàn vẹn thất bại.') from exc


@app.post('/api/backups/{name}/restore')
def restore(name:str,v:Restore,response:Response,u=Depends(admin)):
    reject(v.confirm==name,'Nhập lại chính xác mã sao lưu.',400)
    reject(ops_lock.acquire(False),'Đang sao lưu hoặc khôi phục.',409)
    try:
        with db() as c:
            account=c.execute("SELECT password FROM users WHERE id=%s AND active AND role='admin'",(u['id'],)).fetchone()
            try:
                valid=account and ph.verify(account['password'],v.password)
            except VerificationError:
                valid=False
            reject(valid,'Mật khẩu Admin không đúng.',403)
            c.execute("SET LOCAL lock_timeout='5s'")
            c.execute("LOCK TABLE users,settings,patients,studies,images,events,sessions IN ACCESS EXCLUSIVE MODE")
            previous=snapshots.save(c)
            counts=snapshots.load(c,name,temporary=False)
            sync_admin_name(c)
            log(c,u,'Khôi phục dữ liệu',name+' · Bản trước khôi phục '+previous)
        response.delete_cookie('sid')
        return dict(previous=previous,counts=counts)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(409,'Khôi phục thất bại. Giao dịch đã được hoàn tác.') from exc
    finally:
        ops_lock.release()

app.mount('/',StaticFiles(directory='dist',html=True),name='ui')

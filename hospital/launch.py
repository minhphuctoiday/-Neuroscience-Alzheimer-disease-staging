import os,subprocess,sys,secrets,time
from pathlib import Path
import psycopg
root=Path(__file__).resolve().parent
os.chdir(root)
runtime=root/'private'
runtime.mkdir(exist_ok=True)
cluster=runtime/'pgdata'
binpath=root/'node_modules/@embedded-postgres/windows-x64/native/bin'
pwd=runtime/'pg.key'
def pg(exe,*args,check=True):
    return subprocess.run([str(binpath/(exe+'.exe')),*map(str,args)],check=check,creationflags=subprocess.CREATE_NO_WINDOW)
def connection():
    return dict(host='127.0.0.1',port=55439,dbname='postgres',user='hospital',password=pwd.read_text().strip(),connect_timeout=4)
def startdb():
    if not (cluster/'PG_VERSION').exists():
        if not pwd.exists(): pwd.write_text(secrets.token_urlsafe(36))
        pg('initdb','-D',cluster,'-U','hospital','-A','scram-sha-256','--pwfile='+str(pwd),'-E','UTF8','--locale=C')
    if pg('pg_ctl','-D',cluster,'status',check=False).returncode:
        pg('pg_ctl','-D',cluster,'-l',runtime/'pg.log','-o','-p 55439 -h 127.0.0.1','-w','start')
    with psycopg.connect(**connection()) as c:
        print(c.execute('select version()').fetchone()[0])
if __name__=='__main__':
    if 'stop' in sys.argv:
        pg('pg_ctl','-D',cluster,'stop','-m','fast')
    else:
        startdb()
        if 'db' not in sys.argv:
            import uvicorn
            uvicorn.run('api:app',host='127.0.0.1',port=8765,access_log=False)

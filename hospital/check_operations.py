"""Launch an isolated copy of the application for Edge + Playwright tests."""
import gzip,os,socket,subprocess,tempfile,threading,time,uuid
from pathlib import Path
import uvicorn,psycopg
from psycopg import sql
from psycopg.rows import dict_row
import api,snapshots
from test_operations import make_dcm,nii
from launch import connection


def run():
    name='mri_browser_'+uuid.uuid4().hex
    cfg={**connection(),'dbname':name}
    with psycopg.connect(**connection(),autocommit=True) as control, tempfile.TemporaryDirectory() as temp:
        control.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
        try:
            api.db=lambda:psycopg.connect(**cfg,row_factory=dict_row)
            api.runtime=Path(temp)
            snapshots.FOLDER=api.runtime/'backups'
            (api.runtime/'volume.nii.gz').write_bytes(gzip.compress(nii()))
            for i in range(2):
                (api.runtime/f'{i}.dcm').write_bytes(make_dcm(i).file.read())
            sock=socket.socket()
            sock.bind(('127.0.0.1',0))
            url='http://127.0.0.1:'+str(sock.getsockname()[1])+'/'
            server=uvicorn.Server(uvicorn.Config(api.app,log_level='error'))
            thread=threading.Thread(target=server.run,kwargs={'sockets':[sock]})
            thread.start()
            try:
                for _ in range(120):
                    if server.started:break
                    time.sleep(.25)
                if not server.started:raise RuntimeError('Test server failed')
                subprocess.run(['node','check_operations.cjs'],env={**os.environ,'TEMP_APP':temp,'TEMP_URL':url},
                               check=True,timeout=160)
            finally:
                server.should_exit=True
                thread.join(timeout=30)
        finally:
            control.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(name)))


if __name__=='__main__':
    run()

"""Local PostgreSQL snapshots. Use a single transaction and fixed table names."""
from pathlib import Path
from datetime import datetime, timezone
import secrets, re, hmac, json, zipfile
from launch import runtime

FOLDER = runtime/'backups'
TABLES = ('users','settings','patients','studies','images','events')
SERIAL = ('users','patients','studies','events')
FORMAT = 'mri-pg-copy-v1'
SCHEMA = Path(__file__).with_name('schema.sql')


def archive(name):
    if not re.fullmatch(r'\d{8}-\d{6}-[0-9a-f]{8}',name):
        raise ValueError('Invalid backup name')
    return FOLDER/(name+'.zip')


def digest(stream):
    key = (FOLDER/'backup.key').read_bytes()
    if len(key)!=32:
        raise ValueError('Invalid key')
    value = hmac.new(key,digestmod='sha256')
    while block := stream.read(1024*1024):
        value.update(block)
    return value.hexdigest()


def inventory():
    items = []
    for f in sorted(FOLDER.glob('*.zip'), reverse=True):
        if f.is_file() and not f.is_symlink() and re.fullmatch(r'\d{8}-\d{6}-[0-9a-f]{8}',f.stem):
            items.append(dict(id=f.stem,size=f.stat().st_size,created=f.stat().st_mtime))
    return items


def save(c):
    FOLDER.mkdir(exist_ok=True,parents=True)
    key = FOLDER/'backup.key'
    if not key.exists():
        if inventory():
            raise ValueError('Missing backup key')
        with key.open('xb') as f:
            f.write(secrets.token_bytes(32))
    name = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-')+secrets.token_hex(4)
    target = archive(name)
    tmp = target.with_suffix('.part')
    try:
        with zipfile.ZipFile(tmp,'x',zipfile.ZIP_DEFLATED,compresslevel=2) as out:
            counts = {}
            for table in TABLES:
                counts[table] = c.execute(f'SELECT count(*) AS n FROM {table}').fetchone()['n']
                with c.cursor().copy(f'COPY {table} TO STDOUT (FORMAT BINARY)') as source, out.open(table,'w',force_zip64=True) as dest:
                    for row in source:
                        dest.write(row)
            out.writestr('manifest.json',json.dumps(dict(format=FORMAT,counts=counts,screen_fold=True)))
        with tmp.open('rb') as stream:
            target.with_suffix('.sig').write_text(digest(stream), encoding='ascii')
        tmp.replace(target)
        return name
    finally:
        tmp.unlink(missing_ok=True)


def load(c,name,*,temporary):
    path = archive(name)
    with path.open('rb') as stream:
        if not hmac.compare_digest(digest(stream), path.with_suffix('.sig').read_text(encoding='ascii')):
            raise ValueError('Invalid signature')
        stream.seek(0)
        with zipfile.ZipFile(stream) as data:
            manifest = json.loads(data.read('manifest.json'))
            if manifest.get('format')!=FORMAT:
                raise ValueError('Unknown format')
            if temporary:
                c.execute('SET LOCAL search_path TO pg_temp')
                schema = SCHEMA.read_text(encoding='utf-8-sig')
                c.execute(schema.replace('create table if not exists','create temporary table'))
                c.execute('DELETE FROM settings')
            else:
                c.execute('TRUNCATE sessions,users,settings,patients,studies,images,events RESTART IDENTITY')
            for table in TABLES:
                target = 'settings(id,model,fold,viewpatients)' if table=='settings' and not manifest.get('screen_fold') else table
                with data.open(table) as f, c.cursor().copy(f'COPY {target} FROM STDIN (FORMAT BINARY)') as dest:
                    while chunk := f.read(1024*1024):
                        dest.write(chunk)
                actual = c.execute(f'SELECT count(*) AS n FROM {table}').fetchone()['n']
                if actual!=manifest['counts'][table]:
                    raise ValueError('Count mismatch')
            if not c.execute("SELECT 1 FROM users WHERE role='admin' AND active").fetchone():
                raise ValueError('Missing active admin')
            if not c.execute('SELECT 1 FROM settings WHERE id=1').fetchone():
                raise ValueError('Missing settings')
            if not temporary:
                for table in SERIAL:
                    next_id = c.execute(f'SELECT coalesce(max(id),0)+1 AS n FROM {table}').fetchone()['n']
                    c.execute(f'ALTER SEQUENCE {table}_id_seq RESTART WITH {int(next_id)}')
            return manifest['counts']

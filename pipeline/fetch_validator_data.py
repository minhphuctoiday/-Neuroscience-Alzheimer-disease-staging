"""Download selected ZIP ranges and Imagenette locally. See hospital/README.md."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
import io
from pathlib import Path
import shutil
import tarfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1] / 'hospital/local-artifacts/mri-data'
URL = 'https://huggingface.co/datasets/PrateekShetty2552/Medical-Modality-Dataset/resolve/main/modality_dataset.zip'
PHOTOS = 'https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz'
SIZE = 821261597
START = SIZE - 2001000
COUNTS = {'CT_Head':199, 'MRI_Brain':900, 'MRI_Spine':260,
          'XRAY_Chest':125, 'CT_Chest':75, 'US_Kidney':100}


def fetch(start, stop):
    req = urllib.request.Request(URL, headers={'Range':f'bytes={start}-{stop-1}'})
    with urllib.request.urlopen(req, timeout=90) as response:
        if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{stop-1}/{SIZE}':
            raise RuntimeError('Unexpected ZIP range or version')
        data = response.read()
        if len(data) != stop-start:
            raise RuntimeError('Truncated ZIP range')
        return data


class RemoteZip(io.RawIOBase):
    """Seek in a ZIP with just the central directory and one member range in memory."""
    def __init__(self, tail, start=0, part=b''):
        self.tail, self.start, self.part, self.pos = tail, start, part, 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, SIZE)[whence] + offset
        return self.pos

    def read(self, size=-1):
        start = self.pos
        end = SIZE if size < 0 else min(SIZE, start+size)
        if start >= START:
            data = self.tail[start-START:end-START]
        elif self.start <= start <= end <= self.start + len(self.part):
            data = self.part[start-self.start:end-self.start]
        else:
            raise ValueError('Requested range outside downloaded data')
        self.pos += len(data)
        return data


def collect(label, rows, tail):
    folder = ROOT / label
    folder.mkdir(exist_ok=True)
    start, stop = rows[0].header_offset, rows[-1].header_offset
    if all((folder / Path(r.filename).name).is_file() and
           (folder / Path(r.filename).name).stat().st_size == r.file_size for r in rows[:-1]):
        return
    with zipfile.ZipFile(RemoteZip(tail, start, fetch(start, stop))) as reader:
        for row in rows[:-1]:
            (folder / Path(row.filename).name).write_bytes(reader.read(row.filename))


def photos():
    path = ROOT / 'imagenette2-160.tgz'
    if not path.exists():
        tmp = path.with_suffix('.part')
        with urllib.request.urlopen(PHOTOS, timeout=120) as response, tmp.open('wb') as out:
            shutil.copyfileobj(response, out)
        tmp.replace(path)
    folder = ROOT / 'photos'
    folder.mkdir(exist_ok=True)
    counts = Counter()
    with tarfile.open(path) as tar:
        for item in tar:
            p = Path(item.name)
            if item.isfile() and p.suffix.lower()=='.jpeg' and not p.name.startswith('.') and counts[p.parent.name]<44:
                (folder/p.name).write_bytes(tar.extractfile(item).read())
                counts[p.parent.name] += 1


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    index = ROOT / 'index.dat'
    if not index.exists():
        index.write_bytes(fetch(START, SIZE))
    tail = index.read_bytes()
    groups = defaultdict(list)
    with zipfile.ZipFile(RemoteZip(tail)) as archive:
        for item in archive.infolist():
            if not item.is_dir():
                groups['_'.join(Path(item.filename).parent.parts[-2:])].append(item)
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(photos)]
        for label, n in COUNTS.items():
            rows = groups[label][:n+1]
            if len(rows) != n+1:
                raise ValueError('Missing image group: '+label)
            jobs.append(pool.submit(collect, label, rows, tail))
        for job in jobs:
            job.result()


if __name__ == '__main__':
    main()

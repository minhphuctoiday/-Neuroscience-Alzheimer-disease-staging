"""Train an image-level research classifier separately from the OASIS studies."""
from pathlib import Path
import io, sys, os, json, urllib.request, shutil
from hashlib import sha256
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

APP = Path(__file__).resolve().parents[1] / 'hospital'
sys.path.insert(0, str(APP))
os.environ.setdefault('TORCH_HOME',str(APP/'private/torch'))
import mri_validator as mv

ROOT = APP/'local-artifacts/stage4'
FILES = {'train':'c08a401c53fe5312', 'test':'44110b9df98c5585'}
# Source order: Mild, Moderate, Non, Very Mild. UI order: Non, Very Mild, Mild, Moderate.
LABELS = (2,3,0,1)


def extract(part, net, seen):
    path = ROOT/(part+'.parquet')
    if not path.exists():
        url = f'https://huggingface.co/datasets/Falah/Alzheimer_MRI/resolve/main/data/{part}-00000-of-00001-{FILES[part]}.parquet'
        with urllib.request.urlopen(url,timeout=180) as r, path.with_suffix('.tmp').open('wb') as f:
            shutil.copyfileobj(r,f)
        path.with_suffix('.tmp').replace(path)
    xs, ys = [], []
    source = pq.ParquetFile(path)
    if source.metadata.num_rows != {'train':5120,'test':1280}[part]:
        raise ValueError('Unexpected dataset revision')
    for batch in source.iter_batches(batch_size=32):
        images = []
        for row in batch.to_pylist():
            with Image.open(io.BytesIO(row['image']['bytes'])) as im:
                image = np.asarray(im.convert('L'))
            key = sha256(image.tobytes()).digest()
            if key in seen:
                continue
            seen.add(key)
            images.append(image)
            ys.append(LABELS[row['label']])
        if images:
            xs.append(mv.embed(net,images))
        if len(ys)%512==0:
            print(part,len(ys),flush=True)
    return np.concatenate(xs),np.array(ys)


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    # Use the same frozen ImageNet extractor as the live MRI filter.
    net = mv.load_validator()[0]
    seen = set()
    x,y = extract('train',net,seen)
    a,b = train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
    def fit(indices,c):
        return LogisticRegression(C=c,class_weight='balanced',max_iter=1200).fit(x[indices],y[indices])
    def quality(c):
        return f1_score(y[b],fit(a,c).predict(x[b]),average='macro')
    c = max([10,100,1000],key=quality)
    model = fit(np.arange(len(y)),c)
    z,t = extract('test',net,seen)
    coef,bias = model.coef_.astype('float32'),model.intercept_.astype('float32')
    pred = (z@coef.T+bias).argmax(1)
    metrics = dict(train=len(y),test=len(t),C=c,accuracy=accuracy_score(t,pred),
                   macro_f1=f1_score(t,pred,average='macro'),matrix=confusion_matrix(t,pred).tolist(),
                   source='Falah/Alzheimer_MRI',version='stage4-v1')
    print(metrics,flush=True)
    tmp = ROOT/'classifier.tmp.npz'
    np.savez(tmp,coef=coef,bias=bias,metrics=json.dumps(metrics))
    tmp.replace(ROOT/'classifier.npz')
    (ROOT/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')


if __name__ == '__main__':
    with threadpool_limits(limits=3, user_api='blas'):
        main()

"""Run from hospital with its venv: python ../pipeline/train_validator.py"""
from pathlib import Path
import os
import sys
import json
import random
from hashlib import sha256
from collections import Counter
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'hospital'
sys.path.insert(0, str(APP))
os.environ.setdefault('TORCH_HOME', str(APP / 'private/torch'))
from mri_validator import WEIGHTS, backbone, embed, quality, Rejected

DATA = WEIGHTS.parent / 'mri-data'
EXPECTED = {'MRI_Brain':900, 'CT_Head':199, 'CT_Chest':75, 'MRI_Spine':260,
            'XRAY_Chest':125, 'US_Kidney':100, 'photos':440}


def records():
    # Never split the slices of a single OASIS subject across partitions.
    for split, name in enumerate(['OAS1_0003', 'OAS1_0028', 'OAS1_0034']):
        paths = sorted((ROOT/'demo_mri'/name).glob('*.jpg'))
        if not paths:
            raise FileNotFoundError(name)
        for path in paths:
            yield split, 'OASIS', path
    rng = random.Random(42)
    for group, minimum in EXPECTED.items():
        paths = sorted((DATA/group).glob('*'))
        if len(paths) < minimum:
            raise ValueError(f'{group}: expected {minimum} files, found {len(paths)}')
        rng.shuffle(paths)
        for i, path in enumerate(paths):
            yield (1 if i%5==0 else 2 if i%5==1 else 0), group, path


def extract(net):
    seen, skipped, batch, rows, features = set(), Counter(), [], [], []
    for split, group, path in records():
        with Image.open(path) as img:
            gray = np.asarray(ImageOps.exif_transpose(img).convert('L'))
        digest = sha256(gray.tobytes()).digest()
        if digest in seen:
            skipped['duplicate'] += 1
            continue
        seen.add(digest)
        try:
            quality(gray, 1)
        except Rejected:
            skipped['quality'] += 1
            continue
        rows.append((split, group))
        batch.append(gray)
        if len(batch)==32:
            features.append(embed(net, batch))
            batch.clear()
    if batch:
        features.append(embed(net, batch))
    return np.concatenate(features), np.array([a for a,b in rows]), np.array([b for a,b in rows]), skipped


def main():
    net = backbone(pretrained=True)
    x, split, group, skipped = extract(net)
    y = np.isin(group, ['MRI_Brain','OASIS'])
    train, val, test = (split==s for s in range(3))
    head = LogisticRegression(C=20, class_weight='balanced', max_iter=1000)
    # Prioritize head CT, which can resemble brain MRI.
    head.fit(x[train], y[train], sample_weight=np.where(group[train]=='CT_Head', 4., 1.))
    coef, bias = head.coef_[0].astype('float32'), float(head.intercept_[0])
    scores = x @ coef + bias
    # Select on validation only. Split the gap above the strongest negative.
    negative_max = scores[val & ~y].max()
    next_positive = scores[val & y & (scores > negative_max)].min()
    threshold = float((negative_max + next_positive) / 2)
    if not np.isfinite(threshold):
        raise ValueError('Validation did not separate classes')
    profile = 'mobilenet-v3-small-v2'
    report = dict(profile=profile, threshold=threshold, skipped=dict(skipped),
                  train=dict(Counter(group[train])))
    for name, mask in [('validation', val), ('test', test)]:
        pred = scores >= threshold
        tn, fp, fn, tp = confusion_matrix(y[mask], pred[mask], labels=[False,True]).ravel().tolist()
        report[name] = dict(tp=tp, tn=tn, fp=fp, fn=fn,
            sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
            errors=dict(Counter(group[mask & (pred!=y)])), counts=dict(Counter(group[mask])))
    if (scores[group=='OASIS'] < threshold).any():
        print('Warning: some OASIS slices were rejected')
    tmp = WEIGHTS.with_suffix('.tmp')
    torch.save(dict(version=1, features=net.state_dict(), coef=torch.from_numpy(coef),
                    bias=bias, threshold=threshold, profile=profile), tmp)
    tmp.replace(WEIGHTS)
    metrics = json.dumps(report, indent=2)
    WEIGHTS.with_suffix('.json').write_text(metrics, encoding='utf8')
    print(metrics)


if __name__ == '__main__':
    main()

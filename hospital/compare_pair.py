"""Compare one local scan with held-out Kaggle predictions (multiple scans)."""
import csv
import zipfile
import inference as app
import mri_validator
import torch
import numpy as np
from pipeline.preprocessing.transforms import SlicePreprocessor, to_model_tensor


def compare(models=('attn_mil', 'xgb')):
    with zipfile.ZipFile(app.ROOT/'result2.zip') as z:
        data = z.read('outputs/oasis1/cv5/pooled/predictions/attn_mil_noclahe_s42.csv')
        refs = {r['patient_id']: r for r in csv.DictReader(data.decode().splitlines())}
    for fold in range(5):
        app.screening_model(fold)
    for key in models:
        folder = app.ROOT/'result3/outputs/oasis1_cdr3/cv5/pooled/predictions'
        with (folder/(key+'_noclahe_s42.csv')).open() as f:
            stages = {r['patient_id']: r for r in csv.DictReader(f)}
        cases = sorted((app.ROOT/'demo_mri').glob('OAS1_*'))
        assert cases
        for path in cases:
            a, b = refs[path.name], stages[path.name]
            files = sorted(path.glob('*.jpg'), key=lambda p:int(p.stem.split('_')[-1]))
            raw = [p.read_bytes() for p in files]
            gray = mri_validator.check_series(raw, [p.name for p in files])
            result, _ = app.analyze_pair(raw, key, int(b['fold']), int(a['fold']), gray=gray)
            s = result['screening']
            assert s['threshold'] == float(a['threshold'])
            assert result['agreement'] == (s['positive'] == bool(result['level']))
            model, cfg, _ = app.screening_model(s['fold'])
            prep = SlicePreprocessor(cfg.preprocessing)
            norm = cfg.preprocessing.normalize
            t = to_model_tensor(np.stack([prep(g)[0] for g in gray]), norm.mean, norm.std)
            with torch.inference_mode():
                full = model(t[None], torch.ones((1,len(gray)), dtype=torch.bool))
                np.testing.assert_allclose(full['logits'].softmax(-1)[0,1].item(),s['score'],atol=1e-5)
            v3, _ = app.analyze(raw, key, result['fold'], gray=gray)
            np.testing.assert_allclose(v3['scores'],result['scores'],atol=1e-5)
            print(path.name,key,result['device'],'V2',s['fold'],s['score'],a['p_pos'],int(s['positive']),a['pred'],
                  'V3',result['fold'],result['level'],b['pred'],'max delta',
                  max(abs(p-float(b[f'p_{i}'])) for i,p in enumerate(result['scores'])),flush=True)


if __name__ == '__main__':
    compare()

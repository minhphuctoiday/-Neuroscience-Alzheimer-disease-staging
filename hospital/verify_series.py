"""Compare app outputs from compare_v3.py auto to the original evaluation code on identical slices."""
import json, tempfile, csv
import inference as app
import torch
import pandas as pd
import numpy as np
from pipeline.config import Cfg
from pipeline.data.guard import open_test
from pipeline.data.prepare import Prepared
from pipeline.data.datasets import BagDataset
from pipeline.training.engine import make_loader, predict_bags
from pipeline.training.train_xgb import patient_features,predict_booster

def check():
    reports=app.BASE/'private'
    rows=json.loads((reports/'v3-auto.json').read_text())
    cpu=json.loads((reports/'v3-cpu.json').read_text())
    assert len(rows)==len(cpu)==12
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for row,baseline in zip(rows,cpu):
        key,fold,case=row['model'],row['fold'],row['case']
        assert (key,fold,case)==(baseline['model'],baseline['fold'],baseline['case'])
        np.testing.assert_allclose(row['scores'],baseline['scores'],rtol=0,atol=1e-4)
        model,cfg=app.load(key,fold,device.type)
        files=sorted((app.ROOT/'demo_mri'/case).glob('*.jpg'),key=lambda p:int(p.stem.split('_')[-1]))
        with (app.ROOT/'result3/outputs/oasis1_cdr3/cv5/pooled/predictions'/(key+'_noclahe_s42.csv')).open() as f:
            ref=next(r for r in csv.DictReader(f) if r['patient_id']==case)
        assert int(ref['fold'])==fold
        table=pd.DataFrame([dict(patient_id=case,bag_id=case,split='test',label_idx=int(ref['y_true']),
            path=p.name,slice=i,session='MR1',scan=1) for i,p in enumerate(files)])
        with tempfile.TemporaryDirectory() as temp,open_test('final evaluation'):
            d=cfg.to_dict()
            d['paths'].update(data_root=str(files[0].parent),cache_dir=temp)
            d['train'].update(num_workers=0,amp=False)
            d['xgb']['extract_batch']=8
            cfg=Cfg(d)
            if key=='xgb':
                prepared=Prepared(None,None,'demo',table,'demo',{})
                _,x,_=patient_features(cfg,prepared,'test',device)
                probs=predict_booster(model[1],x,3)[0]
            else:
                ds=BagDataset(cfg,'test',train=False,manifest=table)
                bags=predict_bags(model,make_loader(ds,1,False,cfg),device,False,3,0)
                probs=bags.loc[0,['p_0','p_1','p_2']].to_numpy(dtype=float)
        print(key,case,'difference',np.abs(probs-row['scores']).max(),flush=True)
        np.testing.assert_allclose(probs,row['scores'],rtol=0,atol=1e-4)

if __name__=='__main__':
    check()

"""Compare single-series demo cases against Kaggle patient-level probabilities."""
import csv, json, sys, time
import numpy as np
import psutil
import inference
import mri_validator as mv
import torch

def run(mode):
    folder=inference.ROOT/'result3/outputs/oasis1_cdr3/cv5/pooled/predictions'
    proc=psutil.Process()
    rows=[]
    for key in inference.ARCH:
        with (folder/(key+'_noclahe_s42.csv')).open() as f:
            refs={r['patient_id']:r for r in csv.DictReader(f)}
        for path in sorted((inference.ROOT/'demo_mri').glob('OAS1_*')):
            ref=refs[path.name]
            files=sorted(path.glob('*.jpg'),key=lambda p:int(p.stem.split('_')[-1]))
            raw=[p.read_bytes() for p in files]
            times=[]
            for _ in range(4 if key=='attn_mil' and path.name=='OAS1_0003' else 1):
                start=time.perf_counter()
                gray=mv.check_series(raw,[p.name for p in files])
                r,maps=inference.analyze(raw,key,int(ref['fold']),gray=gray,mode=mode)
                times.append(round(time.perf_counter()-start,3))
                assert len(maps)==(0 if key=='xgb' else 2*len(files))
                del maps
            delta=float(np.max(np.abs(np.array(r['scores'])-[float(ref[f'p_{i}']) for i in range(3)])))
            row=dict(model=key,case=path.name,fold=r['fold'],device=r['device'],times=times,
                     peak_ram=round(proc.memory_info().peak_wset/2**20),
                     peak_vram=round(torch.cuda.max_memory_allocated()/2**20) if r['device']=='cuda' else 0,
                     label=r['level'],kaggle=int(ref['pred']),delta=round(delta,7))
            print(row,flush=True)
            rows.append(dict(row,scores=r['scores']))
            (inference.BASE/'private'/('v3-'+mode+'.json')).write_text(json.dumps(rows))
    print('Agreement:',sum(x['label']==x['kaggle'] for x in rows),'/',len(rows))

if __name__=='__main__':
    run(sys.argv[1])

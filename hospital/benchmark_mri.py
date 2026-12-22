from pathlib import Path
import argparse, time, hashlib, io, json, inspect
import psutil
from PIL import Image
import inference,mri_validator as mv
def run(label):
    reuse='return_inputs' in inspect.signature(mv.validate).parameters
    proc=psutil.Process()
    def cpu():
        t=proc.cpu_times()
        return t.user+t.system
    paths=sorted((inference.ROOT/'demo_mri/OAS1_0034').glob('*.jpg'))
    assert len(paths)==61
    raw=[inference.png(Image.open(p).convert('L')) for p in paths]
    rows={}
    for key,n,repeat in [('attn_mil',16,4),('attn_mil',61,1),('mean_mil',8,1),('attention_ms',8,1),('xgb',8,1)]:
        dt=[];ct=[]
        for rep in range(repeat):
            images=raw[:n]
            start=time.perf_counter();c=cpu()
            screen=mv.validate(images)
            result,maps=inference.analyze(images,key,0)
            ct.append(cpu()-c);dt.append(time.perf_counter()-start)
        digest=hashlib.sha256()
        for m in maps:
            with Image.open(io.BytesIO(m)) as im:digest.update(im.tobytes())
        row=dict(seconds=dt,cpu=ct,peakMB=round(proc.memory_info().peak_wset/1048576),
                 result=result,screen=screen,hash=digest.hexdigest(),count=len(maps),bytes=sum(map(len,maps)))
        rows[key+str(n)]=row
        print(key,n,result['positive'],[round(t,3) for t in dt],ct,row['peakMB'],row['bytes'],flush=True)
        Path('private/bench-'+label+'.json').write_text(json.dumps(rows))
    if label=='after' and Path('private/bench-before.json').is_file():
        ref=json.loads(Path('private/bench-before.json').read_text())
        for k,row in rows.items():
            for prop in ('result','screen','hash','count'):
                assert row[prop]==ref[k][prop],(k,prop)
        print('Exact result and pixels for all cases')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Windows CPU benchmark. Run before/after in separate processes on the corresponding revisions.')
    parser.add_argument('label',choices=['before','after','current'],nargs='?',default='current')
    run(parser.parse_args().label)

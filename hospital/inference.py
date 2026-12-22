"""Local OASIS-1 inference. Each submission is one scan, one patient."""
import sys,os,io,csv,zipfile,threading
from pathlib import Path
from functools import lru_cache
from PIL import Image
ROOT=Path(os.environ.get('OASIS_DIR') or Path(__file__).resolve().parent.parent).resolve()
sys.path.insert(0,str(ROOT))
os.environ.setdefault('TORCH_HOME',str(Path(__file__).resolve().parent/'private/torch'))
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'private/mpl'))
ARCH=['attn_mil','mean_mil','attention_ms','xgb']
lock=threading.Lock()

@lru_cache(1)
def load(key,fold):
    import torch
    from pipeline.config import load_config
    from pipeline.models.factory import load_mil_checkpoint,build_trunk
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    cfg=load_config(ROOT/'configs/oasis1.yaml')
    run=key+'_noclahe_s42'
    with zipfile.ZipFile(ROOT/'result2.zip') as z:
        rows=csv.DictReader(z.read('outputs/oasis1/cv5/pooled/predictions/'+run+'.csv').decode().splitlines())
        thresholds={float(r['threshold']) for r in rows if int(r['fold'])==fold}
        assert len(thresholds)==1
        path='weights/oasis1/cv5/fold'+str(fold)+'/'+run
        if key=='xgb':
            import xgboost as xgb
            booster=xgb.Booster()
            booster.load_model(bytearray(z.read(path+'.ubj')))
            booster.set_param({'nthread':torch.get_num_threads()})
            net=(build_trunk(cfg,pretrained=True).eval(),booster)
        else:
            net,_,cfg=load_mil_checkpoint(io.BytesIO(z.read(path+'.pt')),cfg,'cpu')
    assert list(cfg.data.classes)==['NonDemented','Demented']
    return net,cfg,thresholds.pop()

def png(im):
    buf=io.BytesIO()
    im.save(buf,format='PNG')
    return buf.getvalue()

def analyze(raw,key,fold,*,gray=None):
    import numpy as np
    import torch
    from pipeline.preprocessing.transforms import SlicePreprocessor,to_model_tensor
    from pipeline.explainability.gradcam_mil import bag_cams,normalise,overlay
    with lock:
        model,cfg,threshold=load(key,fold)
        prep=SlicePreprocessor(cfg.preprocessing)
        if gray is None:
            gray=[np.asarray(Image.open(io.BytesIO(b)).convert('L')) for b in raw]
        x,geometry=zip(*(prep(g) for g in gray))
        norm=cfg.preprocessing.normalize
        t=to_model_tensor(np.stack(x),norm.mean,norm.std)
        maps=[];attention=None
        if key=='xgb':
            import xgboost as xgb
            trunk,booster=model
            with torch.inference_mode():
                features=torch.cat([trunk(chunk)['layer4'].mean((2,3)) for chunk in t.split(8)])
            score=float(booster.predict(xgb.DMatrix(features.mean(0,keepdim=True).numpy(),nthread=torch.get_num_threads()))[0])
        else:
            output=bag_cams(model,t,chunk_size=8,decision_threshold=threshold,return_details=False)
            score=float(output['probs'][1])
            del t, x
            if output['attention'] is not None:attention=output['attention'].tolist()
            for name in ('Grad-CAM','Grad-CAM++'):
                for g,geo,cam in zip(gray,geometry,output['maps'][name]):
                    heat=normalise(geo.to_original(cam))
                    rgb=overlay(g,heat)
                    maps.append(png(Image.fromarray((rgb*255).astype('uint8'))))
        return dict(key=key,fold=fold,score=score,threshold=threshold,positive=score>=threshold,attention=attention),maps

if __name__=='__main__':
    raw=[png(Image.new('L',(120,140),v)) for v in [120,230]]
    for key in sys.argv[1:] or ARCH:
        r,m=analyze(raw,key,0)
        print(key,r,len(m),flush=True)

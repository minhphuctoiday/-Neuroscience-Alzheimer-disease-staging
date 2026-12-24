"""OASIS-1 binary screening and CDR3, one MRI series per request. Kaggle source 4ea1967."""
import csv, zipfile
from concurrent.futures import ThreadPoolExecutor
import os, sys, io, json, threading, gc, logging
from pathlib import Path
from functools import lru_cache
from PIL import Image

BASE=Path(__file__).resolve().parent
# Optional wheel set, installed separately so an offline CPU installation still works.
CUDA_LIB=BASE/'private/cuda130'
if (os.getenv('MRI_DEVICE','auto').lower()!='cpu' and (CUDA_LIB/'torch/__init__.py').is_file()
        and (CUDA_LIB/'torchvision/__init__.py').is_file()):
    sys.path.insert(0,str(CUDA_LIB))
ROOT=Path(os.environ.get('OASIS_DIR') or BASE.parent).resolve()
sys.path.insert(0,str(ROOT))
os.environ.setdefault('TORCH_HOME',str(BASE/'private/torch'))
os.environ.setdefault('MPLCONFIGDIR',str(BASE/'private/mpl'))
WEIGHTS=ROOT/'result3/weights/oasis1_cdr3/cv5'
CLASSES=['NonDemented','VeryMild','MildModerate']
ARCH=['attn_mil','mean_mil','attention_ms','xgb']
lock=threading.Lock()


def png(im):
    buf=io.BytesIO()
    im.save(buf,format='PNG')
    return buf.getvalue()


@lru_cache(1)
def load(key,fold,device='cpu'):
    import torch
    from pipeline.config import load_config,with_sections
    from pipeline.models.factory import load_mil_checkpoint,build_trunk
    if key not in ARCH or fold not in range(5):
        raise ValueError('Invalid V3 run')
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    cfg=load_config(ROOT/'configs/oasis1.yaml')
    path=WEIGHTS/f'fold{fold}'/(key+'_noclahe_s42')
    meta=json.loads(path.with_suffix('.meta.json').read_text(encoding='utf8'))
    if meta['classes']!=CLASSES or meta['model']!=key or meta['label_scheme']!='cdr3':
        raise ValueError('Invalid V3 metadata')
    if key=='xgb':
        import xgboost as xgb
        cfg=with_sections(cfg,meta['config'])
        booster=xgb.Booster()
        booster.load_model(str(path.with_suffix('.ubj')))
        booster.set_param({'nthread':torch.get_num_threads(),'device':'cpu'})
        net=(build_trunk(cfg,freeze=()).to(device).eval(),booster)
    else:
        net,_,cfg=load_mil_checkpoint(path.with_suffix('.pt'),cfg,device)
        if cfg.model.head!='ordinal' or cfg.model.name!=key:
            raise ValueError('Expected ordinal MIL')
    if list(cfg.data.classes)!=CLASSES:
        raise ValueError('Invalid checkpoint labels')
    return net,cfg


def _run(gray,key,fold,device):
    import numpy as np
    import torch
    from pipeline.preprocessing.transforms import SlicePreprocessor,to_model_tensor
    from pipeline.explainability.gradcam_mil import bag_cams,normalise,overlay
    model,cfg=load(key,fold,device)
    prep=SlicePreprocessor(cfg.preprocessing)
    x,geometry=zip(*(prep(g) for g in gray))
    norm=cfg.preprocessing.normalize
    t=to_model_tensor(np.stack(x),norm.mean,norm.std)
    chunk=8
    if device=='cuda':
        free,_=torch.cuda.mem_get_info()
        if free<1024**3:
            chunk=2
    maps=[]
    attention=None
    if key=='xgb':
        import xgboost as xgb
        trunk,booster=model
        with torch.inference_mode():
            features=torch.cat([trunk(batch.to(device),taps=('layer4',))['layer4'].mean((2,3)) for batch in t.split(chunk)])
        pooled=features.cpu().numpy().mean(0,keepdims=True)
        probs=booster.predict(xgb.DMatrix(pooled,nthread=torch.get_num_threads()))[0]
    else:
        output=bag_cams(model,t,chunk_size=chunk,return_details=False)
        probs=output['probs']
        if output['attention'] is not None:
            attention=output['attention'].tolist()
        for name in ('Grad-CAM','Grad-CAM++'):
            for g,geo,cam in zip(gray,geometry,output['maps'][name]):
                heat=normalise(geo.to_original(cam))
                maps.append(png(Image.fromarray((overlay(g,heat)*255).astype('uint8'))))
    if probs.shape!=(3,) or not np.isfinite(probs).all() or min(probs)<0 or not np.isclose(probs.sum(),1):
        raise ValueError('Invalid V3 probabilities')
    return dict(version='cdr3',key=key,fold=fold,level=int(probs.argmax()),scores=probs.tolist(),
                device=device,attention=attention),maps


def analyze(raw,key,fold,*,gray=None,mode=None):
    import torch
    import numpy as np
    mode=mode or os.getenv('MRI_DEVICE','auto').lower()
    if mode not in ('cpu','auto'):
        raise ValueError('MRI_DEVICE must be auto or cpu')
    if gray is None:
        gray=[np.asarray(Image.open(io.BytesIO(b)).convert('L')) for b in raw]
    with lock:
        reason=None
        if mode=='auto':
            try:
                if torch.cuda.is_available():
                    name=torch.cuda.get_device_name(0)
                    result,maps=_run(gray,key,fold,'cuda')
                    result['gpu']=name
                    return result,maps
                reason='unavailable'
            except (RuntimeError,OSError) as exc:
                oom=isinstance(exc,torch.cuda.OutOfMemoryError)
                if not oom and not any(s in str(exc).lower() for s in ('cuda','cublas','cudnn','nvidia driver')):
                    raise
                reason='memory' if oom else 'cuda_error'
                logging.warning('CUDA failed (%s), retrying on CPU',reason)
            if reason!='unavailable':
                load.cache_clear()
                gc.collect()
                try:
                    torch.cuda.empty_cache()
                except RuntimeError:
                    pass
        result,maps=_run(gray,key,fold,'cpu')
        result['fallback']=reason
        return result,maps


@lru_cache(1)
def screening_model(fold):
    """Rebuild V2 with its binary labels, not the current three-class defaults."""
    from pipeline.config import load_config, with_sections
    from pipeline.models.factory import load_mil_checkpoint
    if fold not in range(5):
        raise ValueError('Invalid V2 fold')
    run = 'attn_mil_noclahe_s42'
    with zipfile.ZipFile(ROOT/'result2.zip') as archive:
        rows = csv.DictReader(archive.read('outputs/oasis1/cv5/pooled/predictions/'+run+'.csv').decode().splitlines())
        thresholds = {float(row['threshold']) for row in rows if int(row['fold']) == fold}
        if len(thresholds) != 1 or not 0 <= min(thresholds) <= 1:
            raise ValueError('Invalid V2 threshold')
        buf = io.BytesIO(archive.read(f'weights/oasis1/cv5/fold{fold}/{run}.pt'))
    base = load_config(ROOT/'configs/oasis1.yaml')
    binary = with_sections(base, {'data': {'classes': ['NonDemented', 'Demented'],
                                          'positive_class': 'Demented'}}, sections=('data',))
    model, _, cfg = load_mil_checkpoint(buf, binary, 'cpu')
    if cfg.model.name != 'attn_mil' or model.head != 'softmax':
        raise ValueError('Invalid V2 checkpoint')
    return model, cfg, thresholds.pop()


def screen(gray, fold):
    import numpy as np
    import torch
    from pipeline.preprocessing.transforms import SlicePreprocessor, to_model_tensor
    model, cfg, threshold = screening_model(fold)
    prep = SlicePreprocessor(cfg.preprocessing)
    norm = cfg.preprocessing.normalize
    with torch.inference_mode():
        # Pool all slice embeddings as one scan, with bounded CPU memory.
        parts = []
        for start in range(0, len(gray), 8):
            images = np.stack([prep(g)[0] for g in gray[start:start+8]])
            parts.append(model.encode_slices(to_model_tensor(images, norm.mean, norm.std)))
        mask = torch.ones((1, len(gray)), dtype=torch.bool)
        logits = model.pool_and_classify(torch.cat(parts), mask)['logits']
        score = float(logits.softmax(-1)[0, 1])
    if not 0 <= score <= 1:
        raise ValueError('Invalid screening score')
    return dict(version='v2', key='attn_mil', device='cpu', fold=fold,
                score=score, threshold=threshold, positive=score >= threshold)


def analyze_pair(raw, key, fold, screen_fold, *, gray, mode=None):
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='screening') as pool:
        pending = pool.submit(screen, gray, screen_fold)
        result, maps = analyze(raw, key, fold, gray=gray, mode=mode)
        result['screening'] = pending.result()
    result['agreement'] = result['screening']['positive'] == (result['level'] > 0)
    return result, maps

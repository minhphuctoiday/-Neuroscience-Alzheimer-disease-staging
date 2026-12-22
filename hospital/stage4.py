"""Research-only single-image classifier. The class order matches the UI."""
from pathlib import Path
from functools import lru_cache
import io,json

WEIGHTS = Path(__file__).resolve().parent/'local-artifacts/stage4/classifier.npz'


@lru_cache(maxsize=1)
def load():
    import numpy as np
    with np.load(WEIGHTS,allow_pickle=False) as f:
        coef,bias,metrics = f['coef'],f['bias'],json.loads(str(f['metrics']))
    if (coef.shape!=(4,576) or bias.shape!=(4,) or metrics['version']!='stage4-v1'
            or not np.isfinite(coef).all() or not np.isfinite(bias).all()):
        raise ValueError('Invalid staging model')
    return coef,bias,metrics


def predict(raw, *, features=None):
    from PIL import Image
    import numpy as np
    import mri_validator as mv
    if len(raw)!=1:
        raise ValueError('Expected one image')
    coef,bias,metrics = load()
    if features is None:
        with Image.open(io.BytesIO(raw[0])) as im:
            features=mv.embed(mv.load_validator()[0],[np.asarray(im.convert('L'))])
    scores=(features@coef.T+bias)[0]
    probs=np.exp(scores-scores.max())
    probs/=probs.sum()
    return dict(key='stage4',level=int(scores.argmax()),scores=probs.tolist(),version=metrics['version'],
                source=metrics['source'],attention=None),[]

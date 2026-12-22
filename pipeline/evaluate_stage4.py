"""Evaluate single-image classification after the exact production screening rules."""
from train_stage4 import APP,ROOT,LABELS
import io,json
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import stage4, mri_validator as mv, inference


def evaluate():
    net,coef,bias,cut,profile=mv.load_validator()
    m,b,metrics=stage4.load()
    n=accepted=right=0
    for block in pq.ParquetFile(ROOT/'test.parquet').iter_batches(batch_size=32):
        batch=[]
        y=[]
        for row in block.to_pylist():
            n+=1
            img=Image.open(io.BytesIO(row['image']['bytes'])).convert('L')
            try:
                mv.check_series([inference.png(img)])
            except mv.Rejected:
                continue
            batch.append(np.asarray(img))
            y.append(LABELS[row['label']])
        if not batch:
            continue
        x=mv.embed(net,batch)
        passed=x@coef+bias>=cut
        accepted+=int(passed.sum())
        right+=int((((x@m.T+b).argmax(1)==y)&passed).sum())
    result=dict(total=n,accepted=accepted,correct=right,filter=profile,version=metrics['version'])
    (ROOT/'screened.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(result)


if __name__=='__main__':
    evaluate()

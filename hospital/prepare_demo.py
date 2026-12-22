"""Prepare local format fixtures from existing research images. No patient metadata."""
from pathlib import Path
import gzip, io
from PIL import Image
from test_operations import make_dcm, nii
import mri_validator as validator
import pyarrow.parquet as pq
import stage4

def main():
    root=Path('private/demo-formats')
    root.mkdir(parents=True,exist_ok=True)
    for i in range(3):
        (root/f'MR-{i+1}.dcm').write_bytes(make_dcm(i).file.read())
    (root/'MRI-3-slices.nii.gz').write_bytes(gzip.compress(nii()))
    labels=['0-non','1-very-mild','2-mild','3-moderate']
    remaining=set(range(4))
    for row in pq.read_table(stage4.WEIGHTS.parent/'test.parquet').to_pylist():
        label=(2,3,0,1)[row['label']]
        if label not in remaining:continue
        image=Image.open(io.BytesIO(row['image']['bytes'])).convert('L')
        buf=io.BytesIO()
        image.save(buf,format='PNG')
        try:validator.validate([buf.getvalue()])
        except validator.Rejected:continue
        # First accepted case per source class, irrespective of model prediction.
        (root/(labels[label]+'.png')).write_bytes(buf.getvalue())
        remaining.remove(label)
        if not remaining:break
    print('Demo files:',len(list(root.iterdir())))


if __name__=='__main__':
    main()

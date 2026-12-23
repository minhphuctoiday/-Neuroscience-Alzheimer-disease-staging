"""Prepare local format fixtures from existing research images. No patient metadata."""
from pathlib import Path
import gzip, io
from test_operations import make_dcm, nii

def main():
    root=Path('private/demo-formats')
    root.mkdir(parents=True,exist_ok=True)
    for i in range(3):
        (root/f'MR-{i+1}.dcm').write_bytes(make_dcm(i).file.read())
    (root/'MRI-3-slices.nii.gz').write_bytes(gzip.compress(nii()))

if __name__=='__main__': main()

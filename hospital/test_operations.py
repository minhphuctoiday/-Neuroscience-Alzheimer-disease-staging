"""Run from hospital. Backup tests use a new short-lived PostgreSQL database only."""
import io,unittest,tempfile,uuid
from pathlib import Path
from unittest.mock import patch,MagicMock
from contextlib import contextmanager
import gzip
import numpy as np
from PIL import Image
from fastapi import UploadFile,Response,HTTPException
import psycopg
from psycopg.rows import dict_row
from psycopg import sql
import nibabel as nib
from pydicom.dataset import FileDataset,FileMetaDataset
from pydicom.uid import MRImageStorage,ExplicitVRLittleEndian,generate_uid
import api,medical_files,snapshots
from launch import connection

ROOT=Path(__file__).resolve().parent
SAMPLES=sorted((ROOT.parent/'demo_mri/OAS1_0034').glob('*.jpg'))[:3]


def upload(data,name):
    return UploadFile(io.BytesIO(data),filename=name)


def make_dcm(i,series='1.2.3',modality='MR'):
    meta=FileMetaDataset()
    meta.MediaStorageSOPClassUID=MRImageStorage
    meta.MediaStorageSOPInstanceUID=generate_uid()
    meta.TransferSyntaxUID=ExplicitVRLittleEndian
    d=FileDataset(None,{},file_meta=meta,preamble=bytes(128))
    d.SOPClassUID=MRImageStorage
    d.SOPInstanceUID=meta.MediaStorageSOPInstanceUID
    d.Modality=modality
    d.StudyInstanceUID='1.2.3.1'
    d.SeriesInstanceUID=series
    d.PatientID='PRIVATE_TEST_ID'
    d.ImagePositionPatient=[0.,0.,float(i)]
    d.ImageOrientationPatient=[1.,0.,0.,0.,1.,0.]
    arr=np.asarray(Image.open(SAMPLES[i]).convert('L'),dtype='<u2')
    d.Rows,d.Columns=arr.shape
    d.SamplesPerPixel=1
    d.PhotometricInterpretation='MONOCHROME2'
    d.BitsAllocated=d.BitsStored=16
    d.HighBit=15
    d.PixelRepresentation=0
    d.PixelData=arr.tobytes()
    buf=io.BytesIO()
    d.save_as(buf,enforce_file_format=True)
    return upload(buf.getvalue(),f'{i}.dcm')


def nii():
    data=np.stack([np.rot90(np.asarray(Image.open(p).convert('L')),-1) for p in SAMPLES],axis=-1)
    return nib.Nifti1Image(data,np.eye(4)).to_bytes()


class Imports(unittest.TestCase):
    def test_dicom(self):
        raw,meta=medical_files.read([make_dcm(1),make_dcm(0)])
        self.assertEqual(raw[0],medical_files.read([make_dcm(0)])[0][0])
        self.assertNotIn('PRIVATE_TEST_ID',str(meta)+str(raw))
        for files in [[make_dcm(0,modality='CT')],[make_dcm(0),make_dcm(1,series='1.2.8')],
                      [make_dcm(0),make_dcm(0)],[make_dcm(0),upload(b'','x.jpg')],[upload(b'bad','a.dcm')]]:
            with self.assertRaises(medical_files.Invalid):
                medical_files.read(files)

    def test_volume(self):
        raw,meta=medical_files.read([upload(nii(),'test.nii')])
        self.assertEqual(len(raw),3)
        subset,info=medical_files.read([upload(gzip.compress(nii()),'test.nii.gz')],2,1)
        self.assertEqual(subset,[raw[1]])
        self.assertEqual(info['first'],2)
        for file,start in [(upload(nii(),'x.nii'),4),(upload(b'bad','x.nii.gz'),0)]:
            with self.assertRaises(medical_files.Invalid):
                medical_files.read([file],start,1)

    def test_inference(self):
        for files,key in [([make_dcm(0),make_dcm(1)],'attn_mil'),
                          ([upload(gzip.compress(nii()),'x.nii.gz')],'mean_mil'),
                          ([upload(SAMPLES[0].read_bytes(),'x.jpg')],'mean_mil')]:
            db=MagicMock()
            db.execute.return_value.fetchone.return_value={'id':123}
            with patch.object(api,'db',return_value=MagicMock(__enter__=lambda self:db)):
                api.study(patient=1,sample=-1,net=0,files=files,model=key,fold=0,u={'id':1,'name':'Demo'})
            saved=next(c.args[1][-1].obj for c in db.execute.call_args_list if 'insert into studies' in c.args[0])
            self.assertEqual(saved['screening']['key'],'mean_mil')
            self.assertEqual(saved['agreement'],saved['screening']['positive']==(saved['level']>0))
            self.assertEqual(saved['key'],key)
            self.assertEqual(saved['version'],'cdr3')
            self.assertEqual(len(saved['scores']),3)
            self.assertAlmostEqual(sum(saved['scores']),1,places=5)
            self.assertEqual(saved['level'],np.argmax(saved['scores']))
            if key=='attn_mil':
                self.assertEqual(len(saved['attention']),2)


class Recovery(unittest.TestCase):
    def test_backup_verify_and_restore(self):
        name='mri_test_'+uuid.uuid4().hex
        admin={'id':1,'name':'Test','role':'admin'}
        cfg={**connection(),'dbname':name}
        def isolated():
            return psycopg.connect(**cfg,row_factory=dict_row)
        with psycopg.connect(**connection(),autocommit=True) as control:
            control.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
            try:
                with tempfile.TemporaryDirectory() as temp,patch.object(snapshots,'FOLDER',Path(temp)),patch.object(api,'db',isolated):
                    password=uuid.uuid4().hex
                    with isolated() as c:
                        c.execute((ROOT/'schema.sql').read_text(encoding='utf-8-sig'))
                        c.execute("INSERT INTO users(name,email,role,password) VALUES('A','test@local','admin',%s)",(api.ph.hash(password),))
                        c.execute("INSERT INTO patients(name) VALUES('example')")
                        c.execute("INSERT INTO studies(patient,author) VALUES(1,1)")
                        c.execute("INSERT INTO images(study,idx,content) VALUES(1,0,'pixels')")
                        c.execute("INSERT INTO sessions VALUES('dummy',1,now())")
                    self.assertEqual(api.monitor(admin)['db']['images'],1)
                    key=api.backup(admin)['id']
                    self.assertEqual(api.verify_backup(key,admin)['images'],1)
                    with isolated() as c:
                        c.execute("INSERT INTO patients(name) VALUES('second')")
                    with self.assertRaises(HTTPException):
                        api.restore(key,api.Restore(password='wrong',confirm=key),Response(),admin)
                    result=api.restore(key,api.Restore(password=password,confirm=key),Response(),admin)
                    self.assertEqual(api.verify_backup(result['previous'],admin)['patients'],2)
                    with isolated() as c:
                        self.assertEqual(c.execute('select count(*) n from sessions').fetchone()['n'],0)
                        self.assertEqual(c.execute('select content from images').fetchone()['content'],b'pixels')
                        self.assertEqual(c.execute("insert into patients(name) values('new') returning id").fetchone()['id'],2)
                    snapshots.archive(key).write_bytes(b'corrupt')
                    with self.assertRaises(HTTPException):
                        api.restore(key,api.Restore(password=password,confirm=key),Response(),admin)
                    with isolated() as c:
                        self.assertEqual(c.execute('select count(*) n from patients').fetchone()['n'],2)
            finally:
                control.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(name)))


if __name__=='__main__':
    unittest.main(verbosity=2)

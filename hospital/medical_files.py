"""Bounded import of de-identified MRI data. Do not persist headers or identifiers."""
import gzip, io
from PIL import Image
import inference

LIMIT = 192*1024**2


class Invalid(ValueError):
    pass


def require(ok,message):
    if not ok:
        raise Invalid(message)


def render(arr, invert=False):
    import numpy as np
    require(np.isfinite(arr).all(),'Dữ liệu chứa giá trị không hữu hạn.')
    lo,hi=np.percentile(arr,[0.5,99.5])
    require(hi>lo,'Lát cắt trống hoặc quá ít tương phản.')
    gray=np.clip((arr.astype(np.float32)-lo)*(255./(hi-lo)),0,255).astype('uint8')
    return inference.png(Image.fromarray(255-gray if invert else gray))


def volume(file, start, count):
    import nibabel as nib
    import numpy as np
    stream=file.file
    if file.filename.lower().endswith('.gz'):
        stream=gzip.GzipFile(fileobj=stream,mode='rb')
    buf=stream.read(LIMIT+1)
    require(352<=len(buf)<=LIMIT,'NIfTI không hợp lệ hoặc vượt 192 MiB sau giải nén.')
    hdr=nib.Nifti1Header.from_fileobj(io.BytesIO(buf))
    shape=hdr.get_data_shape()
    require(hdr['magic'].item()==b'n+1' and len(shape)==3 and min(shape)>0 and max(shape)<=2048,
            'Chỉ hỗ trợ NIfTI-1 một tệp 3D, tối đa 2048 mỗi chiều.')
    dtype=hdr.get_data_dtype()
    offset=int(hdr['vox_offset'])
    require(dtype.kind in 'iuf' and 352<=offset and offset+int(np.prod(shape))*dtype.itemsize<=len(buf),
            'Kiểu hoặc kích thước dữ liệu NIfTI không hợp lệ.')
    require(int(hdr['qform_code']) or int(hdr['sform_code']),'NIfTI thiếu tọa độ qform/sform.')
    # Canonical RAS reorientation is permutation/flipping only, not registration.
    orient=nib.orientations.io_orientation(hdr.get_best_affine())
    require(np.isfinite(orient).all(),'Trục không gian NIfTI không hợp lệ.')
    data=np.ndarray(shape,dtype=dtype,buffer=buf,offset=offset,order='F')
    data=nib.orientations.apply_orientation(data,orient)
    h,w,n=data.shape
    require(min(h,w)>=32,'Mặt cắt NIfTI quá nhỏ.')
    num=count or min(n,15)
    first=start-1 if start else (n-num)//2
    require(0<=first and 1<=num<=128 and first+num<=n,f'Thể tích có {n} lát. Chọn lại lát bắt đầu và số lượng.')
    require(h*w*num<=24000000,'Vùng chọn vượt 24 triệu pixel.')
    slope,intercept=hdr.get_slope_inter()
    raw=[render(np.rot90(data[:,:,z]).astype(np.float32)*(slope or 1)+(intercept or 0))
         for z in range(first,first+num)]
    return raw,dict(format='NIfTI-1',first=first+1,depth=n,count=num)


def dicom(files):
    import numpy as np
    import pydicom
    from pydicom.uid import MRImageStorage
    rows=[]
    pixels=0
    for pos,upload in enumerate(files,1):
        from pydicom.filereader import read_preamble, _read_file_meta_info
        from pydicom.uid import ExplicitVRLittleEndian,ImplicitVRLittleEndian,ExplicitVRBigEndian
        read_preamble(upload.file,force=False)
        meta=_read_file_meta_info(upload.file)
        require(meta.TransferSyntaxUID in (ImplicitVRLittleEndian,ExplicitVRLittleEndian,ExplicitVRBigEndian),
                'Chỉ hỗ trợ DICOM không nén.')
        upload.file.seek(0)
        ds=pydicom.dcmread(upload.file)
        require(ds.get('Modality')=='MR' and ds.get('SOPClassUID')==MRImageStorage,
                f'Tệp {pos} không phải DICOM MR Image Storage.')
        require(not ds.file_meta.TransferSyntaxUID.is_compressed and int(ds.get('NumberOfFrames',1))==1
                and ds.SamplesPerPixel==1 and ds.PhotometricInterpretation in ('MONOCHROME1','MONOCHROME2')
                and ds.BitsAllocated in (8,16),'Chỉ nhận DICOM MR đơn khung, ảnh xám 8/16 bit không nén.')
        require(ds.get('BurnedInAnnotation')!='YES','Ảnh có chú thích gắn trực tiếp vào pixel. Hãy ẩn thông tin trước.')
        pixels+=ds.Rows*ds.Columns
        require(32<=min(ds.Rows,ds.Columns) and max(ds.Rows,ds.Columns)<=2048 and pixels<=24000000,
                'Kích thước DICOM vượt giới hạn.')
        require(len(ds.PixelData) in (ds.Rows*ds.Columns*(ds.BitsAllocated//8),ds.Rows*ds.Columns*(ds.BitsAllocated//8)+1),
                'Dữ liệu pixel không khớp kích thước DICOM.')
        identity=tuple(str(ds.get(k,'')) for k in ('StudyInstanceUID','SeriesInstanceUID','PatientID','FrameOfReferenceUID'))
        require(all(identity[:2]),'DICOM thiếu mã lần chụp hoặc chuỗi ảnh.')
        require(not rows or identity==rows[0][0],'Không gộp DICOM khác bệnh nhân, lần chụp hoặc chuỗi.')
        orientation=np.array(ds.get('ImageOrientationPatient',[]),dtype=float)
        point=np.array(ds.get('ImagePositionPatient',[]),dtype=float)
        distance=0.
        if len(files)>1:
            require(orientation.shape==(6,) and point.shape==(3,) and (not rows or np.allclose(rows[0][1],orientation,atol=.001)),
                    'Thiếu tọa độ hoặc hướng chụp DICOM không đồng nhất.')
            normal=np.cross(orientation[:3],orientation[3:])
            require(abs(normal[2])>.9,'Chỉ hỗ trợ chuỗi DICOM lát ngang.')
            distance=float(point@normal)
            require(np.isfinite(distance),'Tọa độ DICOM không hợp lệ.')
        rows.append((identity,orientation,distance,ds))
    rows.sort(key=lambda row:row[2])
    if len(rows)>1:
        gaps=np.diff([row[2] for row in rows])
        require(gaps.min()>.001 and np.allclose(gaps,np.median(gaps),rtol=.1,atol=.01),
                'Vị trí lát cắt DICOM trùng hoặc khoảng cách không đều.')
    raw=[]
    for _,_,_,ds in rows:
        arr=ds.pixel_array.astype(np.float32)*float(ds.get('RescaleSlope',1))+float(ds.get('RescaleIntercept',0))
        raw.append(render(arr,ds.PhotometricInterpretation=='MONOCHROME1'))
    return raw,dict(format='DICOM MR',count=len(rows))


def read(files,start=0,count=0):
    kinds=set()
    for f in files:
        name=(f.filename or '').lower()
        kinds.add('nii' if name.endswith(('.nii','.nii.gz')) else 'dcm' if name.endswith(('.dcm','.dicom')) else 'raster')
    require(len(kinds)==1,'Không trộn định dạng y khoa và ảnh thông thường.')
    kind=kinds.pop()
    if kind=='raster':
        return None
    try:
        if kind=='nii':
            require(len(files)==1,'Mỗi lần chỉ nhập một thể tích NIfTI.')
            return volume(files[0],start,count)
        return dicom(files)
    except Invalid:
        raise
    except Exception as exc:
        raise Invalid('Không đọc được ảnh y khoa. Kiểm tra định dạng, dữ liệu và kiểu nén.') from exc

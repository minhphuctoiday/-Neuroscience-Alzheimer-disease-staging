"""Technical checks only. Input modality must be confirmed by the uploader."""
import io

class Rejected(ValueError):
    """A slice is unsuitable for this model."""


def quality(gray, index):
    import cv2
    import numpy as np
    if cv2.meanStdDev(gray)[1].item() < 5 or np.ptp(gray) < 20:
        raise Rejected(f"Ảnh số {index} trống hoặc tương phản quá thấp. Hãy kiểm tra lại bộ ảnh.")


def check_series(raw, filenames=None):
    """Conservative checks for a sequence of contiguous, aligned slices."""
    import re
    import cv2
    import numpy as np
    from hashlib import sha256
    from PIL import Image

    if not raw:
        raise Rejected("Chưa có ảnh để kiểm tra.")
    seen, signatures, decoded = {}, [], []
    shape = series = None
    for i, item in enumerate(raw, 1):
        with Image.open(io.BytesIO(item)) as im:
            gray = np.asarray(im.convert('L'))
        quality(gray, i)
        decoded.append(gray)
        if shape is not None and gray.shape != shape:
            raise Rejected(f"Ảnh số {i} khác kích thước với ảnh đầu. Hãy chọn cùng một chuỗi MRI.")
        shape = gray.shape
        name = filenames[i-1] if filenames else ''
        match = re.fullmatch(r'(OAS\d+_\d+_MR\d+_mpr-\d+)_\d+\.(?:png|jpe?g)', name or '', re.I)
        if match:
            code = match[1].lower()
            if series and code != series:
                raise Rejected(f"Ảnh số {i} có mã chuỗi OASIS khác. Không gộp nhiều ca chụp.")
            series = code
        digest = sha256(gray.tobytes()).digest()
        if digest in seen:
            raise Rejected(f"Ảnh số {i} trùng ảnh số {seen[digest]}. Hãy bỏ bản trùng.")
        seen[digest] = i
        resized = cv2.resize(gray, (224,224), interpolation=cv2.INTER_AREA)
        sharpness = cv2.Laplacian(resized, cv2.CV_32F).var() / gray.var()
        if sharpness < 0.012:
            raise Rejected(f"Ảnh số {i} thiếu chi tiết hoặc quá mờ. Hãy kiểm tra ảnh gốc.")
        thumb = cv2.resize(gray, (64,64), interpolation=cv2.INTER_AREA).astype(np.float32)
        thumb -= thumb.mean()
        signatures.append(thumb.ravel()/max(float(np.linalg.norm(thumb)), 1e-6))

    if len(raw) < 2:
        return decoded
    # Correlation is a similarity heuristic, never proof of patient identity.
    features = np.stack(signatures)
    corr = features @ features.T
    duplicates = np.argwhere(np.triu(corr > 0.9995, k=1))
    if len(duplicates):
        a,b = duplicates[0]+1
        raise Rejected(f"Ảnh số {b} gần như trùng ảnh số {a}. Hãy kiểm tra và bỏ ảnh lặp.")
    # A connected series can arrive in any order. Do not compare just its endpoints.
    reached = np.zeros(len(raw), dtype=bool)
    reached[0] = True
    while not reached.all():
        linked = reached | (corr[reached] >= 0.85).any(axis=0)
        if np.array_equal(linked, reached):
            first = int(np.flatnonzero(~linked)[0])+1
            raise Rejected(f"Ảnh số {first} nằm ngoài nhóm lát cắt đầu tiên. "
                           "Hãy chọn các lát liên tiếp cùng lần chụp, cùng hướng và kích thước.")
        reached = linked
    return decoded

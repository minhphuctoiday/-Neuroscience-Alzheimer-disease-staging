"""Offline input screening for the research app. No downloads at inference."""
from functools import lru_cache
from pathlib import Path
import io

WEIGHTS = Path(__file__).resolve().parent / "local-artifacts" / "mri_validator.pth"


class Rejected(ValueError):
    """A slice is unsuitable for this model."""


def quality(gray, index):
    import cv2
    import numpy as np
    if cv2.meanStdDev(gray)[1].item() < 5 or np.ptp(gray) < 20:
        raise Rejected(f"Ảnh số {index} trống hoặc tương phản quá thấp. Hãy kiểm tra lại bộ ảnh.")


def backbone(pretrained=False):
    import torch
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    torch.set_num_threads(min(4, torch.get_num_threads()))
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    net = mobilenet_v3_small(weights=weights)
    net.classifier = torch.nn.Identity()
    return net.eval().requires_grad_(False)


def embed(net, images):
    import torch
    import cv2
    import numpy as np
    # Preserve the whole slice and aspect ratio. Same transform in training and API.
    batch = []
    for gray in images:
        h, w = gray.shape
        side = max(h, w)
        top, left = (side-h)//2, (side-w)//2
        square = cv2.copyMakeBorder(gray, top, side-h-top, left, side-w-left, cv2.BORDER_CONSTANT)
        batch.append(cv2.resize(square, (224, 224), interpolation=cv2.INTER_AREA))
    with torch.inference_mode():
        x = torch.from_numpy(np.stack(batch)).float().unsqueeze(1) / 255
        mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
        std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
        return torch.nn.functional.normalize(net((x-mean)/std)).numpy()


@lru_cache(maxsize=1)
def load_validator():
    import torch
    import numpy as np
    data = torch.load(WEIGHTS, weights_only=True, map_location="cpu")
    net = backbone()
    net.load_state_dict(data["features"])
    coef = data["coef"].numpy()
    threshold = float(data["threshold"])
    bias = float(data["bias"])
    if (data['version'] != 1 or coef.shape != (576,) or not np.isfinite(coef).all()
            or not np.isfinite([threshold, bias]).all()):
        raise RuntimeError("Invalid MRI validator")
    return net, coef, bias, threshold, data["profile"]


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


def validate(raw, filenames=None, *, return_inputs=False):
    """Decoded slices and the single-slice embedding are scoped to one request."""
    import numpy as np
    decoded = check_series(raw, filenames)
    lowest = float('inf')
    net, coef, bias, threshold, profile = load_validator()
    for start in range(0, len(decoded), 16):
        features = embed(net, decoded[start:start+16])
        margins = features @ coef + bias
        for i, margin in enumerate(margins, start+1):
            if not np.isfinite(margin) or margin < threshold:
                raise Rejected(f"Ảnh số {i} không đủ tương đồng với MRI não trong dữ liệu huấn luyện. "
                               "Đã dừng cả bộ ảnh. Vui lòng kiểm tra lại lát cắt.")
            lowest = min(lowest, float(margin))
    screening = dict(method='MobileNetV3-Small + OpenCV', profile=profile,
                series_checks=2, count=len(raw), min_margin=lowest, threshold=threshold)
    if return_inputs:
        return screening, decoded, features if len(decoded)==1 else None
    return screening

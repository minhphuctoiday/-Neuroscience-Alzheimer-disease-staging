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


def validate(raw):
    from PIL import Image
    import numpy as np
    lowest = float('inf')
    for start in range(0, len(raw), 16):
        batch = []
        for i, item in enumerate(raw[start:start+16], start+1):
            with Image.open(io.BytesIO(item)) as im:
                gray = np.asarray(im.convert('L'))
            quality(gray, i)
            batch.append(gray)
        net, coef, bias, threshold, profile = load_validator()
        margins = embed(net, batch) @ coef + bias
        for i, margin in enumerate(margins, start+1):
            if not np.isfinite(margin) or margin < threshold:
                raise Rejected(f"Ảnh số {i} không đủ tương đồng với MRI não trong dữ liệu huấn luyện. "
                               "Đã dừng cả bộ ảnh. Vui lòng kiểm tra lại lát cắt.")
            lowest = min(lowest, float(margin))
    if not raw:
        raise Rejected("Chưa có ảnh để kiểm tra.")
    return dict(method='MobileNetV3-Small + OpenCV', profile=profile,
                count=len(raw), min_margin=lowest, threshold=threshold)

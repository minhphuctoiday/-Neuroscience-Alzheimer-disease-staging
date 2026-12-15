# Hợp đồng mô hình (Model contract)

Mọi mô hình do 4 notebook pipeline tạo ra (CNN, CNN + XGBoost, ResNet50, VGG16) đều tuân theo các quy ước dưới đây. Ai dùng mô hình (App, `xai_hybrid/`, Grad-CAM T07/T08) chỉ cần dựa vào tài liệu này, không cần đọc code train.

## Input

| Mục | Giá trị |
|---|---|
| Tên lớp input | `image` |
| Shape | `(N, 128, 128, 3)`, `float32` (uint8 cũng được, Keras tự ép kiểu) |
| Định dạng | **RGB, pixel thô 0–255**. Ảnh MRI xám thì lặp thành 3 kênh giống nhau |
| Chuẩn hoá | **Không chuẩn hoá ở bên ngoài.** Mô hình tự làm: CNN dùng lớp `rescale` (chia 255); ResNet50/VGG16 dùng lớp `imagenet_preprocess` (RGB→BGR, trừ mean ImageNet, đúng như `preprocess_input`) |
| Kích thước bên trong | ResNet50/VGG16 có thể có lớp `resize` (ví dụ lên 224 px) nằm **trong** mô hình. Input vẫn luôn là 128 |

> Nếu tự chia 255 hoặc gọi `preprocess_input` trước khi đưa ảnh vào, mô hình sẽ đoán sai **mà không báo lỗi gì**.

## Output và thứ tự lớp

- Output của mô hình là xác suất softmax, tên lớp `probs`, shape `(N, 4)`.
- Thứ tự lớp cố định, lấy từ `src/config.py` → `CLASS_NAMES`:

| Chỉ số | Lớp |
|---|---|
| 0 | `Mild_Demented` |
| 1 | `Moderate_Demented` |
| 2 | `Non_Demented` |
| 3 | `Very_Mild_Demented` |

Chỉ số trên theo **thứ tự chữ cái, không theo mức độ bệnh**. Các metric có thứ tự (như QWK) dùng `ORDINAL_ORDER`: Non → Very Mild → Mild → Moderate.

## Các lớp có tên cố định

| Mô hình | Lớp | Dùng cho |
|---|---|---|
| ResNet50 | `conv5_block3_out` (7×7×2048), dự phòng `conv4_block6_out` (14×14×1024) | Grad-CAM / Grad-CAM++ |
| VGG16 | `block5_conv3` (14×14×512), dự phòng `block4_conv3` (28×28×512) | Grad-CAM / Grad-CAM++ |
| ResNet50, VGG16 | `logits` (trước softmax), `probs`, `gap`, `imagenet_preprocess` | Grad-CAM++ cần tính trên `logits` |
| CNN | `last_conv` (32×32×64), `features` (Dense 32, lớp áp chót), `probs` | XGBoost lấy đặc trưng từ `features`; XAI hybrid |

Kích thước bản đồ ở bảng trên là của bản đã train (cả hai mô hình chọn 224 px bên trong, xem `internal_size` trong `meta.json`). Nếu một mô hình được train ở 128 px thì các bản đồ nhỏ đi: ResNet50 4×4 (dự phòng 8×8), VGG16 8×8 (dự phòng 16×16). Code XAI nên đọc tên lớp từ `meta.json["layers"]` (`last_conv`, `alt_conv`) thay vì ghi cứng.

Các mô hình ResNet50/VGG16 là **một đồ thị Functional phẳng**, nên `model.get_layer("conv5_block3_out")` dùng được trực tiếp:

```python
from src.models import conv_and_output_model
grad_model = conv_and_output_model(model, "conv5_block3_out", "logits")  # -> (conv maps, logits)
```

## File

Các file nằm trong `weights/`, thư mục này **không commit lên git** (ResNet50 nặng khoảng 100 MB). Chia sẻ qua Drive hoặc GitHub Release.

| File | Nội dung |
|---|---|
| `<tên>.keras` | Định dạng chính |
| `<tên>.h5` | Bản dự phòng (Keras 3 vẫn đọc được) |
| `<tên>.meta.json` | Phiên bản TF/Keras, `class_names`, tên các lớp ở bảng trên, `split_csv_md5` (cách chia dữ liệu đã dùng khi train), metric trên val/test |
| `xgb.json` + `xgb.meta.json` | XGBoost của nhánh Hybrid: đặc trưng từ lớp `features` của `cnn.keras`, input pixel thô |

Cách load:

```python
model = tf.keras.models.load_model("weights/resnet50.keras", compile=False)
clf = xgboost.XGBClassifier(); clf.load_model("weights/xgb.json")
```

## Môi trường

`tensorflow==2.15.1` (Keras 2), `numpy<2`, `xgboost>=2,<3`, Python 3.11, giống `xai_hybrid/requirements.txt`. Mô hình được train ở phiên bản nào thì ghi trong `meta.json`.

## Notebook XAI hybrid (`xai_hybrid/hybrid_xai.ipynb`)

Cell CONFIG đã đặt sẵn `CNN_PATH = "../weights/cnn.keras"`, `XGB_PATH = "../weights/xgb.json"`, `FEATURE_LAYER = "features"`, `LAST_CONV = "last_conv"` và giữ `PREPROCESS = "raw"`. Classification report trong notebook XAI phải trùng với report test của notebook Hybrid (`python -m tests.xai_hybrid_compat` kiểm tra tự động: xác suất lệch < 1e-4).

## Notebook Grad-CAM (`xai_gradcam/gradcam_resnet50_vgg16.ipynb`)

Đọc `weights/resnet50.keras` và `weights/vgg16.keras` qua `src.xai.load_bundle()` (kiểm tra thứ tự lớp và md5 của file chia dữ liệu), rồi dự đoán lại toàn bộ tập test và so với `outputs/metrics/<tên>_test_predictions.npz`. Nếu lệch thì dừng ngay. Phương pháp và cách đọc kết quả: `docs/XAI.md`.

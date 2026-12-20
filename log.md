# Nhật ký thay đổi code

Mỗi lần sửa code đều ghi vào đây: ngày, file, nội dung và lý do.

---

## 2026-12-13 — Thống nhất seed và cách chia dữ liệu

**Lý do:** các notebook cũ chia dữ liệu với seed khác nhau (CNN dùng `1345`, ResNet/VGG/Hybrid dùng `42`), nên mỗi mô hình được test trên một tập khác nhau và không so sánh được với nhau. Ngoài ra, chỉ dùng chung seed vẫn chưa đủ, vì thứ tự liệt kê file và phiên bản thư viện trên mỗi máy có thể làm kết quả chia khác đi.

**File mới:**

| File | Nội dung |
|---|---|
| `src/__init__.py` | File rỗng, để Python nhận `src` là package |
| `src/config.py` | Thông số dùng chung cho mọi mô hình: `SEED = 42`, tỉ lệ 80/10/10, thứ tự 4 lớp (`Mild_Demented`, `Moderate_Demented`, `Non_Demented`, `Very_Mild_Demented`), `IMG_SIZE = (128, 128)`, đường dẫn, và hàm `seed_everything()` để cố định ngẫu nhiên của Python, NumPy và TensorFlow khi train |
| `src/split_data.py` | Chia dữ liệu một lần, theo từng lớp (stratified), ghi ra `splits/split_seed42.csv` gồm path, nhãn, tập và md5 của từng ảnh. Nếu CSV đã có thì dùng lại, kiểm tra md5 của toàn bộ ảnh **trước**, rồi mới dựng `data/Splitted/{train,val,test}/<lớp>/`. Script chỉ dùng thư viện chuẩn của Python |

**Cách dùng:**
1. Một người có dữ liệu chạy `python -m src.split_data --data-dir "đường/dẫn/Dataset"` đúng một lần, rồi commit file `splits/split_seed42.csv`.
2. Những người còn lại pull về và chạy cùng lệnh đó để nhận bộ train/val/test giống hệt.

**Số ảnh mỗi tập** (đã chạy thử trên dữ liệu giả có số ảnh từng lớp giống bộ thật):

| Lớp | train | val | test |
|---|---|---|---|
| Mild | 717 | 90 | 89 |
| Moderate | 51 | 6 | 7 |
| Non | 2560 | 320 | 320 |
| Very Mild | 1792 | 224 | 224 |

**Lưu ý:**
- Chưa sửa notebook nào. Các notebook cũ vẫn tự chia bằng `splitfolders`, cho ra tập khác với CSV dù cùng seed 42. Khi viết lại notebook, bỏ ô `splitfolders` và đọc từ `data/Splitted/`.
- Cần đưa `data/` vào `.gitignore` (nhánh `feat/xai_hybrid` đã có) để không commit nhầm ảnh.

---

## 2026-12-13 — P0: Git và lưới an toàn

- Gắn tag `pre-fix-baseline` lên `main` cũ (`456a388`) để có điểm quay lại.
- Merge fast-forward `origin/feat/xai_hybrid` vào `main` local (`447177a`), lấy về `.gitignore` và `xai_hybrid/` của Tùng. Chưa push.
- Tạo nhánh `fix/unified-pipeline`; mọi thay đổi bên dưới nằm trên nhánh này.
- `.gitignore`: chỉ **thêm** các dòng `weights/`, `outputs/`, `*.hdf5`, `.ipynb_checkpoints/`, `.venv/`, `.cache/`. Không xoá dòng nào của Tùng. `App/model.h5`, `splits/` và `src/` vẫn được git theo dõi.
- Môi trường: `.venv/` trên ổ D, Python 3.11, `tensorflow==2.15.1`, `numpy<2`, `xgboost>=2,<3`, scikit-learn, shap, nbconvert/nbclient. Pip cache và file tạm đặt ở `.cache/`.

## 2026-12-13 — P2: Module dùng chung `src/` và tài liệu

**Lý do:** sửa các lỗi ①–⑫ ở một nơi duy nhất thay vì chép lại trong 4 notebook.

| File | Nội dung | Sửa lỗi |
|---|---|---|
| `src/config.py` | **Chỉ thêm:** `ORDINAL_ORDER` (thứ tự mức độ bệnh cho QWK), `WEIGHTS_DIR`, `OUTPUT_DIR`, `CACHE_DIR`, `BATCH_SIZE`, `EPOCHS`, `PATIENCE`, `LEARNING_RATE`, `CLASS_WEIGHT_MODE`, chế độ `SMOKE`. Biến môi trường `ALZ_*` chỉ để smoke test ghi ra thư mục tạm. `KERAS_HOME` trỏ vào `.cache/keras` để trọng số ImageNet tải về ổ D. `SEED`, tỉ lệ chia và `CLASS_NAMES` giữ nguyên | ⑨ |
| `src/data.py` | Bộ nạp dữ liệu duy nhất: `class_names` tường minh, val/test không xáo, ảnh và nhãn lấy cùng một lượt, augmentation nhẹ chỉ cho train (xoay ±10°, zoom, dịch; không lật), `class_weights()` tính từ tập train | ① ④ ⑧ N5 N13 |
| `src/models.py` | `build_cnn()` (cùng kiến trúc notebook CNN, lớp áp chót tên `features`, chia 255 đúng một lần bên trong); `build_transfer()` cho ResNet50/VGG16 dạng Functional phẳng, có lớp `imagenet_preprocess` (Conv 1×1 cố định, đúng như `preprocess_input`), lớp `logits`, tuỳ chọn lớp `resize` lên 224 bên trong mô hình. Trọng số ImageNet được **chép theo tên lớp** (Keras nạp theo thứ tự lớp, một lớp chèn thêm sẽ làm lệch). `unfreeze_top_block()` giữ BatchNorm đóng băng | ③ ⑤ ⑩ ⑫ |
| `src/train_utils.py` | `fit_best()`: checkpoint và early stopping trên `val_loss`, **luôn nạp lại epoch tốt nhất**. `save_bundle()`: lưu `.keras`, `.h5` (không kèm optimizer) và `meta.json`. `layer_weights()`/`set_layer_weights()` lưu và khôi phục trọng số theo tên lớp. `cached_features()` cache đặc trưng của backbone cho giai đoạn 1 | ⑪ N1 N2 |
| `src/evaluate.py` | Accuracy, balanced accuracy, macro-F1, MCC, QWK (theo thứ tự mức độ bệnh), ROC-AUC, report từng lớp, confusion matrix chuẩn hoá đúng, khoảng tin cậy bootstrap 95%, McNemar. `evaluate_model()` `assert` accuracy từ `evaluate()` bằng accuracy từ `predict()` | ① N4 N6 |
| `src/hybrid.py` | Trích đặc trưng từ lớp `features` của CNN đã train; XGBoost dùng `sample_weight` cân bằng, early stopping và grid search chấm điểm trên **val** | ② ③ ④ ⑥ N12 |
| `tests/smoke_test.py` | Kiểm tra toàn bộ code trên dữ liệu giả, ghi vào `.cache/smoke/`, không đụng dữ liệu thật | — |
| `tests/run_notebooks.py` | Chạy 4 notebook từ đầu đến cuối; `--smoke` không ghi đè notebook; chạy thật thì lưu notebook kèm kết quả | N7 |
| `docs/MODEL_CONTRACT.md` | Quy ước input/output, tên các lớp quan trọng, file mô hình, môi trường | — |
| `docs/LIMITATIONS.md` | Hạn chế ⑬ (rò rỉ theo bệnh nhân) và các hạn chế khác cho báo cáo | ⑬ |

**Bẫy phát hiện thêm trong lúc viết, đã chặn trong code:**
- Trong Keras 2, `EarlyStopping(restore_best_weights=True)` chỉ khôi phục khi early stopping thực sự kích hoạt. Vì vậy `fit_best()` luôn nạp lại checkpoint tốt nhất sau khi train.
- XGBoost 2.1.x với scikit-learn ≥ 1.6: `XGBClassifier.save_model()`/`load_model()` báo `TypeError: _estimator_type undefined`. Smoke test phát hiện lỗi này, nên `requirements.txt` ghim `scikit-learn<1.6` (bản đang dùng: 1.5.2). **`xai_hybrid/requirements.txt` của Tùng để `scikit-learn` không ghim nên cũng sẽ gặp lỗi này khi load `xgb.json`**; tôi chưa sửa file đó.
- *Đính chính:* lúc đầu tôi cho rằng `get_weights()` đổi thứ tự sau khi mở khoá lớp. Smoke test cho thấy điều này **sai** với mô hình Functional/Sequential trong Keras 2.15 (`model.weights` xếp theo thứ tự lớp). Việc lưu/khôi phục theo tên lớp vẫn giữ vì rõ ràng hơn, và cần thiết khi chép trọng số giữa hai mô hình khác nhau (head → mô hình đầy đủ).

| File thêm | Nội dung |
|---|---|
| `requirements.txt` | Ghim môi trường: `tensorflow==2.15.1`, `numpy<2`, `xgboost>=2,<3`, `scikit-learn<1.6`, shap, nbclient… |

**Dữ liệu:** Mendeley chặn tải tự động (Cloudflare yêu cầu xác minh trình duyệt; bản zip trên S3 trả về 403), nên cần tải tay bằng trình duyệt.

## 2026-12-13 — P3–P6: Viết lại 4 notebook (chưa chạy trên dữ liệu thật)

Viết lại ngay tại file cũ (bản gốc còn trong tag `pre-fix-baseline`). Notebook chỉ còn các bước setup → data → build → train → evaluate → save; toàn bộ logic nằm ở `src/`.

| Notebook | Nội dung mới |
|---|---|
| `CNN/alzheimer-detection-cnn (1).ipynb` | Cùng kiến trúc CNN gốc, dữ liệu chung, class weight, augmentation nhẹ, giữ epoch tốt nhất, lưu `weights/cnn.*` |
| `Hybrid Learning/alzeihmer-cnn-with-xgboost-gnb-svm.ipynb` | Nạp `cnn.keras` đã train, trích lớp `features` (32 chiều), kiểm tra khớp ảnh-nhãn, XGBoost chọn tham số trên val, phép thử xáo nhãn, so CNN với CNN+XGBoost bằng McNemar, lưu `weights/xgb.json`. Giữ tên file cũ cho lịch sử; notebook này vốn không có GNB/SVM |
| `Transfer Learning/alzheimer-resnet50.ipynb`, `alzeihmer-vgg.ipynb` | Giai đoạn 1 so sánh 128 với 224 px và head gốc với head gọn **trên tập val** (head train trên đặc trưng đã cache); kiểm tra mô hình đầy đủ cho kết quả bằng head trên cache; giai đoạn 2 fine-tune block cuối, chỉ giữ nếu val tốt hơn; test dùng một lần ở cuối; kiểm tra Grad-CAM lấy được gradient; kiểm tra nạp lại file. Chỉ giữ VGG16 (bản gốc: VGG16 đạt 0,927, VGG19 đạt 0,897) |

**Kiểm thử (trên dữ liệu giả, `.cache/smoke/`):**
- `python -m tests.smoke_test`: **11/11 đạt**. Các bài kiểm tra gồm: chia dữ liệu tái lập được; val/test không xáo; class weight đúng công thức; chia 255 đúng một lần; `imagenet_preprocess` bằng `preprocess_input` và đặc trưng của mô hình **trùng với cách dùng chuẩn của Keras `backbone(preprocess_input(x))`** cho cả ResNet50 và VGG16; gradient Grad-CAM khác 0 (4×4 với ResNet, 8×8 với VGG); head trên cache bằng mô hình đầy đủ; `evaluate()` bằng `predict()`; nạp `.keras`/`.h5` trong tiến trình mới; đặc trưng hybrid đúng 32 chiều, tất định và khớp nhãn; XGBoost lưu/nạp đúng; `preprocess_image()` của App cho input hợp lệ với CNN mới, `App/model.h5` vẫn nạp và dự đoán được, `App/` không đổi.
- `python -m tests.run_notebooks --smoke`: cả 4 notebook chạy từ đầu đến cuối không lỗi; file notebook không bị ghi đè (md5 trước/sau trùng).
- `python -m tests.xai_hybrid_compat --smoke`: notebook XAI của Tùng (**không sửa file**) chạy với mô hình mới, tự dò đúng lớp `features`, xác suất trùng notebook Hybrid (chênh lệch lớn nhất = 0).

**Tốc độ đo trên máy (i5-1235U, chỉ CPU, batch 32, ảnh/giây):** CNN train 331; ResNet50 trích đặc trưng 53,5 (128 px) / 17,2 (224 px), fine-tune 33,9; VGG16 trích đặc trưng 19,4 / 6,2, fine-tune 16,6.

## 2026-12-13 — P1: Chia dữ liệu thật (Mendeley)

- Dữ liệu: Mendeley 10.17632/3r8hw8wmmk.1, tải tay rồi giải nén vào `data/raw/download/Alzheimer (Preprocessed Data)/` (git-ignored). Vì đã giải nén sẵn nên không còn file zip để đối chiếu SHA-256; thay vào đó đã kiểm tra: đúng 6.400 file, toàn bộ là JPEG xám (mode `L`) 128×128, số ảnh mỗi lớp khớp mô tả (896 / 64 / 3200 / 2240), **không có ảnh nào trùng nhau về byte** (kể cả giữa các lớp).
- `python -m src.split_data --data-dir "data/raw/download/Alzheimer (Preprocessed Data)"` → `splits/split_seed42.csv` (6.400 dòng, có md5 từng ảnh) và `data/Splitted/`. Tạo lại CSV lần hai ra file giống hệt từng byte.
- Số ảnh: train 5120 (717 / 51 / 2560 / 1792), val 640 (90 / 6 / 320 / 224), test 640 (89 / 7 / 320 / 224).

## 2026-12-13 — Chạy thật lần 1 (CNN + Hybrid) và chọn cấu hình train CNN trên tập val

**Lần chạy đầu** (augmentation bật, class weight balanced):
- CNN học chưa tới: accuracy train 0,64, val_loss dao động 0,78–1,23, early stopping dừng ở epoch 31. Kết quả: val macro-F1 0,603, test accuracy 0,608.
- Notebook Hybrid chạy đúng cơ chế:
  - Đặc trưng shape `(5120, 32)`, các kiểm tra khớp ảnh-nhãn đều đạt.
  - **Phép thử xáo nhãn:** val macro-F1 0,719 với nhãn thật so với 0,248 với nhãn xáo, chứng minh ảnh và nhãn khớp nhau (lỗi ④ đã hết).
  - XGBoost tốt hơn CNN đứng riêng (McNemar p = 0,0007).
- Bước kiểm tra chéo `evaluate()` bằng `predict()` đạt, nên phần đánh giá không sai; vấn đề nằm ở cách train.

**So sánh cấu hình CNN, chỉ chấm điểm trên VAL** (tập test không dùng để chọn; file `outputs/ablation/cnn_ablation.json`):

| Augmentation | Class weight | val macro-F1 | val acc | Epoch (tốt nhất) |
|---|---|---|---|---|
| có | balanced | 0,603 | 0,634 | 31 (21) |
| **không** | **balanced** | **0,996** | **0,995** | 50 (47) |
| không | sqrt | 0,990 | 0,988 | 38 (28) |
| có | sqrt | 0,857 | 0,822 | 50 (50) |

**Quyết định:**
- `src/config.py`: thêm `AUGMENT = {"cnn": False, "finetune": False}`; tăng `EPOCHS["cnn"]` lên 80, vì epoch tốt nhất là 47/50 và early stopping vẫn quyết định thời điểm dừng.
- Giai đoạn fine-tune của ResNet/VGG cũng tắt augmentation theo cùng bằng chứng; giai đoạn này vẫn chỉ được giữ nếu cải thiện kết quả trên val.
- Notebook CNN, ResNet50 và VGG16 đọc `config.AUGMENT` thay vì luôn gọi `augment()`. Đã sinh lại 4 notebook và chạy smoke test.
- Ghi kết quả này vào `docs/LIMITATIONS.md` như một **dấu hiệu gợi ý** về rò rỉ dữ liệu theo bệnh nhân (chưa phải bằng chứng).
- Minh bạch: kết quả test của lần chạy đầu đã được in ra, nhưng **không dùng để chọn cấu hình**; việc chọn chỉ dựa vào val.

## 2026-12-14/15 — Chạy thật lần 2 (ResNet50 + VGG16)

Chạy `python -m tests.run_notebooks cnn hybrid resnet50 vgg16`, exit code 0. Thời gian: CNN 19,3 phút, Hybrid 0,6 phút, ResNet50 1446 phút, VGG16 304 phút. ResNet50 lâu bất thường vì **laptop vào Modern Standby** lúc khoảng 01:30 ngày 14/12 (sau khi đổi nguồn điện), nên quá trình train đứng yên tới khi máy được đánh thức lúc khoảng 23:23. Kết quả không bị ảnh hưởng, chỉ mất thời gian. Từ lần đó, mỗi khi chạy dài tôi bật một tiến trình nền gọi `SetThreadExecutionState` để giữ máy thức; tiến trình tự tắt khi lượt chạy kết thúc. Lệnh này không thay đổi cấu hình nguồn của Windows.

**Giai đoạn 1: chọn kích thước ảnh và head trên VAL** (`outputs/metrics/*_stage1_selection.csv`):

| Mô hình | 224 px, head gốc | 128 px, head gốc | 224 px, head gọn | 128 px, head gọn |
|---|---|---|---|---|
| ResNet50 (val macro-F1) | **0,923** | 0,847 | 0,712 | 0,574 |
| VGG16 (val macro-F1) | **0,909** | 0,886 | 0,648 | 0,584 |

**Giai đoạn 2: fine-tune block cuối.** Bước này cải thiện val ở cả hai mô hình nên được giữ: ResNet50 tăng từ 0,923 lên 0,941, VGG16 từ 0,909 lên 0,949.

**Kết quả trên TEST** (640 ảnh, dùng một lần duy nhất; trong ngoặc là khoảng tin cậy bootstrap 95%):

| Mô hình | Accuracy | Balanced acc | Macro-F1 | QWK | MCC | ROC-AUC |
|---|---|---|---|---|---|---|
| CNN | 0,989 [0,980–0,997] | 0,993 | 0,990 [0,981–0,997] | 0,982 | 0,982 | 1,000 |
| CNN + XGBoost | 0,978 [0,967–0,989] | 0,982 | 0,983 [0,973–0,991] | 0,972 | 0,964 | 0,999 |
| ResNet50 (224, stage 2) | 0,939 [0,920–0,956] | 0,952 | 0,948 [0,931–0,964] | 0,930 | 0,900 | 0,991 |
| VGG16 (224, stage 2) | 0,953 [0,938–0,969] | 0,962 | 0,960 [0,945–0,973] | 0,930 | 0,923 | 0,995 |

- Cả hai notebook đều qua mọi kiểm tra: "head trên cache = mô hình đầy đủ", "Grad-CAM lấy được gradient" (ResNet50 `conv5_block3_out` 7×7×2048, VGG16 `block5_conv3` 14×14×512) và "nạp lại file OK".
- CNN tự xây vẫn tốt nhất. Hai mô hình transfer learning thua có thể vì trọng số ImageNet học từ ảnh màu tự nhiên, còn ảnh ở đây là MRI xám 128 px được phóng lên. Đây chỉ là giả thuyết, chưa được kiểm chứng.

## 2026-12-15 — Hoàn thiện T07/T08 (Grad-CAM, Grad-CAM++) và T09 (SHAP + Eigen-CAM)

**Yêu cầu:** hoàn thiện T07/T08/T09 mà không làm hỏng phần khác. Không commit.

**File mới:**

| File | Nội dung |
|---|---|
| `src/xai.py` | Module XAI dùng chung. `load_bundle()` nạp `.keras` + `meta.json` và `assert` thứ tự lớp cùng md5 của file chia dữ liệu. `compute_cams()` tính Grad-CAM và Grad-CAM++ từ cùng một lượt gradient trên `logits`. `upsample()`, `brain_mask()`, `mass_in_mask()`. `perturbation_curves()`/`auc()` cho deletion/insertion, có tham số `fractions` (điểm đo không đều). `brain_first()`, `random_brain_saliency()`, `random_grid_saliency()` (baseline). `holm()`. `cascade_stages()`/`randomize_layers()` cho sanity check (trả về bản lưu để khôi phục trọng số). `spearman_per_map()`, `overlay()` |
| `tests/xai_test.py` | 9 kiểm tra: Grad-CAM/Grad-CAM++ so với nghiệm giải tích trên mô hình nhỏ; tính theo batch cho kết quả như từng ảnh; upsample và mặt nạ não; deletion/insertion trên mô hình đồ chơi (bản đồ đúng phải thắng bản đồ ngược); `brain_first` và các baseline; ngẫu nhiên hoá rồi khôi phục trọng số y hệt; Spearman; Holm; mô hình thật (dự đoán trùng notebook, kích thước bản đồ 7×7/14×14 với ResNet50, 14×14/28×28 với VGG16) |
| `xai_gradcam/gradcam_resnet50_vgg16.ipynb` | Notebook T07/T08, 11 section: kiểm tra hợp đồng mô hình; CAM cho cả 640 ảnh test (`cams_test.npz`); hình so sánh 2 mô hình × 2 phương pháp; so sánh lớp conv cuối với lớp trước đó; bản đồ trung bình theo lớp; mass in brain và độ đồng thuận; deletion/insertion; sanity check; độ nhạy theo lớp; bảng tổng kết. Output ở `outputs/xai/gradcam/` |
| `docs/XAI.md` | Cách chạy, phương pháp, 5 phép đo, những điều không được kết luận, kết quả |

**File sửa:**

| File | Sửa gì | Lý do |
|---|---|---|
| `xai_hybrid/hybrid_xai.ipynb` (của Tùng) | (1) Ô CONFIG, chỉ đổi 4 giá trị: `CNN_PATH = "../weights/cnn.keras"` (trước là `../App/model.h5`, **không phải** CNN của pipeline), `XGB_PATH = "../weights/xgb.json"` (trước là `None`, tức tự fit một XGBoost tạm), `FEATURE_LAYER = "features"`, `LAST_CONV = "last_conv"`. (2) **Thêm** section 10 (2 ô ở cuối): deletion/insertion trên 67 ảnh theo cùng giao thức với T07/T08. (3) Chạy lại từ đầu đến cuối và lưu output (23 hình nhúng trong notebook). Các ô còn lại của Tùng giữ nguyên; đã đối chiếu từng ô với bản gốc | Để T09 giải thích đúng mô hình T06 đã train, không phải mô hình cũ trong `App/` |
| `xai_hybrid/requirements.txt` | `scikit-learn` → `scikit-learn<1.6`, thêm `scipy` và `pandas` | Lỗi đã ghi ở mục P2: XGBoost 2.x không nạp được `xgb.json` khi scikit-learn ≥ 1.6. `scipy`/`pandas` dùng cho section 10 |
| `tests/run_notebooks.py` | Thêm `gradcam` vào danh sách notebook (đứng sau `resnet50`/`vgg16`) | `python -m tests.run_notebooks gradcam`; chế độ `--smoke` cũng chạy notebook này |
| `src/train_utils.py` | Thêm `_keras_version()`, ghi vào trường `"keras"` của `meta.json` | Trong TF 2.15, `tf.keras` không có `__version__`, nên trường này luôn là `null`. Đã điền tay `"2.15.0"` vào 3 file `weights/*.meta.json` có sẵn (thư mục không được git theo dõi) |
| `docs/MODEL_CONTRACT.md` | Kích thước bản đồ đúng với bản đã train ở 224 px (ResNet50 7×7/14×14, VGG16 14×14/28×28; bảng cũ ghi số của 128 px); ghi chú đọc tên lớp từ `meta.json`; mục XAI hybrid (CONFIG đã đặt sẵn, có kiểm tra tự động); thêm mục notebook Grad-CAM | Tài liệu khớp với mô hình thật |

**Giao thức deletion/insertion phải sửa sau lần chạy thật đầu tiên** (lỗi thiết kế trong code mới của tôi, không phải lỗi mô hình):
1. Bước 10 % quá thô: xác suất đã sụp ngay trong bước đầu với mọi phương pháp. Bản 2 đo tại 0,5 / 1 / 2 / 3 / 5 / 7,5 / 10 / 15 / 20 / 30 … 100 %.
2. Baseline ngẫu nhiên được biết mặt nạ não, còn heatmap thì không, nên heatmap phí bước vào nền đen. Lần đầu, Grad-CAM của ResNet50 có insertion 0,449, thấp hơn random 0,571. Bản 2 xếp **mọi** bản đồ theo thứ tự trong não trước; phần loang ra nền đo riêng bằng mass in brain.
3. Pixel ngẫu nhiên rải rác là nhiễu muối tiêu, làm CNN sai sau khoảng 2 % pixel dù xoá chỗ nào. Bản 2 thêm baseline **Random regions** (nhiễu trên đúng lưới của CAM rồi phóng lên) làm mốc cần vượt, và hiệu chỉnh Holm cho các p-value.
4. Có thêm phép đo **độ nhạy theo lớp** sau khi thấy Grad-CAM++ trượt sanity check. Lý do đã kiểm chứng bằng số: gradient của mỗi kênh bằng nhau ở mọi vị trí (100 % kênh) và `g·ΣA ≈ 0`, nên Grad-CAM++ ≈ Grad-CAM bỏ kênh trọng số âm ≈ kích hoạt trung bình (Spearman 0,95 với ResNet50, 0,87 với VGG16). *Đính chính:* giả thuyết đầu tiên của tôi ("`g·ΣA ≫ 2` nên chỉ còn dấu của gradient") là **sai**; số liệu đo cho thấy ngược lại.

**Kết quả** (chi tiết và cách đọc ở `docs/XAI.md`, mục "Kết quả"):
- **Sanity check:** sau khi ngẫu nhiên hoá cả 3 tầng, Grad-CAM còn tương quan 0,06 (ResNet50) và 0,02 (VGG16), tức là **qua**. Grad-CAM++ còn 0,84 và 0,53, tức là **trượt**.
- **Độ nhạy theo lớp** (tương quan giữa bản đồ của lớp dự đoán và lớp thứ hai): Grad-CAM −0,18 và −0,41, phân biệt được lớp. Grad-CAM++ 0,94 và 0,80, gần như không đổi.
- **Deletion/insertion (T07/T08):** chưa phương pháp nào vượt Random regions có ý nghĩa (p Holm ≥ 0,41). Grad-CAM chỉ nhỉnh hơn về hướng.
- **T09 (hybrid):** SHAP-CAM và Eigen-CAM vượt Random regions trên insertion (0,835 và 0,851 so với 0,762; p Holm 2·10⁻⁵ và 4·10⁻⁸). Trên deletion không bản đồ nào vượt baseline.
- **Khuyến nghị:** dùng Grad-CAM làm heatmap chính cho ResNet50/VGG16. Grad-CAM++ chỉ để so sánh, kèm kết quả sanity check.

**Sự cố nhỏ đã xử lý:**
- Lần chạy T09 đầu tiên đặt `MPLBACKEND=Agg`, nên notebook được lưu với 23 cảnh báo "non-interactive" và không có hình nào. Đã chạy lại không có biến này.
- Ô thêm vào ở T09 dùng `pd`, mà notebook của Tùng không import, nên đã thêm `import pandas as pd` ngay trong ô đó.

**Thời gian chạy:** notebook Grad-CAM 46 phút, notebook T09 1,2 phút.

**Kiểm thử hồi quy sau khi sửa** (chạy lần lượt, tất cả exit 0):

| Lệnh | Kết quả |
|---|---|
| `python -m tests.smoke_test` | 11/11 đạt, gồm "App contract, App untouched" |
| `python -m tests.run_notebooks --smoke` | 5/5 notebook chạy hết (cnn, hybrid, resnet50, vgg16, gradcam), file notebook không bị ghi đè |
| `python -m tests.xai_hybrid_compat --smoke` | Đạt, xác suất lệch 0 |
| `python -m tests.xai_test` | 9/9 đạt, gồm cả hai mô hình thật (dự đoán lệch tối đa 1,6e-11 với ResNet50 và 9,3e-10 với VGG16 so với notebook train) |
| `python -m tests.xai_hybrid_compat` (dữ liệu thật) | Đạt, 640 ảnh, xác suất lệch 0 so với notebook Hybrid |

`git status`: `App/`, `README.md`, `LICENSE`, `Machine Learning/`, `splits/` không đổi. `weights/`, `outputs/` và `xai_hybrid/outputs/` (dòng có sẵn trong `.gitignore` của Tùng) không được git theo dõi. Chưa commit.

## 2026-12-16 — Cập nhật README

**Yêu cầu:** cập nhật README cho pipeline mới.

- **Mục "Key Modifications & Extensions"** (trước đây là tiêu đề trống) đã có nội dung: những gì đã thay đổi, bảng kết quả test của 4 mô hình, kết quả XAI (T07/T08/T09), hướng dẫn chạy nhanh (venv → tải dữ liệu Mendeley → `src.split_data` → smoke test → chạy notebook → kiểm thử XAI), các file/thư mục mới và các hạn chế. Viết bằng tiếng Anh cho cùng ngôn ngữ với phần còn lại của README.
- **Mục gốc của tác giả:** chỉ **thêm** 4 ghi chú "Fork note", không xoá dòng nào.
  - *Dataset:* dùng bản Mendeley vì tải từ Kaggle không được.
  - *Data Preprocessing:* đây là pipeline cũ, đã được thay thế.
  - *AI Models Used:* chỉ 4 notebook được dựng lại.
  - *Model Performances:* đây là số liệu gốc, chưa được tái lập.

## 2026-12-16 — Viết lại app Streamlit (`App/`)

**Yêu cầu:** (1) test được một hoặc nhiều ảnh, (2) test nhiều mô hình, (3) một tab dashboard thông số sau train, (4) chế độ xem "nguyên nhân gây bệnh" bằng Grad-CAM, Grad-CAM++…

**Vì sao viết lại thay vì sửa:** app cũ nạp `App/model.h5` (mô hình gốc, không rõ train bằng code nào), crash trên Streamlit ≥ 1.37 (`deprecation.showPyplotGlobalUse`), báo lỗi với ảnh RGB, và mô tả nhầm là ảnh siêu âm.

**Về yêu cầu (4):** heatmap **không** chỉ ra nguyên nhân gây bệnh hay vị trí tổn thương, chỉ cho biết vùng ảnh làm thay đổi dự đoán của mô hình. Trang heatmap đặt cảnh báo này lên đầu, và gắn kết quả kiểm tra độ tin cậy (T07/T08/T09) dưới mỗi heatmap.

**File:**
- `App/app_core.py` (mới): toàn bộ logic, không import Streamlit nên test riêng được.
  - Nạp 4 mô hình từ `weights/` bằng `src.xai.load_bundle` (kiểm tra thứ tự lớp và md5 của file chia dữ liệu).
  - Đọc ảnh giống hệt pipeline (`tf.io.decode_image` + resize bilinear). Ảnh màu thì chuyển sang xám, ảnh khác 128×128 thì đổi kích thước, và ghi lại để app báo cho người dùng.
  - Heatmap: Grad-CAM/Grad-CAM++ dùng lại `src/xai.py` (cùng mã T07/T08). CNN không có lớp `logits`, nên logits được tính lại từ đầu vào và trọng số của lớp `probs` (tránh gradient bị bão hoà khi p ≈ 1). CNN + XGBoost dùng SHAP-CAM (10 đặc trưng có |SHAP| lớn nhất) và Eigen-CAM như notebook T09 của Tùng.
  - Đọc số liệu cho dashboard từ `outputs/` (metrics, dự đoán đã lưu, log train, bảng chọn cấu hình, kết quả XAI). Không tính lại gì.
  - `method_reliability()`: nhãn độ tin cậy của từng phương pháp, lấy số đo trực tiếp từ `outputs/xai/gradcam/summary.csv` và `xai_hybrid/outputs/faithfulness.json`.
- `App/charts.py` (mới): biểu đồ Altair.
  - Độ lớn (xác suất, recall, ma trận nhầm lẫn) dùng một dải màu xanh từ nhạt đến đậm, có số trong từng ô.
  - Đường train/val: xanh liền / cam đứt nét, có tên ở cuối đường.
  - Heatmap trên ảnh: một sắc đỏ phủ lên ảnh xám, không dùng colormap cầu vồng.
- `App/streamlit_app.py` (viết lại), 3 trang:
  - **Dự đoán:** tải một hoặc nhiều ảnh, hoặc lấy ngẫu nhiên từ tập test. Chọn nhiều mô hình cùng lúc. Bảng mỗi ảnh có lớp dự đoán, xác suất, ✓/✗ khi biết nhãn thật (đọc từ tên file), mức đồng thuận giữa các mô hình, tải CSV. Bấm một dòng để xem chi tiết xác suất 4 lớp của từng mô hình.
  - **Vùng mô hình dựa vào:** heatmap cho lớp dự đoán hoặc một lớp chọn tay. Có tuỳ chọn thêm phương pháp so sánh (Grad-CAM++, Eigen-CAM) và phần so sánh heatmap của cả 4 lớp.
  - **Kết quả sau train:** chỉ số tổng trên test/val, khoảng tin cậy 95%, chỉ số theo lớp, ma trận nhầm lẫn, McNemar (Holm), đường loss/accuracy (đánh dấu lúc bắt đầu fine-tune và epoch được giữ), bảng chọn cấu hình, bảng độ tin cậy heatmap, lưu ý rò rỉ dữ liệu theo bệnh nhân.
- `App/.streamlit/config.toml` (mới): giao diện sáng, chỉ mở trên `127.0.0.1`, không gửi thống kê sử dụng.
- `App/requirements.txt`: ghi rõ phiên bản. App chạy trong môi trường riêng `.cache/app-venv` (git-ignored), không cài vào `.venv`.
- `App/model.h5`: giữ nguyên, app mới không dùng.
- `tests/app_test.py` (mới): 11 kiểm tra, chạy bằng môi trường của app.
- `tests/smoke_test.py`: thay check "App contract, App untouched" (giờ chắc chắn fail vì `App/` đã đổi theo yêu cầu) bằng "App reads images like the pipeline": `app_core.prepare_image` phải cho đúng pixel như `load_split` và vừa đầu vào của CNN. Bỏ `import ast` không còn dùng.
- `README.md`: mục "Streamlit app" (cách cài, chạy, 3 trang), dòng `App/` trong bảng file mới, sửa ý về `App/` ở phần *What changed* và *Limitations*.
- `docs/LIMITATIONS.md` mục 5: app mới, ảnh từ nguồn khác không đáng tin, heatmap không phải nguyên nhân.

**Sự cố môi trường đã xử lý:**
- Cài Streamlit mới vào `.venv` sẽ nâng protobuf lên 7.x và làm hỏng TensorFlow 2.15. Vì vậy app dùng môi trường riêng với Streamlit 1.60, bản mới nhất cài được cùng protobuf < 5.
- Với starlette 1.10, Streamlit 1.60 trả HTTP 500 cho mọi ảnh của `st.image`. Nguyên nhân: starlette 1.8 đổi cách gửi phản hồi trong middleware gzip, đã xem mã nguồn các bản 1.6 → 1.9. Cách xử lý: ghim `starlette<1.8` (đã test với 1.6.0).
- `st.switch_page` gọi từ một nút làm mất các file đã tải lên. Thay bằng `st.page_link`, giữ được file như khi bấm menu.

**Kiểm thử:**

| Lệnh / cách chạy | Kết quả |
|---|---|
| `.cache/app-venv/Scripts/python -m tests.app_test` | 11/11 đạt. Pixel lệch 0 so với pipeline trên 32 ảnh test. Xác suất lệch tối đa so với dự đoán đã lưu: CNN 0, CNN + XGBoost 0, ResNet50 1,5e-12, VGG16 2,5e-12. Cả 3 trang chạy không lỗi (AppTest, gồm upload ảnh) |
| `.venv/Scripts/python -m tests.smoke_test` | 11/11 đạt |
| Chạy app thật, điều khiển bằng Edge headless (Playwright) | Upload 6 ảnh (5 ảnh test + 1 ảnh màu 200×180 không có nhãn), chọn dòng, mở trang heatmap đúng ảnh, bật phương pháp so sánh, so sánh 4 lớp, dashboard, quay lại trang heatmap vẫn giữ lựa chọn, chế độ lấy ảnh ngẫu nhiên + nút "Lấy bộ ảnh khác". Không có lỗi nào |

Chưa commit.

## 2026-12-16 — Sửa app: trang heatmap nhảy về ảnh đầu, mô tả heatmap nói quá

- **Trang heatmap mất ảnh đang chọn sau khi ghé trang Dự đoán.** Trang Dự đoán ghi `focus_img` vào session mỗi lần chạy, nên trang heatmap bị ghi đè về ảnh đang hiện ở phần Chi tiết. (Kiểm thử ở mục trên chỉ đi qua trang Kết quả nên không thấy.) Sửa: số ảnh đi kèm chính link "Xem vùng ảnh mô hình dựa vào" (`?img=`), bấm menu thì giữ ảnh đã chọn. File: `App/streamlit_app.py`.
- **Mô tả heatmap nói quá.** Bản cũ viết heatmap là "vùng làm thay đổi dự đoán của mô hình nhiều nhất" / "vùng mô hình dùng", trong khi deletion/insertion trên ResNet50 và VGG16 không hơn vùng ngẫu nhiên. Đổi thành "vùng mà phương pháp *ước lượng* là mô hình dùng", kèm lưu ý ước lượng có thể sai. File: `App/streamlit_app.py` (cảnh báo), `App/charts.py` (chú thích màu), `README.md` (2 chỗ), `docs/LIMITATIONS.md` mục 5, `docs/XAI.md` (mục lưu ý).
- **Kiểm thử:** `tests/app_test.py` thêm 2 kiểm tra cho lỗi trên (giữ ảnh khi đi qua trang Dự đoán; link mở đúng ảnh), 11/11 đạt. Đã thử lại trên app thật bằng Edge headless, file đã tải lên không bị mất khi bấm link.

Chưa commit.

## 2026-12-16 — Bộ test ngoài, không bị leakage

**Yêu cầu:** tìm một bộ dữ liệu không bị leakage để làm bộ test, xem hiệu quả thật của 4 mô hình.

**Vấn đề của tập test hiện tại:** số ảnh từng lớp (3200 / 2240 / 896 / 64) bằng đúng 32 lát cắt × (100 / 70 / 28 / 2) người, khớp với số người theo CDR của OASIS-1. Ảnh lại được chia train/test theo từng ảnh, nên cùng một người nằm ở cả hai tập. Đã đo: chỉ cần chép nhãn của ảnh train giống nhất (1-NN trên pixel, không học gì) là đúng **99,7 %** tập test, cao hơn CNN. Tương quan trung vị với ảnh train giống nhất: 0,988.

**Bộ dữ liệu chọn:** Besga et al. 2020, https://doi.org/10.5281/zenodo.3935636 (CC BY 4.0, tải thẳng). 35 bệnh nhân Alzheimer + 19 người khoẻ, bệnh viện Álava (Tây Ban Nha), MRI T1 đã tách sọ và chuẩn hoá về MNI. Không dùng OASIS-1 (nhiều khả năng là nguồn của dữ liệu train) và OASIS-2 (nhiều người trùng với OASIS-1).

**File mới:** `src/external_test.py`. Tải 54 file cần dùng (219 MB, đọc từng phần trong zip 5 GB), cắt mỗi người 32 lát ngang (MNI z = −4..27 mm, chọn bằng cách so hình với ảnh train trước khi chạy mô hình nào), đưa về 128×128 cùng khung và dải xám với ảnh train, chạy 4 mô hình, chấm theo **người** (trung bình xác suất 32 lát; khoẻ so với 3 lớp bệnh). Dữ liệu vào `data/external/`, kết quả vào `outputs/external/` (đều git-ignored). Không train gì, không sửa mô hình hay code cũ.

**Kết quả (54 người):**

| | AUC [CI 95 %] | Tìm ra bệnh nhân | Báo nhầm người khoẻ |
|---|---|---|---|
| CNN | 0,47 [0,30–0,63] | 6/35 | 4/19 |
| CNN + XGBoost | 0,53 [0,35–0,70] | 0/35 | 0/19 |
| ResNet50 | 0,47 [0,31–0,63] | 6/35 | 3/19 |
| VGG16 | 0,37 [0,22–0,54] | 0/35 | 0/19 |
| Tham chiếu: chỉ dùng tuổi | 0,68 [0,51–0,84] | | |
| Tham chiếu: diện tích vùng tối giữa não | 0,65 [0,49–0,79] | | |

Không mô hình nào phân biệt được bệnh nhân với người khoẻ trên bộ này.

**Đã kiểm tra trước khi tin kết quả:**
- Cùng đoạn code nạp mô hình chạy trên tập test cũ cho lại 99,1 / 97,8 / 93,6 / 95,8 % (CNN / XGB / ResNet50 / VGG16), khớp số đã báo cáo.
- Ảnh mới mờ hơn ảnh train. Làm mờ tập test cũ đúng bằng độ nét của ảnh mới thì AUC khoẻ-bệnh vẫn là 0,99 / 0,99 / 0,94 / 0,97. Độ mờ không giải thích được việc trượt.

**Giới hạn:** 54 người, CI rộng. Ảnh mới đã bị nắn phi tuyến về não chuẩn (có thể làm yếu dấu hiệu teo não) và từ máy/bệnh viện khác, nên kết quả gộp cả ảnh hưởng của leakage lẫn khác nguồn; bộ này không tách riêng hai phần.

Chưa commit.

## 2026-12-17 — Pipeline OASIS-1 bằng PyTorch: chia theo bệnh nhân, 4 mô hình, Grad-CAM++ (chưa huấn luyện)

**Yêu cầu:** làm lại toàn bộ phần dữ liệu và mô hình vì pipeline cũ bị leakage (chia theo từng ảnh). Dùng OASIS-1 (Kaggle *imagesoasis*), chia nghiêm ngặt theo `patient_id` trước mọi bước tiền xử lý, gộp nhãn thành Demented / NonDemented, lọc age > 35, CLAHE theo từng ảnh có cờ bật/tắt, so sánh 4 kiến trúc trên cùng backbone ResNet50 ở cấp bệnh nhân. Giữ nguyên logic Grad-CAM++. Không viết cứng giá trị nào. **Chỉ viết code và kiểm thử, chưa huấn luyện trên dữ liệu thật.**

**Đã xoá (danh sách đã được duyệt trước khi xoá, chưa stage):**
- `weights/` toàn bộ (cnn / resnet50 / vgg16 `.keras`/`.h5`/`.meta.json`, `xgb.json`, `checkpoints/`).
- `data/raw/Alzheimer (Preprocessed Data).zip`, `data/raw/download/`, `data/Splitted/`.
- `.cache/features/`, `.cache/smoke/`, `.cache/split_first.csv`, `.cache/nb_md5_before.txt`, `.cache/xai_md5.txt`.
- `App/model.h5` và `splits/split_seed42.csv` (hai file git đang theo dõi).
- Giữ lại: `data/external/besga2020/`, `outputs/`, `xai_hybrid/outputs/`, các PDF trong `data/raw/`, `main_file.mp4`, `.venv`, `.cache/app-venv`, `.cache/pip`, `.cache/keras`.

**Tách lõi Grad-CAM (không đổi công thức):**
- Hàm tính Grad-CAM / Grad-CAM++ từ `(A, g)` được chuyển **nguyên văn** từ `src/xai.compute_cams` sang `src/cam_core.py` (`gradcam_maps`, `METHODS`).
- `src/xai.py` giờ import từ đó; chữ ký hàm và kết quả không đổi.
- Kiểm chứng golden: lưu kết quả của 2 mô hình TF trước khi sửa, so lại sau khi sửa, khớp **từng bit** cho cả Grad-CAM và Grad-CAM++.
- Adapter PyTorch cũng gọi đúng hàm này.

**Cài đặt vào `.venv`:**
- torch 2.16.0+cpu, torchvision 0.29.2, opencv-python-headless 4.11.0.86, PyYAML 6.0.5.
- pip tự nâng setuptools 65.5.0 → 84.2.1 (tác dụng phụ, không ảnh hưởng TF 2.15).
- Gói cần thêm được liệt kê ở `requirements-pipeline.txt` mới.

**File mới:**

| File | Nội dung |
|---|---|
| `configs/oasis1.yaml` | Config trung tâm: đường dẫn, regex tên file, ánh xạ lớp, quy tắc tuổi, tỉ lệ chia, CLAHE, augmentation, bag, mô hình, XGBoost, train, đánh giá, Grad-CAM |
| `configs/kaggle.yaml`, `configs/smoke.yaml` | Overlay cho GPU Kaggle (CUDA, AMP, batch, chunk) và cho test trên dữ liệu giả (ảnh 64 px, không tải ImageNet) |
| `pipeline/config.py` | Nạp YAML + `--set`, báo lỗi khi gặp khóa lạ, kiểm tra hợp lệ, chuẩn hoá đường dẫn |
| `pipeline/data/index.py`, `metadata.py`, `split.py`, `prepare.py` | Index từ tên file, tuổi/CDR theo bệnh nhân, đối chiếu nhãn với CDR, lọc cohort, chia bảng bệnh nhân (holdout/kfold, phân tầng nhãn × tuổi), kiểm tra A1/A2, manifest đánh giá có md5 |
| `pipeline/data/guard.py` | Chặn truy cập tập test ngoài `open_test()` |
| `pipeline/data/audit.py`, `leakage.py` | Lệnh `audit` (thư mục, regex, lớp, kích thước, trùng md5, metadata) và `check-leakage` (A1–A6, gồm thăm dò danh tính) |
| `pipeline/data/datasets.py`, `pipeline/preprocessing/` | Đọc và tiền xử lý từng ảnh **sau** khi chia: CLAHE (đặt lại nền = 0), pad vuông, resize, augmentation chỉ ở train, giống nhau cho cả bag |
| `pipeline/models/` | Trunk ResNet theo stage, encoder GAP và multi-scale + CBAM, mean/gated-attention pooling, `MILModel` (chunk + checkpoint), factory |
| `pipeline/training/` | Vòng train chung (AMP, grad accumulation, dừng sớm theo AUC bệnh nhân trên val), `train_mil.py`, `train_xgb.py`, `memprobe.py` |
| `pipeline/evaluation/` | Chỉ số cấp bệnh nhân, ngưỡng Youden chọn trên val, bootstrap, ΔAUC ghép cặp + Holm, baseline chỉ dùng tuổi, kiểm tra tuổi còn sót, các kiểm tra công bằng |
| `pipeline/explainability/` | Adapter Grad-CAM/Grad-CAM++ cho MIL (`layer4`, gradient của logit cả bag), top-k lát theo attention, hình vẽ trên lát gốc |
| `pipeline/__main__.py` | CLI: `audit`, `split`, `check-leakage`, `train-xgb`, `train`, `evaluate`, `gradcam`, `memprobe`, `all` |
| `tests/oasis_fixture.py`, `tests/pipeline_test.py` | Dữ liệu giả kiểu OASIS và 25 kiểm tra |
| `docs/PIPELINE_OASIS.md`, `requirements-pipeline.txt` | Tài liệu (tiếng Việt), danh sách gói |

**Sửa file cũ:**
- `README.md`: thêm mục ngắn về pipeline mới; sửa các câu còn nói `App/model.h5` / `splits/split_seed42.csv` vẫn tồn tại.
- `docs/LIMITATIONS.md`: cập nhật mục 1 và 5, thêm mục 6 về hạn chế của pipeline mới.
- `.gitignore`: chỉ **thêm** `*.pt *.pth *.ckpt *.ubj *.safetensors *.onnx`.

**Lỗi tìm ra khi tự kiểm thử, đã sửa trong code mới:**
- Gộp tầng khi chia: một nhóm `nhãn|*` còn 1 người bị coi như cả nhãn chỉ có 1 người, nên lệnh `split` dừng. Giờ nhóm đó được gộp vào tầng lớn nhất cùng nhãn (tất định).
- XGBoost với backbone không pretrained (config smoke): trunk lúc train và lúc evaluate được khởi tạo ngẫu nhiên khác nhau. Giờ trunk được dựng với seed cố định.
- Checkpoint lưu số kiểu numpy, khiến `torch.load(weights_only=True)` có thể từ chối. Giờ meta/config được chuyển về kiểu JSON thuần trước khi lưu.
- Các kiểm tra leakage và công bằng dùng `assert`, vốn bị `python -O` bỏ qua. Đổi sang raise `LeakageError` / `FairnessError`.
- Spearman giữa điểm mô hình và tuổi báo p = 0 khi n = 3. Giờ chỉ báo p khi n ≥ 10.
- Đường dẫn `/kaggle/...` bị nối thành `D:\kaggle\...` khi đọc trên Windows.

**Kiểm thử:**
- `python -m tests.pipeline_test`: **25/25 đạt** (khoảng 3 phút 20 giây, CPU). Nhóm kiểm tra quan trọng:
  - Chống leakage: ba tập rời nhau; MR1/MR2 cùng tập; tất định; k-fold.
  - Test tự cài leakage để kiểm tra bộ dò: một bản sao gần giống (A4 bắt được) và một file giống hệt (A3 bắt được).
  - Tiền xử lý: CLAHE theo từng ảnh và nền = 0; giữ tỉ lệ; ROI không mất mô.
  - Mô hình: bất biến với padding và thứ tự lát; chunk/checkpoint và grad accumulation cho đúng gradient (float64, sai lệch 4e-16); đóng băng stage và thống kê BN không đổi; overfit được tập nhỏ.
  - Grad-CAM: khớp dạng đóng trên Mean-MIL; gradient tính trên đồ thị tách bằng hook trên toàn đồ thị (3 mô hình, layer4 và layer3); PyTorch khớp `compute_cams` của TF.
  - E2E: `python -m pipeline all` trên dữ liệu giả, thêm run ablation CLAHE, đánh giá 2 lần cho kết quả giống hệt; memprobe.
- Test hồi quy cũ:
  - `tests.xai_test` 9/9.
  - `tests.smoke_test` 11/11.
  - `tests.run_notebooks --smoke`: 5 notebook chạy hết, file notebook không đổi.
  - `tests.app_test` 5 đạt, 6 bỏ qua (do `weights/` và `data/Splitted/` đã xoá).
- Ghi chú về float32: với ResNet50 khởi tạo ngẫu nhiên và BN đóng băng (config smoke), activation rất lớn, nên kiểm tra grad accumulation ở float32 lệch vì thứ tự cộng. Ở float64 thì khớp. Khi train thật, BN dùng thống kê ImageNet nên không gặp vấn đề này.

**Lưu ý khi đọc kết quả sau này:**
- Lọc age > 35 vẫn để lại nhiễu do tuổi: trong OASIS-1, mọi người có CDR > 0 đều trên 60 tuổi. Luôn đọc kết quả cùng baseline chỉ dùng tuổi và kiểm tra tuổi còn sót.
- AttentionMS-Net ở đây là bản chuyển sang ResNet50 (multi-scale chiếu 256 chiều từ layer2/3/4 + CBAM trên layer4) và gộp lát bằng attention-MIL. Đây không phải bản tái lập của bài gốc (EfficientNet-B3).
- Regex tên file `OAS1_xxxx_MRk_mpr-j_<lát>` là giả định. Chạy `audit` trên dữ liệu thật để xác nhận trước khi chia.

Đã commit ở mục 2026-12-18 bên dưới.

## 2026-12-18 — Chạy audit, chia tập và kiểm tra leakage trên OASIS-1 thật

**Không sửa code.** Chỉ chạy ba lệnh đầu của pipeline trên dữ liệu thật và dọn dữ liệu thừa.

**Dữ liệu:** bộ ảnh Kaggle *imagesoasis* (86.437 ảnh) đặt ở `data/oasis1/Data/`, file `oasis_cross-sectional.csv` ở `data/oasis1/`. Đã xoá `data/external/besga2020/` (234 MB, bộ ngoài của bài test hôm 2026-12-16; `python -m src.external_test` tải lại được) và thư mục `data/raw/` rỗng. Kết quả chấm Besga trong `outputs/external/` được giữ.

**`audit`:**
- 86.437/86.437 tên file khớp `data.filename_regex`; không thư mục lớp nào thiếu hay thừa; nhãn thư mục khớp CDR cho cả 347 người; không có file ảnh trùng.
- Mọi ảnh đều 496×248, 3 kênh giống hệt nhau, 61 lát mỗi scan (lát 100–160).
- Lọc age > 35 còn 225 người (NonDemented 144, Demented 81). Tuổi trung bình 65,2 so với 76,7: nhiễu do tuổi vẫn còn.

**`split`** (file `splits/oasis1_patients_seed42.csv`, md5 `3e5b72f0ab3cf5f373f74d170f7cd42b`): train 144 / val 36 / test 45 người; test chỉ có 16 người Demented, nên khoảng tin cậy sẽ rộng.

**`check-leakage`:** A1, A2, A3 (53.558 ảnh, không md5 trùng giữa các tập), A6 đạt; A4 không đánh dấu ai (nearest-train corr tối đa 0,939 so với ngưỡng cùng-người 0,981). Chép nhãn của bệnh nhân train giống nhất chỉ đạt balanced accuracy 0,51 trên test (bộ cũ: 99,7 % accuracy).

**Sửa `.gitignore`:** dòng `data/` chặn mọi thư mục tên `data`, kể cả `pipeline/data/` (9 file), nên `git add` lúc đầu bỏ sót chúng và bản push sẽ thiếu mã chia tập, audit, leakage. Đổi thành `/data/` (chỉ thư mục dữ liệu ở gốc repo). Không còn thư mục `data` nào khác trong repo cần bị chặn (`outputs/` vẫn bị chặn riêng).

**Sửa `configs/kaggle.yaml`:** trên Kaggle thật, dataset được gắn ở `/kaggle/input/datasets/<tác giả>/<tên>/`, không phải `/kaggle/input/<tên>/` như đã giả định. Đã đổi `paths.data_root` thành `/kaggle/input/datasets/ninadaithal/imagesoasis/Data` và `paths.metadata_csv` thành `/kaggle/input/datasets/jboysen/mri-and-alzheimers/oasis_cross-sectional.csv` (đường dẫn lấy từ lệnh `find` chạy trên notebook của người dùng).

**Đã train và đánh giá trên Kaggle (GPU T4), mốc "v1".** Cả 4 mô hình, không CLAHE, 16 lát mỗi bag, seed 42. Mỗi epoch khoảng 33 giây, mỗi mô hình MIL 15–30 phút; memprobe: đỉnh 0,7 GB GPU. Kết quả test (45 người, 16 bệnh): AUC attn_mil 0,815; mean_mil 0,767; attention_ms 0,765; xgb 0,724; baseline chỉ dùng tuổi 0,720. Khoảng tin cậy 95% rộng và chồng nhau; ΔAUC ghép cặp không cặp nào có ý nghĩa (p Holm ≥ 0,41). Điểm mô hình tăng theo tuổi ngay cả trong nhóm khoẻ (Spearman 0,61–0,77, p < 0,001), và mô hình không hơn baseline tuổi một cách chắc chắn (ΔAUC +0,00…+0,10, CI đều qua 0). Chỉ xét người từ 62 tuổi: tuổi 0,49, attn_mil 0,70, mean_mil 0,65, xgb 0,62, attention_ms 0,61 (n = 32, phân tích phụ, rất không chắc). Kết luận: chưa chứng minh được mô hình phát hiện bệnh ngoài yếu tố tuổi.

**Backup mốc v1:** kết quả nhỏ (bảng so sánh, dự đoán từng bệnh nhân, lịch sử epoch, config từng run, tóm tắt Grad-CAM) nằm trong `results/v1_holdout_seed42/` (109 KB, kèm README), code ở git tag `v1-holdout-baseline`. Trọng số (288 MB) và heatmap không đưa vào git, nằm trong `results.zip` của người dùng. Quay về mốc này: `git checkout v1-holdout-baseline`.

Lưu ý: `attention_ms` có phép max-pool không có bản tất định trên GPU, nên chạy lại có thể lệch nhẹ ở chữ số thập phân cuối.

Bước tiếp theo: đánh giá k-fold theo bệnh nhân trên cả 225 người (mục sau).

## 2026-12-18 — K-fold theo bệnh nhân + gộp dự đoán out-of-fold (chưa chạy trên dữ liệu thật)

**Yêu cầu:** sửa theo hướng đã đề xuất sau kết quả v1: test chỉ 45 người (16 người bệnh) nên không phân biệt được mô hình với baseline tuổi. Chấm trên cả 225 người bằng k-fold theo bệnh nhân.

**Thiết kế:** mỗi fold là một lần chạy đầy đủ như holdout (split riêng, weights riêng, `evaluate` riêng, ngưỡng chọn trên val của fold); một bước mới gộp dự đoán test của mọi fold. Pipeline holdout (v1) không đổi: đường dẫn và file split của v1 giữ nguyên (test `check_cv_config_paths`).

**File mới:**
- `pipeline/evaluation/cv_pool.py`: đọc dự đoán test và ngưỡng của từng fold, kiểm tra tính toàn vẹn (các file fold là một phép chia, tập test rời nhau và phủ cohort, mô hình đúng split của fold, cùng danh sách mô hình; sai thì `CVError`), rồi tính: AUC gộp + AUC từng fold, chỉ số theo ngưỡng riêng của fold, CI bootstrap theo bệnh nhân, ΔAUC ghép cặp (gồm baseline tuổi, Holm), Spearman điểm–tuổi trong từng lớp, **AUC hiệu chỉnh theo tuổi** (chỉ so cặp người bệnh–người khoẻ cùng nhóm tuổi) và AUC trong khoảng tuổi mà hai lớp cùng có. Các phân tích tuổi được cố định trong code trước khi chạy fold nào.
- `pipeline/cv.py`: `python -m pipeline cv [--folds ...] [--check-leakage] [--force]` (split → train 4 mô hình → evaluate từng fold; bỏ qua fold đã xong; fold cuối tự gộp).
- `pipeline/training/dispatch.py`: `train_named`, dùng chung cho CLI và vòng lặp fold.

**File sửa:**
- `pipeline/config.py`: `_resolve_paths` hiểu `{fold}`, `{n_folds}`; khi `split.method=kfold` thì `split_csv` lấy từ `paths.split_csv_kfold`, `output_dir` và `weights_dir` thêm thư mục con `cv_subdir`, thêm `paths.cv_summary_dir`; `_validate` kiểm `split.fold` trong `[0, n_folds)`.
- `configs/oasis1.yaml` (3 khóa `paths` mới), `configs/smoke.yaml` (`split_csv_kfold` trỏ vào `.cache`).
- `pipeline/__main__.py`: lệnh `cv`, `cv-evaluate`; `_train` gọi `train_named`.
- `tests/pipeline_test.py`: thêm 4 kiểm tra (đường dẫn, các fold chia cohort đúng một lần, thống kê gộp so với scikit-learn và đếm cặp bằng tay, `cv` chạy trọn trên 3 fold dữ liệu giả + chạy lại + gộp lặp lại cho kết quả giống hệt).
- `docs/PIPELINE_OASIS.md` (mục 5b, lệnh, trạng thái), `README.md`.

**Đã tạo trên dữ liệu thật 5 file split fold** (`splits/oasis1_kfold5_seed42_fold0..4.csv`, chỉ đọc tên file, không train): mỗi fold test 45 người (người bệnh 16 / 15 / 17 / 17 / 16, tổng 81), train 144, val 36; 5 tập test rời nhau và phủ đủ 225 người; tuổi trung bình của nhóm bệnh trong test các fold 75,4–77,9 và của nhóm khoẻ 64,7–65,6. Cần commit các file này để Kaggle dùng đúng cùng một cách chia.

**Lưu ý:** điểm gộp đến từ 5 mô hình khác nhau nên thang điểm không giống hệt (in kèm AUC từng fold); các fold train trên tập chồng lấn nên không độc lập hoàn toàn. Lệnh trên dữ liệu thật chưa chạy: ước mỗi fold khoảng 1–1,5 giờ trên Kaggle T4.

## 2026-12-19 — Version 3: 3 nhãn có thứ tự (NonDemented / VeryMild / MildModerate)

**Yêu cầu:** gộp Mild và Moderate thành một lớp; bài toán có 3 nhãn: không bệnh (CDR 0), rất nhẹ (CDR 0,5), nhẹ–trung bình (CDR ≥ 1). Nghiên cứu cách xử lý cho kết quả tốt nhất, sửa code, rồi báo ngưỡng chỉ số để coi mô hình là hiệu quả. Version 2 là commit `5f15a11` (k-fold 2 nhãn, tag cục bộ `v2-kfold-binary`, chưa push tag).

**Nghiên cứu → quyết định** (chốt trước khi chạy trên dữ liệu thật, không chỉnh theo kết quả):
- Cohort sau lọc tuổi có 144 / 58 / 23 người (Moderate chỉ 2 người, nên gộp vào Mild). Lớp nhỏ nhất chỉ 23 người, mỗi fold test có 3–5 người.
- Các bài chia theo người trên OASIS-1 (Yagis 2021; arXiv 2603.17304; J. Imaging 2026, 12(8):352) cho mức trung thực khoảng: CN vs có suy giảm AUC 0,64–0,78, CN vs CDR 0,5 AUC ≈ 0,60, CDR 0,5 vs ≥ 1 AUC ≈ 0,60, balanced accuracy từng cặp 0,57–0,67. Kết quả 95–99 % thường do chia theo lát cắt (leakage).
- 3 lớp là các mức CDR **có thứ tự**, nên head MIL mặc định là **ordinal** (cumulative-link / proportional odds, giống CORAL: một điểm mức độ, các ngưỡng cắt có thứ tự). Lớp 23 người học chung hướng điểm với ranh giới CDR 0 | ≥ 0,5 thay vì có trọng số riêng.
- Loss: cross-entropy có trọng số lớp cân bằng (như cũ). Dừng sớm và chọn grid XGBoost theo trung bình các AUC tích luỹ `P(y ≥ 1)`, `P(y ≥ 2)` trên val (với 2 lớp đúng bằng AUC cũ).
- Quyết định = argmax, **không dò ngưỡng** (val chỉ có ~4 người MildModerate). Chỉ số chính: balanced accuracy (đoán mò 0,333) và QWK (đoán mò 0). Phụ: AUC "có suy giảm" `P(y ≥ 1)`, AUC lớp kề nhau, macro AUC, recall từng lớp, ma trận nhầm lẫn. Baseline chỉ dùng tuổi: hồi quy logistic đa lớp (trọng số lớp cân bằng, fit trên train). Bootstrap phân tầng theo lớp, so cặp ghép cặp, Holm.
- K-fold gộp là giao thức chính cho 3 nhãn.

**File mới:**
- `configs/binary.yaml`: overlay cho bài toán 2 nhãn của v1/v2 (`label_scheme: binary`, `positive_class: Demented`, `model.head: softmax`). Dùng: `--config configs/oasis1.yaml --config configs/binary.yaml [--config configs/kaggle.yaml]`.
- `pipeline/evaluation/multiclass.py`: chỉ số đa lớp có thứ tự (balanced accuracy, QWK, macro-F1, MAE, AUC tích luỹ / lớp kề / macro OvR, AUC có suy giảm hiệu chỉnh tuổi), bootstrap phân tầng ghép cặp, Holm, baseline tuổi đa lớp, Spearman điểm mức độ–tuổi trong từng lớp, bảng và markdown.

**File sửa:**
- `configs/oasis1.yaml`: 3 lớp, `label_scheme: cdr3`, `positive_class: null`, `model.head: ordinal`; đường dẫn có `{labels}` (`splits/oasis1_cdr3_*.csv`, `outputs/oasis1_cdr3`, `weights/oasis1_cdr3`). `configs/kaggle.yaml`, `configs/smoke.yaml`: đường dẫn có `{labels}`.
- `pipeline/config.py`: placeholder `{labels}`; kiểm `label_scheme` (chỉ chữ, số, `_`, `-`) và `model.head`; `positive_class` bắt buộc khi 2 lớp, null hoặc thuộc `classes` khi 3+ lớp; một file config chỉ áp một lần (để `_base_` của `kaggle.yaml` không ghi đè `binary.yaml`); hàm `positive_index`.
- `pipeline/models/heads.py`: `OrdinalHead` (trả log xác suất từng lớp, tính ổn định số; float32, giữ float64 nếu đầu vào float64; ngưỡng khởi tạo để mọi lớp có xác suất 1/K), `make_head`; `MILModel(head=...)`, `MILModel.cutpoint_parameters()`. `pipeline/models/factory.py`: truyền `model.head` (checkpoint cũ không có khoá này → softmax).
- `pipeline/training/engine.py`: `make_optimizer` thêm nhóm `cutpoints` (lr `train.lr_cutpoints`, không weight decay) cho head ordinal. `configs/oasis1.yaml`: `train.lr_cutpoints: 3.0e-3`.
- `pipeline/evaluation/patient_eval.py`: `aggregate_bags` gộp thêm `label_idx` và `p_0..p_{K-1}`.
- `pipeline/training/train_mil.py`, `train_xgb.py`: `positive_index`; với 3+ lớp theo dõi AUC tích luỹ, ghi `val_bal_acc`, `val_qwk` vào history; meta ghi `label_scheme`, `head`.
- `pipeline/evaluation/compare.py`: với 3+ lớp gọi `evaluate_runs_multiclass` (dự đoán lưu `y_true` = chỉ số lớp và `p_0..p_2`); kiểm thêm mỗi run được train cho đúng danh sách lớp của config.
- `pipeline/evaluation/cv_pool.py`: gộp k-fold 3+ lớp (`pooled_summary_multiclass`, chỉ số từng fold, baseline tuổi fit lại trên train của từng fold); kiểm `y_true` khớp nhãn trong file split.
- `pipeline/data/leakage.py`: phép thử "chép nhãn người train giống nhất" dùng `balanced_accuracy_score` (đúng cho mọi số lớp; với 2 lớp cho cùng giá trị). `pipeline/data/prepare.py`: báo cáo tuổi với 3 lớp so SMD nhóm có suy giảm với nhóm không bệnh.
- `pipeline/explainability/gradcam_mil.py`: chỉ sửa docstring (với head ordinal, điểm của bag là log p_c).
- `tests/pipeline_test.py`: test chạy mặc định 3 lớp; thêm `check_ordinal_head`, `check_multiclass_metrics`, `check_cv_pooled_multiclass`, `check_end_to_end_cli_binary`; cập nhật các test về nhãn, split, đường dẫn, mô hình, E2E.
- `docs/PIPELINE_OASIS.md` (nhãn, head, mục 5c, tiêu chí hiệu quả, lệnh), `README.md`.

**Đổi tên file 2 nhãn** (`git mv`, nội dung và md5 không đổi): `splits/oasis1_patients_seed42.csv` → `splits/oasis1_binary_patients_seed42.csv`, `splits/oasis1_kfold5_seed42_fold<k>.csv` → `splits/oasis1_binary_kfold5_seed42_fold<k>.csv`. Trên máy: `outputs/oasis1` → `outputs/oasis1_binary`, `weights/oasis1` → `weights/oasis1_binary` (không nằm trong git). Kết quả k-fold 2 nhãn chạy bằng code v2 trên Kaggle nằm ở `/kaggle/working/outputs/oasis1/...`; khi tải về đặt vào `outputs/oasis1_binary/`.

**Đã tạo trên dữ liệu thật** (chỉ đọc tên file và CSV, không train):
- `splits/oasis1_cdr3_patients_seed42.csv` (md5 `09f1370af923e0122b15dbb6f4040576`): train 144 / val 36 / test 45 người; test có 29 / 12 / 4 người theo 3 lớp.
- `splits/oasis1_cdr3_kfold5_seed42_fold0..4.csv`: mỗi fold test 45 người; MildModerate trong test 3 / 5 / 5 / 5 / 5, VeryMild 11 / 10 / 12 / 12 / 13. Đã kiểm: 5 file cùng một cột `cv_fold`, các tập test rời nhau và phủ đủ 225 người, A1/A2 đạt cho cả 6 file. Nhãn khớp CDR (CDR 0,5 → VeryMild 58; CDR 1 và 2 → MildModerate 21 + 2; 26 người NonDemented không có CDR được giữ theo nhãn thư mục như v1).
- File split 2 nhãn vẫn được dùng lại đúng (md5 `3e5b72f0…` không đổi).

**Lỗi tìm ra khi chạy test, đã sửa trong cùng lần này:** bản đầu của `OrdinalHead` khởi tạo hai ngưỡng cắt cách nhau 1 logit và cho chúng học với `lr_head = 1e-4`. Xác suất lớp giữa bị chặn bởi khoảng cách hai ngưỡng (`≤ 1 − 2·sigmoid(−khoảng/2)`), và lớp giữa chỉ thắng argmax khi khoảng > 2 ln 2 ≈ 1,39. Với Adam ở lr 1e-4, sau khoảng 300 bước ngưỡng chỉ dịch chừng 0,03, nên mô hình **không bao giờ đoán VeryMild**: bản smoke cho recall VeryMild = 0 ở cả 3 mô hình MIL, và `check_tiny_overfit` không đạt. Sửa: khởi tạo đều (b = ±ln 2) và learning rate riêng cho ngưỡng.

Chọn `lr_cutpoints` trên **đặc trưng giả lập** (không dùng dữ liệu OASIS): 144 người 92/37/15 như train của một fold, đặc trưng 256 chiều có tín hiệu dọc một trục mức độ, lớp embedding + head, AdamW lr 1e-4, cosine, 360 bước, batch 8, CE có trọng số lớp cân bằng, chấm trên 940 người giả; trung bình 6 seed:

| tín hiệu | head | balanced acc. | QWK | recall Non / VeryMild / MildMod |
|---|---|---|---|---|
| yếu | softmax | 0,400 | 0,214 | 0,73 / 0,27 / 0,19 |
| yếu | ordinal, lr cut 1e-3 | 0,425 | 0,245 | 0,78 / 0,12 / 0,37 |
| yếu | ordinal, lr cut 3e-3 | 0,419 | 0,266 | 0,78 / 0,27 / 0,21 |
| yếu | ordinal, lr cut 1e-2 | 0,403 | 0,255 | 0,77 / 0,38 / 0,06 |
| vừa | softmax | 0,471 | 0,387 | 0,75 / 0,33 / 0,34 |
| vừa | ordinal, lr cut 1e-3 | 0,541 | 0,450 | 0,80 / 0,16 / 0,66 |
| vừa | ordinal, lr cut 3e-3 | 0,523 | 0,484 | 0,80 / 0,35 / 0,42 |
| vừa | ordinal, lr cut 1e-2 | 0,485 | 0,468 | 0,80 / 0,50 / 0,15 |
| mạnh | softmax | 0,584 | 0,589 | 0,80 / 0,39 / 0,56 |
| mạnh | ordinal, lr cut 1e-3 | 0,657 | 0,655 | 0,85 / 0,18 / 0,94 |
| mạnh | ordinal, lr cut 3e-3 | 0,710 | 0,732 | 0,85 / 0,44 / 0,84 |
| mạnh | ordinal, lr cut 1e-2 | 0,700 | 0,748 | 0,87 / 0,69 / 0,53 |

Chọn 3e-3: recall 3 lớp cân bằng nhất, BA và QWK cao nhất hoặc gần cao nhất ở mọi mức tín hiệu. Lưu ý: dữ liệu giả có đúng một trục mức độ, đúng giả định của mô hình thứ bậc, nên phần "ordinal hơn softmax" ở đây chỉ để tham khảo, không phải bằng chứng trên MRI thật. Head softmax vẫn dùng được bằng `--set model.head=softmax`.

**Kiểm thử:** `python -m tests.pipeline_test` **33/33 đạt** (16 phút trên CPU), gồm 4 test mới và E2E cho cả 3 nhãn (`all`, `cv` 3 fold, chạy lại, gộp lặp lại cho kết quả giống hệt) lẫn 2 nhãn (`all` với `configs/binary.yaml`). Trên dữ liệu smoke (ResNet ngẫu nhiên, 2 epoch, 23 người), các mô hình MIL vẫn đoán gần như một lớp. Đây là cấu hình kiểm thử, không phải train; khả năng học cả 3 lớp được kiểm bằng `check_tiny_overfit` (6 bag, 2 mỗi lớp, cả hai head đều học thuộc).

**Chưa làm:** chưa train trên dữ liệu thật; chưa commit, chưa push (Kaggle clone code từ GitHub nên cần push trước khi chạy v3 trên Kaggle).

## 2026-12-19 — Thêm `version.md`

File mới ở gốc repo, mô tả base ban đầu (bản gốc HealthCoder và bản nhóm viết lại) và thay đổi, lý do, kết quả của version 1, 2, 3. Không sửa code.

Số liệu version 2 (k-fold 2 nhãn, chạy trên Kaggle) lấy từ log do người dùng dán: AUC gộp và AUC từng fold là số in trong log; balanced accuracy gộp tính lại từ sensitivity/specificity của 5 fold (quy ra số người đúng trên 81 người bệnh và 144 người khoẻ); baseline tuổi từng fold tính lại trên máy từ file split (md5 của 5 file khớp với log Kaggle). Chưa có `cv_comparison.md` của lần chạy này nên chưa có AUC hiệu chỉnh tuổi và so sánh ghép cặp.

## 2026-12-19 — Ghi kết quả version 2 và kiểm tra lại version 3

Không sửa code trong `pipeline/`.

**Kết quả version 2** (chạy lại trên Kaggle từ commit `5f15a11`, kèm script đo train/val/test; nguồn là log người dùng dán):
- `results/v2_kfold5_seed42/cv_comparison.md` và `metrics_3_splits.md`: trích nguyên văn từ log.
- `version.md`: thay phần kết quả và "Còn thiếu" của version 2 bằng số đầy đủ (số người bỏ sót và báo nhầm, AUC hiệu chỉnh tuổi, so với mốc tuổi, AUC trên 3 tập). Mọi số trong bảng đã được đối chiếu tự động với hai file trên.
- `README.md`, `docs/PIPELINE_OASIS.md`: cập nhật trạng thái version 2 (trước đó ghi là chưa chạy trên dữ liệu thật).
- Hai lần chạy version 2 trên Kaggle trùng nhau cả 352/352 dòng log (bỏ giờ và số giây), nên pipeline tái lập được trên cùng loại máy.

**Kiểm tra lại version 3:**
- `python -m tests.pipeline_test`: **33/33 đạt**.
- 6 file split `cdr3` trên dữ liệu thật: 225 người, các tập test rời nhau, nhãn không lệch CDR (26 người không có CDR giữ nhãn thư mục). Git lưu đúng từng byte, nên md5 trên Kaggle sẽ trùng với trên máy.
- Chạy `cv` đủ 5 fold trên **ảnh OASIS thật** với cấu hình tí hon (ảnh 64×64, 2 lát mỗi lần chụp, 6 bước train, ResNet không có trọng số ImageNet), rồi chạy script đo 3 tập: không lỗi, đủ 20 file trọng số. Đây là phép thử kỹ thuật, số đo không có ý nghĩa và đã xoá.
- Mốc "chỉ biết tuổi" của bài 3 nhãn (chỉ cần file split, không cần train): balanced accuracy 0,495, QWK 0,276, AUC "có suy giảm" 0,713, AUC hiệu chỉnh tuổi 0,510. Đã ghi vào `version.md`.
- Bootstrap của bản 3 nhãn chậm hơn bản 2 nhãn (khoảng 2 phút cho mỗi lần đánh giá trên máy này), nên version 3 trên Kaggle sẽ lâu hơn version 2 một chút.

**Chưa làm:** chưa train version 3 trên dữ liệu thật bằng cấu hình đầy đủ.

## 2026-12-20 — Version 4: người từ 60 tuổi, ResNet50 cố định + hồi quy logistic (chưa train đầy đủ trên dữ liệu thật)

**Yêu cầu:** viết cấu trúc mới cho 166 người từ 60 tuổi theo đề xuất đã duyệt, kiểm tra kỹ; chỉ viết code, phần chạy để trên Kaggle. Version 3 là commit `4ea1967`.

**Vì sao đổi:** version 3 không mô hình nào hơn mốc "chỉ biết tuổi" (balanced accuracy 0,39–0,48 so với 0,495). Ở nhóm trên 35 tuổi, riêng tuổi đã cho AUC 0,71; từ 60 tuổi trở lên chỉ còn khoảng 0,46. Mỗi fold chỉ có khoảng 113 người train, nên mô hình chính là đặc trưng cố định + mô hình tuyến tính.

**File mới:**
- `configs/age60.yaml`: overlay của version 4 (2 nhãn, tuổi ≥ 60, `label_scheme: age60`, val 15%, ngưỡng cố định 0,5, 6 mô hình). Cấu hình mặc định của v1–v3 không đổi.
- `pipeline/preprocessing/brain.py`: mặt nạ đầu và não, mức xám chất trắng, 11 số đo teo não mỗi lát, ảnh thu nhỏ để căn lát, làm mờ phần ngoài não. Heuristic tự viết, không phải công cụ tách não chuẩn.
- `pipeline/probes/features.py`: đặc trưng ResNet50 cố định và số đo não, cache theo **bệnh nhân** nên 5 fold dùng chung. Ghi file nguyên tử. Guard tập test vẫn áp dụng khi đã có cache.
- `pipeline/probes/align.py`: căn lát vào mẫu dựng từ người train, không dùng nhãn; gộp số đo theo dải lát đã căn.
- `pipeline/probes/linear.py`: hồi quy logistic (có PCA tuỳ chọn), chọn C bằng CV lồng trong train, hiệu chỉnh Platt, gộp hai mô hình.
- `pipeline/training/train_probe.py`: train, lưu, nạp, dự đoán 4 mô hình `frozen_lr`, `frozen_lr_dim`, `atrophy`, `fusion`. Trọng số là `.npz` (không pickle). Ghi `probe.json`, `train_shifts.csv`, `alignment_check.png` vào thư mục run.
- `splits/oasis1_age60_kfold5_seed42_fold0..4.csv`: tạo từ dữ liệu thật (chỉ đọc tên file và CSV). 166 người (85 / 81), mỗi fold 112–113 train, 20 val, 33–34 test; các tập test rời nhau và phủ đủ.

**File sửa:**
- `configs/oasis1.yaml`: thêm mục `frozen`, `brain`, `atrophy`, `fusion`. `configs/smoke.yaml`: giá trị nhỏ cho dữ liệu giả.
- `pipeline/config.py`: `Cfg` pickle được (xem lỗi bên dưới); kiểm `fusion.members`, `fusion.weight_range`, `atrophy.bands`; `with_sections` mang theo 4 mục mới.
- `pipeline/data/datasets.py`: `SliceDataset` nhận thêm mức chất trắng để làm mờ ngoài não; thêm `ScanMeasureDataset`.
- `pipeline/models/factory.py`, `pipeline/training/dispatch.py`, `pipeline/evaluation/compare.py`, `pipeline/__main__.py`: nhận 4 mô hình mới.
- `pipeline/training/train_xgb.py`: phần trích đặc trưng chuyển sang `pipeline/probes/features.py`; cách train không đổi. Cache đặc trưng cũ không dùng lại được, lần chạy đầu sẽ trích lại.
- `tests/pipeline_test.py`: 9 test mới (42 test).
- `version.md`, `docs/PIPELINE_OASIS.md` (mục 5d), `README.md`: thêm version 4 và **kết quả version 3**. Số liệu version 3 lấy từ log Kaggle người dùng dán, đã đối chiếu lại với log; chưa tạo thư mục `results/` cho version 3.

**Lỗi tìm ra khi viết và kiểm, đã sửa:**
- `Cfg` không pickle được, nên DataLoader nhiều tiến trình trên Windows báo `RecursionError` rồi treo. Sửa bằng `Cfg.__reduce__`, thêm test `check_datasets_in_worker_processes`.
- Căn lát bản đầu: ảnh của chính một người nằm trong mẫu nên người đó khớp với chính mình và đứng yên (dữ liệu giả lệch tới 6 lát). Sửa: khi căn một người train thì bỏ người đó khỏi mẫu.
- Dời mọi người cùng lúc làm vài người nhảy qua lại 1 lát mãi, 4/5 fold không hội tụ. Sửa: dời lần lượt từng người, dừng khi trạng thái lặp lại.

**Kiểm tra trên ảnh thật** (chỉ bước căn lát, dùng ảnh thu nhỏ của 166 người, không train): cả 5 fold hội tụ sau 5–19 vòng, tương quan với mẫu 0,83–0,84. Giữa các fold, độ dời của một người lệch nhau trung vị 1 lát, 90% không quá 2, nhiều nhất 7.

**Kiểm thử:** `python -m tests.pipeline_test` **42/42 đạt** trên dữ liệu giả. Phần mới gồm: thay toàn bộ ảnh val và test bằng nhiễu thì trọng số của 4 mô hình tuyến tính không đổi một số nào (không rò rỉ); mô hình lưu ra trùng với scikit-learn; `cv` 3 fold với cả 6 mô hình, chạy lại bỏ qua fold đã xong và cho bảng giống hệt. Script đo train/val/test của version 2 chạy được với version 4.

**Cần biết khi đọc kết quả sau này:**
- `frozen_lr` được chọn làm mô hình chính sau khi đã thử nhanh trên chính 166 người này (AUC 0,71; khoảng tin cậy ước chừng 0,62–0,78), nên kết quả có thể hơi lạc quan.
- `fusion` mặc định gộp ảnh gốc với số đo teo não đã căn lát, tỉ lệ tự do 0–1. Bản trong tài liệu đề xuất ban đầu (ảnh làm mờ, tỉ lệ 0,25–0,75) bật bằng `fusion.members` và `fusion.weight_range`.

**Chưa làm:** chưa chạy đủ 5 fold trên ảnh thật và chưa thử trên GPU; để Kaggle chạy.

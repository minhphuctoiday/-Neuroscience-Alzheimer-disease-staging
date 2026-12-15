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

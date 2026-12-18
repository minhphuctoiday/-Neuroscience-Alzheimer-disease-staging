# Pipeline OASIS-1 (PyTorch): chia theo bệnh nhân, 4 mô hình, Grad-CAM++

Tài liệu này mô tả pipeline mới trong `pipeline/`, viết lại phần dữ liệu và mô hình để **chặn rò rỉ dữ liệu theo bệnh nhân**. Pipeline Keras cũ chia ảnh theo từng ảnh, xem `docs/LIMITATIONS.md` mục 1.

- **Trạng thái (2026-12-18):**
  - Code đã kiểm thử trên dữ liệu giả lập (`tests/pipeline_test.py`).
  - Đã chạy trên OASIS-1 thật, một lần chia train/val/test (mốc **v1**, git tag `v1-holdout-baseline`, kết quả trong `results/v1_holdout_seed42/`): AUC test 0,72–0,82 trên 45 người, **chưa có mô hình nào hơn baseline tuổi một cách có ý nghĩa thống kê**.
  - Đã thêm **k-fold theo bệnh nhân** (mục 5b) để chấm trên cả 225 người; **chưa chạy trên dữ liệu thật**.
- **Nguyên tắc:**
  - Mọi giá trị (đường dẫn, nhãn, tỉ lệ chia, siêu tham số) nằm trong `configs/*.yaml`. Test `check_no_dataset_constants_in_code` quét code để bắt giá trị viết cứng.
  - Seed cố định (`seed: 42`).
  - Tập test chỉ được mở ở bước đánh giá cuối, bước xuất heatmap và bước kiểm tra leakage.

## 1. Dữ liệu

| Thành phần | Đường dẫn mặc định | Ghi chú |
|---|---|---|
| Ảnh | `data/oasis1/Data/<lớp>/` | Bộ Kaggle *imagesoasis* (ninadaithal), có 4 thư mục lớp, tên thư mục có dấu cách |
| Metadata | `data/oasis1/oasis_cross-sectional.csv` | CSV OASIS-1 (cột `ID`, `Age`, `CDR`, …). **Bắt buộc** vì bộ lọc tuổi cần nó |
| Trên Kaggle | `configs/kaggle.yaml` | `/kaggle/input/...`; sửa slug cho khớp dataset đã gắn vào notebook |

- **Tên file → mã bệnh nhân:** dùng regex `data.filename_regex`, mặc định `OAS1_<4 số>_MR<k>_mpr-<j>_<lát>`.
  - `patient_id = OAS1_xxxx`. Session (MR1/MR2) và scan (mpr-k) được tách thành cột riêng, **không** nằm trong mã bệnh nhân.
  - Vì vậy hai lần chụp MR1/MR2 của cùng một người luôn rơi vào cùng một tập.
  - Định dạng tên này là **giả định**. Lệnh `audit` báo tỉ lệ file khớp regex: chạy nó trước tiên trên dữ liệu thật.
- **Nhãn nhị phân** (`data.class_map`):
  - Non Demented → NonDemented.
  - Very mild / Mild / Moderate Dementia → Demented. Lớp dương là Demented.
  - Nhãn thư mục được đối chiếu với cột CDR trong CSV (`cdr_to_raw_class`). Nếu không khớp thì dừng lại (`on_label_mismatch: error`).
- **Cohort:** chỉ giữ người có `age > 35` (`cohort.age_min: 35`, không lấy bằng 35). Người không có tuổi bị loại. Quy tắc cố định này nằm trong config, không học từ dữ liệu, nên không làm rò thông tin của tập test.

## 2. Thứ tự các bước (chặn leakage từ thiết kế)

```text
1. index         chỉ đọc TÊN FILE (không đọc pixel)          pipeline/data/index.py
2. metadata      tuổi, CDR theo bệnh nhân; đối chiếu nhãn     pipeline/data/metadata.py
3. cohort        age > 35                                     pipeline/data/metadata.py
4. split         chia BẢNG BỆNH NHÂN → splits/*.csv          pipeline/data/split.py
5. kiểm tra      A1-A6                                        pipeline/data/split.py, leakage.py
6. sau đó mới    đọc ảnh, CLAHE, resize, augmentation (train), từng ảnh một, trong Dataset
```

- **Chia tập:**
  - Mỗi dòng của bảng bệnh nhân là một người, nên chia có phân tầng trên bảng này tương đương StratifiedGroupKFold với group là `patient_id`.
  - Tầng = nhãn × nhóm tuổi (`split.stratify_age_bins`). Tầng quá nhỏ được gộp lại theo cách tất định.
  - Mặc định holdout: test 20%; val bằng 20% của phần còn lại. Tức là train 64%, val 16%, test 20% số **bệnh nhân**.
  - Có tùy chọn `split.method: kfold` (`n_folds`, `fold`).
- **File split được ghi một lần rồi dùng lại** (`splits/oasis1_patients_seed42.csv`, nên commit vào git).
  - Lần chạy sau sẽ kiểm tra cohort hiện tại có đúng tập bệnh nhân và nhãn đã chia không. Nếu khác thì dừng, trừ khi chạy với `--regenerate`.
  - md5 của file split được lưu cùng mọi mô hình. Bước `evaluate` từ chối mô hình train trên một split khác.

### Các kiểm tra chống leakage (`python -m pipeline check-leakage`)

| Mã | Kiểm tra | Khi vi phạm |
|---|---|---|
| A1 | Ba tập bệnh nhân train/val/test rời nhau, hợp lại đúng bằng cohort | `LeakageError` |
| A2 | Mọi lát cắt (và mọi lát trong manifest đánh giá) mang đúng split của bệnh nhân của nó | `LeakageError` |
| A3 | Không có file ảnh giống hệt (md5) ở hai tập khác nhau. Lát trống (không có mô) được báo riêng vì không mang thông tin về người | `LeakageError` |
| A4 | Thăm dò danh tính: có bệnh nhân val/test nào giống một bệnh nhân train **như cùng một người** không (xem dưới) | cảnh báo, hoặc lỗi nếu `leakage.probe_action: error` |
| A5 | Mọi mô hình trong `weights_dir` được train trên đúng file split hiện tại | báo cáo; `evaluate` từ chối |
| A6 | Guard chặn việc tạo dataset tập test ngoài `open_test()` | `LeakageError` |

- **Cách làm A4:**
  - Mỗi scan được biểu diễn bằng 8 lát cách đều, mỗi lát thu về 32×32 rồi chuẩn hóa z-score.
  - Mốc so sánh là tương quan giữa hai scan của **cùng một người**.
  - Một bệnh nhân val/test bị đánh dấu nếu bệnh nhân train gần nhất của họ tương quan cao bằng phân vị 5% của mốc này trở lên.
  - Test đã cài thử một "bản sao" (ảnh của một bệnh nhân train, thêm nhiễu, đổi mã sang một bệnh nhân test). A4 bắt được, A3 cũng bắt được khi có file giống hệt.

## 3. Tiền xử lý (`pipeline/preprocessing/`)

```text
đọc xám uint8 → [CLAHE nếu use_clahe] → [ROI: mặc định không crop] → pad 0 thành hình vuông → resize về image_size
            → (chỉ train) augmentation giống nhau cho cả bag → 3 kênh → chuẩn hóa ImageNet (hằng số cố định)
```

- **CLAHE:**
  - Áp dụng cho từng ảnh riêng; không có thống kê nào học từ dữ liệu. Mặc định `clip_limit 1.5` (trong khoảng 1.0–2.0), `tile 8×8`.
  - Sau CLAHE, phần nền được đặt lại bằng 0 theo mặt nạ não của ảnh gốc, vì CLAHE làm nổi nhiễu nền.
  - Bật/tắt bằng `preprocessing.use_clahe` để làm ablation. Run có CLAHE mang tên `*_clahe_*`, run không có mang tên `*_noclahe_*`.
- **Không crop mặc định** (`roi.mode: none`).
  - `foreground_bbox` chỉ cắt viền đen; test kiểm chứng rằng nó không bỏ pixel mô nào.
  - Ảnh luôn được **pad thành hình vuông trước khi resize**, nên giữ nguyên tỉ lệ giải phẫu (test kiểm với hình chữ nhật tỉ lệ 2,5).
- **Ánh xạ ngược:** `Geometry` ghi lại crop/pad/resize, để heatmap được vẽ lên đúng lát gốc.
- **Augmentation** (chỉ train): xoay ±10°, dịch 5%, scale 0,95–1,05, sáng/tương phản ±10%. Không lật ngang (mặc định), vì hai bán cầu không đối xứng.

## 4. Bốn mô hình (backbone chung: ResNet50 ImageNet `IMAGENET1K_V2`)

- **Bag** = các lát của một scan.
- **Khi train:** mỗi bệnh nhân là một bag mỗi epoch. Chọn ngẫu nhiên một scan, rồi lấy 16 lát, mỗi lát rơi vào một khoảng đều nhau của scan.
- **Khi đánh giá:** dùng **mọi** lát của **mọi** scan (`bags.eval_slices: 0`). Điểm bệnh nhân = trung bình xác suất của các bag. Cả 4 mô hình thấy đúng cùng một tập lát; md5 của manifest được kiểm tra.

| Tên | Kiến trúc (input 224 → layer4 7×7) | Huấn luyện |
|---|---|---|
| `xgb` | ResNet50 đóng băng → GAP layer4 (2048) cho từng lát → trung bình mọi lát của bệnh nhân → XGBoost (grid chọn trên val, trọng số lớp cân bằng) | Hai giai đoạn, không backprop |
| `mean_mil` | ResNet50 → GAP → Linear 512 → ReLU → Dropout → **mean pooling** trên các lát → Linear 2 | End-to-end |
| `attn_mil` | Giống trên, thay mean bằng **gated attention** (Ilse 2018, dim 128). Trả về trọng số attention của từng lát | End-to-end |
| `attention_ms` | AttentionMS-Net chuyển sang ResNet50: GAP của layer2/3/4, mỗi tầng chiếu về 256 chiều; thêm **CBAM** trên layer4 (chiếu 256) → nối 1024 → Linear 256 → gated attention → Linear 2 | End-to-end |

- **`attention_ms`:**
  - Bài gốc dùng EfficientNet-B3. Ở đây đổi sang ResNet50 để so sánh công bằng với 3 mô hình còn lại, và giữ Grad-CAM++ ở `layer4`.
  - Cách gộp lát dùng attention-MIL như `attn_mil`.
  - Đây là **bản chuyển thể**, không phải bản tái lập; không so trực tiếp số liệu với bài báo.
- **Chính sách đóng băng:** `stem` và `layer1` đóng băng và chạy trong `no_grad`. BatchNorm giữ thống kê ImageNet (`freeze_bn`), vì bag của 1–2 người sẽ làm lệch thống kê batch.
- **Chống OOM:**
  - Mã hóa lát theo chunk (`train.chunk_size`), mỗi chunk dùng gradient checkpointing.
  - AMP fp16 + GradScaler (chỉ trên CUDA).
  - Gradient accumulation (`grad_accum`). Test kiểm chứng tích lũy k micro-batch cho đúng gradient của một batch gấp k lần.
- **Loss và dừng sớm:** cross-entropy có trọng số lớp tính trên bệnh nhân train. Dừng sớm theo **AUC cấp bệnh nhân trên val**.

## 5. Đánh giá (`python -m pipeline evaluate`)

- **Ngưỡng:** chọn bằng Youden **trên val**, rồi áp nguyên cho test.
- **Chỉ số cấp bệnh nhân:** ROC-AUC, PR-AUC, accuracy, balanced accuracy, F1, sensitivity, specificity, MCC, kèm bootstrap 95% (phân tầng theo nhãn bệnh nhân).
- **So sánh cặp mô hình:** bootstrap ghép cặp ΔAUC trên cùng bệnh nhân, p-value hiệu chỉnh Holm.
- **Kiểm soát tuổi:**
  - Baseline "chỉ biết tuổi" (hồi quy logistic fit trên train).
  - Tương quan Spearman giữa điểm mô hình và tuổi **trong từng lớp** (chỉ báo p-value khi n ≥ 10).
  - SMD tuổi giữa hai lớp trong từng split (`split_report.json`).
- **Kiểm tra công bằng** (raise nếu sai): cùng file split, cùng manifest lát, cùng danh sách bệnh nhân test theo cùng thứ tự, cùng nhãn.
- **Kết quả:** `outputs/oasis1/evaluation/comparison.{csv,json,md}` và dự đoán từng bệnh nhân trong `predictions/`.

## 5b. K-fold theo bệnh nhân (`python -m pipeline cv`)

- **Vì sao:** một lần chia chỉ cho test 45 người (16 người bệnh), nên khoảng tin cậy rất rộng và không phân biệt được mô hình với baseline tuổi. Với k-fold, **mỗi bệnh nhân làm người test đúng một lần**, bởi một mô hình chưa từng thấy họ; tập test gộp là cả 225 người.
- **Mỗi fold là một lần chạy đầy đủ như holdout:**
  - file split riêng `splits/oasis1_kfold5_seed42_fold<k>.csv` (chia theo bảng bệnh nhân, phân tầng nhãn × tuổi; cột `cv_fold` giống nhau ở mọi file);
  - trong fold k: test = bệnh nhân có `cv_fold == k`; val = 20% phần còn lại; train = phần còn lại nữa. Ngưỡng Youden chọn trên val của chính fold đó;
  - trọng số ở `weights/oasis1/cv5/fold<k>/`, kết quả `evaluate` ở `outputs/oasis1/cv5/fold<k>/`. Cache đặc trưng dùng chung.
  - đường dẫn lấy từ `paths.split_csv_kfold`, `paths.cv_subdir`, `paths.cv_summary_subdir` trong `configs/oasis1.yaml`; cấu hình holdout (v1) không đổi.
- **Bước gộp** (`pipeline/evaluation/cv_pool.py`, chạy tự động sau fold cuối hoặc bằng `cv-evaluate`):
  - kiểm tra: các file fold là một phép chia duy nhất, tập test của các fold rời nhau và phủ đúng cohort, mô hình của fold k được train trên đúng split của fold k, mọi fold có cùng danh sách mô hình (sai thì `CVError`);
  - **AUC gộp** trên 225 dự đoán out-of-fold, kèm AUC từng fold (trung bình ± độ lệch chuẩn); sensitivity/specificity dùng ngưỡng riêng của từng fold; khoảng tin cậy 95% bằng bootstrap theo bệnh nhân (phân tầng theo nhãn);
  - **ΔAUC ghép cặp** cho mọi cặp, gồm cả baseline tuổi, hiệu chỉnh Holm;
  - **kiểm soát tuổi** (cố định trong code, không chỉnh sau khi xem kết quả):
    - Spearman giữa điểm và tuổi trong từng lớp;
    - **AUC hiệu chỉnh theo tuổi**: chỉ so sánh các cặp (người bệnh, người khoẻ) cùng một nhóm tuổi (`split.stratify_age_bins`), nên riêng tuổi không tách được (baseline tuổi gần 0,5); kèm ΔAUC so với baseline tuổi và p đã hiệu chỉnh Holm;
    - AUC chỉ trong khoảng tuổi mà cả hai lớp cùng có mặt.
- **Giới hạn:** điểm gộp đến từ 5 mô hình khác nhau (mỗi fold một mô hình), thang điểm tương tự nhưng không giống hệt, nên mình in kèm AUC từng fold; 5 mô hình train trên các tập chồng lấn lớn, nên các fold không độc lập hoàn toàn và khoảng tin cậy có thể hơi hẹp.
- **Kết quả** ở `outputs/oasis1/cv5/pooled/`: `cv_comparison.md/.csv/.json` và `predictions/<run>.csv` (mỗi bệnh nhân một dòng, kèm fold).
- Một fold đã có `evaluation/comparison.json` sẽ được bỏ qua khi chạy lại (tiếp tục được phiên bị ngắt), trừ khi dùng `--force`. Grad-CAM không nằm trong vòng lặp này.

## 6. Grad-CAM / Grad-CAM++ (`python -m pipeline gradcam`)

- **Công thức giữ nguyên:**
  - Hàm `gradcam_maps(A, g)` được **chuyển nguyên văn** từ `src/xai.py` sang `src/cam_core.py`.
  - `src/xai.compute_cams` (Keras) và adapter PyTorch cùng gọi hàm này.
  - Đã kiểm tra golden: kết quả cũ và mới khớp từng bit.
- **Adapter MIL** (`pipeline/explainability/gradcam_mil.py`):
  - Lấy `A` = activation `layer4` của từng lát, và `g` = đạo hàm của **logit cả bag** theo `A`.
  - Do đó `g` đã chứa sức nặng của lát trong quyết định của bag (1/N với mean pooling; trọng số attention cùng đạo hàm qua nhánh attention với attention pooling), và có thể so heatmap giữa các lát của cùng một bag.
  - Chạy fp32, không autocast.
- **Tính đúng đắn đã kiểm chứng:**
  - Với Mean-MIL, gradient khớp dạng đóng `W[c,k]/(N·h·w)`.
  - Gradient tính trên đồ thị tách đôi bằng gradient lấy bằng hook trên toàn đồ thị, cho cả 3 mô hình, ở layer4 và layer3.
  - Trên cùng một mạng nhỏ, adapter PyTorch cho kết quả bằng `compute_cams` của TensorFlow.
- **Giới hạn:** công thức Grad-CAM++ dạng đóng chỉ **chính xác** khi phần đầu sau layer4 tuyến tính từng khúc, tức Mean-MIL. Với attention và CBAM (có sigmoid/tanh/softmax), nó chỉ là xấp xỉ.
- **Đầu ra cho mỗi mô hình MIL:** `explain.n_patients` bệnh nhân cân bằng theo lớp.
  - Hình top-k lát (theo attention, hoặc theo khối lượng CAM với mean pooling), mỗi lát có ảnh gốc / Grad-CAM / Grad-CAM++, kèm biểu đồ attention.
  - File `.npz` chứa map thô; `summary.csv` có Spearman giữa attention và khối lượng CAM.
- Heatmap chỉ là **ước lượng** vùng mô hình dựa vào, không phải vị trí tổn thương.

## 7. Lệnh

```bash
# môi trường: .venv hiện có + requirements-pipeline.txt
.venv\Scripts\python -m pip install -r requirements-pipeline.txt

# kiểm thử trên dữ liệu giả (không cần dữ liệu thật, khoảng 3-5 phút CPU)
.venv\Scripts\python -m tests.pipeline_test            # --fast: bỏ E2E và memprobe

# trên dữ liệu thật, theo thứ tự
python -m pipeline audit          --config configs/oasis1.yaml
python -m pipeline split          --config configs/oasis1.yaml     # rồi commit splits/oasis1_patients_seed42.csv
python -m pipeline check-leakage  --config configs/oasis1.yaml
python -m pipeline memprobe       --config configs/oasis1.yaml --config configs/kaggle.yaml   # trên GPU Kaggle
python -m pipeline train-xgb      --config ...
python -m pipeline train --model mean_mil      --config ...
python -m pipeline train --model attn_mil      --config ...
python -m pipeline train --model attention_ms  --config ...
python -m pipeline train --model attn_mil --set preprocessing.use_clahe=true --config ...    # ablation CLAHE
python -m pipeline evaluate       --config ...
python -m pipeline gradcam        --config ...
python -m pipeline all            --config ...     # audit → split → check-leakage → 4 mô hình → evaluate → gradcam

# k-fold theo bệnh nhân (mục 5b): mỗi fold khoảng 1–1,5 giờ trên T4; chạy từng đợt, chạy lại sẽ bỏ qua fold đã xong
python -m pipeline cv --folds 0 1 --config ...             # hai fold đầu
python -m pipeline cv --folds 2 3 4 --config ...           # ba fold còn lại; fold cuối tự gộp kết quả
python -m pipeline cv-evaluate    --config ...             # chỉ bước gộp
```

- `--config` lặp được (file sau ghi đè file trước). `--set khóa=giá_trị` ghi đè một khóa; khóa sai chính tả bị báo lỗi.
- **Kaggle (P100/T4 16 GB):**
  - `configs/kaggle.yaml` bật `cuda`, AMP, `batch_bags 4 × grad_accum 2`, `chunk_size 16`, `num_workers 4`.
  - Chạy `memprobe` trước để đo bộ nhớ thật.
  - Các bản PyTorch mới có thể không còn hỗ trợ P100 (sm_60). Nếu gặp lỗi "no kernel image", chọn T4.

## 8. Việc cần làm trước khi train thật

1. Tải bộ ảnh và file `oasis_cross-sectional.csv` về đúng đường dẫn, rồi chạy `audit`. Xác nhận regex khớp 100%, các thư mục lớp đúng, nhãn CDR khớp, và xem kích thước ảnh.
2. Chạy `split` và `check-leakage`, xem `outputs/oasis1/data/split_report.json` (số bệnh nhân, SMD tuổi). Sau đó commit file split.
3. Trên Kaggle: `memprobe`, rồi train từng mô hình.
4. **Nhiễu do tuổi vẫn còn sau khi lọc age > 35.** Trong OASIS-1, người có CDR > 0 đều lớn tuổi, nên phải đọc kết quả cùng baseline "chỉ biết tuổi" và kiểm tra tuổi còn sót.

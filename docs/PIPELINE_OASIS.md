# Pipeline OASIS-1 (PyTorch): chia theo bệnh nhân, 4 mô hình, Grad-CAM++

Tài liệu này mô tả pipeline mới trong `pipeline/`, viết lại phần dữ liệu và mô hình để **chặn rò rỉ dữ liệu theo bệnh nhân**. Pipeline Keras cũ chia ảnh theo từng ảnh, xem `docs/LIMITATIONS.md` mục 1.

- **Trạng thái (2026-12-20):**
  - Code đã kiểm thử trên dữ liệu giả lập (`tests/pipeline_test.py`).
  - **v1** (2 nhãn, một lần chia train/val/test; git tag `v1-holdout-baseline`, kết quả trong `results/v1_holdout_seed42/`): AUC test 0,72–0,82 trên 45 người, **chưa có mô hình nào hơn baseline tuổi một cách có ý nghĩa thống kê**.
  - **v2** (2 nhãn, k-fold theo bệnh nhân, mục 5b; commit `5f15a11`, kết quả trong `results/v2_kfold5_seed42/`): AUC gộp 0,73–0,79 trên 225 người, baseline tuổi 0,71. So trong cùng nhóm tuổi, cả 4 mô hình hơn baseline tuổi có ý nghĩa thống kê (AUC 0,63–0,71 so với 0,51).
  - **v3** (mặc định hiện tại): **3 nhãn có thứ tự** NonDemented / VeryMild / MildModerate, head thứ bậc, chỉ số đa lớp (mục 5c); commit `4ea1967`. Trên 225 người, balanced accuracy 0,39–0,48, **không mô hình nào hơn baseline tuổi (0,495)**; 3 mô hình MIL gần như không đoán VeryMild (số liệu trong `version.md`). Bài toán 2 nhãn vẫn chạy được bằng `configs/binary.yaml`.
  - **v4** (mục 5d; thêm `configs/age60.yaml`): 166 người từ 60 tuổi, 2 nhãn, mô hình chính là đặc trưng ResNet50 cố định + hồi quy logistic. **Chưa train đầy đủ trên dữ liệu thật.**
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
- **Nhãn** (`data.class_map`, `data.label_scheme`):
  - Mặc định (`configs/oasis1.yaml`, `label_scheme: cdr3`), 3 lớp **có thứ tự**:
    - Non Demented (CDR 0) → NonDemented;
    - Very mild Dementia (CDR 0,5) → VeryMild;
    - Mild Dementia (CDR 1) và Moderate Dementia (CDR 2) → MildModerate. Gộp vì Moderate chỉ có 2 người sau lọc tuổi.
    - Cohort sau lọc tuổi: **144 / 58 / 23** người.
  - Thêm `--config configs/binary.yaml` (`label_scheme: binary`): Non Demented → NonDemented, mọi mức sa sút → Demented, lớp dương Demented (bài toán của v1/v2).
  - `label_scheme` nằm trong tên file split và thư mục kết quả (`{labels}` trong `paths`), nên hai bài toán không ghi đè lên nhau: `splits/oasis1_cdr3_*.csv`, `outputs/oasis1_cdr3/`; `splits/oasis1_binary_*.csv`, `outputs/oasis1_binary/`.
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
- **File split được ghi một lần rồi dùng lại** (`splits/oasis1_cdr3_patients_seed42.csv`; bản 2 nhãn `splits/oasis1_binary_patients_seed42.csv`; nên commit vào git).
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
| `mean_mil` | ResNet50 → GAP → Linear 512 → ReLU → Dropout → **mean pooling** trên các lát → head | End-to-end |
| `attn_mil` | Giống trên, thay mean bằng **gated attention** (Ilse 2018, dim 128). Trả về trọng số attention của từng lát | End-to-end |
| `attention_ms` | AttentionMS-Net chuyển sang ResNet50: GAP của layer2/3/4, mỗi tầng chiếu về 256 chiều; thêm **CBAM** trên layer4 (chiếu 256) → nối 1024 → Linear 256 → gated attention → head | End-to-end |

- **Head** (`model.head`):
  - `ordinal` (mặc định, 3 lớp): mô hình cumulative-link / proportional odds. Một điểm mức độ `s = w·z` cho mỗi bag, K−1 ngưỡng cắt `b_1 > b_2` (thứ tự được bảo đảm bằng cách xây dựng), `P(y ≥ k) = sigmoid(s + b_k)`. Dùng chung `w` cho mọi ngưỡng như CORAL (Cao 2020). Head trả về **log xác suất từng lớp**, nên loss CE, softmax, argmax và Grad-CAM dùng lại nguyên vẹn.
  - Vì sao: 3 lớp là các mức CDR có thứ tự. Lớp nhỏ nhất (23 người) học chung hướng `w` với ranh giới 0 | ≥0,5 (nhiều dữ liệu hơn), thay vì có trọng số riêng như softmax. Sai hai bậc cũng bị coi là tệ hơn sai một bậc.
  - **Ngưỡng cắt phải học được:** xác suất của lớp giữa không bao giờ vượt `1 − 2·sigmoid(−(b_1 − b_2)/2)`, và lớp giữa chỉ thắng argmax khi `b_1 − b_2 > 2 ln 2 ≈ 1,39`. Vì vậy:
    - ngưỡng khởi tạo để mọi lớp có xác suất 1/K khi `s = 0` (`b = ±ln 2` với 3 lớp);
    - ngưỡng có learning rate riêng `train.lr_cutpoints = 3e-3`, không weight decay. Với `lr_head = 1e-4`, Adam chỉ dịch mỗi tham số khoảng 1e-4 mỗi bước, nên sau vài trăm bước ngưỡng gần như đứng yên và mô hình không bao giờ đoán VeryMild (lỗi này có ở bản đầu của v3 và đã được test `check_tiny_overfit` bắt).
    - Giá trị 3e-3 chọn trên đặc trưng giả lập (6 seed × 3 mức tín hiệu; 1e-3 vẫn gần như không đoán VeryMild, 1e-2 lại bỏ đói MildModerate), **không chọn trên dữ liệu OASIS**.
  - `softmax` (mặc định của `binary.yaml`): Linear K lớp như v1/v2.
  - XGBoost: `multi:softprob` với 3 lớp, trọng số lớp cân bằng.

- **`attention_ms`:**
  - Bài gốc dùng EfficientNet-B3. Ở đây đổi sang ResNet50 để so sánh công bằng với 3 mô hình còn lại, và giữ Grad-CAM++ ở `layer4`.
  - Cách gộp lát dùng attention-MIL như `attn_mil`.
  - Đây là **bản chuyển thể**, không phải bản tái lập; không so trực tiếp số liệu với bài báo.
- **Chính sách đóng băng:** `stem` và `layer1` đóng băng và chạy trong `no_grad`. BatchNorm giữ thống kê ImageNet (`freeze_bn`), vì bag của 1–2 người sẽ làm lệch thống kê batch.
- **Chống OOM:**
  - Mã hóa lát theo chunk (`train.chunk_size`), mỗi chunk dùng gradient checkpointing.
  - AMP fp16 + GradScaler (chỉ trên CUDA).
  - Gradient accumulation (`grad_accum`). Test kiểm chứng tích lũy k micro-batch cho đúng gradient của một batch gấp k lần.
- **Loss và dừng sớm:** cross-entropy có trọng số lớp (cân bằng, tính trên bệnh nhân train). Dừng sớm theo **AUC cấp bệnh nhân trên val**; với 3 lớp là trung bình các AUC tích lũy `P(y ≥ 1)`, `P(y ≥ 2)` (với 2 lớp nó đúng bằng AUC thường). XGBoost chọn grid theo cùng chỉ số này.

## 5. Đánh giá (`python -m pipeline evaluate`)

Mục này là đánh giá **2 nhãn** (`configs/binary.yaml`). Với 3 nhãn xem mục 5c.

- **Ngưỡng:** chọn bằng Youden **trên val**, rồi áp nguyên cho test.
- **Chỉ số cấp bệnh nhân:** ROC-AUC, PR-AUC, accuracy, balanced accuracy, F1, sensitivity, specificity, MCC, kèm bootstrap 95% (phân tầng theo nhãn bệnh nhân).
- **So sánh cặp mô hình:** bootstrap ghép cặp ΔAUC trên cùng bệnh nhân, p-value hiệu chỉnh Holm.
- **Kiểm soát tuổi:**
  - Baseline "chỉ biết tuổi" (hồi quy logistic fit trên train).
  - Tương quan Spearman giữa điểm mô hình và tuổi **trong từng lớp** (chỉ báo p-value khi n ≥ 10).
  - SMD tuổi giữa hai lớp trong từng split (`split_report.json`).
- **Kiểm tra công bằng** (raise nếu sai): cùng file split, cùng manifest lát, cùng danh sách bệnh nhân test theo cùng thứ tự, cùng nhãn.
- **Kết quả:** `outputs/oasis1_<label_scheme>/evaluation/comparison.{csv,json,md}` và dự đoán từng bệnh nhân trong `predictions/`.

## 5b. K-fold theo bệnh nhân (`python -m pipeline cv`)

- **Vì sao:** một lần chia chỉ cho test 45 người (16 người bệnh), nên khoảng tin cậy rất rộng và không phân biệt được mô hình với baseline tuổi. Với k-fold, **mỗi bệnh nhân làm người test đúng một lần**, bởi một mô hình chưa từng thấy họ; tập test gộp là cả 225 người.
- **Mỗi fold là một lần chạy đầy đủ như holdout:**
  - file split riêng `splits/oasis1_<label_scheme>_kfold5_seed42_fold<k>.csv` (chia theo bảng bệnh nhân, phân tầng nhãn × tuổi; cột `cv_fold` giống nhau ở mọi file);
  - trong fold k: test = bệnh nhân có `cv_fold == k`; val = 20% phần còn lại; train = phần còn lại nữa. Với 2 nhãn, ngưỡng Youden chọn trên val của chính fold đó;
  - trọng số ở `weights/oasis1_<label_scheme>/cv5/fold<k>/`, kết quả `evaluate` ở `outputs/oasis1_<label_scheme>/cv5/fold<k>/`. Cache đặc trưng dùng chung.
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
- **Kết quả** ở `outputs/oasis1_<label_scheme>/cv5/pooled/`: `cv_comparison.md/.csv/.json` và `predictions/<run>.csv` (mỗi bệnh nhân một dòng, kèm fold).
- Một fold đã có `evaluation/comparison.json` sẽ được bỏ qua khi chạy lại (tiếp tục được phiên bị ngắt), trừ khi dùng `--force`. Grad-CAM không nằm trong vòng lặp này.
- Với 3 nhãn, mỗi fold test chỉ có khoảng 4–5 người MildModerate. **K-fold gộp là giao thức chính**; số liệu từng fold chỉ để xem độ dao động.

## 5c. Đánh giá 3 nhãn có thứ tự (`pipeline/evaluation/multiclass.py`)

Các lựa chọn sau được chốt **trước khi chạy** trên dữ liệu thật, không chỉnh theo kết quả:

- **Quyết định = lớp có xác suất cao nhất (argmax).** Không dò ngưỡng: val của một fold chỉ có khoảng 4 người MildModerate, ngưỡng dò được sẽ khớp nhiễu. Trọng số lớp cân bằng khi train đã bù mất cân bằng.
- **Chỉ số chính:**
  - **balanced accuracy** = trung bình recall của 3 lớp (đoán mò = 1/3 ≈ 0,333);
  - **QWK** (quadratic weighted kappa): mức đồng thuận trên thang có thứ tự, sai hai bậc bị phạt gấp 4 lần sai một bậc (đoán mò = 0).
- **Chỉ số phụ:** macro-F1, accuracy, MAE (số bậc sai trung bình), recall từng lớp, ma trận nhầm lẫn; **AUC tích lũy** `P(y ≥ 1)` ("có suy giảm", so được với v1/v2) và `P(y ≥ 2)`; **AUC lớp kề nhau** (NonDemented vs VeryMild, VeryMild vs MildModerate); macro AUC one-vs-rest.
- **Kiểm soát tuổi:**
  - baseline "chỉ biết tuổi": hồi quy logistic đa lớp trên tuổi, fit trên train, trọng số lớp cân bằng, chấm bằng đúng các hàm trên;
  - AUC "có suy giảm" **hiệu chỉnh tuổi** (chỉ so cặp cùng nhóm tuổi);
  - Spearman giữa điểm mức độ `E[y] = Σ k·p_k` và tuổi trong từng lớp.
- **Độ bất định:** bootstrap theo bệnh nhân, phân tầng theo lớp; so cặp bằng bootstrap ghép cặp (cùng bệnh nhân lấy lại), luôn tính "mô hình − baseline tuổi", p hiệu chỉnh Holm theo từng chỉ số chính.
- **Khi nào coi là mô hình hiệu quả** (trên k-fold gộp 225 người):
  1. Hơn đoán mò: balanced accuracy > 0,333, QWK > 0, AUC > 0,5, với khoảng tin cậy 95% không chứa các mức này.
  2. **Hơn baseline tuổi**: Δ balanced accuracy, Δ QWK và Δ AUC "có suy giảm" so với `age_only` có khoảng tin cậy 95% không chứa 0 (p Holm < 0,05).
  3. AUC "có suy giảm" hiệu chỉnh tuổi > 0,5, khoảng tin cậy không chứa 0,5.
  - Mốc tham khảo từ các bài chia theo người trên OASIS-1 (không phải chuẩn bắt buộc): CN vs có suy giảm AUC khoảng 0,64–0,78; CN vs CDR 0,5 khoảng 0,60; CDR 0,5 vs ≥1 khoảng 0,60; balanced accuracy từng cặp 0,57–0,67. Mục tiêu ước lượng cho 3 lớp: balanced accuracy ≳ 0,55 và QWK ≳ 0,4.

## 5d. Version 4: cohort từ 60 tuổi, mô hình tuyến tính trên đặc trưng cố định (`configs/age60.yaml`)

`configs/age60.yaml` là overlay đặt sau `oasis1.yaml`, trước `kaggle.yaml`. Nó kế thừa `binary.yaml` (2 nhãn), đặt `label_scheme: age60` nên file split, kết quả và trọng số tách riêng (`oasis1_age60`). Cấu hình mặc định (v3) không đổi.

- **Cohort:** tuổi ≥ 60, 166 người (85 / 81). Mỗi fold: 112–113 train, 20 val, 33–34 test. Phân tầng theo nhãn × nhóm tuổi 60–69 / 70–79 / 80+.
- **Ngưỡng:** cố định 0,5. Mọi mô hình đều train với hai lớp cân bằng.
- **Mô hình** (`evaluation.models`): `frozen_lr` là mô hình chính; `xgb`, `mean_mil`, `atrophy`, `frozen_lr_dim`, `fusion` để so sánh.

| Tên | Đầu vào | Phần được fit (chỉ trên train của fold) |
|---|---|---|
| `frozen_lr` | Đặc trưng GAP layer4 (2048) của mọi lát, ảnh gốc, trung bình theo người; giống hệt đầu vào của `xgb` | chuẩn hoá → hồi quy logistic |
| `frozen_lr_dim` | Như trên, nhưng lát được cắt theo đầu và phần ngoài não chỉ giữ 20% độ sáng (`frozen.dim`) | như trên |
| `atrophy` | 11 số đo mỗi lát (`brain.MEASURES`), gộp theo 3 dải lát **đã căn** (`atrophy.bands`), trung bình các lần chụp | mẫu căn lát, trung vị điền chỗ thiếu, chuẩn hoá → PCA 8 → hồi quy logistic |
| `fusion` | Hai mô hình trong `fusion.members` | hiệu chỉnh Platt từng thành viên, rồi `w·logit₁ + (1 − w)·logit₂` |

- **Chọn tham số:** `C` chọn bằng 5-fold lồng bên trong train, theo AUC. Platt và `w` fit trên dự đoán out-of-fold của train. Val chỉ được in ra log; riêng `mean_mil` dùng val để dừng sớm và `xgb` dùng val để chọn grid như trước.
- **Căn lát** (`pipeline/probes/align.py`): số lát không phải là tầng giải phẫu, hai người có thể lệch nhau khoảng 25 lát.
  - Mẫu là ảnh thu nhỏ trung bình của từng tầng, dựng từ người train, mỗi người một lần chụp, không dùng nhãn.
  - Từng lần chụp được dời một số lát nguyên tới vị trí giống nhất với mẫu của **những người khác**, lặp tới khi không ai dời nữa.
  - Người val và test được căn từng người một vào mẫu đã xong, nên không làm thay đổi mẫu.
- **Mặt nạ não** (`pipeline/preprocessing/brain.py`) là heuristic tự viết (ngưỡng, khoảng cách tới da, bao lồi), không phải công cụ tách não chuẩn. Nó ổn ở tầng não thất trở lên và thô ở đáy sọ. Xem `runs/atrophy_*/alignment_check.png`: các ô cùng cột phải là cùng một tầng, đường đỏ phải bám theo não.
- **Cache theo người** (`pipeline/probes/features.py`): đặc trưng ResNet50 và số đo não không phụ thuộc fold, nên mỗi người chỉ tính một lần cho cả 5 fold. Đọc tập test ngoài bước đánh giá vẫn bị chặn, kể cả khi đã có cache.
- **Trọng số:** 4 mô hình tuyến tính lưu thành `.npz` (mảng số thuần, không pickle), `xgb` là `.ubj`, `mean_mil` là `.pt`. Đủ 5 fold là 30 file, chưa tính `.meta.json`.
- **Tuỳ chọn:**
  - gộp có sàn cho mỗi nhánh, dùng ảnh làm mờ: `--set "fusion.members=[frozen_lr_dim, atrophy]" --set "fusion.weight_range=[0.25, 0.75]"`;
  - `atrophy` không căn lát: `--set atrophy.align=false`.
- 4 mô hình tuyến tính chỉ nhận 2 nhãn; gọi với cấu hình 3 nhãn sẽ báo lỗi ngay.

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

# kiểm thử trên dữ liệu giả (không cần dữ liệu thật, khoảng 15 phút CPU)
.venv\Scripts\python -m tests.pipeline_test            # --fast: bỏ E2E và memprobe

# trên dữ liệu thật, theo thứ tự
python -m pipeline audit          --config configs/oasis1.yaml
python -m pipeline split          --config configs/oasis1.yaml     # rồi commit splits/oasis1_cdr3_patients_seed42.csv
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

# bài toán 2 nhãn (v1/v2): thêm configs/binary.yaml NGAY SAU oasis1.yaml (trước kaggle.yaml)
python -m pipeline cv --config configs/oasis1.yaml --config configs/binary.yaml --config configs/kaggle.yaml

# version 4 (mục 5d): người từ 60 tuổi
python -m pipeline cv --config configs/oasis1.yaml --config configs/age60.yaml --config configs/kaggle.yaml
# không có GPU: bỏ mean_mil
python -m pipeline cv --config configs/oasis1.yaml --config configs/age60.yaml --set "evaluation.models=[frozen_lr, xgb, atrophy, frozen_lr_dim, fusion]"
```

- `--config` lặp được (file sau ghi đè file trước). `--set khóa=giá_trị` ghi đè một khóa; khóa sai chính tả bị báo lỗi.
- **Kaggle (P100/T4 16 GB):**
  - `configs/kaggle.yaml` bật `cuda`, AMP, `batch_bags 4 × grad_accum 2`, `chunk_size 16`, `num_workers 4`.
  - Chạy `memprobe` trước để đo bộ nhớ thật.
  - Các bản PyTorch mới có thể không còn hỗ trợ P100 (sm_60). Nếu gặp lỗi "no kernel image", chọn T4.

## 8. Việc cần làm trước khi train thật

1. Tải bộ ảnh và file `oasis_cross-sectional.csv` về đúng đường dẫn, rồi chạy `audit`. Xác nhận regex khớp 100%, các thư mục lớp đúng, nhãn CDR khớp, và xem kích thước ảnh.
2. Chạy `split` và `check-leakage`, xem `outputs/oasis1_cdr3/data/split_report.json` (số bệnh nhân, SMD tuổi). Sau đó commit file split.
3. Trên Kaggle: `memprobe`, rồi train từng mô hình.
4. **Nhiễu do tuổi vẫn còn sau khi lọc age > 35.** Trong OASIS-1, người có CDR > 0 đều lớn tuổi, nên phải đọc kết quả cùng baseline "chỉ biết tuổi" và kiểm tra tuổi còn sót.

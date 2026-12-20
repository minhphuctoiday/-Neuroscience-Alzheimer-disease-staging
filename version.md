# Các version của dự án

Dự án phân loại bệnh Alzheimer từ ảnh MRI não. Tài liệu này mô tả bản gốc ban đầu (base), rồi từng version: đổi gì, vì sao đổi, và kết quả thế nào. Cập nhật 2026-12-20.

## Tóm tắt

| | Base | Version 1 | Version 2 | Version 3 | Version 4 |
|---|---|---|---|---|---|
| **Dữ liệu** | Alzheimer MRI Preprocessed: 6.400 ảnh, không có mã bệnh nhân | OASIS-1: 225 người trên 35 tuổi | như version 1 | như version 1 | OASIS-1: 166 người từ 60 tuổi |
| **Nhãn** | 4 lớp | 2: không bệnh / có bệnh | 2, như version 1 | 3: không bệnh / rất nhẹ / nhẹ–trung bình | 2, như version 1 |
| **Cách chia tập** | Theo **ảnh**, 80/10/10 | Theo **người**, một lần (144/36/45) | Theo người, **5-fold** | Theo người, 5-fold, chia lại theo 3 nhãn | Theo người, 5-fold, chia lại cho nhóm từ 60 tuổi |
| **Tập test** | 640 ảnh | 45 người | 225 người | 225 người | 166 người |
| **Mô hình** | CNN, CNN + XGBoost, ResNet50, VGG16 (Keras) | XGBoost, Mean-MIL, Attention-MIL, AttentionMS (PyTorch) | như version 1 | như version 1, đầu ra có thứ tự mức độ | Đặc trưng ResNet50 cố định + hồi quy logistic, kèm 5 mô hình so sánh |
| **Kết quả tốt nhất** | Accuracy 0,989 (không đáng tin, xem bên dưới) | AUC 0,815 | AUC gộp 0,789 | Balanced accuracy 0,482, chưa hơn mốc tuổi | chưa train |
| **Chỉ biết tuổi** | – | AUC 0,720 | AUC gộp 0,713 | balanced accuracy 0,495; QWK 0,276; AUC gộp 0,713 | AUC khoảng 0,46 |

Không so trực tiếp các con số giữa base và version 1–4: khác dữ liệu, khác số lớp, khác đơn vị chấm (ảnh so với người). Version 4 cũng không so thẳng được với version 1–3, vì chỉ còn người từ 60 tuổi và đoán theo tuổi không còn giúp gì.

**Cách đọc các chỉ số**

- **AUC:** khả năng xếp người bệnh cao hơn người khoẻ. Đoán mò được 0,5.
- **Balanced accuracy:** trung bình tỉ lệ đoán đúng của từng lớp. Đoán mò được 0,5 với 2 lớp và 0,33 với 3 lớp.
- **QWK:** mức khớp trên thang mức độ bệnh, sai hai bậc bị phạt nặng hơn sai một bậc. Đoán mò được 0.
- **"Chỉ biết tuổi":** mô hình đối chứng chỉ nhận vào tuổi, không xem ảnh. Người bệnh trong OASIS-1 đều lớn tuổi, nên một mô hình ảnh chỉ có ý nghĩa khi hơn được mốc này.

## Base ban đầu

### Bản gốc

Dự án kế thừa từ [HealthCoder](https://github.com/Nirmit1910/alzheimers-detection) của Nirmit Gupta, B. Prithiraj và Sarit Samyak Rath (commit `456a388`).

- **Dữ liệu:** 6.400 ảnh 128×128, 4 lớp: Non (3.200), Very Mild (2.240), Mild (896), Moderate (64).
- **Mô hình:** nhiều notebook Keras rời nhau, gồm CNN tự xây, các mô hình học chuyển giao (VGG, ResNet50, EfficientNetB0…), mô hình lai CNN/VGG với XGBoost, và học máy truyền thống (SVM, Random Forest…).
- **Kết quả do tác giả gốc công bố:** CNN 0,991; EfficientNetB0 0,962; VGG16 0,927; ResNet50 0,900 (accuracy).
- **Vấn đề về code:** mỗi notebook tự chia dữ liệu, riêng CNN dùng seed khác, nên các mô hình không được test trên cùng một tập ảnh.

### Bản nhóm viết lại

Nhóm viết lại 4 notebook (CNN, CNN + XGBoost, ResNet50, VGG16) trên code dùng chung trong `src/`, chung một cách chia dữ liệu, và thêm Grad-CAM, SHAP cùng app Streamlit. Kết quả trên 640 ảnh test:

| Mô hình | Accuracy | Macro-F1 |
|---|---|---|
| CNN | 0,989 | 0,990 |
| CNN + XGBoost | 0,978 | 0,983 |
| VGG16 | 0,953 | 0,960 |
| ResNet50 | 0,939 | 0,948 |

### Vì sao phải bỏ

Các con số trên cao do **rò rỉ dữ liệu**, không phải do mô hình nhận ra bệnh:

- Bộ ảnh không có mã bệnh nhân nên chỉ chia được theo ảnh. Số ảnh từng lớp bằng đúng 32 lát × (100 / 70 / 28 / 2) người, nên nhiều khả năng lát cắt của cùng một người nằm ở cả train lẫn test.
- Không cần học gì, chỉ chép nhãn của ảnh train giống nhất đã đúng **99,7%** tập test, cao hơn cả CNN.
- Trên 54 người từ một bệnh viện khác, cả 4 mô hình chỉ đạt AUC 0,37–0,53, tức là ngang đoán mò. Bộ này khác cả máy chụp lẫn cách xử lý ảnh, nên không tách được bao nhiêu phần là do rò rỉ.

Trọng số và dữ liệu của base đã xoá ngày 2026-12-17. Code vẫn còn trong repo.

## Phần chung của version 1, 2 và 3

Từ version 1, phần dữ liệu và mô hình được viết lại bằng PyTorch trong `pipeline/`.

- **Dữ liệu:** OASIS-1, mỗi ảnh đều biết thuộc về ai. Chỉ lấy người trên 35 tuổi, còn 225 người: 144 không bệnh, 58 rất nhẹ, 21 nhẹ, 2 trung bình.
- **Chia theo người trước khi đọc ảnh**, kèm kiểm tra tự động để không ai nằm ở hai tập.
- **Chấm theo người**, không theo ảnh.
- **Bốn mô hình, cùng dùng ResNet50:**

| Tên | Cách làm |
|---|---|
| `xgb` | ResNet50 cố định trích đặc trưng, lấy trung bình các lát, XGBoost phân loại |
| `mean_mil` | Học đầu–cuối, lấy trung bình các lát của một lần chụp |
| `attn_mil` | Như trên, nhưng mô hình tự học lát nào quan trọng |
| `attention_ms` | Như `attn_mil`, thêm đặc trưng nhiều tầng và CBAM |

## Version 1: chia theo người, 2 nhãn

Git tag `v1-holdout-baseline`. Kết quả lưu ở `results/v1_holdout_seed42/`.

**Thay đổi so với base**

- Đổi sang OASIS-1 và chia theo người để hết rò rỉ. Phép thử chép nhãn của người giống nhất giờ chỉ đạt balanced accuracy 0,51, tức là ngang đoán mò.
- Gộp nhãn còn 2: không bệnh, và có bệnh (rất nhẹ, nhẹ, trung bình).
- Thay 4 mô hình Keras bằng 4 mô hình PyTorch ở trên.
- Thêm mốc so sánh "chỉ biết tuổi".

**Kết quả (45 người test, 16 người bệnh)**

| Mô hình | AUC [khoảng tin cậy 95%] | Balanced accuracy |
|---|---|---|
| `attn_mil` | 0,815 [0,683–0,925] | 0,734 |
| `mean_mil` | 0,767 [0,612–0,894] | 0,685 |
| `attention_ms` | 0,765 [0,621–0,890] | 0,734 |
| `xgb` | 0,724 [0,562–0,860] | 0,640 |
| Chỉ biết tuổi | 0,720 [0,571–0,853] | 0,710 |

**Rút ra:** chưa chứng minh được mô hình nào hơn mốc "chỉ biết tuổi", vì 45 người là quá ít. Điểm của mô hình còn tăng theo tuổi ngay cả ở người khoẻ.

## Version 2: chấm trên cả 225 người

Commit `5f15a11`.

**Thay đổi so với version 1**

- Chỉ đổi cách chấm: 5-fold theo người. Mỗi người được test đúng một lần, bởi mô hình chưa từng thấy họ.
- Thêm AUC hiệu chỉnh theo tuổi, chỉ so người bệnh với người khoẻ cùng nhóm tuổi.
- Mô hình, nhãn và cách train giữ nguyên.

**Kết quả (225 người test, 81 người bệnh)**

| Mô hình | AUC gộp [khoảng tin cậy 95%] | AUC trung bình 5 fold | Balanced accuracy | Bỏ sót người bệnh | Báo nhầm người khoẻ |
|---|---|---|---|---|---|
| `attn_mil` | 0,789 [0,728–0,848] | 0,822 | 0,745 | 16/81 | 45/144 |
| `mean_mil` | 0,787 [0,725–0,846] | 0,827 | 0,736 | 14/81 | 51/144 |
| `xgb` | 0,765 [0,705–0,824] | 0,775 | 0,712 | 23/81 | 42/144 |
| `attention_ms` | 0,730 [0,660–0,794] | 0,820 | 0,676 | 35/81 | 31/144 |
| Chỉ biết tuổi | 0,713 [0,645–0,777] | 0,716 | 0,703 | 7/81 | 73/144 |

**So với mốc "chỉ biết tuổi"**

| Mô hình | Chênh AUC gộp | p (Holm) | AUC hiệu chỉnh tuổi [khoảng tin cậy 95%] | Chênh với mốc tuổi | p (Holm) |
|---|---|---|---|---|---|
| `mean_mil` | +0,075 | 0,287 | 0,705 [0,620–0,788] | +0,197 | < 0,001 |
| `attn_mil` | +0,076 | 0,192 | 0,680 [0,588–0,770] | +0,172 | 0,012 |
| `attention_ms` | +0,017 | 1,000 | 0,638 [0,548–0,728] | +0,131 | 0,034 |
| `xgb` | +0,053 | 0,906 | 0,629 [0,532–0,719] | +0,121 | 0,043 |
| Chỉ biết tuổi | | | 0,508 [0,407–0,601] | | |

AUC hiệu chỉnh tuổi chỉ so người bệnh với người khoẻ trong cùng nhóm tuổi, nên biết tuổi gần như không giúp gì.

**AUC trên 3 tập (trung bình 5 fold)**

| Mô hình | Train | Val | Test | Log loss test |
|---|---|---|---|---|
| `attn_mil` | 0,935 | 0,868 | 0,822 | 0,726 |
| `mean_mil` | 0,937 | 0,878 | 0,827 | 0,813 |
| `attention_ms` | 0,910 | 0,849 | 0,820 | 0,763 |
| `xgb` | 0,999 | 0,807 | 0,775 | 0,553 |
| Chỉ biết tuổi | 0,714 | 0,704 | 0,716 | 0,570 |

Chỉ tập test là số liệu đánh giá. Train và val cho thấy mức học vẹt.

**Rút ra**

- **Mô hình có đọc được dấu hiệu bệnh trong ảnh, không chỉ đoán theo tuổi.** Khi so người cùng nhóm tuổi, cả 4 mô hình đều hơn mốc tuổi có ý nghĩa thống kê. Mức phân biệt ở đây chỉ trung bình (0,63–0,71).
- Nếu so AUC gộp thông thường thì chênh lệch với mốc tuổi **chưa có ý nghĩa thống kê** sau khi hiệu chỉnh so sánh nhiều lần.
- `attn_mil` và `mean_mil` ngang nhau (chênh 0,001), nên chưa có bằng chứng attention giúp ích.
- `attention_ms` có AUC gộp thấp hơn hẳn hai mô hình trên, dù AUC trung bình từng fold ngang nhau. Nguyên nhân chính là thang xác suất của nó lệch nhiều giữa các fold.
- `xgb` học vẹt nặng nhất: AUC từ train sang test tụt 0,22. Ba mô hình còn lại tụt 0,09–0,11.
- Không nên đọc điểm số như xác suất mắc bệnh: log loss trên test của 3 mô hình học đầu–cuối cao hơn cả việc luôn trả lời 50% (0,693), tức là chúng quá tự tin.
- Điểm số vẫn tăng theo tuổi ở người khoẻ (tương quan Spearman 0,48–0,64).
- AUC gộp thấp hơn version 1 không có nghĩa là mô hình kém đi. Con số này đáng tin hơn vì chấm trên nhiều người hơn.

Version 2 đã chạy hai lần trên Kaggle, và cả hai lần cho kết quả trùng nhau từng số. Bảng đầy đủ nằm ở `results/v2_kfold5_seed42/`. Bộ trọng số (20 file) nằm trong `result2.zip` trên Kaggle, không đưa vào git.

## Version 3: 3 nhãn theo mức độ bệnh

Commit `4ea1967`. Đây là cấu hình mặc định của repo.

**Thay đổi so với version 2**

- **Ba nhãn có thứ tự.** Nhẹ và trung bình được gộp lại vì mức trung bình chỉ có 2 người.

| Nhãn | Mức CDR (thang đo sa sút trí tuệ) | Số người |
|---|---|---|
| NonDemented | 0 | 144 |
| VeryMild | 0,5 | 58 |
| MildModerate | 1 và 2 | 23 |

- **Đầu ra có thứ tự (ordinal)** cho 3 mô hình học đầu–cuối: học một điểm "mức độ bệnh" và hai ngưỡng cắt, để lớp chỉ có 23 người học chung được với các lớp khác. XGBoost chuyển sang dự đoán 3 lớp.
- **Không dò ngưỡng:** chọn luôn lớp có xác suất cao nhất, vì mỗi fold test chỉ có 3–5 người MildModerate.
- **Chỉ số chính** là balanced accuracy và QWK. Vẫn tính AUC "có suy giảm hay không" để so với version 2.
- **Bài toán 2 nhãn vẫn chạy được** bằng `configs/binary.yaml`.

**Khi nào coi là hiệu quả** (đặt ra trước khi train, xét trên cả 225 người)

1. Hơn đoán mò: balanced accuracy trên 0,33, QWK trên 0, AUC trên 0,5.
2. Hơn mốc "chỉ biết tuổi" ở cả balanced accuracy, QWK và AUC "có suy giảm". Trên 225 người, mốc này đạt balanced accuracy 0,495 [0,411–0,573], QWK 0,276 [0,175–0,378] và AUC 0,713 [0,648–0,777].
3. AUC hiệu chỉnh theo tuổi trên 0,5.

Cả ba đều phải có khoảng tin cậy 95% nằm hẳn phía trên mốc so sánh. Mục tiêu ước lượng là balanced accuracy khoảng 0,55 và QWK khoảng 0,4 trở lên; đây là ước lượng dựa trên các bài báo cùng dữ liệu, không phải chuẩn công bố.

**Kết quả (225 người test: 144 không bệnh, 58 rất nhẹ, 23 nhẹ–trung bình)**

| Mô hình | Balanced accuracy [khoảng tin cậy 95%] | QWK [khoảng tin cậy 95%] | AUC "có suy giảm" | AUC hiệu chỉnh tuổi |
|---|---|---|---|---|
| `xgb` | 0,482 [0,412–0,558] | 0,337 [0,203–0,469] | 0,753 | 0,649 |
| `attn_mil` | 0,421 [0,357–0,489] | 0,244 [0,105–0,380] | 0,747 | 0,602 |
| `attention_ms` | 0,394 [0,341–0,455] | 0,174 [0,033–0,309] | 0,793 | 0,684 |
| `mean_mil` | 0,387 [0,335–0,448] | 0,162 [0,024–0,301] | 0,733 | 0,616 |
| Chỉ biết tuổi | 0,495 | 0,276 | 0,713 | 0,510 |

| Mô hình | Đúng NonDemented | Đúng VeryMild | Đúng MildModerate | Bỏ sót người bệnh | Báo nhầm người khoẻ |
|---|---|---|---|---|---|
| `xgb` | 80% | 43% | 22% | 36/81 | 29/144 |
| `attn_mil` | 88% | 3% | 35% | 58/81 | 17/144 |
| `attention_ms` | 97% | 0% | 22% | 72/81 | 5/144 |
| `mean_mil` | 94% | 0% | 22% | 71/81 | 8/144 |
| Chỉ biết tuổi | 59% | 24% | 65% | 20/81 | 59/144 |

**Rút ra**

- **Không đạt tiêu chí hiệu quả.** Không mô hình nào có balanced accuracy cao hơn mốc "chỉ biết tuổi".
- Ba mô hình học đầu–cuối gần như không bao giờ đoán "rất nhẹ". Hai ngưỡng cắt của đầu ra có thứ tự nằm quá gần nhau, nên lớp ở giữa không thắng được. Lỗi này thấy cả trên tập train.
- Phần xếp hạng vẫn dùng được: AUC "có suy giảm" là 0,73–0,79, ngang version 2. Hỏng ở bước chọn nhãn, không phải ở bước đọc ảnh.
- Nhóm "nhẹ–trung bình" chỉ có 23 người, quá ít để học riêng một lớp.

Nguồn số liệu là log chạy trên Kaggle (commit `4ea1967`). Bộ trọng số (20 file) nằm trong `result3.zip` trên Kaggle, không đưa vào git.

## Version 4: người từ 60 tuổi, mô hình đơn giản hơn

**Chưa train đầy đủ trên dữ liệu thật.** Chạy bằng cách thêm `configs/age60.yaml`; cấu hình mặc định của repo vẫn là version 3.

**Thay đổi so với version 3**

- **Chỉ lấy người từ 60 tuổi: 166 người** (85 không bệnh, 81 có bệnh). Ở các version trước, người khoẻ trẻ hơn người bệnh nhiều, nên đoán theo tuổi đã được AUC 0,71. Từ 60 tuổi trở lên, đoán theo tuổi chỉ còn khoảng 0,46, tức là ngang đoán mò. Mô hình muốn có điểm thì phải đọc được ảnh.
- **Quay lại 2 nhãn:** không bệnh, và có bệnh (mọi mức CDR trên 0). Vẫn là 5-fold theo người.
- **Mô hình chính đơn giản hơn.** ResNet50 giữ nguyên, không train lại, chỉ dùng để trích đặc trưng; một hồi quy logistic phân loại ở sau. Mỗi fold chỉ có khoảng 113 người để học, quá ít cho một mạng hàng chục triệu tham số.
- **Ngưỡng cố định 0,5** cho mọi mô hình. Tập val chỉ có khoảng 20 người, dò ngưỡng trên đó phần lớn là bắt nhiễu.

**Sáu mô hình**

| Tên | Cách làm | Vai trò |
|---|---|---|
| `frozen_lr` | Đặc trưng ResNet50 cố định của ảnh gốc, hồi quy logistic | **Mô hình chính** |
| `xgb` | Cùng đặc trưng, XGBoost phân loại | So sánh: cây quyết định với mô hình tuyến tính |
| `mean_mil` | ResNet50 được train lại đầu–cuối | So sánh: train lại với giữ nguyên |
| `atrophy` | Đo não thất, dịch, chất xám, chất trắng theo từng tầng não, hồi quy logistic | So sánh: số đo teo não, dễ giải thích |
| `frozen_lr_dim` | Như `frozen_lr`, nhưng cắt sát đầu và làm mờ phần ngoài não | Kiểm tra mô hình có dựa vào phần ngoài não không |
| `fusion` | Gộp `frozen_lr` và `atrophy` | So sánh: gộp hai nhánh có lợi không |

**Số lát không phải là tầng não.** Cùng một số lát, hai người có thể lệch nhau tới 25 lát hoặc hơn. Vì vậy `atrophy` phải căn các lần chụp về cùng một mẫu trước khi đo. Mẫu chỉ dựng từ người trong tập train và không dùng nhãn.

**Trông đợi gì**

Trước khi viết code, mình đã thử nhanh trên 166 người này, mỗi người một lần chụp:

| Cách làm | AUC |
|---|---|
| Chỉ biết tuổi | 0,46 |
| `frozen_lr` | 0,71 (khoảng tin cậy ước chừng 0,62–0,78) |
| Bản thử của `atrophy` | 0,58 |
| Bản thử của ảnh làm mờ ngoài não | 0,63 |
| Thể tích não có sẵn trong file CSV, kèm tuổi và giới | 0,73 |

- Mức hợp lý để trông đợi ở `frozen_lr` là AUC khoảng 0,65–0,75.
- Coi là hiệu quả khi khoảng tin cậy 95% của AUC gộp nằm hẳn trên 0,5 và `frozen_lr` hơn mốc "chỉ biết tuổi" có ý nghĩa thống kê.
- `frozen_lr` được chọn làm mô hình chính sau khi đã xem kết quả thử trên chính 166 người này, nên kết quả version 4 có thể hơi lạc quan. Muốn chắc thì phải thử trên bộ dữ liệu khác.
- Ảnh gốc cho điểm cao hơn ảnh làm mờ, nên có thể một phần tín hiệu đến từ ngoài não. `frozen_lr_dim` có mặt để theo dõi điều này.

## Xem lại code của từng version

| Version | Lệnh |
|---|---|
| Bản gốc HealthCoder | `git checkout 456a388` |
| Base nhóm viết lại | `git checkout e78f0e3` |
| Version 1 | `git checkout v1-holdout-baseline` |
| Version 2 | `git checkout 5f15a11` |
| Version 3 | `git checkout 4ea1967` |

Chi tiết kỹ thuật nằm trong `docs/PIPELINE_OASIS.md`, hạn chế của dữ liệu trong `docs/LIMITATIONS.md`, và nhật ký từng lần sửa trong `log.md`.

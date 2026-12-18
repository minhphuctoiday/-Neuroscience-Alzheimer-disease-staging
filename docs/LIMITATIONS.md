# Hạn chế của dữ liệu và kết quả

Tài liệu này ghi lại những hạn chế khách quan, cần nêu trong báo cáo. Code không khắc phục được các hạn chế này, và nhóm cũng không chỉnh sửa dữ liệu để che chúng đi.

## 1. Nguy cơ rò rỉ dữ liệu theo bệnh nhân (hạn chế chính)

**Bộ dữ liệu:** *Alzheimer MRI Preprocessed Dataset* (Mendeley Data, DOI 10.17632/3r8hw8wmmk.1, tác giả Sachin Kumar và Sourabh Shastri), gồm 6.400 ảnh MRI 128×128 chia 4 lớp. Theo mô tả của tác giả, ảnh được *"thu thập từ nhiều website, bệnh viện và kho dữ liệu công khai"*.

**Vấn đề:**
- Bộ dữ liệu **không có mã bệnh nhân** và không cho biết ảnh nào là lát cắt của cùng một người.
- Ảnh MRI não thường gồm nhiều lát cắt liền kề của cùng một lần chụp, và các lát cắt này rất giống nhau.
- Vì không có mã bệnh nhân, dữ liệu chỉ chia được ngẫu nhiên **theo từng ảnh** (80/10/10, theo từng lớp, seed 42, xem `src/split_data.py`). Lát cắt của cùng một người vì vậy có thể nằm ở cả tập train lẫn tập test.

**Hệ quả:**
- Kết quả trên tập test có thể **cao hơn thực tế**, vì mô hình có thể đã "nhận ra người" thay vì nhận ra dấu hiệu bệnh.
- Dấu hiệu nghi ngờ: trong các lần chạy của repo gốc, một CNN nhỏ train từ đầu đạt khoảng 99% trên tập test, cao hơn ResNet50 pretrain (khoảng 90%).
- Dấu hiệu thứ hai, từ phép so sánh cấu hình CNN trên tập val (`log.md`, mục ngày 2026-12-13):
  - Khi train **không** augmentation, CNN đạt macro-F1 **0,996** trên val.
  - Khi thêm augmentation rất nhẹ (xoay ±10°, zoom 10%, dịch 5%), macro-F1 chỉ còn **0,603** (class weight balanced), hoặc **0,857** (class weight sqrt, vẫn đang tăng ở epoch 50).
  - Một mô hình thực sự học dấu hiệu teo não thường không nhạy đến vậy với các biến đổi nhỏ như thế. Kết quả này phù hợp với giả thuyết mô hình dựa vào chi tiết pixel của các lát cắt gần giống nhau, có mặt ở cả train lẫn val/test.
  - Đây là **dấu hiệu gợi ý, chưa phải bằng chứng**. Các giải thích khác vẫn có thể đúng: phép nội suy khi biến đổi ảnh làm mờ ảnh, CNN nhỏ, hoặc chưa đủ epoch.
- Không thể khẳng định mô hình sẽ đạt kết quả tương tự trên **bệnh nhân mới**.

**Cách trình bày trong báo cáo:**
- Gọi các con số là "độ chính xác trên tập test chia theo ảnh", không gọi là "độ chính xác chẩn đoán".
- Nêu rõ cần kiểm chứng trên dữ liệu chia theo bệnh nhân, ví dụ OASIS hoặc ADNI có mã bệnh nhân, trước khi rút ra kết luận lâm sàng.
- So sánh giữa các mô hình vẫn có ý nghĩa tương đối, vì mọi mô hình dùng **cùng một** cách chia dữ liệu (`splits/split_seed42.csv`; file này đã xoá ngày 2026-12-17 cùng các trọng số cũ, chạy `python -m src.split_data` sẽ tạo lại đúng file đó).
- Pipeline mới trên OASIS-1 (`pipeline/`, mục 6) chia theo **bệnh nhân** để khắc phục hạn chế này.

## 2. Lớp Moderate quá ít ảnh

- Lớp Moderate_Demented chỉ có 64 ảnh: 51 train, 6 val, 7 test.
- Precision và recall của lớp này trên tập test dựa vào **7 ảnh**, nên dao động rất mạnh: một ảnh đúng hay sai làm thay đổi khoảng 14 điểm phần trăm.
- Báo cáo kèm khoảng tin cậy bootstrap 95% (có trong `outputs/metrics/*.json`) và ưu tiên dùng macro-F1 hoặc balanced accuracy thay vì accuracy.

## 3. Ảnh 2D, độ phân giải thấp, đã qua tiền xử lý không rõ

- Mỗi mẫu là một lát cắt 2D kích thước 128×128, không phải ảnh 3D cả não.
- Không phải lát cắt nào cũng thấy được các vùng liên quan đến Alzheimer như hồi hải mã hay thuỳ thái dương trong.
- Quy trình tiền xử lý gốc (chọn lát cắt, chuẩn hoá cường độ, tách hộp sọ) không được công bố.

## 4. Diễn giải XAI

- Heatmap Grad-CAM, Grad-CAM++ và SHAP cho biết **vùng ảnh mà mô hình dựa vào để quyết định**, không cho biết nguyên nhân sinh học của bệnh.
- Ở input 128 px, lớp conv cuối của ResNet50 chỉ có bản đồ 4×4, nên heatmap rất thô.
- Mọi nhận xét kiểu "trùng với vùng teo não" phải kèm kiểm tra độ tin cậy (deletion test, sanity check) và đối chiếu với y văn.

## 5. App Streamlit (`App/`)

- App đã viết lại (2026-12-16): nó dùng 4 mô hình Keras của pipeline cũ trong `weights/` và số liệu trong `outputs/`.
- `App/model.h5` (mô hình gốc, kiến trúc `Dense 32 → 16 → 4` không khớp notebook CNN nào trong repo, không rõ train bằng code nào) đã **xoá** ngày 2026-12-17. Cùng ngày, `weights/` cũng bị xoá, nên app không dự đoán được cho đến khi có lại trọng số (train lại pipeline cũ, hoặc lấy từ thư mục chung của nhóm).
- App là công cụ học tập, **không dùng để chẩn đoán**. Ảnh tải lên từ nguồn khác (máy chụp khác, cách tiền xử lý khác, ảnh màu, ảnh chụp màn hình) khác phân bố với dữ liệu train: app đổi ảnh về xám 128×128 như pipeline, nhưng dự đoán trên những ảnh đó không đáng tin, kể cả khi xác suất gần 100%.
- Heatmap trong app tô vùng ảnh mà phương pháp **ước lượng** là mô hình dùng, không phải nguyên nhân gây bệnh hay vị trí tổn thương. Ước lượng này có thể sai: với ResNet50/VGG16, che vùng được tô không làm dự đoán thay đổi rõ hơn so với che một vùng ngẫu nhiên (xem mục 4 và `docs/XAI.md`). Kiểm tra độ tin cậy mới chạy cho ResNet50/VGG16 (T07/T08) và CNN + XGBoost (T09); Grad-CAM của CNN chưa được kiểm tra, app ghi rõ điều đó.
- App chạy trong môi trường riêng (`App/requirements.txt`): Streamlit 1.60 là bản mới nhất cài được cùng TensorFlow 2.15 (protobuf < 5), và cần starlette < 1.8.

## 6. Pipeline OASIS-1 (`pipeline/`, chưa huấn luyện trên dữ liệu thật)

- **Nhiễu do tuổi:** trong OASIS-1, mọi người có CDR > 0 đều trên 60 tuổi. Lọc `age > 35` loại nhóm trẻ chỉ có ở lớp NonDemented, nhưng chênh lệch tuổi giữa hai lớp vẫn còn. Mô hình có thể học "tuổi của não" thay vì dấu hiệu bệnh. Vì vậy kết quả luôn được báo cáo kèm:
  - SMD tuổi theo từng split (`split_report.json`);
  - baseline "chỉ biết tuổi";
  - tương quan giữa điểm mô hình và tuổi trong từng lớp.
- **Ít bệnh nhân:** đơn vị thống kê là người, không phải lát cắt. Tập test chỉ có khoảng vài chục người, nên khoảng tin cậy sẽ rộng. Muốn so sánh mô hình thì dùng bootstrap ghép cặp (ΔAUC, Holm), không so điểm số đơn lẻ.
- **Nhãn:** gộp Very mild / Mild / Moderate (CDR 0,5–2) thành Demented. CDR 0,5 là mức rất nhẹ, ranh giới với NonDemented không rõ ràng.
- **AttentionMS-Net** ở đây là bản chuyển sang ResNet50 (bài gốc dùng EfficientNet-B3), gộp lát bằng attention-MIL. Đây không phải bản tái lập, nên không so trực tiếp với số liệu của bài báo.
- **Grad-CAM++:** công thức dạng đóng chỉ chính xác với Mean-MIL; với attention và CBAM nó là xấp xỉ. Ở 224 px, `layer4` chỉ có 7×7 nên heatmap thô. Trọng số attention cho biết lát nào được mô hình dùng, **không** phải lát nào có bệnh.
- **Kiểm tra danh tính (A4)** chỉ so ảnh đã thu nhỏ bằng tương quan. Nó bắt được bản sao hoặc gần-bản-sao, nhưng không chứng minh được rằng không có người nào xuất hiện hai lần dưới hai mã khác nhau.

# XAI: Grad-CAM, Grad-CAM++ (T07/T08) và SHAP + Eigen-CAM (T09)

Tài liệu cho nhóm: chạy cái gì, mỗi con số nghĩa là gì, và **không được kết luận gì** từ heatmap.

## Các file

| Task | Notebook | Mô hình được giải thích | Output |
|---|---|---|---|
| T07/T08 | `xai_gradcam/gradcam_resnet50_vgg16.ipynb` | `weights/resnet50.keras`, `weights/vgg16.keras` | `outputs/xai/gradcam/` |
| T09 | `xai_hybrid/hybrid_xai.ipynb` (của Tùng; đã trỏ vào mô hình thật và thêm section 10) | `weights/cnn.keras` + `weights/xgb.json` | `xai_hybrid/outputs/` |
| Dùng chung | `src/xai.py` | Grad-CAM, Grad-CAM++, deletion/insertion, kiểm tra ngẫu nhiên hoá trọng số | |
| Kiểm thử | `tests/xai_test.py` | So công thức với nghiệm giải tích, kiểm tra trên mô hình thật | |

Cách chạy (dùng venv của project):

```bash
python -m tests.run_notebooks gradcam     # T07/T08, lưu output vào notebook (khoảng 45 phút trên CPU i5-1235U)
python -m tests.xai_test                  # kiểm thử src/xai.py
python -m tests.xai_hybrid_compat         # T09 vẫn khớp với notebook Hybrid
```

Hoặc mở notebook trong Jupyter với kernel của `.venv`. Notebook T09 phải chạy từ thư mục `xai_hybrid/` (đường dẫn `../weights`).

## Phương pháp

**Grad-CAM** (Selvaraju 2017): lấy gradient của điểm lớp cần giải thích theo bản đồ đặc trưng `A` của lớp conv cuối. Trọng số mỗi kênh là trung bình gradient: `w_k = mean_ij(∂S/∂A_ij^k)`. Heatmap: `ReLU(Σ_k w_k A^k)`.

**Grad-CAM++** (Chattopadhay 2018): mỗi vị trí có hệ số riêng `α = g² / (2g² + Σ_ab A_ab^k · g³)`, và chỉ cộng gradient dương: `w_k = Σ_ij α_ij^k ReLU(g_ij^k)`. Mục đích là phủ được nhiều vùng cùng lúc thay vì chỉ vùng mạnh nhất. Công thức dạng đóng này là chính xác với mô hình của mình, vì sau lớp conv cuối chỉ có GAP + lớp affine + ReLU (tuyến tính từng khúc). `tests/xai_test.py` so cả hai phương pháp với nghiệm giải tích.

**Vì sao Grad-CAM++ trượt ở hai mô hình này:**
1. Sau lớp conv cuối là GAP, nên gradient của mỗi kênh bằng nhau ở mọi vị trí. Đã đo: 100 % kênh như vậy ở cả ResNet50 lẫn VGG16.
2. Thêm nữa, `g·ΣA ≈ 0` (trung vị 0,0 với ResNet50 và 0,2 với VGG16), nên `α = 1/(2 + g·ΣA) ≈ 1/2` ở mọi nơi.
3. Do đó Grad-CAM++ rút gọn thành **Grad-CAM bỏ đi các kênh có trọng số âm**.
4. Cộng các bản đồ kích hoạt không âm với trọng số dương thì ra gần đúng "chỗ mạng đang sáng". Bản đồ này gần như giống nhau dù giải thích lớp nào, và dù head có bị thay bằng trọng số ngẫu nhiên. Grad-CAM giữ cả trọng số âm, nên các kênh "phản đối" lớp được trừ đi, và bản đồ phân biệt được lớp.
5. Số liệu ở mục "Kết quả": tương quan với kích hoạt trung bình là 0,94 với ResNet50 và 0,86 với VGG16.

Đây là đặc điểm của công thức Grad-CAM++ khi đi với head GAP, không phải lỗi code: hàm cài đặt khớp nghiệm giải tích trong `tests/xai_test.py`, và cũng giống cách làm của thư viện `pytorch-grad-cam`.

Một số chi tiết:
- Điểm `S` là **logit** (lớp `logits`, trước softmax). Softmax bão hoà khi p ≈ 1, mà đa số ảnh test ở đây có p ≈ 1, nên gradient qua softmax gần như bằng 0.
- Lớp được giải thích là lớp **mô hình dự đoán**. Với ảnh dự đoán sai, heatmap trả lời câu hỏi "vì sao mô hình nghĩ đây là lớp X".
- Độ phân giải: ResNet50 `conv5_block3_out` là 7×7, VGG16 `block5_conv3` là 14×14, vì cả hai mô hình phóng ảnh lên 224 px bên trong. Heatmap được kéo giãn bilinear về 128 px. Section 5 của notebook so sánh với lớp trước đó (14×14 và 28×28).

**SHAP + Eigen-CAM (T09):** xem markdown trong notebook của Tùng. SHAP (TreeExplainer) cho biết XGBoost dựa vào đặc trưng nào trong 32 đặc trưng `features`. SHAP-CAM chiếu giá trị đó ngược lên ảnh bằng Grad-CAM của từng đặc trưng. Eigen-CAM là thành phần chính thứ nhất của `last_conv`, không phụ thuộc lớp.

## Đánh giá heatmap: 5 phép đo

| Phép đo | Cách làm | Tốt khi |
|---|---|---|
| **Deletion AUC** (Petsiuk 2018) | Xoá dần các pixel nổi bật nhất (đặt về 0 = nền MRI), theo dõi xác suất của lớp được giải thích | **Thấp**, và thấp hơn baseline "Random regions" |
| **Insertion AUC** | Bắt đầu từ ảnh làm mờ, chèn dần pixel nổi bật nhất trở lại | **Cao**, và cao hơn baseline "Random regions" |
| **Mass in brain** | Tỉ lệ "khối lượng" heatmap nằm trong mặt nạ não (nền ảnh luôn = 0). Một bản đồ ngẫu nhiên cho ra khoảng diện tích não, tức khoảng 52 % | Cao. Nếu thấp hơn nhiều so với diện tích não thì mô hình đang nhìn nền hoặc mép ảnh (đường tắt) |
| **Sanity check** (Adebayo 2018) | Ngẫu nhiên hoá trọng số từ trên xuống (logits → head → block conv cuối), tính lại heatmap, đo tương quan Spearman với heatmap gốc. Sau đó khôi phục trọng số và kiểm tra dự đoán y hệt | Tương quan **giảm về 0**: heatmap thật sự phụ thuộc mô hình. Nếu vẫn cao thì heatmap chỉ phản ánh ảnh hoặc chỗ mạng "sáng" lên, không phản ánh điều mô hình học được |
| **Độ nhạy theo lớp** | So heatmap của lớp được dự đoán với heatmap của lớp đứng thứ hai (Spearman), và với kích hoạt trung bình của lớp conv (không có lớp, không có gradient) | Tương quan **thấp**: heatmap trả lời được "vì sao là lớp này mà không phải lớp kia" |

**Giao thức deletion/insertion (bản 2, sau lần chạy thật đầu tiên):**
- **Điểm đo:** 0,5 / 1 / 2 / 3 / 5 / 7,5 / 10 / 15 / 20 / 30 … 100 % số pixel (`xai.FRACTIONS`). Lần chạy đầu dùng bước đều 10 %, nhưng đường cong đã sụp ngay trong bước đầu tiên nên không phân biệt được các phương pháp.
- **Mọi bản đồ đều xếp pixel trong não trước** (`xai.brain_first`). Baseline ngẫu nhiên được biết trước mặt nạ não, nên heatmap cũng phải được biết, nếu không heatmap sẽ phí bước vào nền đen. Ở lần chạy đầu, chỗ chênh này làm Grad-CAM của ResNet50 trông như thua cả ngẫu nhiên. Phần heatmap loang ra nền được đo riêng bằng "mass in brain".
- **Baseline "Random regions"** (mốc cần vượt): giá trị ngẫu nhiên trên đúng lưới của CAM (7×7, 14×14 hoặc 32×32), phóng lên như CAM. Baseline này có cùng cấu trúc vùng với heatmap, nên trả lời đúng câu hỏi: heatmap chỉ vào vùng tốt hơn một vùng ngẫu nhiên cùng kích thước không?
- **Baseline "Random pixels"** (chỉ để tham khảo): các pixel trong não theo thứ tự ngẫu nhiên. Chấm đen rải rác hoạt động như nhiễu muối tiêu, làm CNN sai sau khoảng 2 % pixel dù xoá chỗ nào. Vì thế trên deletion, baseline này gần như không bản đồ liền vùng nào thắng được. Lý do không phải heatmap sai mà là ảnh đã bị đẩy ra ngoài phân phối.
- **So sánh:** kiểm định Wilcoxon cặp đôi trên AUC của từng ảnh, p-value hiệu chỉnh Holm trên cả bảng. Mẫu là tối đa 20 ảnh test mỗi lớp, phân tầng, seed 42 (67 ảnh, vì lớp Moderate chỉ có 7).
- **Cùng một giao thức** (`src/xai.perturbation_curves`) được dùng cho cả ResNet50/VGG16 và mô hình hybrid, nên số liệu so được với nhau **về mặt phương pháp**. Tuy vậy, mỗi heatmap giải thích một mô hình khác nhau.

## Cách đọc, và những điều KHÔNG được kết luận

1. **Heatmap giải thích mô hình, không giải thích bệnh.** Vùng đỏ là vùng phương pháp *ước lượng* là mô hình dùng để ra quyết định, không phải vị trí tổn thương.
2. **Rò rỉ theo bệnh nhân** (`docs/LIMITATIONS.md`): các lát cắt của cùng một người có thể nằm ở cả train lẫn test. Một heatmap trông hợp lý (ví dụ quanh não thất hay hồi hải mã) **không chứng minh** mô hình lập luận đúng về mặt lâm sàng. Mô hình có thể đang nhận ra "bộ não của người này".
3. **Deletion có nhược điểm:** pixel đen bên trong não tạo ra ảnh "lạ" (ngoài phân phối). Đã đo: với ResNet50, xoá 2 % pixel rải rác là xác suất rơi từ 0,99 xuống 0,25. Vì vậy deletion gần như không phân biệt được các phương pháp ở đây. Insertion (từ ảnh mờ) ít bị ảnh hưởng hơn. Nên báo cáo **cả hai**, và không kết luận gì từ deletion khi nó không vượt baseline.
4. **Bản đồ trung bình theo lớp** (section 6) chỉ có tính gợi ý: các lát cắt không được đăng ký (register) về cùng một không gian chuẩn.
5. **Lớp Moderate** chỉ có 7 ảnh test, nên mọi con số riêng cho lớp này rất bất định.
6. **Độ phân giải thô:** ở 7×7, mỗi ô của ResNet50 phủ khoảng 18×18 pixel ảnh gốc, quá thô để chỉ ra một cấu trúc nhỏ như hồi hải mã.

## Kết quả (chạy thật ngày 2026-12-15, giao thức bản 2)

File gốc: `outputs/xai/gradcam/summary.csv`, `outputs/xai/gradcam/metrics.json` và `xai_hybrid/outputs/faithfulness.json`. Deletion/insertion và độ nhạy theo lớp đo trên 67 ảnh test (20/7/20/20), sanity check trên 16 ảnh.

**T07/T08: ResNet50 và VGG16**

| Mô hình | Phương pháp | Deletion ↓ | Insertion ↑ | Mass in brain | Sanity: sau khi ngẫu nhiên hoá logits → cả 3 tầng | Lớp dự đoán vs lớp thứ hai | Giống kích hoạt trung bình |
|---|---|---|---|---|---|---|---|
| ResNet50 | **Grad-CAM** | 0,311 | 0,584 | 0,69 | −0,40 → 0,06 ✅ | −0,18 ✅ | 0,32 |
| ResNet50 | Grad-CAM++ | 0,344 | 0,594 | 0,76 | 0,94 → 0,84 ❌ | 0,94 ❌ | 0,94 |
| ResNet50 | *Random regions* | 0,341 | 0,578 | | | | |
| VGG16 | **Grad-CAM** | 0,308 | 0,497 | 0,67 | −0,29 → 0,02 ✅ | −0,41 ✅ | 0,25 |
| VGG16 | Grad-CAM++ | 0,338 | 0,482 | 0,74 | 0,80 → 0,53 ❌ | 0,80 ❌ | 0,86 |
| VGG16 | *Random regions* | 0,331 | 0,458 | | | | |

(Diện tích não chiếm 52 % ảnh. *Random pixels*: ResNet50 0,310 / 0,566; VGG16 0,326 / 0,469.)

- **Sanity check và độ nhạy theo lớp cho kết quả rõ ràng.** Grad-CAM **qua** cả hai: ngẫu nhiên hoá trọng số làm heatmap đổi hẳn (tương quan về khoảng 0), đổi lớp cần giải thích cũng làm heatmap đổi (tương quan âm). Grad-CAM++ **trượt** cả hai, vì lý do toán học ở mục "Phương pháp". Trông nó "đẹp" hơn, phủ đều não hơn và mass in brain cao hơn, nhưng đó chính là cái bẫy: nó cho thấy chỗ mạng hoạt động, không cho thấy vì sao mạng chọn lớp này.
- **Deletion/insertion: chưa phương pháp nào vượt Random regions một cách có ý nghĩa** (mọi p sau hiệu chỉnh Holm ≥ 0,41).
  - Grad-CAM nhỉnh hơn về hướng: deletion thấp hơn ở cả hai mô hình (ResNet50 −0,030, VGG16 −0,023); insertion cao hơn ở VGG16 (+0,038, p chưa hiệu chỉnh 0,02).
  - Nhưng chênh lệch nhỏ so với độ nhiễu, vì hai mô hình phản ứng mạnh với bất kỳ nhiễu loạn nào.
  - Vì vậy **không** được viết "Grad-CAM trung thực ở mức pixel". Chỉ được viết: heatmap phụ thuộc mô hình và lớp, và có xu hướng tốt hơn vùng ngẫu nhiên.
- **ResNet50 và VGG16 nhìn khác nhau:** tương quan giữa Grad-CAM của hai mô hình chỉ khoảng 0,08. Grad-CAM++ của hai mô hình lại giống nhau (0,63), vì cả hai đều gần với "hình dạng não".
- **Khuyến nghị cho báo cáo:** dùng **Grad-CAM** làm heatmap chính cho ResNet50/VGG16. Đưa Grad-CAM++ vào phần so sánh, kèm sanity check, như một ví dụ "heatmap đẹp chưa chắc đã đúng".

**T09: Hybrid CNN + XGBoost**

| Bản đồ | Deletion ↓ | Insertion ↑ | Mass in brain |
|---|---|---|---|
| SHAP-CAM | 0,315 | 0,835 | 0,83 |
| Eigen-CAM | 0,320 | 0,851 | 0,87 |
| *Random regions* (lưới 32×32) | 0,310 | 0,762 | |
| *Random pixels* | 0,305 | 0,721 | |

- **Insertion:** cả SHAP-CAM và Eigen-CAM đều vượt Random regions một cách có ý nghĩa (p Holm lần lượt 2·10⁻⁵ và 4·10⁻⁸). SHAP-CAM và Eigen-CAM không khác nhau có ý nghĩa (p Holm 0,41).
- **Deletion:** không bản đồ nào vượt baseline (p Holm = 1).
- Eigen-CAM vốn không phụ thuộc lớp (là thành phần chính thứ nhất của `last_conv`): nó trung thực ở chỗ "mạng dùng vùng nào", nhưng không trả lời "vì sao lớp này". Câu hỏi đó thuộc về SHAP-CAM (phân tích theo từng đặc trưng của XGBoost).
- Insertion AUC của hybrid cao hơn ResNet50/VGG16, nhưng đây là **hai mô hình khác nhau** (CNN 128 px so với backbone ImageNet 224 px). Con số này không có nghĩa phương pháp XAI của hybrid "tốt hơn".

**Lần chạy đầu (giao thức bản 1) đã bị thay thế:** bước 10 % và heatmap không được xếp não trước. Khi đó Grad-CAM của ResNet50 có insertion 0,449, thấp hơn random 0,571, nhưng đó là do lỗi thiết kế phép đo, không phải do heatmap. Riêng kết quả sanity check của lần đó trùng với lần này.

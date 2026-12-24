# BỆNH VIỆN ĐẠI HỌC QUỐC GIA · Ứng dụng nghiên cứu MRI

Bài tập lớn trên localhost, sử dụng tên và logo minh họa do nhóm lựa chọn. Không phải phần mềm bệnh viện chính thức, không dùng để chẩn đoán hay điều trị. Chỉ dùng hồ sơ giả lập và dữ liệu đã loại bỏ thông tin nhận dạng.

## Mở trên máy đã cài

Nếu đây là lần đầu cài từ Git, làm theo phần “Kiến trúc và chạy lại từ mã nguồn” trước. Mỗi bản cài có cơ sở dữ liệu riêng. Chỉ chạy một bản cài trên cùng hai cổng tại một thời điểm.

1. Chạy Start.bat để khởi động cục bộ hoặc mở http://127.0.0.1:8765 nếu dịch vụ đang chạy.
2. Xem private/tai-khoan.txt để lấy email và mật khẩu khởi tạo ngẫu nhiên. Tệp chỉ được tạo khi database chưa có tài khoản. Hai vai trò dùng hai tài khoản riêng. Đăng xuất ở góc trên trước khi đổi vai trò.
3. Chạy Stop.bat sau khi dùng xong. Đóng trình duyệt không dừng dịch vụ. Dữ liệu tồn tại sau khi khởi động lại.

Không gửi thư mục private cho người khác. Thư mục này có mật khẩu khởi tạo dạng rõ, khóa truy cập cơ sở dữ liệu, dữ liệu ảnh, cache, nhật ký và kết quả kiểm thử. Dịch vụ web chỉ phục vụ dist/ và các API. PostgreSQL lưu dữ liệu trên ổ đĩa cục bộ, không cấu hình mã hóa ổ đĩa. Mật khẩu tài khoản trong PostgreSQL được băm Argon2. Không đưa dịch vụ lên Internet. Tất cả tài khoản bác sĩ dùng chung danh sách hồ sơ. Ca MRI chỉ thuộc về bác sĩ tạo ca.

## Demo V2 và V3

Giữ result2.zip nguyên tệp ở gốc repository. V2 dùng Attention MIL, lấy trọng số và ngưỡng theo fold từ archive Kaggle. V2 chạy CPU song song với V3 (tự chọn GPU/CPU). Chỉ lưu ca mới khi cả hai nhánh thành công. Trong Quản lý mô hình, đặt riêng fold V2 và V3 theo cột fold trong từng tệp pooled/predictions. V3 mặc định dùng Attention MIL với trọng số phân tầng riêng. Bác sĩ có thể đổi mô hình V3 khi tải ảnh. Các bản đồ nhiệt chỉ thuộc V3.

V2 so điểm với ngưỡng để phân biệt CDR 0 và CDR > 0. V3 chọn nhóm có xác suất lớn nhất độc lập với V2. Bất đồng khi chỉ một nhánh dự đoán CDR 0. Không gộp điểm, không dự báo bệnh trong tương lai. Chọn QR kèm kết quả AI để đưa tóm tắt cả hai nhánh vào mã.

Chạy .venv/Scripts/python.exe compare_pair.py từ hospital để so với Kaggle trên demo_mri. Kết quả từng chuỗi có thể khác kết quả tổng hợp nhiều lần chụp của cùng một người.

Chọn bệnh nhân rồi tải 1–128 lát MRI cùng chuỗi, tổng dưới 99 MB. Hỗ trợ PNG, JPEG, DICOM MR đơn khung không nén và NIfTI-1 3D. Người dùng xác nhận loại ảnh. Hệ thống chỉ kiểm tra định dạng và chất lượng kỹ thuật. Chọn một trong bốn mô hình. Admin cấu hình fold mặc định.

Kết quả CDR 0 (không sa sút), CDR 0,5 (rất nhẹ), CDR từ 1 (nhẹ đến trung bình theo nhãn gộp của bộ dữ liệu) được chọn bằng argmax. Không suy ra căn nguyên Alzheimer. Ba nhánh MIL có Grad-CAM và Grad-CAM++. XGBoost dùng đặc trưng ResNet50. Phiếu lịch sử hiển thị theo phiên bản gốc.

## Kiểm thử

Các bảng phân chia bệnh nhân được giữ ngoài bản phát hành ứng dụng. Để chạy bộ kiểm thử nghiên cứu từ gốc repo đã có nhánh fix/unified-pipeline, lấy đúng bản trên máy bằng `git restore --source=4ea1967 --worktree -- "splits/oasis1_cdr3_*.csv" "splits/oasis1_binary_*.csv"` khi chưa có các tệp này. Chạy `python -m tests.pipeline_test --fast`. Không cần các bảng này khi sử dụng ứng dụng.

Chạy `python -m unittest discover`, `python check_operations.py` và `node check_reader.cjs` trong hospital với PostgreSQL đang chạy, đã build frontend, cài Playwright cho Node, có Edge và thư mục demo_mri.

Chạy `python compare_v3.py cpu` và `python compare_v3.py auto` riêng biệt để đo từng chuỗi mẫu theo fold kiểm thử. Tệp đo nằm trong private. Chương trình đối chiếu lớp dự đoán và chênh lệch xác suất với CSV ngoài mẫu của Kaggle. Kaggle tổng hợp theo bệnh nhân trên tất cả lần chụp, app xử lý từng chuỗi. Không coi tỷ lệ trùng dự đoán là accuracy. Sau hai lượt, chạy python verify_series.py để đối chiếu riêng trên cùng chuỗi ảnh với mã đánh giá gốc ở FP32. Chỉ số trên giao diện lấy từ cv_comparison.json, 225 người, 5 fold, commit 4ea1967.

## Kiến trúc và chạy lại từ mã nguồn

React và FastAPI chạy với PostgreSQL cục bộ. Giải nén result3.zip ở gốc repository để có result3/weights/oasis1_cdr3/cv5/fold0 đến fold4, mỗi fold có bốn checkpoint và bốn tệp .meta.json. Giữ result3/outputs cho kiểm thử. Không đăng dữ liệu hay trọng số lên Git.

Mặc định ưu tiên CUDA và chạy lại trên CPU khi thiếu VRAM hoặc gặp lỗi CUDA. Đặt MRI_DEVICE=cpu trước khi mở app để ép CPU. Trên Windows Python 3.10 với môi trường CPU đã cài và driver NVIDIA tương thích, có thể cài riêng bằng lệnh sau trong hospital, rồi khởi động lại. Chỉ sử dụng gói tin cậy. XGBoost suy luận cây trên CPU, GPU tăng tốc ResNet50. Ghép màu bản đồ và xử lý ảnh chạy trên CPU.

    .\.venv\Scripts\python.exe -m pip install --target private/cuda130 --no-deps --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130 torchvision==0.29.1+cu130

Trên máy Windows x64 mới, cài Python 3.10 và Node.js 24, mở PowerShell tại thư mục chứa mã nguồn rồi chạy

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm.cmd ci
npm.cmd run check
npm.cmd run build
.\Start.bat
~~~

Lần đầu dùng XGBoost trên máy mới, torchvision cần tải trọng số ResNet50 V2 từ PyTorch nếu chưa có tại private/torch/hub/checkpoints/resnet50-11ad3fa6.pth. Sau khi sửa React chạy lại npm.cmd run build và tải lại trang. Sau khi sửa Python cần dừng và mở lại máy chủ. Xem private/error.log và private/pg.log khi gặp lỗi.

## Đổi tên hiển thị

- Admin mở Tài khoản và chọn Chỉnh sửa để đổi tên bác sĩ. Bác sĩ không có quyền tự sửa. Sau khi đổi, bác sĩ đăng nhập lại.
- Để đổi tên Admin chính (ID 1), sửa giá trị `ADMIN_NAME` trong `hospital/api.py`, lưu UTF-8 rồi chạy `Stop.bat` và `Start.bat`. Khi khởi động, máy chủ chỉ đồng bộ tên nếu tài khoản ID 1 vẫn là Admin. Tên các tài khoản khác được giữ nguyên. Giá trị này sẽ công khai nếu bạn đẩy mã lên GitHub.
- Đổi tên không sửa email, mật khẩu hay phiếu đã hoàn tất. Tệp private/tai-khoan.txt chỉ lưu thông tin khởi tạo và không phải cấu hình đăng nhập.

## Phòng đọc và phiếu kết quả MRI

- Mở ca có nhiều lát. Dùng phím ← → hoặc thanh trượt để chọn lát. Chọn **Song song** hoặc **Kéo so sánh** để đối chiếu MRI gốc với Grad-CAM hoặc Grad-CAM++. XGBoost chỉ hiển thị MRI gốc.
- Khi có trọng số Attention hợp lệ, chọn cột để xem ảnh, chọn một trong tối đa 5 ảnh có trọng số cao nhất hoặc đưa cả nhóm vào phiếu. Trọng số thể hiện cách mô hình gộp thông tin theo lát. Không suy ra vị trí tổn thương hoặc xác suất bệnh từ trọng số này.
- Chọn từ 1 đến 5 lát. Lát đầu tiên là ảnh chính, các lát khác in trong phụ lục theo thứ tự lựa chọn, tối đa 2 lát mỗi trang phụ lục. Dùng **Xem trước phiếu** để soát lại. **Lưu nháp** lưu cả nhận xét và danh sách lát vào PostgreSQL. Khi hoàn tất, phiếu bị khóa.
- API lưu vị trí lát từ 0 trong `studies.snapshot.slices`. Giao diện đánh số từ 1. Không yêu cầu thay đổi lược đồ. Phiếu cũ thiếu trường này giữ nguyên ảnh đầu tiên.
- Trong Báo cáo, QR ngoại tuyến mặc định chỉ chứa mã BN và MRI. Có thể bỏ QR hoặc chọn **Kèm kết quả AI** trước khi in. QR tóm tắt là văn bản đọc được bởi bất kỳ ai có mã, không bao gồm họ tên hay nhận xét. Tùy chọn này chỉ có hiệu lực cho lần mở phiếu hiện tại.
- In hoặc lưu PDF khổ A4 ở tỷ lệ 100%. Tắt đầu và chân trang của trình duyệt nếu không muốn in URL. Nhận xét dài tự chảy sang trang sau.
- Kiểm thử giao diện bằng `node check_reader.cjs` khi đã build và có Edge cùng Playwright. Các yêu cầu API được mô phỏng. Kiểm tra lưu, khóa và quyền truy cập ở PostgreSQL bằng `test_permissions.py`.

## Quản trị hệ thống

Tổng quan Admin cập nhật mỗi 15 giây khi tab đang mở. Biểu đồ 7 ngày tính theo ngày tiếp nhận trong PostgreSQL và trạng thái hiện tại, bao gồm ca mẫu. CPU, RAM và dung lượng đĩa đo trên máy chủ. Số ảnh trong cơ sở dữ liệu bao gồm cả bản đồ nhiệt. Thống kê phân tích và thời gian xử lý gần nhất (đọc, kiểm tra kỹ thuật, suy luận) tính từ lần khởi động API. Thống kê ca lấy từ PostgreSQL.

### Sao lưu và khôi phục

Chạy một tiến trình API trên localhost. Trong **Sao lưu và khôi phục**, chọn **Tạo bản sao ngay**. Hệ thống lưu bảng dữ liệu ứng dụng bằng PostgreSQL COPY dạng nhị phân và đóng gói ZIP. Giữ cả tệp .zip, .sig và backup.key tại private/backups. Đây là bản sao dữ liệu cho cùng phiên bản PostgreSQL và lược đồ, không phải bản sao cả ứng dụng. Phiên đăng nhập, mã nguồn, tệp cấu hình máy và trọng số không nằm trong bản sao.

- Bản sao chứa ảnh, hồ sơ, nhật ký, email và mật khẩu đã băm. Chữ ký HMAC dùng để phát hiện thay đổi. Nội dung không được mã hóa. Không đưa thư mục private lên Git. Giữ bản dự phòng và khóa ở nơi bảo mật ngoài ổ dự án để phòng hỏng đĩa.
- **Kiểm tra bản sao** xác minh chữ ký, thử nạp vào bảng tạm và đối chiếu số bản ghi. Bước này không thay đổi hồ sơ đang dùng.
- Khi thực sự cần phục hồi, dừng thao tác trên các tab khác. Nhập mã bản sao, mật khẩu Admin hiện tại và xác nhận. Hệ thống tự lưu bản dự phòng, thay dữ liệu trong giao dịch và hủy phiên đăng nhập. Sau đó dùng tài khoản trong bản đã khôi phục. Tệp tai-khoan.txt chỉ chứa thông tin khởi tạo và không tự đồng bộ theo bản sao. Lỗi trong khi nạp sẽ rollback.

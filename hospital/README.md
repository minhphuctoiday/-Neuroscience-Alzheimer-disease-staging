# Bệnh viện Đại học Quốc gia · Ứng dụng nghiên cứu MRI

Bài tập lớn trên localhost, sử dụng tên và logo minh họa do nhóm lựa chọn. Không phải phần mềm bệnh viện chính thức, không dùng để chẩn đoán hay điều trị. Chỉ dùng hồ sơ giả lập và dữ liệu đã loại bỏ thông tin nhận dạng.

## Mở trên máy đã cài

Nếu đây là lần đầu cài từ Git, làm theo phần “Kiến trúc và chạy lại từ mã nguồn” trước. Mỗi bản cài có cơ sở dữ liệu riêng. Chỉ chạy một bản cài trên cùng hai cổng tại một thời điểm.

1. Chạy Start.bat để khởi động cục bộ hoặc mở http://127.0.0.1:8765 nếu dịch vụ đang chạy.
2. Xem private/tai-khoan.txt để lấy email và mật khẩu khởi tạo ngẫu nhiên. Tệp chỉ được tạo khi database chưa có tài khoản. Hai vai trò dùng hai tài khoản riêng. Đăng xuất ở góc trên trước khi đổi vai trò.
3. Chạy Stop.bat sau khi dùng xong. Đóng trình duyệt không dừng dịch vụ. Dữ liệu tồn tại sau khi khởi động lại.

Không gửi thư mục private cho người khác. Thư mục này có mật khẩu khởi tạo dạng rõ, khóa truy cập cơ sở dữ liệu, dữ liệu ảnh, cache, nhật ký và kết quả kiểm thử. Dịch vụ web chỉ phục vụ dist/ và các API. PostgreSQL lưu dữ liệu trên ổ đĩa cục bộ, không cấu hình mã hóa ổ đĩa. Mật khẩu tài khoản trong PostgreSQL được băm Argon2. Không đưa dịch vụ lên Internet. Tất cả tài khoản bác sĩ cùng dùng chung danh sách hồ sơ và ca.

## Demo

- Bác sĩ vào Bệnh nhân để tạo hồ sơ giả lập, chọn Phân tích MRI. Các ảnh đã có trong thư viện là ví dụ phân loại 4 mức theo ảnh với kết quả và bản đồ nhiệt lưu sẵn, lấy từ XAI_results/comparison_grid.png. Chọn ảnh #383 để đối chiếu hai dự đoán sai.
- Muốn chạy thực tế, chọn 1–128 ảnh JPEG/PNG dạng lát cắt ngang đã chuẩn bị tương tự OASIS-1, cùng bệnh nhân và cùng lần chụp. Mỗi chiều 32–2048 px, tổng tối đa 24 triệu pixel và dưới 99 MB. Chưa hỗ trợ DICOM hoặc NIfTI, chưa tự xác nhận ảnh MRI. Ảnh được chuyển thang xám trước khi lưu. Ảnh không đúng miền dữ liệu vẫn có thể sinh điểm vô nghĩa.
- Chọn mô hình và fold. Mỗi lượt chạy dùng đúng một checkpoint và ngưỡng xác thực của fold đó trong result2.zip. Toàn bộ ảnh gửi lên được coi là một túi lát cắt. Đầu ra là hai nhóm NonDemented / Demented, không phân giai đoạn trên ảnh mới. Điểm không phải xác suất lâm sàng. Không suy diễn tình trạng Alzheimer từ kết quả này.
- Với Attention MIL, Mean MIL và AttentionMS-Net, chuyển giữa hai bản đồ Grad-CAM và Grad-CAM++ của lớp dự đoán tại layer4. Chuẩn hóa theo từng bản đồ để xem, không so sánh cường độ màu giữa các lát. Bản đồ nhiệt không xác định tổn thương. Nhánh XGBoost dùng trích xuất đặc trưng ResNet50 ImageNet V2 và không sinh Grad-CAM.
- Lưu nháp trước khi rời trang. Khi hoàn tất, phiếu được khóa. In qua trình duyệt và chọn Save as PDF. Mục nghiên cứu có 4 ca minh họa nhị phân, các bảng 5-fold, holdout, số liệu 4 mức, lịch sử huấn luyện và tải CSV. Các báo cáo nghiên cứu tĩnh độc lập với dữ liệu mới của bác sĩ.
- Admin có thể quản lý tài khoản khác, thay đổi cấu hình mặc định, bật hoặc tắt quyền đọc danh sách bệnh nhân và xem nhật ký. Admin không được tải ảnh MRI qua API. Đổi tài khoản sẽ thu hồi các phiên cũ của tài khoản được sửa.

## Kiến trúc và chạy lại từ mã nguồn

React, TypeScript, Vite và Tailwind CSS cho phần quản lý và phòng đọc. Trang nghiên cứu dùng lại bảng điều khiển JS tĩnh trong public/reports.html. FastAPI phục vụ frontend đã build, xác thực và API. Python/PyTorch chạy trên CPU. PostgreSQL 19 chạy từ gói native Windows x64, port 55439. Không cần Docker.

Thư mục dự án ML mặc định là thư mục gốc repo, ngay phía trên hospital/. Đặt result2.zip ở gốc repo để chạy AI trên ảnh mới. Thư viện ảnh mẫu và báo cáo đã lưu hoạt động độc lập với file này. Có thể đặt biến môi trường OASIS_DIR trỏ đến thư mục khác chứa đúng phiên bản pipeline/, src/, configs/ và result2.zip trước khi khởi động. Không gửi kèm ZIP trọng số. Chỉ dùng mã và trọng số từ nguồn tin cậy.

Trên máy Windows x64 mới, cài Python 3.10 và Node.js 24, mở PowerShell tại thư mục chứa mã nguồn rồi chạy

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm.cmd ci
npm.cmd run check
npm.cmd run build
.\Start.bat
~~~

Lần đầu dùng XGBoost trên máy mới, torchvision cần tải trọng số ResNet50 V2 từ PyTorch nếu chưa có tại private/torch/hub/checkpoints/resnet50-11ad3fa6.pth. Sau khi sửa React chạy lại npm.cmd run build và tải lại trang. Sau khi sửa Python cần dừng và mở lại máy chủ. Xem private/error.log và private/pg.log khi gặp lỗi. Để thử khả năng nạp cả bốn model trên ảnh tổng hợp, chạy .\.venv\Scripts\python.exe inference.py. Kiểm thử này không đo độ chính xác y khoa.

## Đổi tên hiển thị

- Admin mở Tài khoản và chọn Chỉnh sửa để đổi tên bác sĩ. Bác sĩ không có quyền tự sửa. Sau khi đổi, bác sĩ đăng nhập lại.
- Tên Admin chỉ đổi qua mã nguồn cục bộ. Nếu chưa có file, sao chép local_admin.example.py thành local_admin.py trong hospital. Đặt ADMIN_NAMES theo ID hiển thị ở trang Tài khoản, ví dụ `ADMIN_NAMES = {1: 'Quản trị viên'}`. Lưu UTF-8 rồi chạy Stop.bat và Start.bat. Máy chủ chỉ đồng bộ những ID còn mang vai trò admin. Không commit local_admin.py.
- Đổi tên không sửa email, mật khẩu hay phiếu đã hoàn tất. Tệp private/tai-khoan.txt chỉ lưu thông tin khởi tạo và không phải cấu hình đăng nhập.

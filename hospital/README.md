# BỆNH VIỆN ĐẠI HỌC QUỐC GIA · Ứng dụng nghiên cứu MRI

Bài tập lớn trên localhost, sử dụng tên và logo minh họa do nhóm lựa chọn. Không phải phần mềm bệnh viện chính thức, không dùng để chẩn đoán hay điều trị. Chỉ dùng hồ sơ giả lập và dữ liệu đã loại bỏ thông tin nhận dạng.

## Mở trên máy đã cài

Nếu đây là lần đầu cài từ Git, làm theo phần “Kiến trúc và chạy lại từ mã nguồn” trước. Mỗi bản cài có cơ sở dữ liệu riêng. Chỉ chạy một bản cài trên cùng hai cổng tại một thời điểm.

1. Chạy Start.bat để khởi động cục bộ hoặc mở http://127.0.0.1:8765 nếu dịch vụ đang chạy.
2. Xem private/tai-khoan.txt để lấy email và mật khẩu khởi tạo ngẫu nhiên. Tệp chỉ được tạo khi database chưa có tài khoản. Hai vai trò dùng hai tài khoản riêng. Đăng xuất ở góc trên trước khi đổi vai trò.
3. Chạy Stop.bat sau khi dùng xong. Đóng trình duyệt không dừng dịch vụ. Dữ liệu tồn tại sau khi khởi động lại.

Không gửi thư mục private cho người khác. Thư mục này có mật khẩu khởi tạo dạng rõ, khóa truy cập cơ sở dữ liệu, dữ liệu ảnh, cache, nhật ký và kết quả kiểm thử. Dịch vụ web chỉ phục vụ dist/ và các API. PostgreSQL lưu dữ liệu trên ổ đĩa cục bộ, không cấu hình mã hóa ổ đĩa. Mật khẩu tài khoản trong PostgreSQL được băm Argon2. Không đưa dịch vụ lên Internet. Tất cả tài khoản bác sĩ dùng chung danh sách hồ sơ. Ca MRI chỉ thuộc về bác sĩ tạo ca.

## Demo

- Bác sĩ vào Bệnh nhân để tạo hồ sơ giả lập, chọn Phân tích MRI. Các ảnh đã có trong thư viện là ví dụ phân loại 4 mức theo ảnh với kết quả và bản đồ nhiệt lưu sẵn, lấy từ XAI_results/comparison_grid.png. Chọn ảnh #383 để đối chiếu hai dự đoán sai.
- Muốn chạy thực tế, chọn 1–128 ảnh JPEG/PNG dạng lát cắt ngang đã chuẩn bị tương tự OASIS-1, cùng bệnh nhân và cùng lần chụp. Mỗi chiều 32–2048 px, tổng tối đa 24 triệu pixel và dưới 99 MB. Có thể nhập DICOM MR và NIfTI-1 theo hướng dẫn ở cuối tài liệu. Ảnh được chuyển thang xám trước khi lưu. Ảnh không đúng miền dữ liệu vẫn có thể sinh điểm vô nghĩa.
- Với luồng OASIS, chọn mô hình và fold. Mỗi lượt chạy dùng đúng một checkpoint và ngưỡng xác thực của fold đó trong result2.zip. Toàn bộ ảnh gửi lên được coi là một túi lát cắt. Đầu ra là hai nhóm NonDemented / Demented, chế độ bốn mức dùng mô hình riêng. Điểm không phải xác suất lâm sàng. Không suy diễn tình trạng Alzheimer từ kết quả này.
- Với Attention MIL, Mean MIL và AttentionMS-Net, chuyển giữa hai bản đồ Grad-CAM và Grad-CAM++ của lớp dự đoán tại layer4. Chuẩn hóa theo từng bản đồ để xem, không so sánh cường độ màu giữa các lát. Bản đồ nhiệt không xác định tổn thương. Nhánh XGBoost dùng trích xuất đặc trưng ResNet50 ImageNet V2 và không sinh Grad-CAM.
- Lưu nháp trước khi rời trang. Khi hoàn tất, phiếu được khóa. In qua trình duyệt và chọn Save as PDF. Mục nghiên cứu có 4 ca minh họa nhị phân, các bảng 5-fold, holdout, số liệu 4 mức, lịch sử huấn luyện và tải CSV. Các báo cáo nghiên cứu tĩnh độc lập với dữ liệu mới của bác sĩ.
- Admin có thể quản lý tài khoản khác, thay đổi cấu hình mặc định, bật hoặc tắt quyền đọc danh sách bệnh nhân và xem nhật ký. Admin không được tải ảnh MRI qua API. Đổi tài khoản sẽ thu hồi các phiên cũ của tài khoản được sửa.

## Kiến trúc và chạy lại từ mã nguồn

React, TypeScript, Vite và Tailwind CSS cho phần quản lý và phòng đọc. Trang nghiên cứu dùng lại bảng điều khiển JS tĩnh trong public/reports.html. FastAPI phục vụ frontend đã build, xác thực và API. Python/PyTorch chạy trên CPU. PostgreSQL 19 chạy từ gói native Windows x64, port 55439. Không cần Docker.

Thư mục dự án ML mặc định là thư mục gốc repo, ngay phía trên hospital/. Đặt result2.zip ở gốc repo để chạy luồng OASIS trên ảnh mới. Thư viện ảnh mẫu và báo cáo đã lưu hoạt động độc lập với file này. Có thể đặt biến môi trường OASIS_DIR trỏ đến thư mục khác chứa đúng phiên bản pipeline/, src/, configs/ và result2.zip trước khi khởi động. Không gửi kèm ZIP trọng số. Chỉ dùng mã và trọng số từ nguồn tin cậy.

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
- Để đổi tên Admin chính (ID 1), sửa giá trị `ADMIN_NAME` trong `hospital/api.py`, lưu UTF-8 rồi chạy `Stop.bat` và `Start.bat`. Khi khởi động, máy chủ chỉ đồng bộ tên nếu tài khoản ID 1 vẫn là Admin. Tên các tài khoản khác được giữ nguyên. Giá trị này sẽ công khai nếu bạn đẩy mã lên GitHub.
- Đổi tên không sửa email, mật khẩu hay phiếu đã hoàn tất. Tệp private/tai-khoan.txt chỉ lưu thông tin khởi tạo và không phải cấu hình đăng nhập.

## Sàng lọc MRI não trước khi phân tích

Mỗi ảnh tải lên phải qua bộ lọc trong `mri_validator.py`. OpenCV kiểm tra độ lệch chuẩn mức xám (tối thiểu 5) và dải mức xám (tối thiểu 20). Ảnh được đệm vuông, đổi về 224×224, lặp kênh xám và chuẩn hóa ImageNet. MobileNetV3-Small đóng băng trích xuất 576 đặc trưng, chuẩn hóa L2 rồi phân loại bằng hồi quy logistic. Điểm quyết định là giá trị của hàm tuyến tính, không phải xác suất bệnh. Phiên bản v2 tăng trọng số CT đầu lên 4 lần trong hàm mất mát. Ngưỡng là trung điểm giữa điểm cao nhất của nhóm âm và điểm dương gần nhất phía trên trên tập validation.

Chọn các lát liên tiếp cùng chiều và cùng kích thước. Bộ lọc kiểm tra mã chuỗi nếu tên tệp theo mẫu OASIS, SHA-256 của pixel xám, độ nét bằng phương sai Laplacian chia cho phương sai ảnh (ngưỡng thử nghiệm 0,012) và tương quan ảnh thu nhỏ 64×64. Tương quan trên 0,9995 bị coi là gần trùng. Các lát phải tạo thành một nhóm liên thông với ngưỡng 0,85, không yêu cầu thứ tự tải lên. Đây là quy tắc thử nghiệm trên dữ liệu demo, có thể loại nhầm lát cách xa, khác góc hoặc quá giống nhau và bỏ sót ảnh trộn tương đồng. Không dùng kết quả này để xác nhận danh tính.

### Quyền và bản tạm

Danh sách bệnh nhân và thông tin hồ sơ do các bác sĩ dùng chung. Ca MRI, ảnh, báo cáo và số liệu ca chỉ hiển thị cho bác sĩ tạo ca. Khi bật xem danh sách, Admin nhận mã, tên, năm sinh và giới tính, không nhận ghi chú hoặc ảnh. Admin vẫn xem tổng số ca.

Thay đổi chưa lưu trong phòng đọc được giữ trong bộ nhớ của tab theo mã ca. Đóng tab, tải lại trang, đăng xuất hoặc hết phiên có thể xóa bản tạm. Dùng **Lưu nháp** để ghi vào PostgreSQL. Đổi bệnh nhân hoặc chọn tệp không hợp lệ sẽ xóa lựa chọn ảnh trước đó.

API dừng cả ca nếu có một ảnh không đạt (422) hoặc bộ lọc không hoạt động (503). Không lưu ca bị từ chối. Ca đạt có trường `result.screening` lưu phương pháp, phiên bản, số ảnh, điểm thấp nhất và ngưỡng. Các mẫu 4 mức dùng kết quả tính sẵn, không qua bước này. Không tự xác minh được danh tính bệnh nhân, chuỗi xung, cùng lần chụp, chất lượng lâm sàng hay sự phù hợp với OASIS. Bác sĩ vẫn cần kiểm tra đầu vào.

### Tái tạo trên máy mới

Đặt 3 thư mục OAS1_0003, OAS1_0028, OAS1_0034 trong `demo_mri` ở gốc repo. Nếu đã có `hospital/local-artifacts/mri_validator.pth` thì app dùng trực tiếp, không cần tải lại hay huấn luyện. Trọng số, ảnh và báo cáo cục bộ không nằm trong Git. Khi cần tái tạo, từ thư mục hospital chạy PowerShell với môi trường đã cài requirements.

```powershell
.\.venv\Scripts\python.exe ..\pipeline\fetch_validator_data.py
.\.venv\Scripts\python.exe ..\pipeline\train_validator.py
.\.venv\Scripts\python.exe test_mri_validator.py
```

Khởi động lại API sau khi thay trọng số. Bài kiểm thử tích hợp cần cả dữ liệu trên, result2.zip và cấu hình pipeline. Script đầu tải khoảng 200 MB, yêu cầu máy chủ hỗ trợ HTTP Range và phiên bản ZIP đúng kích thước. Nguồn là [Medical Modality Dataset của PrateekShetty2552](https://huggingface.co/datasets/PrateekShetty2552/Medical-Modality-Dataset) và [Imagenette 160 px](https://github.com/fastai/imagenette). Script huấn luyện dùng [MobileNetV3-Small của torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) với trọng số ImageNet. Xem điều kiện sử dụng của từng nguồn trước khi phân phối lại.

### Kết quả thử nghiệm cục bộ v2

Loại 16 ảnh trùng chính xác. Huấn luyện 1.310 ảnh, chọn ngưỡng −0,34665 trên 478 ảnh validation, kiểm thử trên 478 ảnh riêng. Ba ca OASIS được chia theo người, lần lượt 0003, 0028, 0034. Dữ liệu công khai còn lại chia theo ảnh trong từng nhóm do thiếu mã người bệnh. Có thể còn ảnh tương tự hoặc cùng bệnh nhân giữa các tập. Đặc trưng nguồn dữ liệu cũng có thể ảnh hưởng kết quả.

| Nhãn thật trên tập kiểm thử | Cho qua | Từ chối |
| --- | ---: | ---: |
| MRI não | 237 | 1 |
| Nhóm khác | 1 | 239 |

Cả 40 ảnh CT đầu đều bị chặn, còn một CT ngực lọt qua. Đã đánh giá lại trên cùng tập kiểm thử của v1 sau khi điều chỉnh mô hình, cần tập độc lập để xác minh khả năng tổng quát. Đây là kết quả phân loại từng ảnh trong tập thử nghiệm của bộ lọc, không dùng làm ước tính độ chính xác chẩn đoán hay hiệu quả trên cả ca. Chi tiết trong `local-artifacts/mri_validator.json`.

Khi PostgreSQL cục bộ đang chạy, kiểm thử quyền theo ca bằng `.\.venv\Scripts\python.exe -m unittest -v test_permissions test_mri_validator`. Bài thử quyền dùng bảng tạm và rollback. Với app đã build, Edge và Playwright có sẵn trong Node, chạy `node check_screening.cjs` để thử giao diện với API giả lập.

## Phòng đọc và phiếu kết quả MRI

- Mở ca có nhiều lát. Dùng phím ← → hoặc thanh trượt để chọn lát. Chọn **Song song** hoặc **Kéo so sánh** để đối chiếu MRI gốc với Grad-CAM hoặc Grad-CAM++. XGBoost chỉ hiển thị MRI gốc.
- Khi có trọng số Attention hợp lệ, chọn cột để xem ảnh, chọn một trong tối đa 5 ảnh có trọng số cao nhất hoặc đưa cả nhóm vào phiếu. Trọng số thể hiện cách mô hình gộp thông tin theo lát. Không suy ra vị trí tổn thương hoặc xác suất bệnh từ trọng số này.
- Chọn từ 1 đến 5 lát. Lát đầu tiên là ảnh chính, các lát khác in trong phụ lục theo thứ tự lựa chọn, tối đa 2 lát mỗi trang phụ lục. Dùng **Xem trước phiếu** để soát lại. **Lưu nháp** lưu cả nhận xét và danh sách lát vào PostgreSQL. Khi hoàn tất, phiếu bị khóa.
- API lưu vị trí lát từ 0 trong `studies.snapshot.slices`. Giao diện đánh số từ 1. Không yêu cầu thay đổi lược đồ. Phiếu cũ thiếu trường này giữ nguyên ảnh đầu tiên.
- Trong Báo cáo, QR ngoại tuyến mặc định chỉ chứa mã BN và MRI. Có thể bỏ QR hoặc chọn **Kèm kết quả AI** trước khi in. QR tóm tắt là văn bản đọc được bởi bất kỳ ai có mã, không bao gồm họ tên hay nhận xét. Tùy chọn này chỉ có hiệu lực cho lần mở phiếu hiện tại.
- In hoặc lưu PDF khổ A4 ở tỷ lệ 100%. Tắt đầu và chân trang của trình duyệt nếu không muốn in URL. Nhận xét dài tự chảy sang trang sau.
- Kiểm thử giao diện bằng `node check_reader.cjs` khi đã build và có Edge cùng Playwright. Các yêu cầu API được mô phỏng. Kiểm tra lưu, khóa và quyền truy cập ở PostgreSQL bằng `test_permissions.py`.

## Quản trị hệ thống

Tổng quan Admin cập nhật mỗi 15 giây khi tab đang mở. Biểu đồ 7 ngày tính theo ngày tiếp nhận trong PostgreSQL và trạng thái hiện tại, bao gồm ca mẫu. CPU, RAM và dung lượng đĩa đo trên máy chủ. Số ảnh trong cơ sở dữ liệu bao gồm cả bản đồ nhiệt. Thống kê sàng lọc và thời gian xử lý gần nhất (đọc, lọc, suy luận) tính từ lần khởi động API. Thống kê ca lấy từ PostgreSQL.

### Sao lưu và khôi phục

Chạy một tiến trình API trên localhost. Trong **Sao lưu và khôi phục**, chọn **Tạo bản sao ngay**. Hệ thống lưu bảng dữ liệu ứng dụng bằng PostgreSQL COPY dạng nhị phân và đóng gói ZIP. Giữ cả tệp .zip, .sig và backup.key tại private/backups. Đây là bản sao dữ liệu cho cùng phiên bản PostgreSQL và lược đồ, không phải bản sao cả ứng dụng. Phiên đăng nhập, mã nguồn, tệp cấu hình máy và trọng số không nằm trong bản sao.

- Bản sao chứa ảnh, hồ sơ, nhật ký, email và mật khẩu đã băm. Chữ ký HMAC dùng để phát hiện thay đổi. Nội dung không được mã hóa. Không đưa thư mục private lên Git. Giữ bản dự phòng và khóa ở nơi bảo mật ngoài ổ dự án để phòng hỏng đĩa.
- **Kiểm tra bản sao** xác minh chữ ký, thử nạp vào bảng tạm và đối chiếu số bản ghi. Bước này không thay đổi hồ sơ đang dùng.
- Khi thực sự cần phục hồi, dừng thao tác trên các tab khác. Nhập mã bản sao, mật khẩu Admin hiện tại và xác nhận. Hệ thống tự lưu bản dự phòng, thay dữ liệu trong giao dịch và hủy phiên đăng nhập. Sau đó dùng tài khoản trong bản đã khôi phục. Tệp tai-khoan.txt chỉ chứa thông tin khởi tạo và không tự đồng bộ theo bản sao. Lỗi trong khi nạp sẽ rollback.

## Dữ liệu MRI và chế độ bốn mức

Đăng nhập bác sĩ, chọn hồ sơ và vào **Phân tích MRI**. Chỉ sử dụng dữ liệu nghiên cứu đã loại bỏ thông tin cá nhân, kể cả chữ gắn trên pixel. App lưu lát cắt PNG xám đã chuyển đổi và mô tả nguồn tối giản, không lưu header DICOM/NIfTI gốc. Hệ thống không phải trình xem DICOM chẩn đoán, không đo đạc theo đơn vị vật lý.

- DICOM .dcm/.dicom hỗ trợ MR Image Storage một khung hình mỗi tệp, xám 8/16 bit không nén. Một chuỗi cần cùng mã lần chụp, chuỗi, định danh bệnh nhân và hệ tọa độ nếu có. Các tệp nhiều lát được xếp theo tọa độ không gian, kiểm tra hướng ngang và khoảng cách. Không hỗ trợ Enhanced MR, đa khung hoặc DICOM nén.
- NIfTI-1 .nii/.nii.gz hỗ trợ một thể tích 3D có sform/qform. Đổi trục theo RAS bằng hoán vị và lật, không đăng ký ảnh hoặc tái lấy mẫu. Lát đầu đánh số từ 1 sau đổi trục. Mặc định lấy tối đa 15 lát giữa cho OASIS hoặc 1 lát giữa cho bốn mức. Giới hạn 192 MiB sau giải nén. NIfTI không tự xác nhận nguồn là MRI.
- Giới hạn giao diện 99 MB, tối đa 128 lát được chọn, 24 triệu pixel. Với định dạng y khoa, mỗi lát được chuyển về 8 bit theo phân vị 0,5 và 99,5. Vẫn áp dụng bộ kiểm tra MRI. Dữ liệu khác miền huấn luyện có thể bị từ chối hoặc dự đoán sai.
- **Bốn mức · Một lát** sử dụng MobileNetV3-Small đóng băng và hồi quy logistic đa lớp trên [Falah/Alzheimer_MRI](https://huggingface.co/datasets/Falah/Alzheimer_MRI). Tách riêng với bốn mô hình OASIS và thư viện mẫu. Không có Attention hoặc Grad-CAM ở chế độ này. Các mức lần lượt là không sa sút, rất nhẹ, nhẹ, trung bình theo nhãn nguồn, không quy đổi sang CDR hay kết luận bệnh.
- Huấn luyện từ 5.120 ảnh, chọn C bằng macro-F1 trên 20% phần huấn luyện rồi huấn luyện lại trên toàn bộ phần này. Trên 1.280 ảnh kiểm thử, accuracy 71,25%, macro-F1 0,745. Bộ lọc hiện tại nhận 884 ảnh, trong đó 627 ảnh phân loại đúng. Đánh giá theo ảnh, chưa xác minh tính độc lập theo người bệnh. Không dùng các số này để đánh giá khả năng chẩn đoán.

Từ hospital, sau khi có bộ lọc v2, dùng các lệnh sau để tái tạo trên máy mới. Mô hình và dữ liệu Falah nằm tại local-artifacts/stage4, không theo Git. Sau khi đổi trọng số cần khởi động lại app.

~~~powershell
.\.venv\Scripts\python.exe ..\pipeline\train_stage4.py
.\.venv\Scripts\python.exe ..\pipeline\evaluate_stage4.py
.\.venv\Scripts\python.exe prepare_demo.py
~~~

Thư mục private/demo-formats có ba DICOM cùng chuỗi và một NIfTI tạo từ lát OASIS mẫu để kiểm tra chuyển định dạng. Bốn PNG lấy ảnh đầu tiên qua bộ lọc của mỗi nhãn trong tập test Falah. Tên ảnh ghi nhãn gốc, không phải dự đoán. Đây là dữ liệu demo, không dùng để đánh giá độc lập.

Với PostgreSQL cục bộ đang chạy, dùng **python -m unittest -v test_permissions test_mri_validator test_operations** trong môi trường dự án. **python check_operations.py** cần có Edge, Playwright cho Node và frontend đã build. Kiểm thử khôi phục tạo và xóa database tạm riêng. Không chạy check_operations.cjs trực tiếp.

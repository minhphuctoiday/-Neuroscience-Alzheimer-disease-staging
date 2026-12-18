# v1: split train/val/test một lần (holdout), seed 42

Kết quả đầu tiên của pipeline OASIS-1 trên dữ liệu thật, chạy trên Kaggle T4 (2026-12-18). Giữ lại làm mốc để so sánh.

- Code: git tag `v1-holdout-baseline` (commit chứa thư mục này).
- Split: `splits/oasis1_patients_seed42.csv`, md5 `3e5b72f0ab3cf5f373f74d170f7cd42b` (train 144 / val 36 / test 45 người).
- Cấu hình: `configs/oasis1.yaml` + `configs/kaggle.yaml`, không CLAHE, 16 lát mỗi bag.
- Có trong thư mục này: `evaluation/` (bảng so sánh, dự đoán từng bệnh nhân), `runs/` (config + lịch sử từng epoch), `memprobe.json`.
- **Không** có trong git: trọng số (`weights/oasis1/*.pt|.ubj`, 288 MB), heatmap, nằm trong `results.zip`. Hãy cất bản zip ở nơi khác (Drive...).

Kết quả test (45 người, 16 bệnh): AUC attn_mil 0,815; mean_mil 0,767; attention_ms 0,765; xgb 0,724; baseline chỉ dùng tuổi 0,720.
Khoảng tin cậy 95% rộng và chồng nhau; không mô hình nào hơn baseline tuổi có ý nghĩa thống kê.

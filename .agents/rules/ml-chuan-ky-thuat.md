---
trigger: glob
globs: "**/Du_an/**"
description: Chuẩn kỹ thuật ML của dự án (tránh rò rỉ dữ liệu, đánh giá trung thực, nhận xét kèm số)
---

# Chuẩn kỹ thuật ML của dự án (các lỗi bị trừ điểm theo tiêu chí chấm)

## Rò rỉ dữ liệu – lỗi nặng nhất
- Chia tập **trước** mọi biến đổi có học (fit). Scaler, imputer, chọn đặc trưng, PCA, oversampling: `fit` trên train, `transform` cho val/test.
- Từ Bài kiểm tra 2: tiền xử lý + mô hình gói trong `Pipeline`/`ColumnTransformer` để CV không rò rỉ. Còn rò rỉ đã bị nhắc ở BKT1 ⇒ tiêu chí liên quan tối đa 0,5.
- Tập kiểm tra 10.000 ảnh chỉ dùng **một lần** để đánh giá cuối. Chọn siêu tham số bằng CV trên train; dùng test để chọn ⇒ tiêu chí 5 và 7 của BKT3 tối đa 0,25.
- MNIST: dùng `src.data_loader.official_split` (60k/10k, test khác người viết); kiểm định `StratifiedKFold(5, shuffle=True, random_state=42)` trong train.

## Đánh giá trung thực
- Seed 42 ở mọi nơi (`np.random.seed`, `random_state`, khởi tạo trọng số, shuffle mini-batch).
- Báo cáo **trung bình ± độ lệch chuẩn** qua fold/lần chạy. Không chỉ báo lần chạy tốt nhất (không trung thực ⇒ tiêu chí 4 thi cuối = 0).
- Chỉ số thống nhất xuyên suốt: Accuracy (chính), Macro-F1 + F1 từng lớp, ma trận nhầm lẫn, Cross-Entropy theo epoch, thời gian huấn luyện.
- Luôn so với baseline: đoán lớp đa số (≈11,35 % test) và `LogisticRegression`. Bảng so sánh phải cùng dữ liệu, cùng cách chia, cùng chỉ số (khác điều kiện ⇒ tối đa 0,5).
- Cải tiến không tăng chỉ số vẫn được điểm nếu đúng phương pháp và giải thích được – không "chế" số cho đẹp.

## Biểu đồ và nhận xét
- Mỗi hình có số thứ tự, tiêu đề, nhãn trục, đơn vị; lưu vào `Du_an/experiments/` khi dùng cho báo cáo.
- Mỗi hình có **nhận xét cụ thể kèm số** rút ra từ kết quả vừa chạy. Quy trình: chạy → đọc output/hình → mới viết nhận xét. Không viết "phân bố đều", "kết quả tốt" chung chung (tối đa 0,5).
- Mỗi quyết định tiền xử lý/mô hình phải có lý do gắn với dữ liệu của nhóm, không chép mô tả chung.

## Viết cho sinh viên giải thích được
Điểm cá nhân [N] = MIN(điểm nhóm, mức hiểu). Ưu tiên mã ngắn, tuần tự, có chú thích tiếng Việt; tránh thủ thuật khó hiểu (metaclass, decorator phức tạp, vector hóa quá đà không chú thích). Mỗi phần mới viết xong, liệt kê 2–3 câu vấn đáp có thể bị hỏi.

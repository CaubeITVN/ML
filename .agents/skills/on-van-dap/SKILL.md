---
name: on-van-dap
description: Soạn bộ câu hỏi vấn đáp và bài thực hành tại chỗ (tiêu chí cá nhân [CN]) dựa trên chính mã nguồn và notebook của nhóm, kèm đáp án ngắn, rồi hỏi thử người dùng từng câu. Dùng khi người dùng nói "ôn vấn đáp", "chuẩn bị bảo vệ", "thầy sẽ hỏi gì", hoặc trước buổi chấm một mốc.
---

# Ôn vấn đáp và thực hành tại chỗ

Theo tiêu chí chấm: GV hỏi nhanh 2–3 tiêu chí [N] mỗi người (điểm = MIN(điểm nhóm, mức hiểu): 1,0 / 0,75 / 0,5 / 0,25), cộng các tiêu chí [CN] (giải thích + thao tác trực tiếp 10–15 phút). Hai người được hỏi **câu khác nhau**, mỗi người phải hiểu cả phần của người kia.

## Bước 1 – Thu thập
- Mốc cần ôn và người ôn (Lê Xuân Nhất / Nông Thị Hương); phân công trong `Du_an/BANG_PHAN_CONG.md`.
- Đọc notebook + `src/` của mốc đó; ghi lại các quyết định có số (vd: loại 67 điểm ảnh hằng số, chia 60k/10k, Accuracy + Macro-F1, baseline 11,35 %).

## Bước 2 – Bộ câu hỏi (viết ra chat, không tạo file trừ khi người dùng muốn; nếu tạo thì `Du_an/report/on_van_dap_BKT<n>.md`)
Nhóm câu, mỗi câu kèm **đáp án gợi ý 2–4 câu bằng lời của sinh viên** và chỗ minh chứng (ô notebook / hàm):
1. **"Vì sao"** – vì sao chọn cách chia, chỉ số, phương pháp xử lý (vd "Vì sao chia 255 mà không StandardScaler?").
2. **"Nếu … thì sao"** – phản biện (vd "Nếu fit VarianceThreshold trên cả 70.000 ảnh thì sai ở đâu?").
3. **Nguyên lý** – ý tưởng, hàm mục tiêu, vai trò siêu tham số của thuật toán đã dùng (không cần chứng minh đầy đủ).
4. **Đọc kết quả** – chỉ vào một bảng/hình, hỏi ý nghĩa con số.
5. **Thực hành tại chỗ** (3–5 bài, mỗi bài ≤ 15 phút) bám mẫu trong tiêu chí: thống kê lại một đặc trưng, vẽ một biểu đồ, đổi phương pháp xử lý, đổi siêu tham số, thêm chỉ số, thay thuật toán – ghi **ô nào cần sửa, sửa thế nào, kết quả mong đợi**.

Ưu tiên câu về phần người kia phụ trách (dễ bị hỏi, dễ hổng).

## Bước 3 – Hỏi thử
Hỏi từng câu một, chờ người dùng trả lời, rồi chấm theo thang 1,0/0,75/0,5/0,25 và chỉ ra ý thiếu. Không đưa đáp án trước khi người dùng trả lời. Cuối buổi: tóm tắt câu yếu nhất cần ôn lại.

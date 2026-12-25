---
name: kiem-tra-moc
description: Tự chấm sản phẩm hiện tại của dự án Học máy theo đúng 10 tiêu chí của một mốc (Bài kiểm tra 1, 2, 3 hoặc thi cuối) trong "Document/Tiêu chí chấm.md", chỉ ra tiêu chí nào có nguy cơ mất điểm và việc cần làm. Dùng khi bắt đầu hoặc trước khi nộp một mốc, hoặc khi người dùng hỏi "đủ điểm chưa", "còn thiếu gì", "làm bài kiểm tra số N".
---

# Tự chấm theo tiêu chí của một mốc

Đầu vào: số mốc (1, 2, 3 hoặc "cuối"). Không rõ thì suy từ ngày hiện tại (BKT1 tuần 4, BKT2 tuần 6, BKT3 tuần 8, thi tuần 9) hoặc hỏi.

## Bước 1 – Đọc đúng tiêu chí
Đọc phần của mốc trong `Document/Tiêu chí chấm.md`: 10 tiêu chí, "Yêu cầu cần đạt", "Minh chứng", và **"Hướng dẫn chấm và lưu ý"** (các mức trần 0,25/0,5). Đọc cả mục V (chấm cá nhân nhóm 2 người).

## Bước 2 – Tìm minh chứng
Với từng tiêu chí, tìm minh chứng thật trong `Du_an/` (notebook, `src/`, `experiments/`, README, `BANG_PHAN_CONG.md`). Đọc output notebook bằng `.agents/skills/chay-notebook/scripts/xem_ket_qua.py`. Không chấm theo trí nhớ hội thoại.

Tiêu chí [N] ở mốc sau thường kế thừa mốc trước: BKT2 dùng đúng chỉ số đã chọn ở BKT1; BKT3 so sánh trước–sau cùng điều kiện; thi cuối đòi đã sửa các tồn tại được nhận xét.

## Bước 3 – Bảng tự chấm
| # | Tiêu chí | Minh chứng (file:mục) | Mức dự kiến | Rủi ro / mức trần áp dụng | Việc cần làm |
|---|---|---|---|---|---|

Quy tắc:
- Chấm khắt khe như GV: thiếu nhận xét kèm số → 0,5; rò rỉ dữ liệu → trần theo hướng dẫn; chỉ Accuracy khi mất cân bằng → 0,5; mã phụ thuộc đường dẫn máy → 0,5.
- Tiêu chí [CN]: không chấm điểm, ghi "chuẩn bị vấn đáp" và liệt kê nội dung cần nắm (gợi ý skill `on-van-dap`).
- Kiểm tra minh chứng đóng góp (mục V.4): thiếu ⇒ mọi [N] tối đa 0,5 cho người thiếu.

## Bước 4 – Kế hoạch
Sắp xếp việc cần làm theo (điểm có thể mất) / (công sức), việc nặng điểm làm trước. Hỏi người dùng có muốn làm ngay không; nếu có, làm lần lượt và chạy lại bước 2 cho tiêu chí đã sửa.

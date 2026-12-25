---
trigger: glob
globs: "**/*.ipynb"
description: Quy ước notebook và cách thực thi
---

# Quy ước notebook

- Tên: `BKT<n>_<NoiDung>.ipynb` trong `Du_an/notebooks/` (vd `BKT2_HuanLuyen_DanhGia.ipynb`).
- Ô đầu: tiêu đề, đề tài, nhóm, **khai báo phạm vi dùng AI**, mục lục bám 10 tiêu chí của bài kiểm tra đó.
- Ô thiết lập: import, `sys.path.insert(0, str(Path.cwd().parent))`, `SEED = 42`, `EXP = Path.cwd().parent / "experiments"`. Không đường dẫn tuyệt đối.
- Logic dùng lại đặt trong `Du_an/src/` rồi import; notebook chỉ gọi hàm, vẽ, nhận xét.
- Mỗi mục có tiêu đề ghi rõ tiêu chí (vd "## 5. Huấn luyện và kiểm thử đúng phương pháp").
- Thường tạo/sửa notebook bằng script dựng (nbformat) ở scratchpad, rồi thực thi:
  `cd Du_an/notebooks && ../../.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute --inplace <file>.ipynb`
- Sau khi chạy, đọc kết quả bằng skill `chay-notebook` (script `xem_ket_qua.py`) và **đối chiếu từng nhận xét với số thật** trước khi bàn giao.
- Notebook nộp phải chạy được từ đầu đến cuối (Restart & Run All) và lưu kèm output.
- Ô chạy lâu (> 2 phút) in tiến độ; có cờ `QUICK = False` để giảng viên chạy thử nhanh khi cần.

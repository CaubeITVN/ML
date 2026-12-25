---
name: chay-notebook
description: Thực thi một notebook của dự án Học máy từ đầu đến cuối, đọc lại toàn bộ output và hình, rồi đối chiếu từng nhận xét trong notebook với số liệu thật. Dùng sau khi tạo/sửa notebook, trước khi bàn giao hoặc nộp, hoặc khi người dùng nói "chạy notebook", "kiểm tra notebook".
---
# Chạy và kiểm chứng notebook

Đầu vào: đường dẫn notebook (mặc định notebook mới sửa nhất trong `Du_an/notebooks/`).

## Bước 1 – Thực thi

```bash
cd D:/Tren_lop/ML/Du_an/notebooks && ../../.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute --inplace <ten>.ipynb
```

- Notebook nặng: thêm `--ExecutePreprocessor.timeout=1800` và chạy `run_in_background`.
- Lỗi khi chạy: đọc traceback, sửa nguyên nhân gốc (trong `src/` hoặc script dựng notebook), chạy lại. Không xóa ô lỗi để "qua".

## Bước 2 – Đọc kết quả

```bash
cd D:/Tren_lop/ML && .venv/Scripts/python.exe -I -X utf8 .agents/skills/chay-notebook/scripts/xem_ket_qua.py Du_an/notebooks/<ten>.ipynb <scratchpad>/hinh_<ten>
```

Hình xuất vào scratchpad (không vào dự án). Mở bằng `read_file` những hình có nhận xét định tính (hình dạng phân bố, cụm, ảnh mẫu).

## Bước 3 – Đối chiếu nhận xét

Với mỗi ô markdown có nhận xét/kết luận:

1. Mọi con số trong nhận xét phải khớp output (kể cả làm tròn, tên lớp, chiều tăng/giảm).
2. Mô tả hình phải đúng với hình thật (đọc ảnh, không đoán).
3. Sai lệch → sửa nhận xét theo số thật (không sửa số cho khớp nhận xét), chạy lại nếu cần.

## Bước 4 – Báo cáo ngắn

- Số ô, số hình, số ô lỗi (phải 0), thời gian chạy ước lượng.
- Danh sách nhận xét đã sửa (trước → sau).
- File dữ liệu/hình mà notebook ghi ra (xác nhận nằm trong `Du_an/`).

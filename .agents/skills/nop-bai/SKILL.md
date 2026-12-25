---
name: nop-bai
description: Kiểm tra lần cuối và đóng gói dự án Học máy thành "Nhom 04.zip" để nộp lên Google Classroom (Bài kiểm tra 1/2/3, thi cuối). Dùng khi người dùng nói "nộp bài", "đóng gói", "nén zip", "chuẩn bị nộp".
---

# Đóng gói nộp bài

Quy định của GV: tạo thư mục `Nhom 04`, chứa nội dung báo cáo, nén thành `Nhom 04.zip`, nộp qua nút "Thêm hoặc tạo" trên Classroom rồi "Đánh dấu là đã hoàn thành". Không nộp được sau hạn.

## Bước 1 – Kiểm tra trước khi nén (dừng lại báo người dùng nếu có lỗi)
1. Mọi notebook của mốc này chạy được, **0 ô lỗi**, có output: dùng skill `chay-notebook` (bước 2 là đủ nếu notebook vừa chạy).
2. `Du_an/BANG_PHAN_CONG.md`: không còn "(điền)". Nếu còn → nhắc người dùng tự điền nhật ký thật; **không tự điền thay**.
3. `Du_an/README.md`: có hướng dẫn chạy, khai báo AI, mô tả đúng file của mốc hiện tại (cập nhật danh sách nội dung nếu đã thêm notebook/mã mới).
4. Không có đường dẫn tuyệt đối trong mã/notebook: `Grep` mẫu `[A-Za-z]:\\\\|D:/` trong `Du_an/src` và `Du_an/notebooks`.
5. Đối chiếu nhanh tiêu chí của mốc bằng skill `kiem-tra-moc` nếu chưa làm.

## Bước 2 – Đóng gói
```powershell
& "D:\Tren_lop\ML\.agents\skills\nop-bai\scripts\dong_goi.ps1" -Nhom "04"
```
- Mặc định ghi ra `%USERPROFILE%\Downloads\Nhom 04.zip`; thư mục tạm ở `%TEMP%`, tự xóa sau khi nén.
- Bỏ qua: `mnist_prepared.npz` (notebook tự tạo lại), cache. Giữ `mnist_raw.npz` để GV chạy lại không cần mạng.
- Đọc phần `CẢNH BÁO` ở cuối output và báo lại người dùng.

## Bước 3 – Bàn giao
Báo: đường dẫn zip, dung lượng, danh sách file trong zip, cảnh báo còn lại, hạn nộp (xem `Document/Tiêu chí chấm.md` hoặc hỏi người dùng nếu chưa biết). Nhắc chuẩn bị phần vấn đáp cá nhân [CN] (gợi ý skill `on-van-dap`).

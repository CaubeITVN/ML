# DigitLab · Hướng dẫn sử dụng và trình diễn

## 1. Cách khởi chạy từ thư mục dự án

Mở PowerShell tại `D:\Tren_lop\ML` và chạy:

```powershell
& ".\.venv\Scripts\python.exe" -B -X utf8 ".\Du_an\src\web_demo.py" --port 8000
```

- Nếu trình duyệt chưa tự mở, truy cập **http://127.0.0.1:8000/**.
- Nếu cổng `8000` đang được dùng, đổi sang cổng trống khác (ví dụ `--port 8001`).
- Thêm `--no-open` nếu không muốn tự mở tab trình duyệt mới.
- Nhấn `Ctrl + C` tại cửa sổ PowerShell để dừng máy chủ.

*(Bản ứng dụng desktop Tkinter gốc `Du_an\src\demo.py --gui` vẫn được giữ nguyên làm phương án dự phòng offline.)*

## 2. Các tính năng và phím tắt

- **Vẽ chữ số trực tiếp:** kéo chuột trái hoặc thao tác cảm ứng trên bảng vẽ nền `#14172D` có lưới chấm tinh tế (lưới chấm vẽ bằng CSS nên không lọt vào ảnh đầu vào mô hình). Ví dụ `2026` được vẽ sẵn khi mở trang; nét vẽ đầu tiên sẽ tự động thay ví dụ.
- **Cỡ bút:** thanh trượt **`Cỡ bút`** (`12px` – `36px`, mặc định `23px`). Mỗi nét vẽ lưu độ dày riêng nên khi **Hoàn tác** sẽ giữ nguyên độ dày của các nét còn lại.
- **Hoàn tác:** xóa nét vẽ gần nhất và xóa kết quả cũ để tránh hiển thị nhầm.
- **Xóa bảng:** làm trống bảng vẽ, đặt lại kết quả dự đoán và biểu đồ Softmax.
- **Tải ảnh lên:** nhận dạng ảnh chữ số chụp ngoài (tự xoay hướng EXIF, trừ nền bóng đổ, ngưỡng Otsu và lọc đường kẻ mảnh). Nên dùng giấy trắng trơn, viết cách nhẹ từng chữ số.
- **Mẫu MNIST:** gọi `GET /api/random-test` lấy ngẫu nhiên 1 ảnh trong 10.000 mẫu kiểm thử kèm nhãn thật và tự động suy diễn.
- **Dự đoán / Phím tắt `Enter`:** chạy suy diễn khi đang ở trên trang (hoặc đang chọn thanh trượt cỡ bút).
- **Chọn chữ số đã tách:** bấm từng ô trong dãy **`Chữ số đã tách`** để đồng bộ khung bao nổi bật màu xanh ngọc, ảnh đầu vào `28×28` và biểu đồ xác suất Softmax 10 lớp.
- **Hướng dẫn:** bấm nút **`Hướng dẫn`** trên thanh đầu trang để mở hộp thoại giải thích nhanh (`Esc` hoặc nút **`Đã hiểu`** để đóng).

## 3. Kịch bản thuyết trình trong 1 phút

- **0–15 giây:** Dùng ví dụ `2026` hiển thị sẵn để giới thiệu kiến trúc `MLPNumPy [913 → 256 → 128 → 10]`, đặc trưng `pixel_sobel_913` và cách tách chữ số từ trái sang phải.
- **15–30 giây:** Vẽ trực tiếp một dãy số mới (chừa khoảng cách nhẹ giữa các số). Thử **Hoàn tác** 1 nét nếu sai, sau đó nhấn **`Enter`** hoặc **`Dự đoán`**.
- **30–45 giây:** Chọn lần lượt từng ô chữ số đã tách để minh họa ảnh đầu vào `28×28` đã căn trọng tâm `(14, 14)` và phân bố xác suất Softmax 10 lớp. Lưu ý phân biệt *độ tin cậy* của 1 dự đoán với *độ chính xác* trên toàn tập kiểm thử (`98,47 %`).
- **45–60 giây:** Bấm **`Mẫu MNIST`** để đối chiếu nhãn thật với dự đoán, hoặc bấm **`Tải ảnh lên`** để minh họa ảnh chụp giấy thực tế.

## 4. Cách khôi phục giao diện cũ

1. Dừng máy chủ đang chạy (`Ctrl + C`).
2. Sao chép đè bản sao lưu có dấu thời gian trước khi nâng cấp DigitLab về `Du_an\src\web_demo.py`:

```powershell
Copy-Item "D:\Tren_lop\ML\Document\DigitLab\Backup\web_demo_20261222_213546.py" "D:\Tren_lop\ML\Du_an\src\web_demo.py" -Force
```

*(Các bản sao lưu khác trong `Document\DigitLab\Backup\`: `web_demo.before_digitlab.py` và `demo.before_digitlab.py`.)*

3. Khởi động lại máy chủ và nhấn `F5` trên trình duyệt.

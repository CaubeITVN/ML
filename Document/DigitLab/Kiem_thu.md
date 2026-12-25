# DigitLab · Báo cáo kiểm thử thực tế

Ngày thực hiện: `22/12/2026`  
Môi trường: Windows, Python `.venv`, máy chủ cục bộ `http://127.0.0.1:8000/` (`Du_an\src\web_demo.py`), trình duyệt kiểm thử tự động và Google Chrome headless (CDP).

## 1. Bảo toàn mô hình, dữ liệu và API

| Kiểm tra | Kết quả mong đợi | Kết quả thực tế | Trạng thái | Ghi chú |
|---|---|---|---|---|
| Đối chiếu AST giữa bản sao lưu và bản mới | Chỉ thay docstring đầu tệp và hàm `_build_html_page` | Khớp hoàn toàn các nút AST ngoài `_build_html_page` và docstring | Đạt | Đối chiếu với `Backup\web_demo_20261222_213546.py` |
| API `/api/health` | Trả `ok: true`, kiến trúc và đặc trưng thật | `ok: true`, `layer_sizes: [913, 256, 128, 10]`, `feature_mode: "pixel_sobel_913"` | Đạt | HTTP `200 OK` |
| Không lỗi console/JS và API | 0 lỗi JS, không request lỗi | 0 lỗi console/JS; 12/12 lượt gọi `/api/*` trả `200 OK` | Đạt | — |

## 2. Kiểm thử chức năng tương tác trên trình duyệt

| Ca kiểm thử | Kết quả mong đợi | Kết quả thực tế | Trạng thái | Ghi chú |
|---|---|---|---|---|
| Mở trang & tự dự đoán ví dụ `2026` | Hiện logo DigitLab, `Mô hình sẵn sàng`, trả kết quả `2026`, 4 `.tile` | `#answer = 2026`, `#confidence = 100.0%`, `#time = 0.836 ms`, `#label = Ví dụ 2026`, 4 `.tile` (`2`, `0`, `2`, `6`, đều `100.0%`) | Đạt | Ví dụ vẽ bằng Path2D và gọi `/api/predict` thật |
| Hộp thoại `Hướng dẫn` | Bấm `#help` mở dialog tiếng Việt rõ ràng, bấm `Đã hiểu` để đóng | Mở `<dialog id="guide">` (`460×362.5px`), đóng gọn khi bấm `Đã hiểu` | Đạt | Không lỗi font hay cắt chữ |
| Chọn từng chữ số trong `2026` | Đồng bộ khung bao, ảnh `28×28`, tiêu đề vị trí và 10 thanh Softmax | Ô thứ 2 (`Số 0`) và ô thứ 4 (`Số 6`) cập nhật đồng bộ `#detail`, `#preview`, lớp `.best` trên `#bars` và khung `#overlay` | Đạt | — |
| Thanh trượt cỡ bút `#brush` | Đổi giá trị cập nhật nhãn `px` | `15` → `15px`; `26` → `26px` | Đạt | Mỗi nét lưu riêng độ dày |
| Vẽ 1 chữ số (`3`) + phím `Enter` | Nét đầu tiên thay ví dụ `2026`, `Enter` trả dự đoán đúng | Tự xóa ví dụ cũ, `#hint` ẩn, `#undo` bật; nhấn `Enter` trả `3` (`100.0%`, `0.629 ms`, 1 `.tile`) | Đạt | Đã bổ sung `user-select: none` và `e.preventDefault()` để tránh bôi đen trang khi kéo chuột vẽ |
| Vẽ nhiều số (`8 4`) + nét sai + `Hoàn tác` | `Hoàn tác` chỉ xóa nét sai cuối và xóa kết quả cũ; `Dự đoán` đọc `84` | Mất đúng nét cuối, giữ nguyên `8 4`, `#answer` về `—`; bấm `Dự đoán` ra `84` (`100.0%`, `0.858 ms`, 2 `.tile`) | Đạt | — |
| Bảng trống & bấm `Dự đoán` | Hiện nhắc nhở, không lỗi | `#msg = "Hãy viết chữ số hoặc chọn ảnh trước."`, `#answer = —`, 0 `.tile` | Đạt | — |
| Bấm `Mẫu MNIST` 2 lần | Hiển thị nhãn thật, Đúng/Sai, `28×28`, Softmax khớp | Lần 1: `Nhãn thật 3 · Đúng`, `3` (`100.0%`, `0.155 ms`); Lần 2: `Nhãn thật 1 · Đúng`, `1` (`100.0%`, `0.188 ms`) | Đạt | — |
| Upload ảnh nền sáng `paper_2026.png` | Tách đúng 4 số trên ảnh bóng đổ nghiêng, khung bao khớp khi đổi số | `#answer = 2026`, `100.0%`, `0.448 ms`, 4 `.tile`; chọn ô 2 và ô 3 thì khung xanh khớp chính xác | Đạt | — |
| Xóa bảng khi request đang chờ | Chặn kết quả cũ ghi đè sau khi xóa | Đã có cơ chế tăng `version++` và kiểm tra `ticket === version` trong JS | Chưa kiểm tra | Chưa giả lập độ trễ mạng để bấm xóa đúng giữa lúc request `POST` đang xử lý |
| Tương tác cảm ứng trên thiết bị di động thật | Vẽ mượt bằng ngón tay trên điện thoại | Dùng sự kiện `pointer*` và `touch-action: none` | Chưa kiểm tra | Chỉ kiểm tra hiển thị responsive qua giả lập CDP `390×844` |

## 3. Kiểm thử bố cục đa màn hình (Chrome CDP sau tinh chỉnh CSS)

| Độ phân giải | `innerW × innerH` | `scrollW × scrollH` | Tràn ngang | `#state` | `#answer` | Ảnh lưu | Trạng thái |
|---|---:|---:|:---:|---|---:|---|:---:|
| Desktop `1920×1080` | `1920 × 1080` | `1920 × 1080` | Không (`false`) | `Mô hình sẵn sàng` | `2026` | `Anh\desktop.png` | Đạt |
| Laptop `1366×768` | `1366 × 768` | `1366 × 768` | Không (`false`) | `Mô hình sẵn sàng` | `2026` | `Anh\laptop.png` | Đạt |
| Mobile `390×844` | `390 × 844` | `390 × 1215` | Không (`false`) | `Mô hình sẵn sàng` | `2026` | `Anh\mobile.png` | Đạt |

*(Lưu ý: Trên cả 3 ảnh đã kiểm tra trực tiếp bằng mắt, `widest = []`, không có phần tử nào vượt biên phải; toàn bộ nội dung chính trên `1366×768` nằm trọn trong một màn hình không cần cuộn.)*

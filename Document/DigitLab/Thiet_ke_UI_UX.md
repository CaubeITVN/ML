# DigitLab · Thiết kế UI/UX

## 1. Định hướng thẩm mỹ

Giao diện **DigitLab** được thiết kế theo phong cách **Modern AI Dashboard** tối giản, sáng rõ, hướng tới môi trường nghiên cứu khoa học và báo cáo tiểu luận cuối kỳ môn Học máy. Hệ thống hoạt động hoàn toàn **offline** (thuần Python stdlib + HTML/CSS/JavaScript, không phụ thuộc CDN hay framework bên ngoài) và không sử dụng emoji làm icon.

## 2. Hệ thống thiết kế (Design System)

| Thành phần | Giá trị áp dụng |
|---|---|
| Màu nền trang | `#F5F6FB` |
| Màu nhấn chính | `#6446E9` (hover `#5133CC`) |
| Màu chữ chính | `#191C37` (chữ phụ `#626B82`) |
| Nền bảng vẽ | `#14172D` kèm lưới chấm `radial-gradient` `20×20px` (chỉ hiển thị CSS, không lọt vào ảnh suy diễn) |
| Nền thẻ (Card) | `#FFFFFF`, viền `#E4E5EF`, bo góc `20px` (mobile `16px`), đổ bóng nhẹ `0 4px 14px #20204105` |
| Kiểu chữ | `"Segoe UI", Arial, sans-serif` (hỗ trợ đầy đủ tiếng Việt); số liệu và xác suất dùng `Consolas, monospace` |
| Icon & Minh họa | Bộ icon SVG nét mảnh (`stroke-width: 1.85`) đồng bộ; logo DigitLab SVG `36×36`; minh họa kiến trúc mạng neural SVG (`#net`) |
| Chuyển động | Hiệu ứng chuyển mượt cho nút (`0,15s`), thanh xác suất Softmax (`0,22s ease-out`), hỗ trợ `prefers-reduced-motion` |
| Khả năng truy cập | Hỗ trợ focus bàn phím (`focus-visible`), `aria-live="polite"`, `aria-pressed`, `role="status"`, hộp thoại `<dialog>` chuẩn |

## 3. Bố cục và luồng tương tác

- **Thanh đầu trang (Header):** Logo `DigitLab`, chỉ báo trạng thái mô hình thực tế gọi `GET /api/health` (chấm xanh `#15B388` khi sẵn sàng) và nút **`Hướng dẫn`** mở `<dialog id="guide">`.
- **Vùng tiêu đề (Hero):** Tiêu đề **`Nhận dạng chữ số viết tay`**, phụ đề `Học máy / MNIST · Mạng MLP với NumPy` và sơ đồ SVG kiến trúc mạng neural.
- **Lưới chính 2 cột (`1.43fr` / `1fr`, tương đương ~`59 %` / `41 %`, tối đa `1190px`):**
  - **Cột trái (Bảng vẽ & tách chữ số):** thanh trượt **`Cỡ bút`** (`12px`–`36px`, mặc định `23px`), **`Hoàn tác`**, **`Xóa bảng`**; bảng vẽ `840×350` kèm lớp `#overlay` vẽ khung bao đồng bộ (màu `#58EBD0` cho số đang chọn, `#AE9CFF` cho các số còn lại); 3 nút **`Tải ảnh lên`**, **`Mẫu MNIST`**, **`Dự đoán`**; thông báo trạng thái và dãy thẻ **`Chữ số đã tách`** có thể chọn từng số.
  - **Cột phải (Kết quả & xác suất):** khối kết quả dự đoán cỡ lớn (`#answer`), **`Độ tin cậy TB`**, **`Thời gian suy diễn`**, nhãn thật (khi dùng `Mẫu MNIST`) hoặc nhãn ví dụ, ảnh đầu vào đã tiền xử lý **`28×28`** và biểu đồ **10 thanh xác suất Softmax (`0–9`)** tô đậm tím `#6446E9` cho lớp cao nhất.
- **Chân trang (Footer):** Hiển thị động kiến trúc `913 → 256 → 128 → 10` và chế độ đặc trưng `pixel_sobel_913` trực tiếp từ mô hình đã nạp.

## 4. Đáp ứng đa màn hình (Responsive)

- **Desktop `1920×1080` (`Anh\desktop.png`):** căn giữa cân đối, đầy đủ 2 cột và SVG mạng neural.
- **Laptop `1366×768` (`Anh\laptop.png`):** thu gọn hợp lý khoảng cách dọc để toàn bộ bảng vẽ, 4 thẻ chữ số đã tách, 10 thanh Softmax và chân trang hiển thị trọn trong 1 màn hình không cần cuộn.
- **Tablet / hẹp (`≤ 940px`):** chuyển thành 1 cột (tối đa `710px`) và ẩn minh họa SVG mạng neural để ưu tiên không gian thao tác.
- **Mobile `390×844` (`Anh\mobile.png`):** thanh công cụ bảng vẽ tự xếp xuống hàng dưới tiêu đề; lưới nút 2+1 (`Dự đoán` chiếm toàn chiều ngang); không tràn ngang (`scrollWidth = 390px`).

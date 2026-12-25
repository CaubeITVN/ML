# DigitLab · Nhật ký thay đổi (Changelog)

## 22/12/2026 — Nâng cấp giao diện Web Demo sang DigitLab

### Sao lưu trước khi chỉnh sửa
- `Document\DigitLab\Backup\web_demo_20261222_213546.py` (bản ngay trước khi tích hợp AST).
- `Document\DigitLab\Backup\web_demo.before_digitlab.py` (bản dự phòng đầu phiên).
- `Document\DigitLab\Backup\demo.before_digitlab.py` (sao lưu `Du_an\src\demo.py`; tệp gốc không bị sửa trong đợt nâng cấp UI này).

### Nguồn tài liệu
- Sao chép từ `C:\Users\Admin\Documents\Codex\2026-12-22\new-chat\Document\DigitLab` vào `D:\Tren_lop\ML\Document\DigitLab` (`Prompt_Helium.md`, `Huong_dan.md`, `Thiet_ke\web_demo.py`).

### Thay đổi trong `Du_an\src\web_demo.py`
- Cập nhật docstring đầu tệp sang **DigitLab**.
- Dùng Python `ast` trích xuất và thay duy nhất hàm `_build_html_page` từ `Document\DigitLab\Thiet_ke\web_demo.py`.
- Bổ sung theo yêu cầu người dùng và kết quả kiểm thử thực tế:
  1. Thanh kéo **Cỡ bút** (`12px`–`36px`, mặc định `23px`) kèm `<output>` hiển thị `px`; mỗi nét lưu `{path, width}` riêng khi hoàn tác.
  2. Hiệu ứng chuyển động nhẹ cho nút và thanh Softmax, hỗ trợ `prefers-reduced-motion` và `focus-visible`.
  3. Đặt `height: 100%` cho lớp khung bao `#overlay`, thêm `user-select: none` cho `.board` và `e.preventDefault()` khi nhấn chuột lên canvas để tránh bôi đen văn bản lúc vẽ.
  4. Cho phép nhấn `Enter` để dự đoán cả khi focus đang nằm trên thanh trượt cỡ bút.
  5. Tinh chỉnh khoảng cách dọc để toàn bộ giao diện (gồm 4 thẻ chữ số, 10 thanh Softmax và chân trang) lọt gọn trong màn hình laptop `1366×768` (`scrollH = 768`).
  6. Sửa CSS responsive ở breakpoint `≤ 560px` (xếp gọn thanh công cụ bảng vẽ, header, lưới nút) để triệt tiêu tràn ngang ở `390×844` (`scrollW = 390`).

### Bảo toàn ML và dữ liệu
- **Không** sửa mô hình `MLPNumPy`, trọng số `best_mlp_model.npz`, dữ liệu `mnist_prepared.npz`, hàm tiền xử lý/phân đoạn (`_extract_foreground`, `_crop_to_mnist_28x28`, `_merge_broken_boxes`, `_segment_line_boxes`, `predict_image_payload`) hay các API (`/`, `/api/health`, `/api/random-test`, `/api/predict`).
- Đã kiểm chứng tự động bằng đối chiếu AST với bản sao lưu.

### Tài liệu và ảnh chụp bàn giao
- `Document\DigitLab\Prompt_Helium.md`
- `Document\DigitLab\Huong_dan.md`
- `Document\DigitLab\Kiem_thu.md`
- `Document\DigitLab\Thiet_ke_UI_UX.md`
- `Document\DigitLab\Changelog.md`
- `Document\DigitLab\Anh\desktop.png` (`1920×1080`)
- `Document\DigitLab\Anh\laptop.png` (`1366×768`)
- `Document\DigitLab\Anh\mobile.png` (`390×844`)

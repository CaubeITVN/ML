"""Chương trình Demo cuối kỳ: Suy diễn nhận dạng chữ số viết tay MNIST bằng mô hình MLPNumPy đã huấn luyện.

Hỗ trợ 3 chế độ sử dụng:
1. Mặc định (CLI): suy diễn trên mẫu ngẫu nhiên hoặc chỉ định từ tập Test MNIST và xuất ảnh minh họa.
2. Nạp ảnh ngoài (--image): tiền xử lý ảnh chữ số chụp/vẽ bên ngoài về chuẩn MNIST 28x28 rồi dự đoán.
3. Giao diện vẽ tay trực tiếp (--gui): vẽ chữ số bằng chuột hoặc mở ảnh từ máy, xem ảnh sau tiền xử lý
   và phân bố xác suất 10 lớp theo thời gian thực.
"""
import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageTk
from scipy import ndimage

SRC_DIR = Path(__file__).resolve().parent
DU_AN_DIR = SRC_DIR.parent
for p in (str(SRC_DIR), str(DU_AN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.bkt3_experiments import extract_sobel_pooled_features
from src.data_loader import reconstruct_image
from src.mlp_numpy import MLPNumPy

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def load_demo_assets() -> Tuple[MLPNumPy, np.ndarray, np.ndarray, np.ndarray, Path]:
    """Nạp mô hình MLPNumPy tốt nhất và tập Test + mask từ đĩa."""
    exp_dir = DU_AN_DIR / "experiments"
    model_path = exp_dir / "best_mlp_model.npz"
    data_path = DU_AN_DIR / "data" / "mnist_prepared.npz"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Chưa có mô hình đã lưu tại {model_path}. Hãy chạy 'python Du_an/src/bkt3_experiments.py' trước."
        )
    if not data_path.exists():
        raise FileNotFoundError(
            f"Chưa có dữ liệu tại {data_path}. Hãy chạy notebook BKT1 trước."
        )

    model = MLPNumPy.load_model(model_path)
    with np.load(data_path) as d:
        Xte = d["Xte"]
        yte = d["yte"]
        mask = d["mask"]
    return model, Xte, yte, mask, exp_dir


def apply_saved_feature_mode(X_717: np.ndarray, mask: np.ndarray, feature_mode: str, exp_dir: Path) -> np.ndarray:
    """Biến đổi dữ liệu đầu vào khớp đúng chế độ đặc trưng của mô hình đã lưu."""
    if feature_mode == "pixel_sobel_913":
        return extract_sobel_pooled_features(X_717, mask)
    tfm_path = exp_dir / "best_feature_transform.npz"
    if feature_mode in ("standard_717", "pca_150") and tfm_path.exists():
        with np.load(tfm_path, allow_pickle=False) as tfm:
            kind = str(tfm["kind"].item())
            if kind == "standard_717":
                return ((X_717 - tfm["mean"]) / tfm["scale"]).astype(np.float32)
            if kind == "pca_150":
                return np.dot(X_717 - tfm["mean"], tfm["components"].T).astype(np.float32)
    return X_717.astype(np.float32)


def _otsu_threshold(values: np.ndarray) -> float:
    """Tính ngưỡng nhị phân hóa Otsu (0..255) tối đa hóa phương sai giữa hai lớp."""
    hist, _ = np.histogram(np.clip(values, 0.0, 255.0), bins=256, range=(0.0, 256.0))
    total = hist.sum()
    if total == 0:
        return 0.0
    bins = np.arange(256, dtype=np.float64)
    w_bg = np.cumsum(hist)
    w_fg = total - w_bg
    valid = (w_bg > 0) & (w_fg > 0)
    if not np.any(valid):
        return 0.0
    sum_all = np.dot(bins, hist)
    sum_bg = np.cumsum(bins * hist)
    mean_bg = np.zeros(256, dtype=np.float64)
    mean_fg = np.zeros(256, dtype=np.float64)
    mean_bg[valid] = sum_bg[valid] / w_bg[valid]
    mean_fg[valid] = (sum_all - sum_bg[valid]) / w_fg[valid]
    between_var = w_bg * w_fg * (mean_bg - mean_fg) ** 2
    return float(np.argmax(between_var))


def _remove_small_components(mask_bin: np.ndarray) -> np.ndarray:
    """Loại bỏ các đốm nhiễu rời rạc quá nhỏ so với nét chữ chính (dùng 8-lân cận)."""
    labeled, num_feat = ndimage.label(mask_bin, structure=np.ones((3, 3), dtype=np.int8))
    if num_feat <= 1:
        return mask_bin
    sizes = np.bincount(labeled.ravel())[1:]
    min_area = max(4, int(round(0.02 * float(sizes.max()))))
    keep = np.zeros(num_feat + 1, dtype=bool)
    keep[1:] = sizes >= min_area
    return keep[labeled]


def _remove_paper_grid_lines(mask_bin: np.ndarray) -> np.ndarray:
    """Loại bỏ đường kẻ ngang/dọc mảnh của giấy vở (kể cả khi mờ dần do bóng đổ)."""
    h, w = mask_bin.shape
    lines = np.zeros_like(mask_bin, dtype=bool)
    has_h_grid = False
    if w >= 120:
        kw = max(25, int(0.18 * w))
        h_open = ndimage.binary_opening(ndimage.binary_closing(mask_bin, np.ones((1, 5), bool)), np.ones((1, kw), bool))
        h_thick = ndimage.binary_opening(mask_bin, np.ones((5, kw), bool))
        h_lines = h_open & ~ndimage.binary_dilation(h_thick, np.ones((5, 5), bool))
        has_h_grid = bool(np.any(h_lines))
        lines |= h_lines
    if h >= 120:
        kh = max(35, int(0.32 * h if has_h_grid else 0.60 * h))
        v_open = ndimage.binary_opening(ndimage.binary_closing(mask_bin, np.ones((5, 1), bool)), np.ones((kh, 1), bool))
        v_thick = ndimage.binary_opening(mask_bin, np.ones((kh, 5), bool))
        lines |= v_open & ~ndimage.binary_dilation(v_thick, np.ones((5, 5), bool))
    if not np.any(lines):
        return mask_bin
    cleaned = ndimage.binary_closing(mask_bin & (~lines), structure=np.ones((3, 3), dtype=bool))
    # Nếu là giấy có đường kẻ, loại thêm các đoạn kẻ mảnh <= 3 px còn sót lại
    labeled, num_feat = ndimage.label(cleaned, structure=np.ones((3, 3), dtype=np.int8))
    if num_feat > 1:
        sizes = np.bincount(labeled.ravel())[1:]
        max_area = float(sizes.max())
        keep = np.zeros(num_feat + 1, dtype=bool)
        for idx, sl in enumerate(ndimage.find_objects(labeled), start=1):
            if sl is None:
                continue
            bh = sl[0].stop - sl[0].start
            bw = sl[1].stop - sl[1].start
            area = float(sizes[idx - 1])
            if min(bh, bw) <= 3 and area < 0.2 * max_area:
                continue
            keep[idx] = area >= max(4.0, 0.02 * max_area)
        cleaned = keep[labeled]
    return cleaned


def _extract_foreground(gray: np.ndarray, auto_invert: bool) -> np.ndarray:
    """Tách nét chữ khỏi nền: hỗ trợ bảng vẽ nền đen, ảnh giấy bóng đổ, viền bàn tối và giấy kẻ dòng."""
    if not auto_invert:
        return np.where(gray > 20.0, gray, 0.0)

    h, w = gray.shape
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    border_med = float(np.median(border))
    # Dùng trung vị toàn ảnh để không bị đánh lừa khi quanh tờ giấy trắng là mặt bàn tối
    img_med = float(np.median(gray))

    if img_med > 127.0:
        # Giấy sáng chữ tối: trừ nền Gaussian mờ để khử bóng đổ/ánh sáng không đều
        sigma = max(12.0, max(h, w) / 10.0)
        bg = ndimage.gaussian_filter(gray, sigma=sigma, mode="nearest")
        fg = np.clip(bg - gray, 0.0, 255.0)
        # Bỏ phần mặt bàn tối bao quanh tờ giấy (nếu có)
        paper_level = float(np.percentile(gray, 80))
        if border_med < 0.55 * paper_level:
            paper_mask = ndimage.binary_fill_holes(gray >= 0.65 * paper_level)
            paper_mask = ndimage.binary_erosion(paper_mask, iterations=4, border_value=0)
            fg = np.where(paper_mask, fg, 0.0)
        is_paper = True
    else:
        # Nền tối chữ sáng: trừ nhẹ mức nền viền
        fg = np.clip(gray - border_med, 0.0, 255.0)
        is_paper = border_med > 5.0

    if float(fg.max()) < 15.0:
        return np.zeros_like(fg)

    if is_paper:
        thr = max(_otsu_threshold(fg), 15.0)
        mask_bin = fg >= thr
        if max(h, w) > 80:
            mask_bin = _remove_paper_grid_lines(mask_bin)
        if max(h, w) > 40:
            mask_bin = _remove_small_components(mask_bin)
        # Dùng thêm giá trị lấp nhẹ ở chỗ đóng hình thái xuyên qua kẻ ngang để không đứt nét
        fill_val = float(np.percentile(fg[fg >= thr], 75)) if np.any(fg >= thr) else thr
        out = np.where(fg >= thr, fg, 0.0)
        out = np.where(mask_bin & (out <= 0.0), fill_val, out)
        return np.where(mask_bin, out, 0.0)

    return np.where(fg > 12.0, fg, 0.0)


def preprocess_to_mnist_28x28(pil_img: Image.Image, auto_invert: bool = True) -> np.ndarray:
    """Tiền xử lý ảnh chữ số thực tế về đúng chuẩn MNIST (28x28, nền đen chữ trắng, căn giữa trọng tâm).

    Các bước thực hiện tương đồng quy trình chuẩn hóa tập MNIST gốc (LeCun et al., 1998):
    1. Chuyển ảnh sang thang xám [0, 255]; thu nhỏ ảnh chụp lớn về tối đa 512 px để xử lý nhanh.
    2. Tách nền: với ảnh giấy sáng, khử bóng đổ bằng nền Gaussian + ngưỡng Otsu + lọc đốm nhiễu nhỏ.
    3. Cắt khung bao nét chữ, kéo tương phản theo phân vị 95 và làm dày nhẹ nét mảnh (nếu ảnh ngoài).
    4. Co giãn giữ tỉ lệ sao cho cạnh lớn nhất bằng 20 px, đặt giữa khung 28x28 và căn trọng tâm (13.5, 13.5).
    5. Chuẩn hóa cường độ điểm ảnh về đoạn [0.0, 1.0].
    """
    pil_gray = pil_img.convert("L")
    if auto_invert and max(pil_gray.size) > 512:
        scale_in = 512.0 / float(max(pil_gray.size))
        new_size = (max(1, int(round(pil_gray.size[0] * scale_in))), max(1, int(round(pil_gray.size[1] * scale_in))))
        pil_gray = pil_gray.resize(new_size, Image.Resampling.LANCZOS)

    gray = np.asarray(pil_gray, dtype=np.float32)
    fg = _extract_foreground(gray, auto_invert=auto_invert)
    coords = np.argwhere(fg > 0.0)
    if coords.size == 0:
        return np.zeros((28, 28), dtype=np.float32)

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    cropped = fg[y0:y1, x0:x1].copy()

    # Kéo dãn tương phản theo phân vị 95 để tránh 1 điểm nhiễu sáng làm mờ nét chính
    nonzero = cropped[cropped > 0.0]
    ref_val = float(np.percentile(nonzero, 95)) if nonzero.size > 0 else 0.0
    if ref_val > 0.0:
        cropped = np.clip(cropped * (255.0 / ref_val), 0.0, 255.0)

    # Nếu là ảnh chụp ngoài nét bút mảnh (mật độ nét thấp), làm dày nhẹ trước khi thu nhỏ
    h, w = cropped.shape
    max_side = max(h, w)
    if auto_invert and max_side >= 60:
        ink_density = float(np.mean(cropped > 100.0))
        if ink_density < 0.13:
            k = max(3, min(7, int(round(max_side / 45.0))))
            if k % 2 == 0:
                k += 1
            pad = k // 2 + 1
            padded = np.pad(cropped, pad, mode="constant", constant_values=0.0)
            cropped = ndimage.maximum_filter(padded, size=k)
            h, w = cropped.shape
            max_side = max(h, w)

    # Co giãn giữ tỉ lệ sao cho cạnh lớn nhất = 20 px
    scale = 20.0 / float(max_side)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    resized = np.asarray(
        Image.fromarray(cropped.astype(np.uint8)).resize((new_w, new_h), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )

    # Đặt vào chính giữa khung 28x28
    canvas = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized

    # Căn giữa theo trọng tâm khối lượng (center of mass) về (14.0, 14.0) đúng chuẩn MNIST gốc
    if float(canvas.sum()) > 0.0:
        cy, cx = ndimage.center_of_mass(canvas)
        shift_y = 14.0 - cy
        shift_x = 14.0 - cx
        canvas = ndimage.shift(canvas, shift=(shift_y, shift_x), order=1, mode="constant", cval=0.0)

    return np.clip(canvas / 255.0, 0.0, 1.0).astype(np.float32)


def predict_single_28x28(
    img_28x28: np.ndarray,
    model: MLPNumPy,
    mask: np.ndarray,
    exp_dir: Path,
) -> Tuple[int, np.ndarray, float]:
    """Suy diễn 1 ảnh 28x28 (giá trị [0, 1]) bằng mô hình đã lưu.

    Trả về: (nhãn dự đoán, vector xác suất 10 lớp, thời gian suy diễn tính bằng ms).
    """
    x_717 = img_28x28.reshape(1, 784)[:, mask].astype(np.float32)
    x_feat = apply_saved_feature_mode(x_717, mask, model.feature_mode, exp_dir)
    t0 = time.perf_counter()
    probs = model.predict_proba(x_feat)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    pred = int(np.argmax(probs))
    return pred, probs, elapsed_ms


def run_image_demo(image_path: Path, show: bool = False) -> None:
    """Chạy suy diễn cho 1 ảnh chữ số viết tay từ bên ngoài."""
    if not image_path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp ảnh: {image_path}")

    model, _, _, mask, exp_dir = load_demo_assets()
    pil_img = Image.open(image_path)
    img_28 = preprocess_to_mnist_28x28(pil_img, auto_invert=True)
    pred, probs, elapsed_ms = predict_single_28x28(img_28, model, mask, exp_dir)

    top3 = np.argsort(probs)[::-1][:3]
    print("=" * 68)
    print(f" SUY DIỄN ẢNH NGOÀI - MLPNumPy {model.layer_sizes} ({model.feature_mode})")
    print("=" * 68)
    print(f"Tệp ảnh      : {image_path}")
    print(f"Dự đoán      : Chữ số {pred} (độ tin cậy {probs[pred] * 100:.2f}%)")
    print(f"Thời gian    : {elapsed_ms:.4f} ms")
    print("Top-3 lớp    :", ", ".join(f"{c} ({probs[c] * 100:.2f}%)" for c in top3))
    print("=" * 68)

    if show:
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.4))
        axes[0].imshow(pil_img.convert("L"), cmap="gray")
        axes[0].set_title("Ảnh gốc đầu vào")
        axes[0].axis("off")
        axes[1].imshow(img_28, cmap="gray_r", interpolation="nearest")
        axes[1].set_title(f"Chuẩn hóa 28x28\nĐoán: {pred} ({probs[pred] * 100:.1f}%)")
        axes[1].axis("off")
        plt.tight_layout()
        plt.show()


def launch_gui_demo() -> None:
    """Mở giao diện vẽ tay trực tiếp (Tkinter) để minh họa suy diễn thời gian thực."""
    import tkinter as tk
    from tkinter import filedialog, messagebox

    model, Xte, yte, mask, exp_dir = load_demo_assets()
    rng = np.random.default_rng()

    root = tk.Tk()
    root.title(f"Demo Nhận dạng Chữ số Viết tay – MLPNumPy {model.layer_sizes}")
    root.resizable(False, False)
    root.configure(bg="#f5f7fa")

    canvas_size = 280
    brush_radius = 10

    # Ảnh PIL đồng bộ với bảng vẽ Tkinter để lấy mảng pixel sạch không phụ thuộc hệ điều hành
    pil_canvas = Image.new("L", (canvas_size, canvas_size), color=0)
    draw_pil = ImageDraw.Draw(pil_canvas)
    state = {"last_x": None, "last_y": None, "true_label": None, "preview_photo": None}

    # --- Tiêu đề ---
    header = tk.Frame(root, bg="#1d3557", pady=10, padx=16)
    header.pack(fill="x")
    tk.Label(
        header,
        text="DEMO NHẬN DẠNG CHỮ SỐ VIẾT TAY (MNIST – MLP NumPy)",
        font=("Segoe UI", 13, "bold"),
        fg="white",
        bg="#1d3557",
    ).pack(anchor="w")
    tk.Label(
        header,
        text=f"Mô hình: MLPNumPy {model.layer_sizes} | Đặc trưng: {model.feature_mode} | Vẽ bằng chuột trái hoặc mở ảnh từ máy",
        font=("Segoe UI", 9),
        fg="#dbe7f5",
        bg="#1d3557",
    ).pack(anchor="w")

    # --- Nội dung chính (trái: bảng vẽ, phải: tiền xử lý + kết quả + xác suất 10 lớp) ---
    body = tk.Frame(root, bg="#f5f7fa", padx=16, pady=14)
    body.pack()

    left_col = tk.Frame(body, bg="#f5f7fa")
    left_col.grid(row=0, column=0, sticky="n", padx=(0, 18))

    tk.Label(
        left_col,
        text="Bảng vẽ chữ số (nền đen, nét trắng)",
        font=("Segoe UI", 10, "bold"),
        bg="#f5f7fa",
        fg="#1d3557",
    ).pack(anchor="w", pady=(0, 6))

    canvas = tk.Canvas(
        left_col,
        width=canvas_size,
        height=canvas_size,
        bg="black",
        cursor="crosshair",
        highlightthickness=2,
        highlightbackground="#457b9d",
    )
    canvas.pack()

    btn_frame = tk.Frame(left_col, bg="#f5f7fa", pady=10)
    btn_frame.pack(fill="x")

    right_col = tk.Frame(body, bg="#f5f7fa")
    right_col.grid(row=0, column=1, sticky="n")

    # Khối trên bên phải: ảnh 28x28 sau tiền xử lý + chữ số dự đoán
    top_right = tk.Frame(right_col, bg="#f5f7fa")
    top_right.pack(fill="x", pady=(0, 10))

    preview_box = tk.Frame(top_right, bg="white", bd=1, relief="solid", padx=8, pady=6)
    preview_box.pack(side="left", padx=(0, 12))
    tk.Label(
        preview_box,
        text="Đầu vào 28×28\n(đã căn giữa)",
        font=("Segoe UI", 9, "bold"),
        bg="white",
        fg="#333333",
    ).pack()
    preview_label = tk.Label(preview_box, bg="black", width=112, height=112)
    preview_label.pack(pady=(4, 0))

    result_box = tk.Frame(top_right, bg="white", bd=1, relief="solid", padx=14, pady=8, width=215, height=158)
    result_box.pack(side="left", fill="both", expand=True)
    result_box.pack_propagate(False)
    tk.Label(
        result_box,
        text="KẾT QUẢ DỰ ĐOÁN",
        font=("Segoe UI", 9, "bold"),
        bg="white",
        fg="#457b9d",
    ).pack()
    pred_digit_var = tk.StringVar(value="–")
    pred_info_var = tk.StringVar(value="Hãy vẽ một chữ số (0–9)")
    pred_time_var = tk.StringVar(value="")

    tk.Label(
        result_box,
        textvariable=pred_digit_var,
        font=("Segoe UI", 46, "bold"),
        bg="white",
        fg="#1b7f4b",
    ).pack()
    tk.Label(
        result_box,
        textvariable=pred_info_var,
        font=("Segoe UI", 9, "bold"),
        bg="white",
        fg="#222222",
    ).pack()
    tk.Label(
        result_box,
        textvariable=pred_time_var,
        font=("Segoe UI", 9),
        bg="white",
        fg="#666666",
    ).pack()

    # Khối dưới bên phải: biểu đồ thanh xác suất 10 lớp
    prob_box = tk.Frame(right_col, bg="white", bd=1, relief="solid", padx=10, pady=8)
    prob_box.pack(fill="x")
    tk.Label(
        prob_box,
        text="Xác suất Softmax theo 10 lớp (0–9)",
        font=("Segoe UI", 10, "bold"),
        bg="white",
        fg="#1d3557",
    ).pack(anchor="w", pady=(0, 6))

    bar_width = 210
    bar_canvases = []
    bar_pct_vars = []
    for digit in range(10):
        row = tk.Frame(prob_box, bg="white")
        row.pack(fill="x", pady=1)
        tk.Label(row, text=f"{digit}", width=2, font=("Consolas", 10, "bold"), bg="white").pack(side="left")
        bc = tk.Canvas(row, width=bar_width, height=13, bg="#edf2f7", highlightthickness=0)
        bc.pack(side="left", padx=6)
        pv = tk.StringVar(value="  0.0%")
        tk.Label(row, textvariable=pv, width=7, anchor="e", font=("Consolas", 9), bg="white").pack(side="left")
        bar_canvases.append(bc)
        bar_pct_vars.append(pv)

    def update_preview(img_28: np.ndarray) -> None:
        img_u8 = (np.clip(img_28, 0.0, 1.0) * 255.0).astype(np.uint8)
        pil_preview = Image.fromarray(img_u8, mode="L").resize((112, 112), Image.Resampling.NEAREST)
        photo = ImageTk.PhotoImage(pil_preview)
        state["preview_photo"] = photo
        preview_label.configure(image=photo)

    def update_bars(probs: np.ndarray, top_digit: int) -> None:
        for d in range(10):
            bc = bar_canvases[d]
            bc.delete("all")
            p = float(probs[d])
            fill_w = int(round(p * bar_width))
            color = "#1b7f4b" if d == top_digit else "#457b9d"
            if fill_w > 0:
                bc.create_rectangle(0, 0, fill_w, 13, fill=color, outline="")
            bar_pct_vars[d].set(f"{p * 100:5.1f}%")

    def run_predict_on_28x28(img_28: np.ndarray, true_label: Optional[int] = None) -> None:
        update_preview(img_28)
        if float(img_28.max()) <= 0.0:
            pred_digit_var.set("–")
            pred_info_var.set("Bảng đang trống")
            pred_time_var.set("")
            update_bars(np.zeros(10, dtype=np.float32), -1)
            return
        pred, probs, elapsed_ms = predict_single_28x28(img_28, model, mask, exp_dir)
        pred_digit_var.set(str(pred))
        if true_label is not None:
            status = "ĐÚNG" if pred == true_label else "SAI"
            pred_info_var.set(f"Tin cậy: {probs[pred] * 100:.1f}% | Thật: {true_label} ({status})")
        else:
            pred_info_var.set(f"Độ tin cậy: {probs[pred] * 100:.2f}%")
        pred_time_var.set(f"Thời gian suy diễn: {elapsed_ms:.3f} ms")
        update_bars(probs, pred)

    def predict_canvas() -> None:
        img_28 = preprocess_to_mnist_28x28(pil_canvas, auto_invert=False)
        run_predict_on_28x28(img_28, true_label=state["true_label"])

    def clear_canvas() -> None:
        canvas.delete("all")
        draw_pil.rectangle([0, 0, canvas_size, canvas_size], fill=0)
        state["last_x"] = None
        state["last_y"] = None
        state["true_label"] = None
        update_preview(np.zeros((28, 28), dtype=np.float32))
        pred_digit_var.set("–")
        pred_info_var.set("Hãy vẽ một chữ số (0–9)")
        pred_time_var.set("")
        update_bars(np.zeros(10, dtype=np.float32), -1)

    def paint_stroke(event) -> None:
        x, y = event.x, event.y
        state["true_label"] = None
        r = brush_radius
        if state["last_x"] is not None:
            lx, ly = state["last_x"], state["last_y"]
            canvas.create_line(lx, ly, x, y, fill="white", width=r * 2, capstyle=tk.ROUND, smooth=True)
            draw_pil.line([lx, ly, x, y], fill=255, width=r * 2)
        canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
        draw_pil.ellipse([x - r, y - r, x + r, y + r], fill=255)
        state["last_x"], state["last_y"] = x, y

    def on_release(_event) -> None:
        state["last_x"] = None
        state["last_y"] = None
        predict_canvas()

    def open_external_image() -> None:
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh chữ số viết tay",
            filetypes=[("Ảnh", "*.png;*.jpg;*.jpeg;*.bmp;*.webp"), ("Tất cả tệp", "*.*")],
        )
        if not file_path:
            return
        try:
            ext_img = Image.open(file_path)
            img_28 = preprocess_to_mnist_28x28(ext_img, auto_invert=True)
            # Hiển thị lại ảnh đã chuẩn hóa lên bảng vẽ để dễ quan sát
            clear_canvas()
            disp = Image.fromarray((img_28 * 255).astype(np.uint8), mode="L").resize(
                (canvas_size, canvas_size), Image.Resampling.NEAREST
            )
            pil_canvas.paste(disp)
            photo_big = ImageTk.PhotoImage(disp)
            state["canvas_photo"] = photo_big
            canvas.create_image(0, 0, anchor="nw", image=photo_big)
            run_predict_on_28x28(img_28, true_label=None)
        except Exception as exc:
            messagebox.showerror("Lỗi mở ảnh", f"Không thể đọc ảnh:\n{exc}")

    def load_random_test_sample() -> None:
        idx = int(rng.integers(0, len(Xte)))
        img_28 = reconstruct_image(Xte[idx : idx + 1], mask)[0]
        true_lbl = int(yte[idx])
        clear_canvas()
        state["true_label"] = true_lbl
        disp = Image.fromarray((img_28 * 255).astype(np.uint8), mode="L").resize(
            (canvas_size, canvas_size), Image.Resampling.NEAREST
        )
        pil_canvas.paste(disp)
        photo_big = ImageTk.PhotoImage(disp)
        state["canvas_photo"] = photo_big
        canvas.create_image(0, 0, anchor="nw", image=photo_big)
        run_predict_on_28x28(img_28, true_label=true_lbl)

    canvas.bind("<Button-1>", paint_stroke)
    canvas.bind("<B1-Motion>", paint_stroke)
    canvas.bind("<ButtonRelease-1>", on_release)

    tk.Button(
        btn_frame, text="Dự đoán", command=predict_canvas,
        bg="#1b7f4b", fg="white", font=("Segoe UI", 9, "bold"), padx=10, pady=5, relief="flat",
    ).grid(row=0, column=0, padx=(0, 6), pady=3, sticky="ew")
    tk.Button(
        btn_frame, text="Xóa bảng", command=clear_canvas,
        bg="#c1121f", fg="white", font=("Segoe UI", 9, "bold"), padx=10, pady=5, relief="flat",
    ).grid(row=0, column=1, padx=(0, 0), pady=3, sticky="ew")
    tk.Button(
        btn_frame, text="Mở ảnh ngoài...", command=open_external_image,
        bg="#457b9d", fg="white", font=("Segoe UI", 9), padx=10, pady=5, relief="flat",
    ).grid(row=1, column=0, padx=(0, 6), pady=3, sticky="ew")
    tk.Button(
        btn_frame, text="Mẫu Test ngẫu nhiên", command=load_random_test_sample,
        bg="#1d3557", fg="white", font=("Segoe UI", 9), padx=10, pady=5, relief="flat",
    ).grid(row=1, column=1, padx=(0, 0), pady=3, sticky="ew")
    btn_frame.columnconfigure(0, weight=1)
    btn_frame.columnconfigure(1, weight=1)

    clear_canvas()
    root.mainloop()


def run_demo(
    n_samples: int = 12,
    seed: int = 42,
    indices: Optional[List[int]] = None,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Chạy suy diễn trực tiếp trên mẫu tập kiểm tra, in bảng kết quả và xuất hình minh họa."""
    model, Xte, yte, mask, exp_dir = load_demo_assets()

    if indices:
        chosen_idx = np.asarray(indices, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        chosen_idx = rng.choice(len(Xte), size=min(n_samples, len(Xte)), replace=False)

    X_sel_raw = Xte[chosen_idx]
    y_sel = yte[chosen_idx]
    X_sel_feat = apply_saved_feature_mode(X_sel_raw, mask, model.feature_mode, exp_dir)

    t0 = time.perf_counter()
    probs = model.predict_proba(X_sel_feat)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    preds = np.argmax(probs, axis=1)

    print("=" * 82)
    print(f" DEMO NHẬN DẠNG CHỮ SỐ MNIST - MLPNumPy {model.layer_sizes} ({model.feature_mode})")
    print("=" * 82)
    print(f"{'STT':<4} | {'Chỉ số':<7} | {'Nhãn thật':<10} | {'Dự đoán':<8} | {'Tin cậy':<9} | {'Top-2':<16} | {'Kết quả':<7}")
    print("-" * 82)

    correct_cnt = 0
    for i, idx in enumerate(chosen_idx):
        p_vec = probs[i]
        top2 = np.argsort(p_vec)[::-1][:2]
        top2_str = f"{top2[0]}({p_vec[top2[0]]*100:.1f}%), {top2[1]}({p_vec[top2[1]]*100:.1f}%)"
        is_ok = int(preds[i] == y_sel[i])
        correct_cnt += is_ok
        status = "ĐÚNG" if is_ok else "SAI"
        print(
            f"{i+1:<4} | {int(idx):<7} | {int(y_sel[i]):<10} | {int(preds[i]):<8} | "
            f"{p_vec[preds[i]]*100:6.2f}%  | {top2_str:<16} | {status:<7}"
        )

    print("-" * 82)
    print(
        f"Độ chính xác trên {len(chosen_idx)} mẫu: {correct_cnt}/{len(chosen_idx)} "
        f"({correct_cnt/len(chosen_idx)*100:.2f}%) | Độ trễ trung bình: {elapsed_ms/len(chosen_idx):.4f} ms/ảnh"
    )

    # Vẽ lưới ảnh minh họa kết quả suy diễn
    imgs = reconstruct_image(X_sel_raw, mask)
    cols = min(4, len(chosen_idx))
    rows = int(np.ceil(len(chosen_idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 3.2 * rows))
    axes = np.atleast_1d(axes).ravel()

    for i, idx in enumerate(chosen_idx):
        ok = preds[i] == y_sel[i]
        color = "#1b7f4b" if ok else "#c1121f"
        conf = probs[i, preds[i]] * 100
        axes[i].imshow(imgs[i], cmap="gray_r", interpolation="nearest")
        axes[i].set_title(
            f"Mẫu #{int(idx)}\nThật: {int(y_sel[i])} | Đoán: {int(preds[i])} ({conf:.1f}%)",
            fontsize=9.5,
            fontweight="bold",
            color=color,
        )
        axes[i].axis("off")

    for j in range(len(chosen_idx), len(axes)):
        axes[j].axis("off")

    fig.suptitle(
        f"Minh họa suy diễn MLPNumPy {model.layer_sizes} ({correct_cnt}/{len(chosen_idx)} đúng)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    out_img = save_path if save_path else (exp_dir / "demo_predictions.png")
    out_img.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_img, dpi=220, bbox_inches="tight")
    print(f"[ĐÃ XUẤT ẢNH MINH HỌA]: {out_img}")

    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Demo suy diễn MNIST bằng MLPNumPy đã lưu.")
    parser.add_argument("--gui", action="store_true", help="Mở giao diện vẽ tay trực tiếp (Tkinter).")
    parser.add_argument("--image", type=str, default=None, help="Đường dẫn ảnh chữ số viết tay bên ngoài để dự đoán.")
    parser.add_argument("--n", type=int, default=12, help="Số ảnh ngẫu nhiên lấy từ Test Set.")
    parser.add_argument("--seed", type=int, default=42, help="Seed chọn mẫu ngẫu nhiên.")
    parser.add_argument("--indices", type=int, nargs="*", default=None, help="Danh sách chỉ số ảnh cụ thể trong Test Set.")
    parser.add_argument("--save", type=str, default=None, help="Đường dẫn lưu ảnh minh họa.")
    parser.add_argument("--show", action="store_true", help="Hiển thị cửa sổ đồ thị trực tiếp.")
    args = parser.parse_args()

    if args.gui:
        launch_gui_demo()
    elif args.image:
        run_image_demo(Path(args.image), show=args.show)
    else:
        run_demo(
            n_samples=args.n,
            seed=args.seed,
            indices=args.indices,
            save_path=Path(args.save) if args.save else None,
            show=args.show,
        )

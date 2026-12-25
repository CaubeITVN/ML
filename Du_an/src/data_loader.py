"""Tải, chuẩn bị và chia tập dữ liệu MNIST (dùng chung cho các bài kiểm tra)."""
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CACHE = DATA_DIR / "mnist_raw.npz"
N_TRAIN_OFFICIAL = 60_000  # 60.000 ảnh đầu của mnist_784 là tập huấn luyện chính thức


def load_raw():
    """Trả về (X uint8 [70000, 784], y uint8 [70000]); lần đầu tải từ OpenML rồi lưu cache."""
    if CACHE.exists():
        with np.load(CACHE) as d:  # with ... để file .npz được đóng ngay sau khi đọc
            return d["X"], d["y"]
    from sklearn.datasets import fetch_openml

    X, y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True)
    X, y = X.astype(np.uint8), y.astype(np.uint8)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, X=X, y=y)
    return X, y


def official_split(X, y):
    """Chia theo chuẩn MNIST: 60.000 ảnh huấn luyện / 10.000 ảnh kiểm tra (khác người viết)."""
    n = N_TRAIN_OFFICIAL
    return X[:n], X[n:], y[:n], y[n:]


def one_hot(y, n_classes=10):
    out = np.zeros((len(y), n_classes), dtype=np.float32)
    out[np.arange(len(y)), y] = 1.0
    return out


def reconstruct_image(X_reduced, mask, fill_value=0.0):
    """Khôi phục ảnh 28×28 từ vector đã bỏ điểm ảnh hằng số.

    X_reduced: (n_kept,) hoặc (m, n_kept) – ví dụ 717 cột sau VarianceThreshold.
    mask: (784,) bool – vt.get_support(), True = điểm ảnh được giữ.
    Trả về (28, 28) hoặc (m, 28, 28); các điểm ảnh bị loại điền fill_value (nền = 0).
    """
    X_reduced = np.asarray(X_reduced)
    mask = np.asarray(mask, dtype=bool)
    full = np.full(X_reduced.shape[:-1] + (mask.size,), fill_value, dtype=X_reduced.dtype)
    full[..., mask] = X_reduced  # đặt từng giá trị về đúng vị trí cột gốc
    return full.reshape(X_reduced.shape[:-1] + (28, 28))

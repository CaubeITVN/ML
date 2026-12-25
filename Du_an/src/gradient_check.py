"""Kiểm tra Gradient (Gradient Checking) bằng phương pháp sai phân trung tâm hữu hạn.

Công thức sai phân trung tâm:
    dJ/d_theta_i ≈ [ J(theta_i + eps) - J(theta_i - eps) ] / (2 * eps)

Sai số tương đối:
    relative_error = || g_num - g_ana ||_2 / ( || g_num ||_2 + || g_ana ||_2 )

Yêu cầu theo tiêu chuẩn kỹ thuật (Tiêu chí chấm BKT2 & rules/mlp-numpy.md):
- Sử dụng float64 để tránh sai số làm tròn số học.
- eps = 1e-7.
- Kiểm tra trên mạng nơ-ron thử nghiệm nhỏ (ví dụ: m=5 mẫu, n_in=10, n_hidden=6, n_out=3).
- Sai số tương đối bắt buộc < 1e-7 trên cả hai trường hợp: tắt L2 (l2_lambda=0) và bật L2 (l2_lambda=0.1).
"""
import sys
from typing import Dict, Tuple

import numpy as np

from pathlib import Path

# Thêm đường dẫn src và Du_an vào sys.path để chạy được từ mọi vị trí
SRC_DIR = Path(__file__).resolve().parent
DU_AN_DIR = SRC_DIR.parent
for p in (str(SRC_DIR), str(DU_AN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from src.mlp_numpy import MLPNumPy
except ImportError:
    from mlp_numpy import MLPNumPy


def check_gradient(
    mlp: MLPNumPy,
    X: np.ndarray,
    Y_onehot: np.ndarray,
    eps: float = 1e-7,
    tolerance: float = 1e-7,
    verbose: bool = True,
) -> Tuple[bool, float, Dict[str, float]]:
    """Thực hiện kiểm tra sai phân số học trên toàn bộ tham số của mô hình MLPNumPy.

    Parameters:
    -----------
    mlp : MLPNumPy
        Mô hình MLP khởi tạo với dtype=np.float64.
    X : np.ndarray, shape (m, n_in)
        Dữ liệu đầu vào thử nghiệm.
    Y_onehot : np.ndarray, shape (m, n_out)
        Nhãn one-hot thử nghiệm.
    eps : float, default=1e-7
        Bước vi phân sai phân trung tâm.
    tolerance : float, default=1e-7
        Ngưỡng sai số tương đối tối đa cho phép để kết luận PASS.
    verbose : bool, default=True
        In bảng chi tiết kết quả từng tham số.

    Returns:
    --------
    passed : bool
        True nếu sai số tổng thể < tolerance.
    overall_rel_error : float
        Sai số tương đối trên toàn bộ vector tham số theta.
    layer_errors : Dict[str, float]
        Bảng chi tiết sai số tương đối cho từng ma trận W_l và vector b_l.
    """
    assert mlp.dtype == np.float64, "Gradient check bắt buộc phải chạy trên kiểu dữ liệu float64!"
    X = np.asarray(X, dtype=np.float64)
    Y_onehot = np.asarray(Y_onehot, dtype=np.float64)

    # 1. Tính đạo hàm giải tích (Analytical Gradient) bằng Backpropagation
    A_out, cache = mlp.forward(X)
    dW_list, db_list = mlp.backward(Y_onehot, cache)

    # Gộp tất cả đạo hàm giải tích thành vector 1D
    ana_grad_parts = []
    for dW in dW_list:
        ana_grad_parts.append(dW.ravel())
    for db in db_list:
        ana_grad_parts.append(db.ravel())
    g_ana = np.concatenate(ana_grad_parts)

    # 2. Tính đạo hàm số học (Numerical Gradient) bằng sai phân trung tâm
    theta = mlp.get_params_vector()
    g_num = np.zeros_like(theta)

    for i in range(len(theta)):
        theta_plus = np.copy(theta)
        theta_plus[i] += eps
        mlp.set_params_vector(theta_plus)
        loss_plus = mlp.compute_loss(mlp.forward(X)[0], Y_onehot)

        theta_minus = np.copy(theta)
        theta_minus[i] -= eps
        mlp.set_params_vector(theta_minus)
        loss_minus = mlp.compute_loss(mlp.forward(X)[0], Y_onehot)

        g_num[i] = (loss_plus - loss_minus) / (2.0 * eps)

    # Khôi phục lại trọng số gốc cho mô hình
    mlp.set_params_vector(theta)

    # 3. Tính sai số tương đối tổng thể
    numerator = np.linalg.norm(g_num - g_ana)
    denominator = np.linalg.norm(g_num) + np.linalg.norm(g_ana)
    overall_rel_error = float(numerator / max(denominator, 1e-12))
    passed = overall_rel_error < tolerance

    # 4. Tính sai số cho từng tầng ma trận W và b
    layer_errors: Dict[str, float] = {}
    idx = 0
    L = len(mlp.weights)

    if verbose:
        print("\n" + "=" * 76)
        print(f" BẢNG KIỂM TRA GRADIENT (eps={eps:g}, L2_lambda={mlp.l2_lambda})")
        print("=" * 76)
        print(f"{'Tham số':<10} | {'Shape':<14} | {'||g_ana||':<12} | {'||g_num||':<12} | {'Sai số tương đối':<16} | {'Kết quả':<6}")
        print("-" * 76)

    for l in range(L):
        w_size = mlp.weights[l].size
        w_ana = g_ana[idx : idx + w_size]
        w_num = g_num[idx : idx + w_size]
        w_err = float(np.linalg.norm(w_num - w_ana) / max(np.linalg.norm(w_num) + np.linalg.norm(w_ana), 1e-12))
        layer_errors[f"W_{l+1}"] = w_err
        if verbose:
            res = "PASS" if w_err < tolerance else "FAIL"
            print(f"W_{l+1:<8} | {str(mlp.weights[l].shape):<14} | {np.linalg.norm(w_ana):<12.6e} | {np.linalg.norm(w_num):<12.6e} | {w_err:<16.6e} | {res:<6}")
        idx += w_size

    for l in range(L):
        b_size = mlp.biases[l].size
        b_ana = g_ana[idx : idx + b_size]
        b_num = g_num[idx : idx + b_size]
        b_err = float(np.linalg.norm(b_num - b_ana) / max(np.linalg.norm(b_num) + np.linalg.norm(b_ana), 1e-12))
        layer_errors[f"b_{l+1}"] = b_err
        if verbose:
            res = "PASS" if b_err < tolerance else "FAIL"
            print(f"b_{l+1:<8} | {str(mlp.biases[l].shape):<14} | {np.linalg.norm(b_ana):<12.6e} | {np.linalg.norm(b_num):<12.6e} | {b_err:<16.6e} | {res:<6}")
        idx += b_size

    if verbose:
        print("-" * 76)
        status_text = ">> ĐẠT CHUẨN (PASS) <<" if passed else ">> THẤT BẠI (FAIL) <<"
        print(f"Tổng thể: Sai số tương đối = {overall_rel_error:.6e} (ngưỡng < {tolerance:.0e}) -> {status_text}")
        print("=" * 76)

    return passed, overall_rel_error, layer_errors


def run_gradient_verification() -> bool:
    """Thực thi đầy đủ kịch bản kiểm tra gradient cho cả 2 trường hợp: L2=0 và L2>0."""
    rng = np.random.default_rng(42)
    m = 5
    n_in = 8
    n_hidden = 6
    n_out = 3

    X_toy = rng.normal(0.0, 1.0, size=(m, n_in))
    y_toy = rng.integers(0, n_out, size=m)
    Y_toy_onehot = np.zeros((m, n_out), dtype=np.float64)
    Y_toy_onehot[np.arange(m), y_toy] = 1.0

    print("\n[BƯỚC 1/2] Kiểm tra Gradient khi TẮT chính quy hóa L2 (l2_lambda = 0.0)...")
    mlp_no_l2 = MLPNumPy(
        layer_sizes=[n_in, n_hidden, n_out],
        activation="relu",
        l2_lambda=0.0,
        random_state=42,
        dtype=np.float64,
    )
    pass1, err1, _ = check_gradient(mlp_no_l2, X_toy, Y_toy_onehot, eps=1e-7, tolerance=1e-7, verbose=True)

    print("\n[BƯỚC 2/2] Kiểm tra Gradient khi BẬT chính quy hóa L2 (l2_lambda = 0.1)...")
    mlp_with_l2 = MLPNumPy(
        layer_sizes=[n_in, n_hidden, n_out],
        activation="relu",
        l2_lambda=0.1,
        random_state=42,
        dtype=np.float64,
    )
    pass2, err2, _ = check_gradient(mlp_with_l2, X_toy, Y_toy_onehot, eps=1e-7, tolerance=1e-7, verbose=True)

    all_pass = pass1 and pass2
    print(f"\nKẾT QUẢ CUỐI CÙNG: {'TẤT CẢ ĐỀU ĐẠT CHUẨN (< 1e-7)' if all_pass else 'CÓ LỖI CHƯA ĐẠT'}")
    return all_pass


if __name__ == "__main__":
    success = run_gradient_verification()
    sys.exit(0 if success else 1)

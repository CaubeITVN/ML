"""Mạng nơ-ron nhiều lớp (Multi-Layer Perceptron - MLP) cài đặt từ đầu bằng NumPy.

Hỗ trợ:
- Tùy biến kiến trúc lớp (layer_sizes: [n_in, n_h1, ..., n_out]).
- Hàm kích hoạt: ReLU, Sigmoid (lớp ẩn), Softmax (lớp ra).
- Khởi tạo He (ReLU) và Xavier (Sigmoid/Softmax).
- Hàm mất mát Categorical Cross-Entropy có ổn định số học và chính quy hóa L2.
- Tối ưu hóa Mini-batch SGD, SGD + Momentum, Adam và lịch giảm tốc độ học (LR Decay).
- Cơ chế Early Stopping theo dõi loss trên tập kiểm định (val) và khôi phục trọng số tốt nhất.
- Lưu/nạp mô hình (.npz) và giao diện tương thích Scikit-Learn (fit, predict, predict_proba, score).
"""
import copy
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


def relu(Z: np.ndarray) -> np.ndarray:
    """Hàm kích hoạt ReLU: A = max(0, Z)."""
    return np.maximum(0.0, Z)


def relu_derivative(Z: np.ndarray) -> np.ndarray:
    """Đạo hàm cấp 1 của ReLU: dZ = 1 nếu Z > 0, ngược lại 0."""
    return (Z > 0).astype(Z.dtype)


def sigmoid(Z: np.ndarray) -> np.ndarray:
    """Hàm kích hoạt Sigmoid có chặn ngưỡng chống tràn số: A = 1 / (1 + exp(-Z))."""
    Z_clip = np.clip(Z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-Z_clip))


def sigmoid_derivative(A: np.ndarray) -> np.ndarray:
    """Đạo hàm Sigmoid tính theo đầu ra kích hoạt A: dA = A * (1 - A)."""
    return A * (1.0 - A)


def softmax(Z: np.ndarray) -> np.ndarray:
    """Hàm kích hoạt Softmax ổn định số học (trừ max theo từng hàng mẫu).

    Z: shape (m, n_classes)
    Trả về A: shape (m, n_classes), tổng mỗi hàng bằng 1.
    """
    shift_Z = Z - np.max(Z, axis=1, keepdims=True)
    exp_Z = np.exp(shift_Z)
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)


class MLPNumPy:
    """Mô hình Multi-Layer Perceptron (MLP) thuần NumPy."""

    def __init__(
        self,
        layer_sizes: List[int],
        activation: str = "relu",
        learning_rate: float = 0.05,
        l2_lambda: float = 0.0001,
        batch_size: int = 128,
        epochs: int = 30,
        patience: int = 5,
        random_state: int = 42,
        dtype: type = np.float32,
        optimizer: str = "sgd",
        momentum: float = 0.0,
        lr_decay: float = 0.0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        adam_eps: float = 1e-8,
    ):
        """Khởi tạo siêu tham số của mạng MLP.

        Parameters:
        -----------
        layer_sizes : List[int]
            Số nơ-ron từng tầng, ví dụ: [717, 128, 10] hoặc [717, 128, 64, 10].
        activation : str, default='relu'
            Hàm kích hoạt tầng ẩn ('relu' hoặc 'sigmoid').
        learning_rate : float, default=0.05
            Tốc độ học (alpha) cho thuật toán tối ưu hóa.
        l2_lambda : float, default=0.0001
            Hệ số phạt chính quy hóa L2 (phạt trọng số W, không phạt bias b).
        batch_size : int, default=128
            Kích thước mini-batch.
        epochs : int, default=30
            Số lượt duyệt qua toàn bộ dữ liệu.
        patience : int, default=5
            Số epoch chờ đợi loss val không giảm trước khi dừng sớm (Early Stopping).
        random_state : int, default=42
            Seed ngẫu nhiên đảm bảo tính tái lập.
        dtype : type, default=np.float32
            Kiểu dữ liệu ma trận trọng số (float32 cho huấn luyện nhanh, float64 cho gradient check).
        optimizer : str, default='sgd'
            Bộ tối ưu hóa thuần NumPy ('sgd' hoặc 'adam').
        momentum : float, default=0.0
            Hệ số động lượng cho SGD (ví dụ 0.9); 0.0 tương đương SGD thuần.
        lr_decay : float, default=0.0
            Hệ số giảm tốc độ học theo epoch: lr_t = learning_rate / (1 + lr_decay * (epoch - 1)).
        beta1, beta2, adam_eps : float
            Các siêu tham số chuẩn của thuật toán Adam.
        """
        assert len(layer_sizes) >= 2, "layer_sizes phải có ít nhất 2 tầng (input và output)."
        self.layer_sizes = layer_sizes
        self.activation = activation.lower()
        self.learning_rate = learning_rate
        self.l2_lambda = l2_lambda
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.random_state = random_state
        self.dtype = dtype
        self.optimizer = optimizer.lower()
        assert self.optimizer in ("sgd", "adam"), f"Optimizer không hỗ trợ: {self.optimizer}"
        self.momentum = float(momentum)
        self.lr_decay = float(lr_decay)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.adam_eps = float(adam_eps)

        self.rng = np.random.default_rng(self.random_state)
        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []
        self.vW: List[np.ndarray] = []
        self.vb: List[np.ndarray] = []
        self.sW: List[np.ndarray] = []
        self.sb: List[np.ndarray] = []
        self._t: int = 0
        self.feature_mode: str = "raw_717"
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }

        self._init_weights()

    def _init_optimizer_state(self) -> None:
        """Khởi tạo bộ đệm trạng thái cho Momentum / Adam thuần NumPy."""
        self.vW = [np.zeros_like(W, dtype=self.dtype) for W in self.weights]
        self.vb = [np.zeros_like(b, dtype=self.dtype) for b in self.biases]
        self.sW = [np.zeros_like(W, dtype=self.dtype) for W in self.weights]
        self.sb = [np.zeros_like(b, dtype=self.dtype) for b in self.biases]
        self._t = 0

    def _init_weights(self) -> None:
        """Khởi tạo trọng số He (cho ReLU) hoặc Xavier (cho Sigmoid/Softmax)."""
        self.weights = []
        self.biases = []
        for i in range(len(self.layer_sizes) - 1):
            n_in = self.layer_sizes[i]
            n_out = self.layer_sizes[i + 1]

            # Xác định chuẩn khởi tạo
            is_output_layer = (i == len(self.layer_sizes) - 2)
            if self.activation == "relu" and not is_output_layer:
                # He initialization: std = sqrt(2 / n_in)
                std = np.sqrt(2.0 / n_in)
            else:
                # Xavier / Glorot initialization: std = sqrt(2 / (n_in + n_out))
                std = np.sqrt(2.0 / (n_in + n_out))

            W = self.rng.normal(0.0, std, size=(n_in, n_out)).astype(self.dtype)
            b = np.zeros((1, n_out), dtype=self.dtype)
            self.weights.append(W)
            self.biases.append(b)
        self._init_optimizer_state()

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, Tuple[List[np.ndarray], List[np.ndarray]]]:
        """Lan truyền tiến qua các tầng của mạng.

        Parameters:
        -----------
        X : np.ndarray, shape (m, n_in)
            Dữ liệu đầu vào.

        Returns:
        --------
        A_out : np.ndarray, shape (m, n_out)
            Xác suất dự đoán ở tầng ra (Softmax).
        cache : Tuple[List[np.ndarray], List[np.ndarray]]
            Lưu vết (activations [A0, A1, ...], linear_cache [Z1, Z2, ...]) phục vụ lan truyền ngược.
        """
        A = [X]
        Z_list = []
        L = len(self.weights)

        # Các tầng ẩn
        for i in range(L - 1):
            Z = np.dot(A[-1], self.weights[i]) + self.biases[i]
            Z_list.append(Z)
            if self.activation == "relu":
                A_next = relu(Z)
            elif self.activation == "sigmoid":
                A_next = sigmoid(Z)
            else:
                raise ValueError(f"Hàm kích hoạt không hợp lệ: {self.activation}")
            A.append(A_next)

        # Tầng ra: Softmax
        Z_out = np.dot(A[-1], self.weights[-1]) + self.biases[-1]
        Z_list.append(Z_out)
        A_out = softmax(Z_out)
        A.append(A_out)

        return A_out, (A, Z_list)

    def compute_loss(self, Y_pred: np.ndarray, Y_true_onehot: np.ndarray) -> float:
        """Tính hàm mất mát Categorical Cross-Entropy kèm số hạng chính quy hóa L2.

        J = - (1/m) * sum(Y * log(Y_pred + eps)) + (lambda / (2*m)) * sum(||W||^2)
        """
        m = Y_pred.shape[0]
        eps = 1e-15
        Y_pred_clipped = np.clip(Y_pred, eps, 1.0 - eps)

        cross_entropy = -np.sum(Y_true_onehot * np.log(Y_pred_clipped)) / m

        # Phạt L2 trên trọng số W (không phạt bias b)
        l2_cost = 0.0
        if self.l2_lambda > 0.0:
            l2_sum = sum(np.sum(np.square(W)) for W in self.weights)
            l2_cost = (self.l2_lambda / (2.0 * m)) * l2_sum

        return float(cross_entropy + l2_cost)

    def backward(
        self, Y_true_onehot: np.ndarray, cache: Tuple[List[np.ndarray], List[np.ndarray]]
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Lan truyền ngược (Backpropagation) tính đạo hàm dW, db cho tất cả các tầng.

        Quy ước toán học:
        - Tầng ra (Softmax + Cross-Entropy): dZ_L = (A_L - Y) / m
        - dW_l = A_{l-1}^T * dZ_l + (lambda / m) * W_l
        - db_l = sum(dZ_l, axis=0, keepdims=True)
        - dZ_{l-1} = (dZ_l * W_l^T) * g'(Z_{l-1})
        """
        A_list, Z_list = cache
        m = Y_true_onehot.shape[0]
        L = len(self.weights)

        dW_list: List[np.ndarray] = [None] * L
        db_list: List[np.ndarray] = [None] * L

        # Đạo hàm tầng ra Softmax + Cross-Entropy: dZ_L = (A_L - Y) / m
        dZ = (A_list[-1] - Y_true_onehot) / m

        for i in reversed(range(L)):
            # Đạo hàm W và b của tầng i
            dW = np.dot(A_list[i].T, dZ)
            if self.l2_lambda > 0.0:
                dW += (self.l2_lambda / m) * self.weights[i]
            db = np.sum(dZ, axis=0, keepdims=True)

            dW_list[i] = dW.astype(self.dtype)
            db_list[i] = db.astype(self.dtype)

            # Truyền ngược về tầng trước i-1 nếu chưa tới tầng input
            if i > 0:
                dA_prev = np.dot(dZ, self.weights[i].T)
                if self.activation == "relu":
                    dZ = dA_prev * relu_derivative(Z_list[i - 1])
                elif self.activation == "sigmoid":
                    dZ = dA_prev * sigmoid_derivative(A_list[i])

        return dW_list, db_list

    def _update_parameters(
        self,
        dW_list: List[np.ndarray],
        db_list: List[np.ndarray],
        current_lr: Optional[float] = None,
    ) -> None:
        """Cập nhật tham số bằng SGD, SGD + Momentum hoặc Adam thuần NumPy."""
        lr = self.learning_rate if current_lr is None else current_lr

        if self.optimizer == "sgd":
            for i in range(len(self.weights)):
                if self.momentum > 0.0:
                    self.vW[i] = (self.momentum * self.vW[i] + dW_list[i]).astype(self.dtype)
                    self.vb[i] = (self.momentum * self.vb[i] + db_list[i]).astype(self.dtype)
                    self.weights[i] -= (lr * self.vW[i]).astype(self.dtype)
                    self.biases[i] -= (lr * self.vb[i]).astype(self.dtype)
                else:
                    self.weights[i] -= (lr * dW_list[i]).astype(self.dtype)
                    self.biases[i] -= (lr * db_list[i]).astype(self.dtype)
            return

        # Bộ tối ưu Adam có hiệu chỉnh độ lệch (bias correction)
        self._t += 1
        bc1 = 1.0 - (self.beta1 ** self._t)
        bc2 = 1.0 - (self.beta2 ** self._t)
        for i in range(len(self.weights)):
            self.vW[i] = (self.beta1 * self.vW[i] + (1.0 - self.beta1) * dW_list[i]).astype(self.dtype)
            self.vb[i] = (self.beta1 * self.vb[i] + (1.0 - self.beta1) * db_list[i]).astype(self.dtype)
            self.sW[i] = (self.beta2 * self.sW[i] + (1.0 - self.beta2) * np.square(dW_list[i])).astype(self.dtype)
            self.sb[i] = (self.beta2 * self.sb[i] + (1.0 - self.beta2) * np.square(db_list[i])).astype(self.dtype)

            vW_hat = self.vW[i] / bc1
            vb_hat = self.vb[i] / bc1
            sW_hat = self.sW[i] / bc2
            sb_hat = self.sb[i] / bc2

            self.weights[i] -= (lr * vW_hat / (np.sqrt(sW_hat) + self.adam_eps)).astype(self.dtype)
            self.biases[i] -= (lr * vb_hat / (np.sqrt(sb_hat) + self.adam_eps)).astype(self.dtype)

    def _to_one_hot(self, y: np.ndarray, num_classes: int) -> np.ndarray:
        """Chuyển đổi nhãn lớp nguyên thành ma trận one-hot."""
        m = y.shape[0]
        one_hot = np.zeros((m, num_classes), dtype=self.dtype)
        one_hot[np.arange(m), y] = 1.0
        return one_hot

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        verbose: bool = True,
    ) -> "MLPNumPy":
        """Huấn luyện mô hình MLP bằng Mini-batch SGD.

        Parameters:
        -----------
        X : np.ndarray, shape (m, n_in)
            Tập dữ liệu huấn luyện.
        y : np.ndarray, shape (m,)
            Nhãn nguyên 0..n_classes-1.
        X_val : np.ndarray, optional
            Tập kiểm định để theo dõi loss và dừng sớm.
        y_val : np.ndarray, optional
            Nhãn tập kiểm định.
        verbose : bool, default=True
            In tiến độ sau mỗi 5 epoch.
        """
        X = np.asarray(X, dtype=self.dtype)
        y = np.asarray(y, dtype=np.int64)
        m = X.shape[0]
        num_classes = self.layer_sizes[-1]
        Y_onehot = self._to_one_hot(y, num_classes)

        has_val = X_val is not None and y_val is not None
        if has_val:
            X_val = np.asarray(X_val, dtype=self.dtype)
            y_val = np.asarray(y_val, dtype=np.int64)
            Y_val_onehot = self._to_one_hot(y_val, num_classes)

        best_val_loss = float("inf")
        best_weights = copy.deepcopy(self.weights)
        best_biases = copy.deepcopy(self.biases)
        patience_counter = 0
        stopped_early = False
        self._init_optimizer_state()
        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

        for epoch in range(1, self.epochs + 1):
            current_lr = self.learning_rate / (1.0 + self.lr_decay * (epoch - 1))

            # Xáo trộn dữ liệu (shuffle) mỗi epoch
            indices = self.rng.permutation(m)
            X_shuffled = X[indices]
            Y_shuffled = Y_onehot[indices]

            # Huấn luyện theo từng mini-batch
            for start_idx in range(0, m, self.batch_size):
                end_idx = min(start_idx + self.batch_size, m)
                X_batch = X_shuffled[start_idx:end_idx]
                Y_batch = Y_shuffled[start_idx:end_idx]

                A_out, cache = self.forward(X_batch)
                dW_list, db_list = self.backward(Y_batch, cache)
                self._update_parameters(dW_list, db_list, current_lr=current_lr)

            # Đánh giá sau mỗi epoch
            train_pred, _ = self.forward(X)
            train_loss = self.compute_loss(train_pred, Y_onehot)
            train_acc = float(np.mean(np.argmax(train_pred, axis=1) == y))

            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)

            val_log = ""
            if has_val:
                val_pred, _ = self.forward(X_val)
                val_loss = self.compute_loss(val_pred, Y_val_onehot)
                val_acc = float(np.mean(np.argmax(val_pred, axis=1) == y_val))
                self.history["val_loss"].append(val_loss)
                self.history["val_acc"].append(val_acc)
                val_log = f" - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}"

                # Kiểm tra Early Stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_weights = copy.deepcopy(self.weights)
                    best_biases = copy.deepcopy(self.biases)
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        if verbose:
                            print(f"Early stopping kích hoạt tại epoch {epoch}. Khôi phục trọng số tốt nhất (val_loss={best_val_loss:.4f}).")
                        self.weights = best_weights
                        self.biases = best_biases
                        stopped_early = True
                        break

            if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == self.epochs):
                print(f"Epoch {epoch:02d}/{self.epochs} - train_loss: {train_loss:.4f} - train_acc: {train_acc:.4f}{val_log}")

        if has_val and not stopped_early:
            self.weights = best_weights
            self.biases = best_biases

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán phân bố xác suất Softmax cho dữ liệu X: shape (m, n_classes)."""
        X = np.asarray(X, dtype=self.dtype)
        probs, _ = self.forward(X)
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán nhãn lớp có xác suất cao nhất: shape (m,)."""
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Tính độ chính xác Accuracy trên tập dữ liệu."""
        preds = self.predict(X)
        return float(np.mean(preds == np.asarray(y)))

    # --- Tiện ích chuyển đổi phẳng hóa tham số cho Gradient Check ---
    def get_params_vector(self) -> np.ndarray:
        """Gộp toàn bộ ma trận trọng số W và bias b thành 1 vector 1 chiều theta."""
        parts = []
        for W in self.weights:
            parts.append(W.ravel())
        for b in self.biases:
            parts.append(b.ravel())
        return np.concatenate(parts)

    def set_params_vector(self, theta: np.ndarray) -> None:
        """Nạp vector tham số 1 chiều theta ngược lại vào cấu trúc W và b."""
        idx = 0
        for i in range(len(self.weights)):
            w_shape = self.weights[i].shape
            w_size = self.weights[i].size
            self.weights[i] = theta[idx : idx + w_size].reshape(w_shape).astype(self.dtype)
            idx += w_size

        for i in range(len(self.biases)):
            b_shape = self.biases[i].shape
            b_size = self.biases[i].size
            self.biases[i] = theta[idx : idx + b_size].reshape(b_shape).astype(self.dtype)
            idx += b_size

    # --- Lưu và nạp mô hình phục vụ Demo cuối kỳ ---
    def save_model(self, path: Union[str, Path], feature_mode: str = "raw_717") -> None:
        """Lưu toàn bộ trọng số, bias và siêu dữ liệu kiến trúc ra file .npz nén."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "layer_sizes": np.asarray(self.layer_sizes, dtype=np.int64),
            "activation": np.asarray(self.activation),
            "dtype_name": np.asarray(np.dtype(self.dtype).name),
            "feature_mode": np.asarray(feature_mode),
            "num_layers": np.asarray(len(self.weights), dtype=np.int64),
        }
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            payload[f"W_{i}"] = W
            payload[f"b_{i}"] = b
        np.savez_compressed(out_path, **payload)

    @classmethod
    def load_model(cls, path: Union[str, Path]) -> "MLPNumPy":
        """Nạp lại mô hình MLPNumPy từ file .npz để suy diễn trực tiếp."""
        with np.load(Path(path), allow_pickle=False) as d:
            layer_sizes = [int(x) for x in d["layer_sizes"]]
            activation = str(d["activation"].item())
            dtype_name = str(d["dtype_name"].item())
            dtype = np.float64 if dtype_name == "float64" else np.float32
            feature_mode = str(d["feature_mode"].item()) if "feature_mode" in d else "raw_717"
            num_layers = int(d["num_layers"].item())

            model = cls(layer_sizes=layer_sizes, activation=activation, dtype=dtype)
            model.weights = [d[f"W_{i}"].astype(dtype) for i in range(num_layers)]
            model.biases = [d[f"b_{i}"].astype(dtype) for i in range(num_layers)]
            model.feature_mode = feature_mode
        return model

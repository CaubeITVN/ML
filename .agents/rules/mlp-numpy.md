---
trigger: glob
globs: "**/Du_an/src/**"
description: Cài đặt MLP bằng NumPy và kiểm tra gradient check
---

# Cài đặt MLP bằng NumPy (nhiệm vụ 2–3 của đề tài)

Kế hoạch file trong `Du_an/src/`: `data_loader.py` (đã có), `mlp_numpy.py`, `gradient_check.py`, `train_and_evaluate.py`, `visualize.py` – xem `Du_an/KE_HOACH_THUC_HIEN.md`.

## Yêu cầu bắt buộc
- **Chỉ NumPy** cho MLP tự viết (không PyTorch/TensorFlow/autograd). Scikit-learn chỉ dùng làm đối chứng (`MLPClassifier`, `LogisticRegression`) và tiện ích (chia tập, chỉ số).
- Kiến trúc cấu hình được: `[784→128→10]`, `[784→128→64→10]` (đầu vào thực tế 717 chiều sau `VarianceThreshold` – đọc từ `data/mnist_prepared.npz`).
- Hàm kích hoạt ReLU, Sigmoid, Softmax và đạo hàm; Softmax ổn định số học (trừ max theo hàng); Cross-Entropy có `eps`/log-sum-exp, cộng L2 `λ/2m·ΣW²` (không phạt bias).
- Khởi tạo He cho ReLU, Xavier cho Sigmoid, dùng `np.random.default_rng(42)`.
- Lan truyền ngược: với Softmax + Cross-Entropy, `dZ_L = (A_L − Y)/m`. Trả về `dW, db` cùng shape với `W, b`.
- Mini-batch SGD có xáo trộn mỗi epoch (rng có seed); ghi lịch sử loss/accuracy train và val theo epoch; early stopping theo loss val với `patience`, lưu trọng số tốt nhất.

## Kiểm tra gradient
- Sai phân trung tâm `(J(θ+ε) − J(θ−ε)) / 2ε`, ε = 1e-7, trên mạng nhỏ (vd 5 mẫu, lớp ẩn 4–8 nơ-ron) và **float64**.
- Sai số tương đối `‖g_num − g_ana‖ / (‖g_num‖ + ‖g_ana‖) < 1e-7` (đạt khi tắt L2 lẫn bật L2). In bảng kết quả từng tham số.

## Phong cách
- Docstring ngắn tiếng Việt ghi shape: `X: (m, n_in)`, `W1: (n_in, n_h)`. Quy ước hàng = mẫu.
- Hàm thuần, ít trạng thái ẩn; mỗi hàm ≤ ~30 dòng để dễ giải thích khi vấn đáp.
- Sau khi sửa, chạy thử nhanh trên 1.000 ảnh trước khi chạy đủ 60.000.

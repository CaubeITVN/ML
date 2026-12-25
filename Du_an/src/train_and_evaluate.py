"""Quy trình huấn luyện, kiểm định chéo 5-Fold và đánh giá toàn diện các mô hình cho BKT2.

Các mô hình đánh giá:
1. Baseline Lớp đa số (Majority Class Baseline - luôn đoán chữ số 1).
2. Mô hình tuyến tính đối chứng: Logistic Regression (Softmax) của Scikit-learn.
3. Mạng nơ-ron tự cài đặt: MLPNumPy [717 -> 128 -> 10] (1 lớp ẩn).
4. Mạng nơ-ron tự cài đặt: MLPNumPy [717 -> 128 -> 64 -> 10] (2 lớp ẩn).
5. Mô hình đối chứng thư viện: Scikit-learn MLPClassifier [717 -> 128 -> 10].

Quy tắc phương pháp luận:
- 5-Fold Stratified K-Fold trên tập huấn luyện 60.000 ảnh (báo cáo Mean ± Std).
- Tập kiểm tra 10.000 ảnh chỉ được nạp để đánh giá một lần duy nhất ở bước cuối cùng.
- Cố định random_state = 42 ở mọi vị trí.
- Lưu trữ đầy đủ bảng kết quả (CSV) và đồ thị (PNG) vào Du_an/experiments/.
"""
import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier

# Thiết lập đường dẫn import
SRC_DIR = Path(__file__).resolve().parent
DU_AN_DIR = SRC_DIR.parent
for p in (str(SRC_DIR), str(DU_AN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.mlp_numpy import MLPNumPy
from src.visualize import (
    plot_confusion_matrix,
    plot_cv_comparison,
    plot_loss_and_accuracy,
    plot_misclassified_examples,
)


class MajorityBaseline:
    """Mô hình cơ sở đơn giản nhất: luôn dự đoán lớp xuất hiện nhiều nhất trong tập train."""

    def __init__(self):
        self.majority_class_ = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        values, counts = np.unique(y, return_counts=True)
        self.majority_class_ = values[np.argmax(counts)]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self.majority_class_, dtype=np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = np.zeros((X.shape[0], 10), dtype=np.float32)
        probs[:, self.majority_class_] = 1.0
        return probs


def load_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Nạp dữ liệu đã tiền xử lý từ Du_an/data/mnist_prepared.npz."""
    npz_path = DU_AN_DIR / "data" / "mnist_prepared.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu {npz_path}. Hãy chạy notebook BKT1 trước!")
    with np.load(npz_path) as data:
        Xtr = data["Xtr"]
        Xte = data["Xte"]
        ytr = data["ytr"]
        yte = data["yte"]
        mask = data["mask"]
    return Xtr, Xte, ytr, yte, mask


def evaluate_cv_5fold(
    model_builder,
    X: np.ndarray,
    y: np.ndarray,
    model_name: str,
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Thực hiện kiểm định chéo 5-Fold Stratified K-Fold và tính trung bình ± độ lệch chuẩn."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    acc_scores = []
    f1_scores = []
    fit_times = []

    print(f"\n--> Bắt đầu 5-Fold CV: [{model_name}]...")
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_train_f, y_train_f = X[train_idx], y[train_idx]
        X_val_f, y_val_f = X[val_idx], y[val_idx]

        model = model_builder()
        t0 = time.time()
        # Đối với MLPNumPy, truyền thêm X_val để theo dõi Early Stopping
        if isinstance(model, MLPNumPy):
            model.fit(X_train_f, y_train_f, X_val=X_val_f, y_val=y_val_f, verbose=False)
        else:
            model.fit(X_train_f, y_train_f)
        elapsed = time.time() - t0

        y_val_pred = model.predict(X_val_f)
        fold_acc = accuracy_score(y_val_f, y_val_pred)
        fold_f1 = f1_score(y_val_f, y_val_pred, average="macro")

        acc_scores.append(fold_acc)
        f1_scores.append(fold_f1)
        fit_times.append(elapsed)
        print(f"    Fold {fold}/{n_splits}: Acc = {fold_acc*100:.2f}%, Macro-F1 = {fold_f1:.4f}, Thời gian = {elapsed:.1f}s")

    res = {
        "Model": model_name,
        "CV_Accuracy_Mean": float(np.mean(acc_scores)),
        "CV_Accuracy_Std": float(np.std(acc_scores)),
        "CV_MacroF1_Mean": float(np.mean(f1_scores)),
        "CV_MacroF1_Std": float(np.std(f1_scores)),
        "Fit_Time_Mean": float(np.mean(fit_times)),
        "Fit_Time_Total": float(np.sum(fit_times)),
    }
    print(f"==> KẾT QUẢ CV [{model_name}]: Accuracy = {res['CV_Accuracy_Mean']*100:.2f} ± {res['CV_Accuracy_Std']*100:.2f}%, Macro-F1 = {res['CV_MacroF1_Mean']:.4f} ± {res['CV_MacroF1_Std']:.4f}")
    return res


def run_full_pipeline(quick_mode: bool = False) -> Dict[str, Any]:
    """Chạy toàn bộ quy trình thực nghiệm BKT2 và xuất báo cáo dữ liệu."""
    exp_dir = DU_AN_DIR / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)

    Xtr, Xte, ytr, yte, mask = load_data()
    n_in = Xtr.shape[1]  # 717
    n_classes = 10

    if quick_mode:
        print("\n[CHẾ ĐỘ CHẠY NHANH - QUICK MODE KÍCH HOẠT]: Rút gọn 3.000 mẫu train để kiểm tra code.")
        Xtr = Xtr[:3000]
        ytr = ytr[:3000]
        Xte = Xte[:1000]
        yte = yte[:1000]
        epochs_mlp = 8
    else:
        print(f"\n[CHẾ ĐỘ THỰC NGHIỆM ĐẦY ĐỦ]: Tập huấn luyện = {Xtr.shape[0]} mẫu, Tập kiểm tra = {Xte.shape[0]} mẫu.")
        epochs_mlp = 25

    # 1. Định nghĩa các mô hình thử nghiệm
    model_definitions = [
        (
            "Majority Baseline (Lớp đa số)",
            lambda: MajorityBaseline(),
        ),
        (
            "Logistic Regression (Softmax)",
            lambda: LogisticRegression(
                multi_class="multinomial",
                solver="lbfgs",
                max_iter=150 if not quick_mode else 30,
                C=1.0,
                random_state=42,
            ),
        ),
        (
            "MLPNumPy 1 lớp ẩn [717-128-10]",
            lambda: MLPNumPy(
                layer_sizes=[n_in, 128, n_classes],
                activation="relu",
                learning_rate=0.08,
                l2_lambda=1e-4,
                batch_size=128,
                epochs=epochs_mlp,
                patience=5,
                random_state=42,
            ),
        ),
        (
            "MLPNumPy 2 lớp ẩn [717-128-64-10]",
            lambda: MLPNumPy(
                layer_sizes=[n_in, 128, 64, n_classes],
                activation="relu",
                learning_rate=0.08,
                l2_lambda=1e-4,
                batch_size=128,
                epochs=epochs_mlp,
                patience=5,
                random_state=42,
            ),
        ),
        (
            "MLPClassifier Scikit-learn [717-128-10]",
            lambda: MLPClassifier(
                hidden_layer_sizes=(128,),
                activation="relu",
                solver="sgd",
                alpha=1e-4,
                learning_rate_init=0.08,
                batch_size=128,
                max_iter=epochs_mlp,
                random_state=42,
            ),
        ),
    ]

    # 2. Thực hiện 5-Fold Cross Validation trên tập train
    cv_records = []
    for name, builder in model_definitions:
        res = evaluate_cv_5fold(builder, Xtr, ytr, model_name=name, n_splits=5, random_state=42)
        cv_records.append(res)

    cv_df = pd.DataFrame(cv_records)

    # 3. Huấn luyện mô hình tốt nhất trên toàn bộ 60.000 mẫu train và đánh giá một lần duy nhất trên tập test
    print("\n" + "=" * 76)
    print(" HUẤN LUYỆN TOÀN BỘ VÀ ĐÁNH GIÁ TRÊN TẬP KIỂM TRA CHÍNH THỨC (TEST SET 10.000 ẢNH)")
    print("=" * 76)

    test_records = []
    best_mlp_model = None

    for name, builder in model_definitions:
        model = builder()
        t0 = time.time()
        if isinstance(model, MLPNumPy):
            # Tách 10% từ train làm val theo dõi loss trong quá trình fit toàn bộ
            val_split = int(Xtr.shape[0] * 0.9)
            model.fit(Xtr[:val_split], ytr[:val_split], X_val=Xtr[val_split:], y_val=ytr[val_split:], verbose=False)
            if name == "MLPNumPy 1 lớp ẩn [717-128-10]":
                best_mlp_model = model
        else:
            model.fit(Xtr, ytr)
        t_fit = time.time() - t0

        yte_pred = model.predict(Xte)
        test_acc = accuracy_score(yte, yte_pred)
        test_f1 = f1_score(yte, yte_pred, average="macro")

        test_records.append({
            "Model": name,
            "Test_Accuracy": float(test_acc),
            "Test_MacroF1": float(test_f1),
            "Final_Fit_Time": float(t_fit),
        })
        print(f"-> {name:<40} | Test Accuracy: {test_acc*100:.2f}% | Test Macro-F1: {test_f1:.4f} | Time: {t_fit:.1f}s")

    test_df = pd.DataFrame(test_records)
    summary_df = pd.merge(cv_df, test_df, on="Model")

    # Lưu bảng so sánh mô hình
    summary_csv_path = exp_dir / "bkt2_bang_so_sanh_mo_hinh.csv"
    summary_df.to_csv(summary_csv_path, index=False, encoding="utf-8-sig")
    print(f"\n[XUẤT FILE]: Bảng so sánh mô hình -> {summary_csv_path}")

    # 4. Trực quan hóa
    # Hình 1: Loss curves của MLPNumPy tốt nhất
    if best_mlp_model and best_mlp_model.history["train_loss"]:
        hinh1_path = exp_dir / "bkt2_hinh1_loss_curves.png"
        plot_loss_and_accuracy(
            best_mlp_model.history,
            title_suffix="MLP tự cài đặt bằng NumPy [717 -> 128 -> 10]",
            save_path=hinh1_path,
        )
        print(f"[XUẤT HÌNH]: Đồ thị hàm mất mát & Accuracy -> {hinh1_path}")

    # Hình 2: Biểu đồ cột so sánh CV Accuracy & Macro-F1
    hinh4_path = exp_dir / "bkt2_hinh4_cv_comparison.png"
    plot_cv_comparison(summary_df, save_path=hinh4_path)
    print(f"[XUẤT HÌNH]: Biểu đồ so sánh kiểm định chéo -> {hinh4_path}")

    # Đánh giá chi tiết mô hình MLPNumPy tốt nhất trên Test Set
    y_test_pred = best_mlp_model.predict(Xte)
    y_test_prob = best_mlp_model.predict_proba(Xte)

    # Hình 3: Ma trận nhầm lẫn
    cm = confusion_matrix(yte, y_test_pred)
    hinh2_path = exp_dir / "bkt2_hinh2_confusion_matrix.png"
    plot_confusion_matrix(cm, title="Ma trận nhầm lẫn - MLPNumPy [717-128-10] trên Test Set", save_path=hinh2_path)
    print(f"[XUẤT HÌNH]: Ma trận nhầm lẫn -> {hinh2_path}")

    # Bảng chi tiết từng lớp
    report_dict = classification_report(yte, y_test_pred, output_dict=True, digits=4)
    per_class_df = pd.DataFrame(report_dict).T
    class_csv_path = exp_dir / "bkt2_bang_chi_tiet_tung_lop.csv"
    per_class_df.to_csv(class_csv_path, encoding="utf-8-sig")
    print(f"[XUẤT FILE]: Bảng chi tiết Precision/Recall/F1 từng lớp -> {class_csv_path}")

    # Hình 4: Phân tích lỗi (Error Analysis)
    hinh3_path = exp_dir / "bkt2_hinh3_error_analysis.png"
    plot_misclassified_examples(Xte, yte, y_test_pred, y_test_prob, mask, n_samples=12, save_path=hinh3_path)
    print(f"[XUẤT HÌNH]: Trực quan hóa các mẫu bị đoán sai -> {hinh3_path}")

    # Tìm các cặp nhầm lẫn nhiều nhất
    wrong_pairs = []
    for i in range(10):
        for j in range(10):
            if i != j and cm[i, j] > 0:
                wrong_pairs.append({
                    "Cặp (Thực tế -> Dự đoán)": f"{i} -> {j}",
                    "Số mẫu nhầm": int(cm[i, j]),
                    "Tỉ lệ nhầm trên tổng lỗi (%)": float(cm[i, j] / np.sum(yte != y_test_pred) * 100),
                })
    wrong_pairs_df = pd.DataFrame(wrong_pairs).sort_values(by="Số mẫu nhầm", ascending=False).head(10)
    error_csv_path = exp_dir / "bkt2_bang_phan_tich_loi.csv"
    wrong_pairs_df.to_csv(error_csv_path, index=False, encoding="utf-8-sig")
    print(f"[XUẤT FILE]: Bảng phân tích các cặp chữ số dễ nhầm nhất -> {error_csv_path}")

    return {
        "summary_df": summary_df,
        "per_class_df": per_class_df,
        "wrong_pairs_df": wrong_pairs_df,
        "cm": cm,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy quy trình huấn luyện & đánh giá BKT2.")
    parser.add_argument("--quick", action="store_true", help="Chạy chế độ nhanh trên tập con để kiểm thử.")
    args = parser.parse_args()

    results = run_full_pipeline(quick_mode=args.quick)
    print("\nHOÀN TẤT TOÀN BỘ QUY TRÌNH THỰC NGHIỆM BKT2 THÀNH CÔNG!")

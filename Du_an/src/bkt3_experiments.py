"""Quy trình thực nghiệm BKT3: Phân tích hạn chế, cải tiến đặc trưng, tối ưu siêu tham số và đánh giá tổng quát.

Tuân thủ chuẩn kỹ thuật ML của dự án:
- MLP tự cài đặt hoàn toàn bằng NumPy (SGD, Momentum, Adam, LR Decay).
- Không rò rỉ dữ liệu: mọi phép biến đổi có học (StandardScaler, PCA) chỉ fit trên tập train từng fold.
- Tìm kiếm siêu tham số chỉ thực hiện bằng kiểm định chéo (CV) trên 60.000 ảnh train.
- Tập kiểm tra 10.000 ảnh chỉ dùng một lần ở bước đánh giá tổng quát hóa cuối cùng.
- Cố định random_state = 42 ở mọi nơi; báo cáo trung bình ± độ lệch chuẩn.
"""
import argparse
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parent
DU_AN_DIR = SRC_DIR.parent
for p in (str(SRC_DIR), str(DU_AN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.data_loader import reconstruct_image
from src.mlp_numpy import MLPNumPy
from src.visualize import (
    plot_ablation_study,
    plot_feature_comparison,
    plot_final_error_comparison,
    plot_learning_curve,
    plot_validation_curves,
)

SEED = 42


def load_prepared_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Nạp tập train/test đã loại bỏ 67 điểm ảnh hằng số từ BKT1."""
    npz_path = DU_AN_DIR / "data" / "mnist_prepared.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {npz_path}. Hãy chạy BKT1 trước.")
    with np.load(npz_path) as d:
        return d["Xtr"], d["Xte"], d["ytr"], d["yte"], d["mask"]


def extract_sobel_pooled_features(X_717: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Trích xuất đặc trưng biên độ cạnh Sobel gộp trung bình 2x2 (14x14 = 196 chiều) ghép với 717 pixel.

    Phép biến đổi thực hiện độc lập trên từng ảnh (stateless) nên không gây rò rỉ dữ liệu.
    """
    imgs = reconstruct_image(X_717.astype(np.float32), mask, fill_value=0.0)
    padded = np.pad(imgs, ((0, 0), (1, 1), (1, 1)), mode="constant")

    gx = (
        -padded[:, :-2, :-2] + padded[:, :-2, 2:]
        - 2.0 * padded[:, 1:-1, :-2] + 2.0 * padded[:, 1:-1, 2:]
        - padded[:, 2:, :-2] + padded[:, 2:, 2:]
    )
    gy = (
        -padded[:, :-2, :-2] - 2.0 * padded[:, :-2, 1:-1] - padded[:, :-2, 2:]
        + padded[:, 2:, :-2] + 2.0 * padded[:, 2:, 1:-1] + padded[:, 2:, 2:]
    )
    grad_mag = np.sqrt(gx * gx + gy * gy)

    # Chuẩn hóa biên độ cạnh từng ảnh về [0, 1] và gộp trung bình 2x2 -> (m, 14, 14)
    max_per_img = np.maximum(grad_mag.max(axis=(1, 2), keepdims=True), 1e-6)
    grad_norm = grad_mag / max_per_img
    pooled = grad_norm.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4)).reshape(-1, 196)
    return np.hstack([X_717.astype(np.float32), pooled.astype(np.float32)])


def _fit_single_or_ensemble(
    builder: Callable[[], Any],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray = None,
    y_val: np.ndarray = None,
) -> Any:
    """Huấn luyện một mô hình đơn (MLPNumPy / sklearn) hoặc SoftVotingMLP."""
    model = builder()
    if isinstance(model, MLPNumPy):
        model.fit(X_tr, y_tr, X_val=X_val, y_val=y_val, verbose=False)
    elif isinstance(model, SoftVotingMLP):
        model.fit(X_tr, y_tr, X_val=X_val, y_val=y_val)
    else:
        model.fit(X_tr, y_tr)
    return model


class SoftVotingMLP:
    """Tổ hợp bỏ phiếu mềm (Soft Voting) thuần NumPy từ nhiều mạng MLPNumPy độc lập."""

    def __init__(self, seeds: List[int], **mlp_kwargs):
        self.seeds = seeds
        self.mlp_kwargs = mlp_kwargs
        self.models: List[MLPNumPy] = []

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray = None, y_val: np.ndarray = None):
        self.models = []
        for s in self.seeds:
            cfg = dict(self.mlp_kwargs)
            cfg["random_state"] = s
            m = MLPNumPy(**cfg)
            m.fit(X, y, X_val=X_val, y_val=y_val, verbose=False)
            self.models.append(m)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = [m.predict_proba(X) for m in self.models]
        return np.mean(probs, axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


def run_cv_with_optional_transform(
    X: np.ndarray,
    y: np.ndarray,
    model_builder: Callable[[int], Any],
    transform_fn: Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]] = None,
    n_splits: int = 5,
    label: str = "",
) -> Dict[str, Any]:
    """Chạy StratifiedKFold CV; transform_fn(X_tr_f, X_val_f) đảm bảo chỉ fit trên fold train."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    tr_accs, va_accs, va_f1s, times = [], [], [], []
    n_features = X.shape[1]

    print(f"  -> Đang chạy {n_splits}-Fold CV: {label}...")
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        X_tr_f, y_tr_f = X[tr_idx], y[tr_idx]
        X_va_f, y_va_f = X[va_idx], y[va_idx]

        t0 = time.time()
        if transform_fn is not None:
            X_tr_f, X_va_f = transform_fn(X_tr_f, X_va_f)
        n_features = X_tr_f.shape[1]

        model = _fit_single_or_ensemble(lambda: model_builder(n_features), X_tr_f, y_tr_f, X_va_f, y_va_f)
        elapsed = time.time() - t0

        tr_pred = model.predict(X_tr_f)
        va_pred = model.predict(X_va_f)
        tr_acc = accuracy_score(y_tr_f, tr_pred)
        va_acc = accuracy_score(y_va_f, va_pred)
        va_f1 = f1_score(y_va_f, va_pred, average="macro")

        tr_accs.append(tr_acc)
        va_accs.append(va_acc)
        va_f1s.append(va_f1)
        times.append(elapsed)
        print(f"     Fold {fold}/{n_splits}: Val Acc={va_acc*100:.2f}%, F1={va_f1:.4f}, Time={elapsed:.1f}s")

    return {
        "N_Features": int(n_features),
        "Train_Acc_Mean": float(np.mean(tr_accs)),
        "Train_Acc_Std": float(np.std(tr_accs)),
        "CV_Accuracy_Mean": float(np.mean(va_accs)),
        "CV_Accuracy_Std": float(np.std(va_accs)),
        "CV_MacroF1_Mean": float(np.mean(va_f1s)),
        "CV_MacroF1_Std": float(np.std(va_f1s)),
        "Fit_Time_Mean": float(np.mean(times)),
        "Fit_Time_Total": float(np.sum(times)),
    }


def experiment_1_learning_curve(Xtr: np.ndarray, ytr: np.ndarray, exp_dir: Path, quick: bool) -> pd.DataFrame:
    """Thí nghiệm 1: Đường cong học tập so sánh SGD thuần (BKT2) và Adam (cải tiến)."""
    print("\n=== THÍ NGHIỆM 1: ĐƯỜNG CONG HỌC TẬP (LEARNING CURVE) ===")
    fractions = [0.10, 0.25, 0.50, 0.75, 1.00]
    epochs = 8 if quick else 14
    n_splits = 3
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    rng = np.random.default_rng(SEED)

    configs = [
        ("MLPNumPy BKT2 (SGD thuần, lr=0.08)", dict(optimizer="sgd", momentum=0.0, learning_rate=0.08, l2_lambda=1e-4, epochs=epochs, patience=4)),
        ("MLPNumPy Cải tiến (Adam, lr=0.001)", dict(optimizer="adam", learning_rate=0.001, lr_decay=0.05, l2_lambda=1e-4, epochs=epochs, patience=4)),
    ]

    rows = []
    for name, cfg in configs:
        for frac in fractions:
            tr_accs, va_accs = [], []
            train_n = int(Xtr.shape[0] * (1.0 - 1.0 / n_splits) * frac)
            for tr_idx, va_idx in skf.split(Xtr, ytr):
                if frac < 1.0:
                    sub_n = max(50, int(len(tr_idx) * frac))
                    chosen = rng.choice(tr_idx, size=sub_n, replace=False)
                else:
                    chosen = tr_idx
                m = MLPNumPy(layer_sizes=[Xtr.shape[1], 128, 10], batch_size=128, random_state=SEED, **cfg)
                m.fit(Xtr[chosen], ytr[chosen], X_val=Xtr[va_idx], y_val=ytr[va_idx], verbose=False)
                tr_accs.append(m.score(Xtr[chosen], ytr[chosen]))
                va_accs.append(m.score(Xtr[va_idx], ytr[va_idx]))
            rows.append({
                "Model": name,
                "Fraction": frac,
                "Train_Size": train_n,
                "Train_Acc_Mean": float(np.mean(tr_accs)),
                "Train_Acc_Std": float(np.std(tr_accs)),
                "Val_Acc_Mean": float(np.mean(va_accs)),
                "Val_Acc_Std": float(np.std(va_accs)),
            })
            print(f"  {name} | N={train_n}: Train={np.mean(tr_accs)*100:.2f}%, Val={np.mean(va_accs)*100:.2f}%")

    lc_df = pd.DataFrame(rows)
    lc_df.to_csv(exp_dir / "bkt3_learning_curve.csv", index=False, encoding="utf-8-sig")
    plot_learning_curve(lc_df, save_path=exp_dir / "bkt3_hinh1_learning_curve.png")
    return lc_df


def experiment_2_features(Xtr: np.ndarray, ytr: np.ndarray, mask: np.ndarray, exp_dir: Path, quick: bool) -> Tuple[pd.DataFrame, str]:
    """Thí nghiệm 2: So sánh 4 phương án dữ liệu/đặc trưng trên 5-Fold CV (fit trong fold)."""
    print("\n=== THÍ NGHIỆM 2: CẢI TIẾN DỮ LIỆU VÀ ĐẶC TRƯNG (5-FOLD CV) ===")
    epochs = 8 if quick else 15
    Xtr_sobel = extract_sobel_pooled_features(Xtr, mask)

    def scale_in_fold(X_tr_f: np.ndarray, X_va_f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        scaler = StandardScaler()
        return scaler.fit_transform(X_tr_f).astype(np.float32), scaler.transform(X_va_f).astype(np.float32)

    def pca_in_fold(X_tr_f: np.ndarray, X_va_f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n_comp = min(150, X_tr_f.shape[0] - 1, X_tr_f.shape[1])
        pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=SEED)
        return pca.fit_transform(X_tr_f).astype(np.float32), pca.transform(X_va_f).astype(np.float32)

    builder = lambda n_in: MLPNumPy(
        layer_sizes=[n_in, 128, 10],
        optimizer="adam",
        learning_rate=0.001,
        lr_decay=0.05,
        l2_lambda=1e-4,
        batch_size=128,
        epochs=epochs,
        patience=5,
        random_state=SEED,
    )

    specs = [
        ("Pixel chuẩn hóa [0, 1] (717 chiều)", "raw_717", Xtr, None),
        ("StandardScaler (fit trong fold, 717 chiều)", "standard_717", Xtr, scale_in_fold),
        ("PCA giữ 150 thành phần (fit trong fold)", "pca_150", Xtr, pca_in_fold),
        ("Pixel [0, 1] + Cạnh Sobel 14x14 (913 chiều)", "pixel_sobel_913", Xtr_sobel, None),
    ]

    rows = []
    for label, key, X_data, tfm in specs:
        res = run_cv_with_optional_transform(X_data, ytr, builder, transform_fn=tfm, n_splits=5, label=label)
        res["Feature_Set"] = label
        res["Feature_Key"] = key
        rows.append(res)

    feat_df = pd.DataFrame(rows)
    feat_df.to_csv(exp_dir / "bkt3_bang_dac_trung.csv", index=False, encoding="utf-8-sig")
    plot_feature_comparison(feat_df, save_path=exp_dir / "bkt3_hinh2_feature_comparison.png")

    best_idx = int(feat_df["CV_Accuracy_Mean"].idxmax())
    best_key = str(feat_df.loc[best_idx, "Feature_Key"])
    print(f"==> Phương án đặc trưng cao nhất trên CV: {feat_df.loc[best_idx, 'Feature_Set']} ({feat_df.loc[best_idx, 'CV_Accuracy_Mean']*100:.2f}%)")
    return feat_df, best_key


def experiment_3_hyperparams(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    mask: np.ndarray,
    best_feat_key: str,
    exp_dir: Path,
    quick: bool,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Thí nghiệm 3: Tối ưu hóa siêu tham số bằng 3-Fold CV (tuyệt đối không dùng tập test)."""
    print("\n=== THÍ NGHIỆM 3: TỐI ƯU HÓA SIÊU THAM SỐ (3-FOLD CV TRÊN TRAIN) ===")
    epochs = 8 if quick else 13

    if best_feat_key == "pixel_sobel_913":
        X_feat = extract_sobel_pooled_features(Xtr, mask)
        tfm = None
    elif best_feat_key == "standard_717":
        X_feat = Xtr
        def tfm(a, b):
            sc = StandardScaler()
            return sc.fit_transform(a).astype(np.float32), sc.transform(b).astype(np.float32)
    elif best_feat_key == "pca_150":
        X_feat = Xtr
        def tfm(a, b):
            nc = min(150, a.shape[0] - 1, a.shape[1])
            pca = PCA(n_components=nc, svd_solver="randomized", random_state=SEED)
            return pca.fit_transform(a).astype(np.float32), pca.transform(b).astype(np.float32)
    else:
        X_feat = Xtr
        tfm = None

    n_in = 150 if best_feat_key == "pca_150" else X_feat.shape[1]

    # Nhóm A: Bộ tối ưu và tốc độ học
    opt_candidates = [
        ("SGD thuần (lr=0.08)", dict(optimizer="sgd", momentum=0.0, learning_rate=0.08, lr_decay=0.0)),
        ("SGD+Mom0.9 (lr=0.05)", dict(optimizer="sgd", momentum=0.9, learning_rate=0.05, lr_decay=0.05)),
        ("SGD+Mom0.9 (lr=0.10)", dict(optimizer="sgd", momentum=0.9, learning_rate=0.10, lr_decay=0.05)),
        ("Adam (lr=0.0005)", dict(optimizer="adam", learning_rate=0.0005, lr_decay=0.05)),
        ("Adam (lr=0.001)", dict(optimizer="adam", learning_rate=0.001, lr_decay=0.05)),
        ("Adam (lr=0.002)", dict(optimizer="adam", learning_rate=0.002, lr_decay=0.05)),
    ]

    all_rows = []
    opt_rows = []
    for label, kw in opt_candidates:
        builder = lambda nf, k=kw: MLPNumPy([nf, 128, 10], l2_lambda=1e-4, batch_size=128, epochs=epochs, patience=4, random_state=SEED, **k)
        res = run_cv_with_optional_transform(X_feat, ytr, builder, transform_fn=tfm, n_splits=3, label=label)
        row = {
            "Group": "Optimizer_LR",
            "Label": label,
            "Hidden": "[128]",
            "Optimizer": kw["optimizer"],
            "Momentum": kw.get("momentum", 0.0),
            "Learning_Rate": kw["learning_rate"],
            "LR_Decay": kw.get("lr_decay", 0.0),
            "L2_Lambda": 1e-4,
            "Train_Acc_Mean": res["Train_Acc_Mean"],
            "Train_Acc_Std": res["Train_Acc_Std"],
            "Val_Acc_Mean": res["CV_Accuracy_Mean"],
            "Val_Acc_Std": res["CV_Accuracy_Std"],
            "Fit_Time_Mean": res["Fit_Time_Mean"],
        }
        opt_rows.append(row)
        all_rows.append(row)

    opt_df = pd.DataFrame(opt_rows)
    best_opt_row = opt_df.loc[int(opt_df["Val_Acc_Mean"].idxmax())]
    best_opt_kw = dict(
        optimizer=str(best_opt_row["Optimizer"]),
        momentum=float(best_opt_row["Momentum"]),
        learning_rate=float(best_opt_row["Learning_Rate"]),
        lr_decay=float(best_opt_row["LR_Decay"]),
    )

    # Nhóm B: Đường cong kiểm định theo hệ số phạt L2
    l2_values = [0.0, 1e-4, 5e-4, 1e-3, 5e-3]
    l2_rows = []
    for l2_val in l2_values:
        label = f"L2={l2_val:g}"
        builder = lambda nf, lv=l2_val: MLPNumPy([nf, 128, 10], l2_lambda=lv, batch_size=128, epochs=epochs, patience=4, random_state=SEED, **best_opt_kw)
        res = run_cv_with_optional_transform(X_feat, ytr, builder, transform_fn=tfm, n_splits=3, label=label)
        row = {
            "Group": "L2_Validation",
            "Label": label,
            "Hidden": "[128]",
            "Optimizer": best_opt_kw["optimizer"],
            "Momentum": best_opt_kw["momentum"],
            "Learning_Rate": best_opt_kw["learning_rate"],
            "LR_Decay": best_opt_kw["lr_decay"],
            "L2_Lambda": l2_val,
            "Train_Acc_Mean": res["Train_Acc_Mean"],
            "Train_Acc_Std": res["Train_Acc_Std"],
            "Val_Acc_Mean": res["CV_Accuracy_Mean"],
            "Val_Acc_Std": res["CV_Accuracy_Std"],
            "Fit_Time_Mean": res["Fit_Time_Mean"],
        }
        l2_rows.append(row)
        all_rows.append(row)

    l2_df = pd.DataFrame(l2_rows)
    best_l2 = float(l2_df.loc[int(l2_df["Val_Acc_Mean"].idxmax()), "L2_Lambda"])

    # Nhóm C: Khảo sát kiến trúc ẩn trên bộ tối ưu & L2 tốt nhất
    arch_candidates = [
        ("Kiến trúc [128]", [n_in, 128, 10]),
        ("Kiến trúc [256]", [n_in, 256, 10]),
        ("Kiến trúc [256, 128]", [n_in, 256, 128, 10]),
    ]
    arch_rows = []
    for label, layers in arch_candidates:
        builder = lambda nf, ls=layers: MLPNumPy(ls, l2_lambda=best_l2, batch_size=128, epochs=epochs, patience=4, random_state=SEED, **best_opt_kw)
        res = run_cv_with_optional_transform(X_feat, ytr, builder, transform_fn=tfm, n_splits=3, label=label)
        row = {
            "Group": "Architecture",
            "Label": label,
            "Hidden": str(layers[1:-1]),
            "Optimizer": best_opt_kw["optimizer"],
            "Momentum": best_opt_kw["momentum"],
            "Learning_Rate": best_opt_kw["learning_rate"],
            "LR_Decay": best_opt_kw["lr_decay"],
            "L2_Lambda": best_l2,
            "Train_Acc_Mean": res["Train_Acc_Mean"],
            "Train_Acc_Std": res["Train_Acc_Std"],
            "Val_Acc_Mean": res["CV_Accuracy_Mean"],
            "Val_Acc_Std": res["CV_Accuracy_Std"],
            "Fit_Time_Mean": res["Fit_Time_Mean"],
        }
        arch_rows.append(row)
        all_rows.append(row)

    arch_df = pd.DataFrame(arch_rows)
    best_arch_idx = int(arch_df["Val_Acc_Mean"].idxmax())
    best_layers = arch_candidates[best_arch_idx][1]

    hp_df = pd.DataFrame(all_rows)
    hp_df.to_csv(exp_dir / "bkt3_bang_sieu_tham_so.csv", index=False, encoding="utf-8-sig")
    plot_validation_curves(opt_df, l2_df, save_path=exp_dir / "bkt3_hinh3_validation_curves.png")

    best_cfg = {
        "layer_sizes": best_layers,
        "l2_lambda": best_l2,
        **best_opt_kw,
    }
    print(f"==> Cấu hình siêu tham số tối ưu trên CV: {best_cfg}")
    return hp_df, best_cfg


def experiment_4_and_5_ablation_and_final(
    Xtr: np.ndarray,
    Xte: np.ndarray,
    ytr: np.ndarray,
    yte: np.ndarray,
    mask: np.ndarray,
    best_feat_key: str,
    best_cfg: Dict[str, Any],
    exp_dir: Path,
    quick: bool,
) -> Dict[str, Any]:
    """Thí nghiệm 4 & 5: Ablation Study 5-Fold CV thống nhất + Đánh giá 1 lần trên Test Set + Độ ổn định."""
    print("\n=== THÍ NGHIỆM 4: ABLATION STUDY & THUẬT TOÁN TỔ HỢP (5-FOLD CV) ===")
    epochs = 10 if quick else 20
    Xtr_sobel = extract_sobel_pooled_features(Xtr, mask)
    Xte_sobel = extract_sobel_pooled_features(Xte, mask)

    def get_feat_pair(key: str) -> Tuple[np.ndarray, np.ndarray]:
        if key == "pixel_sobel_913":
            return Xtr_sobel, Xte_sobel
        return Xtr, Xte

    def get_fold_tfm(key: str):
        if key == "standard_717":
            def _s(a, b, c=None):
                sc = StandardScaler()
                a_t = sc.fit_transform(a).astype(np.float32)
                b_t = sc.transform(b).astype(np.float32)
                if c is None:
                    return a_t, b_t
                return a_t, b_t, sc.transform(c).astype(np.float32), sc
            return _s
        if key == "pca_150":
            def _p(a, b, c=None):
                nc = min(150, a.shape[0] - 1, a.shape[1])
                pca = PCA(n_components=nc, svd_solver="randomized", random_state=SEED)
                a_t = pca.fit_transform(a).astype(np.float32)
                b_t = pca.transform(b).astype(np.float32)
                if c is None:
                    return a_t, b_t
                return a_t, b_t, pca.transform(c).astype(np.float32), pca
            return _p
        return None

    Xtr_best, Xte_best = get_feat_pair(best_feat_key)
    tfm_best = get_fold_tfm(best_feat_key)

    # Tham chiếu trung thực các mô hình BKT2 đã chạy cùng dữ liệu & 5-fold seed=42 (nếu không ở chế độ quick)
    bkt2_csv = exp_dir / "bkt2_bang_so_sanh_mo_hinh.csv"
    bkt2_ref = {}
    if not quick and bkt2_csv.exists():
        b2_df = pd.read_csv(bkt2_csv)
        for _, r in b2_df.iterrows():
            bkt2_ref[str(r["Model"])] = r.to_dict()

    ablation_rows = []
    val_split = int(Xtr.shape[0] * 0.9)

    def eval_and_record(
        display_name: str,
        X_train_use: np.ndarray,
        X_test_use: np.ndarray,
        builder: Callable[[int], Any],
        tfm=None,
        reuse_bkt2_key: str = None,
    ):
        if reuse_bkt2_key and reuse_bkt2_key in bkt2_ref:
            r = bkt2_ref[reuse_bkt2_key]
            ablation_rows.append({
                "Model": display_name,
                "CV_Accuracy_Mean": float(r["CV_Accuracy_Mean"]),
                "CV_Accuracy_Std": float(r["CV_Accuracy_Std"]),
                "CV_MacroF1_Mean": float(r["CV_MacroF1_Mean"]),
                "CV_MacroF1_Std": float(r["CV_MacroF1_Std"]),
                "Test_Accuracy": float(r["Test_Accuracy"]),
                "Test_MacroF1": float(r["Test_MacroF1"]),
                "Fit_Time_Mean": float(r["Fit_Time_Mean"]),
                "Final_Fit_Time": float(r["Final_Fit_Time"]),
            })
            print(f"  [Tham chiếu BKT2] {display_name}: CV={r['CV_Accuracy_Mean']*100:.2f}±{r['CV_Accuracy_Std']*100:.2f}%, Test={r['Test_Accuracy']*100:.2f}%")
            return None

        cv_res = run_cv_with_optional_transform(X_train_use, ytr, builder, transform_fn=tfm, n_splits=5, label=display_name)

        # Huấn luyện 1 lần trên toàn bộ tập train và đánh giá 1 lần trên tập test
        X_tr_final, X_te_final = X_train_use, X_test_use
        X_tr_sub, y_tr_sub = X_tr_final[:val_split], ytr[:val_split]
        X_va_sub, y_va_sub = X_tr_final[val_split:], ytr[val_split:]
        t0 = time.time()
        if tfm is not None:
            X_tr_sub, X_va_sub, X_te_final, _ = tfm(X_tr_sub, X_va_sub, X_test_use)
        model = _fit_single_or_ensemble(lambda: builder(X_tr_sub.shape[1]), X_tr_sub, y_tr_sub, X_va_sub, y_va_sub)
        fit_t = time.time() - t0
        y_te_pred = model.predict(X_te_final)
        te_acc = float(accuracy_score(yte, y_te_pred))
        te_f1 = float(f1_score(yte, y_te_pred, average="macro"))

        ablation_rows.append({
            "Model": display_name,
            "CV_Accuracy_Mean": cv_res["CV_Accuracy_Mean"],
            "CV_Accuracy_Std": cv_res["CV_Accuracy_Std"],
            "CV_MacroF1_Mean": cv_res["CV_MacroF1_Mean"],
            "CV_MacroF1_Std": cv_res["CV_MacroF1_Std"],
            "Test_Accuracy": te_acc,
            "Test_MacroF1": te_f1,
            "Fit_Time_Mean": cv_res["Fit_Time_Mean"],
            "Final_Fit_Time": float(fit_t),
        })
        print(f"  ==> {display_name}: CV={cv_res['CV_Accuracy_Mean']*100:.2f}±{cv_res['CV_Accuracy_Std']*100:.2f}%, Test={te_acc*100:.2f}%, F1={te_f1:.4f}")
        return model

    # 1. Logistic Regression (tham chiếu BKT2)
    from sklearn.linear_model import LogisticRegression
    eval_and_record(
        "Logistic Regression Softmax (Baseline)",
        Xtr, Xte,
        lambda nf: LogisticRegression(solver="lbfgs", max_iter=30 if quick else 150, C=1.0, random_state=SEED),
        reuse_bkt2_key="Logistic Regression (Softmax)",
    )

    # 2. MLPNumPy BKT2 (tham chiếu BKT2)
    eval_and_record(
        "MLPNumPy BKT2 [717-128-10] (SGD thuần)",
        Xtr, Xte,
        lambda nf: MLPNumPy([nf, 128, 10], optimizer="sgd", learning_rate=0.08, l2_lambda=1e-4, epochs=epochs, patience=5, random_state=SEED),
        reuse_bkt2_key="MLPNumPy 1 lớp ẩn [717-128-10]",
    )

    # 3. Cải tiến tối ưu hóa (giữ nguyên kiến trúc 128 và dữ liệu gốc 717)
    opt_kw = {k: best_cfg[k] for k in ("optimizer", "momentum", "learning_rate", "lr_decay")}
    eval_and_record(
        f"+ Cải tiến tối ưu ({best_cfg['optimizer'].upper()}, lr={best_cfg['learning_rate']})",
        Xtr, Xte,
        lambda nf: MLPNumPy([nf, 128, 10], l2_lambda=1e-4, batch_size=128, epochs=epochs, patience=5, random_state=SEED, **opt_kw),
    )

    # 4. Cải tiến đặc trưng Sobel (đóng góp của kỹ thuật đặc trưng trên cùng kiến trúc 128)
    eval_and_record(
        "+ Đặc trưng cạnh Sobel (913 chiều, [128])",
        Xtr_sobel, Xte_sobel,
        lambda nf: MLPNumPy([nf, 128, 10], l2_lambda=1e-4, batch_size=128, epochs=epochs, patience=5, random_state=SEED, **opt_kw),
    )

    # 5. Mô hình đơn MLPNumPy tối ưu siêu tham số (kiến trúc + L2 + optimizer + đặc trưng tốt nhất)
    hidden_str = "-".join(str(x) for x in best_cfg["layer_sizes"][1:-1])
    best_single_name = f"MLPNumPy Tối ưu [{Xtr_best.shape[1]}-{hidden_str}-10]"
    best_single_model = eval_and_record(
        best_single_name,
        Xtr_best, Xte_best,
        lambda nf: MLPNumPy(
            [nf] + best_cfg["layer_sizes"][1:],
            l2_lambda=best_cfg["l2_lambda"],
            batch_size=128,
            epochs=epochs,
            patience=5,
            random_state=SEED,
            **opt_kw,
        ),
        tfm=tfm_best,
    )

    # 6. Thuật toán cây tổ hợp ExtraTreesClassifier (Scikit-learn)
    eval_and_record(
        "ExtraTreesClassifier (200 cây, đối chứng)",
        Xtr, Xte,
        lambda nf: ExtraTreesClassifier(n_estimators=50 if quick else 200, random_state=SEED, n_jobs=-1),
    )

    # 7. Tổ hợp bỏ phiếu mềm 3× MLPNumPy tối ưu (seed 42, 123, 2026)
    ensemble_name = f"Soft Voting Ensemble (3× MLPNumPy [{hidden_str}])"
    ensemble_model = eval_and_record(
        ensemble_name,
        Xtr_best, Xte_best,
        lambda nf: SoftVotingMLP(
            seeds=[42, 123, 2026],
            layer_sizes=[nf] + best_cfg["layer_sizes"][1:],
            l2_lambda=best_cfg["l2_lambda"],
            batch_size=128,
            epochs=epochs,
            patience=5,
            **opt_kw,
        ),
        tfm=tfm_best,
    )

    # 8. Đối chứng MLPClassifier Scikit-learn BKT2
    from sklearn.neural_network import MLPClassifier
    eval_and_record(
        "MLPClassifier Scikit-learn [717-128-10] (BKT2)",
        Xtr, Xte,
        lambda nf: MLPClassifier(hidden_layer_sizes=(128,), solver="sgd", alpha=1e-4, learning_rate_init=0.08, batch_size=128, max_iter=epochs, random_state=SEED),
        reuse_bkt2_key="MLPClassifier Scikit-learn [717-128-10]",
    )

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(exp_dir / "bkt3_bang_ablation.csv", index=False, encoding="utf-8-sig")
    plot_ablation_study(ablation_df, target_acc=97.0, save_path=exp_dir / "bkt3_hinh4_ablation_comparison.png")

    # === THÍ NGHIỆM 5: ĐÁNH GIÁ TỔNG QUÁT HÓA, ĐỘ ỔN ĐỊNH ĐA SEED & LƯU MÔ HÌNH ===
    print("\n=== THÍ NGHIỆM 5: ĐỘ ỔN ĐỊNH ĐA SEED & ĐÁNH GIÁ CUỐI CÙNG ===")
    # Chuẩn bị X_tr_sub/X_va_sub/X_te_final nếu có tfm_best
    X_tr_s, X_va_s = Xtr_best[:val_split], Xtr_best[val_split:]
    X_te_eval = Xte_best
    fitted_tfm_obj = None
    if tfm_best is not None:
        X_tr_s, X_va_s, X_te_eval, fitted_tfm_obj = tfm_best(X_tr_s, X_va_s, Xte_best)

    seed_rows = []
    saved_single_42 = None
    for s in [42, 123, 2026]:
        t0 = time.time()
        m_s = MLPNumPy(
            [X_tr_s.shape[1]] + best_cfg["layer_sizes"][1:],
            l2_lambda=best_cfg["l2_lambda"],
            batch_size=128,
            epochs=epochs,
            patience=5,
            random_state=s,
            **opt_kw,
        )
        m_s.fit(X_tr_s, ytr[:val_split], X_val=X_va_s, y_val=ytr[val_split:], verbose=False)
        fit_time = time.time() - t0

        t_inf0 = time.perf_counter()
        preds = m_s.predict(X_te_eval)
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / X_te_eval.shape[0]

        seed_rows.append({
            "Seed": s,
            "Test_Accuracy": float(accuracy_score(yte, preds)),
            "Test_MacroF1": float(f1_score(yte, preds, average="macro")),
            "Fit_Time_s": float(fit_time),
            "Latency_ms_per_image": float(inf_ms),
        })
        if s == 42:
            saved_single_42 = m_s

    # Đo độ trễ cho Soft Voting Ensemble trên cùng Test Set
    t_inf_ens = time.perf_counter()
    y_ens_pred = ensemble_model.predict(X_te_eval)
    ens_inf_ms = (time.perf_counter() - t_inf_ens) * 1000.0 / X_te_eval.shape[0]
    seed_rows.append({
        "Seed": "Ensemble (42+123+2026)",
        "Test_Accuracy": float(accuracy_score(yte, y_ens_pred)),
        "Test_MacroF1": float(f1_score(yte, y_ens_pred, average="macro")),
        "Fit_Time_s": float(sum(r["Fit_Time_s"] for r in seed_rows)),
        "Latency_ms_per_image": float(ens_inf_ms),
    })

    stab_df = pd.DataFrame(seed_rows)
    stab_df.to_csv(exp_dir / "bkt3_bang_on_dinh_test.csv", index=False, encoding="utf-8-sig")
    print(stab_df.to_string(index=False))

    # Tái tạo ma trận nhầm lẫn BKT2 trên Test Set để so sánh trực tiếp lỗi từng chữ số
    bkt2_m = MLPNumPy([Xtr.shape[1], 128, 10], optimizer="sgd", learning_rate=0.08, l2_lambda=1e-4, epochs=epochs, patience=5, random_state=SEED)
    bkt2_m.fit(Xtr[:val_split], ytr[:val_split], X_val=Xtr[val_split:], y_val=ytr[val_split:], verbose=False)
    cm_bkt2 = confusion_matrix(yte, bkt2_m.predict(Xte))

    # Mô hình cuối để báo cáo chi tiết lỗi: Soft Voting Ensemble (cao nhất) + lưu best_mlp_model.npz cho demo nhanh
    cm_final = confusion_matrix(yte, y_ens_pred)
    plot_final_error_comparison(
        cm_final,
        cm_bkt2,
        final_name=ensemble_name,
        save_path=exp_dir / "bkt3_hinh5_final_confusion_matrix.png",
    )

    rep_dict = classification_report(yte, y_ens_pred, output_dict=True, digits=4)
    pd.DataFrame(rep_dict).T.to_csv(exp_dir / "bkt3_bang_chi_tiet_cuoi.csv", encoding="utf-8-sig")

    total_err = int(np.sum(yte != y_ens_pred))
    wrong_pairs = []
    for i in range(10):
        for j in range(10):
            if i != j and cm_final[i, j] > 0:
                wrong_pairs.append({
                    "Cặp (Thực tế -> Dự đoán)": f"{i} -> {j}",
                    "Số mẫu nhầm": int(cm_final[i, j]),
                    "Tỉ lệ trên tổng lỗi (%)": float(cm_final[i, j] / max(total_err, 1) * 100.0),
                })
    pd.DataFrame(wrong_pairs).sort_values("Số mẫu nhầm", ascending=False).head(10).to_csv(
        exp_dir / "bkt3_bang_loi_cuoi.csv", index=False, encoding="utf-8-sig"
    )

    # Lưu mô hình đơn MLPNumPy tối ưu (seed=42) để demo.py nạp và suy diễn tức thì
    save_path = exp_dir / "best_mlp_model.npz"
    saved_single_42.save_model(save_path, feature_mode=best_feat_key)
    if fitted_tfm_obj is not None:
        tfm_path = exp_dir / "best_feature_transform.npz"
        if isinstance(fitted_tfm_obj, StandardScaler):
            np.savez_compressed(tfm_path, kind=np.asarray("standard_717"), mean=fitted_tfm_obj.mean_, scale=fitted_tfm_obj.scale_)
        elif isinstance(fitted_tfm_obj, PCA):
            np.savez_compressed(tfm_path, kind=np.asarray("pca_150"), mean=fitted_tfm_obj.mean_, components=fitted_tfm_obj.components_)
    print(f"[ĐÃ LƯU MÔ HÌNH DEMO]: {save_path} (feature_mode={best_feat_key})")

    return {
        "ablation_df": ablation_df,
        "stab_df": stab_df,
        "cm_bkt2": cm_bkt2,
        "cm_final": cm_final,
    }


def run_all_bkt3(quick_mode: bool = False) -> Dict[str, Any]:
    """Chạy toàn bộ 5 thí nghiệm của Bài kiểm tra 3."""
    exp_dir = DU_AN_DIR / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    Xtr, Xte, ytr, yte, mask = load_prepared_data()

    if quick_mode:
        print("[CHẾ ĐỘ NHANH --quick]: Rút gọn 3.000 train / 1.000 test để kiểm tra pipeline.")
        Xtr, ytr = Xtr[:3000], ytr[:3000]
        Xte, yte = Xte[:1000], yte[:1000]
    else:
        print(f"[CHẾ ĐỘ ĐẦY ĐỦ]: Train = {Xtr.shape[0]:,} mẫu, Test = {Xte.shape[0]:,} mẫu.")

    t_start = time.time()
    lc_df = experiment_1_learning_curve(Xtr, ytr, exp_dir, quick=quick_mode)
    feat_df, best_feat_key = experiment_2_features(Xtr, ytr, mask, exp_dir, quick=quick_mode)
    hp_df, best_cfg = experiment_3_hyperparams(Xtr, ytr, mask, best_feat_key, exp_dir, quick=quick_mode)
    final_res = experiment_4_and_5_ablation_and_final(
        Xtr, Xte, ytr, yte, mask, best_feat_key, best_cfg, exp_dir, quick=quick_mode
    )
    print(f"\nHOÀN TẤT TOÀN BỘ THỰC NGHIỆM BKT3 TRONG {time.time() - t_start:.1f} GIÂY!")
    return {
        "lc_df": lc_df,
        "feat_df": feat_df,
        "hp_df": hp_df,
        **final_res,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy toàn bộ thực nghiệm tối ưu hóa BKT3.")
    parser.add_argument("--quick", action="store_true", help="Chạy nhanh trên tập con để kiểm thử.")
    args = parser.parse_args()
    run_all_bkt3(quick_mode=args.quick)

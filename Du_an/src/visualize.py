"""Module trực quan hóa kết quả thực nghiệm (Loss curves, Confusion Matrix, Error Analysis)."""
from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

try:
    from src.data_loader import reconstruct_image
except ImportError:
    from data_loader import reconstruct_image


# Cấu hình phông chữ và phong cách vẽ nhất quán
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def plot_loss_and_accuracy(
    history: Dict[str, List[float]],
    title_suffix: str = "",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Vẽ đường cong hàm mất mát (Loss) và độ chính xác (Accuracy) theo từng epoch.

    Parameters:
    -----------
    history : Dict[str, List[float]]
        Từ điển chứa 'train_loss', 'val_loss', 'train_acc', 'val_acc'.
    title_suffix : str
        Hậu tố tiêu đề đồ thị (ví dụ: 'MLP 1 lớp ẩn [717-128-10]').
    save_path : Optional[Union[str, Path]]
        Đường dẫn lưu file ảnh (PNG).
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Đồ thị Hàm mất mát (Loss)
    ax1.plot(epochs, history["train_loss"], "b-o", markersize=4, label="Train Loss", linewidth=1.8)
    if "val_loss" in history and history["val_loss"]:
        ax1.plot(epochs, history["val_loss"], "r--s", markersize=4, label="Val Loss", linewidth=1.8)
    ax1.set_title(f"Đường cong hàm mất mát (Cross-Entropy Loss)\n{title_suffix}".strip(), fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Hàm mất mát J (kèm L2)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="upper right", frameon=True)

    # Đồ thị Độ chính xác (Accuracy)
    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], "b-o", markersize=4, label="Train Acc (%)", linewidth=1.8)
    if "val_acc" in history and history["val_acc"]:
        ax2.plot(epochs, [a * 100 for a in history["val_acc"]], "g--^", markersize=4, label="Val Acc (%)", linewidth=1.8)
    ax2.set_title(f"Độ chính xác theo từng Epoch\n{title_suffix}".strip(), fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("Độ chính xác (%)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_learning_curve(
    lc_df,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Vẽ đường cong học tập (Train & Val Accuracy ± Std) theo kích thước tập huấn luyện."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    models = list(dict.fromkeys(lc_df["Model"]))
    colors = ["#2b5c8f", "#d95f02"]
    y_min = max(50.0, float(min(lc_df["Train_Acc_Mean"].min(), lc_df["Val_Acc_Mean"].min())) * 100 - 2.0)

    for ax, model_name, color in zip(axes, models, colors):
        sub = lc_df[lc_df["Model"] == model_name].sort_values("Train_Size")
        sizes = sub["Train_Size"].to_numpy()
        tr_m = sub["Train_Acc_Mean"].to_numpy() * 100
        tr_s = sub["Train_Acc_Std"].to_numpy() * 100
        va_m = sub["Val_Acc_Mean"].to_numpy() * 100
        va_s = sub["Val_Acc_Std"].to_numpy() * 100

        ax.plot(sizes, tr_m, "o-", color=color, linewidth=2.0, label="Train Accuracy (%)")
        ax.fill_between(sizes, tr_m - tr_s, tr_m + tr_s, color=color, alpha=0.14)
        ax.plot(sizes, va_m, "s--", color="#2a9d8f", linewidth=2.0, label="Validation Accuracy (%)")
        ax.fill_between(sizes, va_m - va_s, va_m + va_s, color="#2a9d8f", alpha=0.16)

        ax.axhline(97.0, color="gray", linestyle=":", linewidth=1.2, label="Mốc mục tiêu (97,0%)")
        ax.set_title(model_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Số mẫu huấn luyện (ảnh)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="lower right", fontsize=8.8, frameon=True)

        for x_val, y_val in zip(sizes, va_m):
            ax.annotate(f"{y_val:.2f}%", (x_val, y_val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.3, color="#165952")

    axes[0].set_ylabel("Độ chính xác (%)", fontsize=10.5)
    axes[0].set_ylim(y_min, 100.8)
    fig.suptitle("Đường cong học tập (Learning Curve): So sánh trước và sau cải tiến tối ưu hóa", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_feature_comparison(
    feat_df,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """So sánh CV Accuracy ± Std và thời gian huấn luyện giữa các phương án đặc trưng."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9))
    labels = feat_df["Feature_Set"].tolist()
    y_pos = np.arange(len(labels))
    acc_m = feat_df["CV_Accuracy_Mean"].to_numpy() * 100
    acc_s = feat_df["CV_Accuracy_Std"].to_numpy() * 100
    times = feat_df["Fit_Time_Mean"].to_numpy()

    x1_min = max(50.0, float(np.min(acc_m - acc_s)) - 1.2)
    x1_max = min(101.2, float(np.max(acc_m + acc_s)) + 1.8)

    bars1 = ax1.barh(y_pos, acc_m, xerr=acc_s, capsize=4, color="#2b5c8f", alpha=0.88, height=0.55)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(x1_min, x1_max)
    ax1.set_xlabel("CV Accuracy 5-Fold (%)", fontsize=10)
    ax1.set_title("Độ chính xác theo phương án đặc trưng (TB ± ĐLC)", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.5)
    for bar, m_val, s_val in zip(bars1, acc_m, acc_s):
        ax1.text(m_val + s_val + 0.12, bar.get_y() + bar.get_height() / 2, f"{m_val:.2f}±{s_val:.2f}%", va="center", fontsize=8.8)

    bars2 = ax2.barh(y_pos, times, color="#e76f51", alpha=0.88, height=0.55)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(labels))
    ax2.invert_yaxis()
    ax2.set_xlim(0, float(np.max(times)) * 1.30)
    ax2.set_xlabel("Thời gian huấn luyện trung bình / fold (giây)", fontsize=10)
    ax2.set_title("Chi phí thời gian huấn luyện theo số chiều", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.5)
    for bar, t_val, n_f in zip(bars2, times, feat_df["N_Features"]):
        ax2.text(t_val + float(np.max(times)) * 0.02, bar.get_y() + bar.get_height() / 2, f"{t_val:.1f}s ({int(n_f)} chiều)", va="center", fontsize=8.8)

    fig.suptitle("Tác động của biến đổi dữ liệu và kỹ thuật đặc trưng (5-Fold CV)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_validation_curves(
    opt_df,
    l2_df,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Vẽ biểu đồ khảo sát bộ tối ưu/tốc độ học và đường cong kiểm định theo L2."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))

    # Subplot 1: So sánh Optimizer & Learning Rate
    x1 = np.arange(len(opt_df))
    acc_m = opt_df["Val_Acc_Mean"].to_numpy() * 100
    acc_s = opt_df["Val_Acc_Std"].to_numpy() * 100
    y1_min = max(50.0, float(np.min(acc_m - acc_s)) - 1.2)
    y1_max = min(100.5, float(np.max(acc_m + acc_s)) + 1.0)
    bars = ax1.bar(x1, acc_m, yerr=acc_s, capsize=4, color="#2a9d8f", alpha=0.9, width=0.58)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(opt_df["Label"].tolist(), rotation=22, ha="right", fontsize=8.8)
    ax1.set_ylim(y1_min, y1_max)
    ax1.set_ylabel("CV Accuracy (%)", fontsize=10)
    ax1.set_title("Khảo sát bộ tối ưu & tốc độ học (3-Fold CV)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    for bar, m_val, s_val in zip(bars, acc_m, acc_s):
        ax1.text(bar.get_x() + bar.get_width() / 2, m_val + s_val + 0.12, f"{m_val:.2f}%", ha="center", va="bottom", fontsize=8.4)

    # Subplot 2: Validation Curve theo hệ số L2
    x2 = np.arange(len(l2_df))
    tr_m = l2_df["Train_Acc_Mean"].to_numpy() * 100
    tr_s = l2_df["Train_Acc_Std"].to_numpy() * 100
    va_m = l2_df["Val_Acc_Mean"].to_numpy() * 100
    va_s = l2_df["Val_Acc_Std"].to_numpy() * 100
    y2_min = max(50.0, float(np.min(va_m - va_s)) - 1.2)
    y2_max = min(100.8, float(np.max(tr_m + tr_s)) + 0.8)

    ax2.plot(x2, tr_m, "o-", color="#2b5c8f", linewidth=2.0, label="Train Accuracy (%)")
    ax2.fill_between(x2, tr_m - tr_s, tr_m + tr_s, color="#2b5c8f", alpha=0.14)
    ax2.plot(x2, va_m, "s--", color="#e76f51", linewidth=2.0, label="Validation Accuracy (%)")
    ax2.fill_between(x2, va_m - va_s, va_m + va_s, color="#e76f51", alpha=0.16)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{v:g}" for v in l2_df["L2_Lambda"]], fontsize=9.5)
    ax2.set_xlabel("Hệ số chính quy hóa L2 (λ)", fontsize=10)
    ax2.set_ylabel("Độ chính xác (%)", fontsize=10)
    ax2.set_title("Đường cong kiểm định theo hệ số phạt L2", fontsize=11, fontweight="bold")
    ax2.set_ylim(y2_min, y2_max)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower left", fontsize=9, frameon=True)
    for xi, yi, si in zip(x2, va_m, va_s):
        ax2.annotate(f"{yi:.2f}%", (xi, yi - si), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8.4, color="#b5442a")

    fig.suptitle("Tối ưu hóa siêu tham số bằng kiểm định chéo trên tập huấn luyện", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_ablation_study(
    ablation_df,
    target_acc: float = 97.0,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Vẽ biểu đồ nghiên cứu loại trừ (Ablation Study) so sánh CV và Test Accuracy."""
    df_plot = ablation_df.copy()
    fig, ax = plt.subplots(figsize=(12.8, 6.4))
    y_pos = np.arange(len(df_plot))
    h = 0.36

    cv_m = df_plot["CV_Accuracy_Mean"].to_numpy() * 100
    cv_s = df_plot["CV_Accuracy_Std"].to_numpy() * 100
    te_m = df_plot["Test_Accuracy"].to_numpy() * 100

    x_min = max(50.0, float(min(np.min(cv_m - cv_s), np.min(te_m))) - 1.2)
    x_max = min(101.2, float(max(np.max(cv_m + cv_s), np.max(te_m))) + 1.4)

    bars1 = ax.barh(y_pos - h / 2, cv_m, height=h, xerr=cv_s, capsize=3, color="#2b5c8f", alpha=0.9, label="CV 5-Fold Accuracy (%)")
    bars2 = ax.barh(y_pos + h / 2, te_m, height=h, color="#2a9d8f", alpha=0.9, label="Test Accuracy (%)")

    ax.axvline(target_acc, color="#d62828", linestyle="--", linewidth=1.3, label=f"Mốc mục tiêu ({target_acc:.1f}%)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["Model"].tolist(), fontsize=9.3)
    ax.invert_yaxis()
    ax.set_xlim(x_min, x_max)
    ax.set_xlabel("Độ chính xác (%)", fontsize=10.5)
    ax.set_title("So sánh đóng góp từng bước cải tiến (Ablation Study) – Cùng dữ liệu & cách chia", fontsize=12, fontweight="bold", pad=30)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9.2, frameon=True)

    for b1, b2, c_v, c_s, t_v in zip(bars1, bars2, cv_m, cv_s, te_m):
        ax.text(c_v + c_s + 0.12, b1.get_y() + b1.get_height() / 2, f"{c_v:.2f}±{c_s:.2f}%", va="center", fontsize=8.2, color="#1d3f66")
        ax.text(t_v + 0.12, b2.get_y() + b2.get_height() / 2, f"{t_v:.2f}%", va="center", fontsize=8.2, color="#1b6b62")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_final_error_comparison(
    cm_final: np.ndarray,
    cm_bkt2: np.ndarray,
    final_name: str = "Mô hình cuối sau cải tiến",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Vẽ ma trận nhầm lẫn mô hình cuối và đối chiếu số mẫu đoán sai từng lớp so với BKT2."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    classes = [str(i) for i in range(10)]

    sns.heatmap(
        cm_final,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar=True,
        ax=ax1,
        linewidths=0.4,
    )
    ax1.set_title(f"Ma trận nhầm lẫn trên Test Set (10.000 ảnh)\n{final_name}", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Nhãn dự đoán", fontsize=10)
    ax1.set_ylabel("Nhãn thực tế", fontsize=10)

    err_bkt2 = cm_bkt2.sum(axis=1) - np.diag(cm_bkt2)
    err_final = cm_final.sum(axis=1) - np.diag(cm_final)
    x = np.arange(10)
    w = 0.38
    b1 = ax2.bar(x - w / 2, err_bkt2, width=w, color="#e76f51", alpha=0.88, label=f"BKT2 MLPNumPy (Tổng lỗi: {int(err_bkt2.sum())})")
    b2 = ax2.bar(x + w / 2, err_final, width=w, color="#2a9d8f", alpha=0.92, label=f"Mô hình cuối (Tổng lỗi: {int(err_final.sum())})")

    ax2.set_xticks(x)
    ax2.set_xticklabels(classes, fontsize=10)
    ax2.set_xlabel("Chữ số (0–9)", fontsize=10)
    ax2.set_ylabel("Số ảnh dự đoán sai (ảnh)", fontsize=10)
    ax2.set_title("So sánh số lỗi theo từng chữ số trên Test Set (Trước vs Sau cải tiến)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylim(0, max(int(err_bkt2.max()), int(err_final.max())) * 1.18)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=9, frameon=True)

    for rect in b1:
        v = int(rect.get_height())
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.6, str(v), ha="center", va="bottom", fontsize=8.2, color="#b5442a")
    for rect in b2:
        v = int(rect.get_height())
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.6, str(v), ha="center", va="bottom", fontsize=8.2, color="#1b6b62")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    title: str = "Ma trận nhầm lẫn (Confusion Matrix)",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Vẽ biểu đồ nhiệt ma trận nhầm lẫn chuẩn hóa kèm số lượng tuyệt đối.

    Parameters:
    -----------
    cm : np.ndarray, shape (n_classes, n_classes)
        Ma trận nhầm lẫn.
    class_names : Optional[List[str]]
        Tên các lớp (mặc định '0'..'9').
    save_path : Optional[Union[str, Path]]
        Đường dẫn lưu ảnh.
    """
    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Nhãn dự đoán (Predicted Label)", fontsize=11, labelpad=8)
    ax.set_ylabel("Nhãn thực tế (True Label)", fontsize=11, labelpad=8)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_learning_curve(
    lc_df,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Vẽ đường cong học tập (Train & Val Accuracy ± Std) theo kích thước tập huấn luyện."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    models = list(dict.fromkeys(lc_df["Model"]))
    colors = ["#2b5c8f", "#d95f02"]
    y_min = max(50.0, float(min(lc_df["Train_Acc_Mean"].min(), lc_df["Val_Acc_Mean"].min())) * 100 - 2.0)

    for ax, model_name, color in zip(axes, models, colors):
        sub = lc_df[lc_df["Model"] == model_name].sort_values("Train_Size")
        sizes = sub["Train_Size"].to_numpy()
        tr_m = sub["Train_Acc_Mean"].to_numpy() * 100
        tr_s = sub["Train_Acc_Std"].to_numpy() * 100
        va_m = sub["Val_Acc_Mean"].to_numpy() * 100
        va_s = sub["Val_Acc_Std"].to_numpy() * 100

        ax.plot(sizes, tr_m, "o-", color=color, linewidth=2.0, label="Train Accuracy (%)")
        ax.fill_between(sizes, tr_m - tr_s, tr_m + tr_s, color=color, alpha=0.14)
        ax.plot(sizes, va_m, "s--", color="#2a9d8f", linewidth=2.0, label="Validation Accuracy (%)")
        ax.fill_between(sizes, va_m - va_s, va_m + va_s, color="#2a9d8f", alpha=0.16)

        ax.axhline(97.0, color="gray", linestyle=":", linewidth=1.2, label="Mốc mục tiêu (97,0%)")
        ax.set_title(model_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Số mẫu huấn luyện (ảnh)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="lower right", fontsize=8.8, frameon=True)

        for x_val, y_val in zip(sizes, va_m):
            ax.annotate(f"{y_val:.2f}%", (x_val, y_val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.3, color="#165952")

    axes[0].set_ylabel("Độ chính xác (%)", fontsize=10.5)
    axes[0].set_ylim(y_min, 100.8)
    fig.suptitle("Đường cong học tập (Learning Curve): So sánh trước và sau cải tiến tối ưu hóa", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_feature_comparison(
    feat_df,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """So sánh CV Accuracy ± Std và thời gian huấn luyện giữa các phương án đặc trưng."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9))
    labels = feat_df["Feature_Set"].tolist()
    y_pos = np.arange(len(labels))
    acc_m = feat_df["CV_Accuracy_Mean"].to_numpy() * 100
    acc_s = feat_df["CV_Accuracy_Std"].to_numpy() * 100
    times = feat_df["Fit_Time_Mean"].to_numpy()

    x1_min = max(50.0, float(np.min(acc_m - acc_s)) - 1.2)
    x1_max = min(101.2, float(np.max(acc_m + acc_s)) + 1.8)

    bars1 = ax1.barh(y_pos, acc_m, xerr=acc_s, capsize=4, color="#2b5c8f", alpha=0.88, height=0.55)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(x1_min, x1_max)
    ax1.set_xlabel("CV Accuracy 5-Fold (%)", fontsize=10)
    ax1.set_title("Độ chính xác theo phương án đặc trưng (TB ± ĐLC)", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.5)
    for bar, m_val, s_val in zip(bars1, acc_m, acc_s):
        ax1.text(m_val + s_val + 0.12, bar.get_y() + bar.get_height() / 2, f"{m_val:.2f}±{s_val:.2f}%", va="center", fontsize=8.8)

    bars2 = ax2.barh(y_pos, times, color="#e76f51", alpha=0.88, height=0.55)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(labels))
    ax2.invert_yaxis()
    ax2.set_xlim(0, float(np.max(times)) * 1.30)
    ax2.set_xlabel("Thời gian huấn luyện trung bình / fold (giây)", fontsize=10)
    ax2.set_title("Chi phí thời gian huấn luyện theo số chiều", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.5)
    for bar, t_val, n_f in zip(bars2, times, feat_df["N_Features"]):
        ax2.text(t_val + float(np.max(times)) * 0.02, bar.get_y() + bar.get_height() / 2, f"{t_val:.1f}s ({int(n_f)} chiều)", va="center", fontsize=8.8)

    fig.suptitle("Tác động của biến đổi dữ liệu và kỹ thuật đặc trưng (5-Fold CV)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_validation_curves(
    opt_df,
    l2_df,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Vẽ biểu đồ khảo sát bộ tối ưu/tốc độ học và đường cong kiểm định theo L2."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))

    # Subplot 1: So sánh Optimizer & Learning Rate
    x1 = np.arange(len(opt_df))
    acc_m = opt_df["Val_Acc_Mean"].to_numpy() * 100
    acc_s = opt_df["Val_Acc_Std"].to_numpy() * 100
    y1_min = max(50.0, float(np.min(acc_m - acc_s)) - 1.2)
    y1_max = min(100.5, float(np.max(acc_m + acc_s)) + 1.0)
    bars = ax1.bar(x1, acc_m, yerr=acc_s, capsize=4, color="#2a9d8f", alpha=0.9, width=0.58)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(opt_df["Label"].tolist(), rotation=22, ha="right", fontsize=8.8)
    ax1.set_ylim(y1_min, y1_max)
    ax1.set_ylabel("CV Accuracy (%)", fontsize=10)
    ax1.set_title("Khảo sát bộ tối ưu & tốc độ học (3-Fold CV)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    for bar, m_val, s_val in zip(bars, acc_m, acc_s):
        ax1.text(bar.get_x() + bar.get_width() / 2, m_val + s_val + 0.12, f"{m_val:.2f}%", ha="center", va="bottom", fontsize=8.4)

    # Subplot 2: Validation Curve theo hệ số L2
    x2 = np.arange(len(l2_df))
    tr_m = l2_df["Train_Acc_Mean"].to_numpy() * 100
    tr_s = l2_df["Train_Acc_Std"].to_numpy() * 100
    va_m = l2_df["Val_Acc_Mean"].to_numpy() * 100
    va_s = l2_df["Val_Acc_Std"].to_numpy() * 100
    y2_min = max(50.0, float(np.min(va_m - va_s)) - 1.2)
    y2_max = min(100.8, float(np.max(tr_m + tr_s)) + 0.8)

    ax2.plot(x2, tr_m, "o-", color="#2b5c8f", linewidth=2.0, label="Train Accuracy (%)")
    ax2.fill_between(x2, tr_m - tr_s, tr_m + tr_s, color="#2b5c8f", alpha=0.14)
    ax2.plot(x2, va_m, "s--", color="#e76f51", linewidth=2.0, label="Validation Accuracy (%)")
    ax2.fill_between(x2, va_m - va_s, va_m + va_s, color="#e76f51", alpha=0.16)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{v:g}" for v in l2_df["L2_Lambda"]], fontsize=9.5)
    ax2.set_xlabel("Hệ số chính quy hóa L2 (λ)", fontsize=10)
    ax2.set_ylabel("Độ chính xác (%)", fontsize=10)
    ax2.set_title("Đường cong kiểm định theo hệ số phạt L2", fontsize=11, fontweight="bold")
    ax2.set_ylim(y2_min, y2_max)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower left", fontsize=9, frameon=True)
    for xi, yi, si in zip(x2, va_m, va_s):
        ax2.annotate(f"{yi:.2f}%", (xi, yi - si), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8.4, color="#b5442a")

    fig.suptitle("Tối ưu hóa siêu tham số bằng kiểm định chéo trên tập huấn luyện", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_ablation_study(
    ablation_df,
    target_acc: float = 97.0,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Vẽ biểu đồ nghiên cứu loại trừ (Ablation Study) so sánh CV và Test Accuracy."""
    df_plot = ablation_df.copy()
    fig, ax = plt.subplots(figsize=(12.8, 6.4))
    y_pos = np.arange(len(df_plot))
    h = 0.36

    cv_m = df_plot["CV_Accuracy_Mean"].to_numpy() * 100
    cv_s = df_plot["CV_Accuracy_Std"].to_numpy() * 100
    te_m = df_plot["Test_Accuracy"].to_numpy() * 100

    x_min = max(50.0, float(min(np.min(cv_m - cv_s), np.min(te_m))) - 1.2)
    x_max = min(101.2, float(max(np.max(cv_m + cv_s), np.max(te_m))) + 1.4)

    bars1 = ax.barh(y_pos - h / 2, cv_m, height=h, xerr=cv_s, capsize=3, color="#2b5c8f", alpha=0.9, label="CV 5-Fold Accuracy (%)")
    bars2 = ax.barh(y_pos + h / 2, te_m, height=h, color="#2a9d8f", alpha=0.9, label="Test Accuracy (%)")

    ax.axvline(target_acc, color="#d62828", linestyle="--", linewidth=1.3, label=f"Mốc mục tiêu ({target_acc:.1f}%)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["Model"].tolist(), fontsize=9.3)
    ax.invert_yaxis()
    ax.set_xlim(x_min, x_max)
    ax.set_xlabel("Độ chính xác (%)", fontsize=10.5)
    ax.set_title("So sánh đóng góp từng bước cải tiến (Ablation Study) – Cùng dữ liệu & cách chia", fontsize=12, fontweight="bold", pad=30)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9.2, frameon=True)

    for b1, b2, c_v, c_s, t_v in zip(bars1, bars2, cv_m, cv_s, te_m):
        ax.text(c_v + c_s + 0.12, b1.get_y() + b1.get_height() / 2, f"{c_v:.2f}±{c_s:.2f}%", va="center", fontsize=8.2, color="#1d3f66")
        ax.text(t_v + 0.12, b2.get_y() + b2.get_height() / 2, f"{t_v:.2f}%", va="center", fontsize=8.2, color="#1b6b62")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_final_error_comparison(
    cm_final: np.ndarray,
    cm_bkt2: np.ndarray,
    final_name: str = "Mô hình cuối sau cải tiến",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Vẽ ma trận nhầm lẫn mô hình cuối và đối chiếu số mẫu đoán sai từng lớp so với BKT2."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    classes = [str(i) for i in range(10)]

    sns.heatmap(
        cm_final,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar=True,
        ax=ax1,
        linewidths=0.4,
    )
    ax1.set_title(f"Ma trận nhầm lẫn trên Test Set (10.000 ảnh)\n{final_name}", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Nhãn dự đoán", fontsize=10)
    ax1.set_ylabel("Nhãn thực tế", fontsize=10)

    err_bkt2 = cm_bkt2.sum(axis=1) - np.diag(cm_bkt2)
    err_final = cm_final.sum(axis=1) - np.diag(cm_final)
    x = np.arange(10)
    w = 0.38
    b1 = ax2.bar(x - w / 2, err_bkt2, width=w, color="#e76f51", alpha=0.88, label=f"BKT2 MLPNumPy (Tổng lỗi: {int(err_bkt2.sum())})")
    b2 = ax2.bar(x + w / 2, err_final, width=w, color="#2a9d8f", alpha=0.92, label=f"Mô hình cuối (Tổng lỗi: {int(err_final.sum())})")

    ax2.set_xticks(x)
    ax2.set_xticklabels(classes, fontsize=10)
    ax2.set_xlabel("Chữ số (0–9)", fontsize=10)
    ax2.set_ylabel("Số ảnh dự đoán sai (ảnh)", fontsize=10)
    ax2.set_title("So sánh số lỗi theo từng chữ số trên Test Set (Trước vs Sau cải tiến)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylim(0, max(int(err_bkt2.max()), int(err_final.max())) * 1.18)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=9, frameon=True)

    for rect in b1:
        v = int(rect.get_height())
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.6, str(v), ha="center", va="bottom", fontsize=8.2, color="#b5442a")
    for rect in b2:
        v = int(rect.get_height())
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.6, str(v), ha="center", va="bottom", fontsize=8.2, color="#1b6b62")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_misclassified_examples(
    X_reduced: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    n_samples: int = 12,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Trực quan hóa các mẫu chữ số viết tay bị mô hình dự đoán sai.

    Tái tạo ảnh 28x28 từ không gian 717 đặc trưng nhờ mask và hiển thị:
    Nhãn thật, Nhãn dự đoán và Độ tin cậy (Confidence).
    """
    wrong_indices = np.where(y_true != y_pred)[0]
    selected_indices = wrong_indices[:n_samples]

    cols = 4
    rows = int(np.ceil(len(selected_indices) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.2 * rows))
    axes = np.atleast_1d(axes).ravel()

    # Khôi phục ảnh 28x28
    images_28x28 = reconstruct_image(X_reduced[selected_indices], mask)

    for i, idx in enumerate(selected_indices):
        img = images_28x28[i]
        true_lbl = y_true[idx]
        pred_lbl = y_pred[idx]
        conf = y_prob[idx, pred_lbl] * 100

        axes[i].imshow(img, cmap="gray_r", interpolation="nearest")
        axes[i].set_title(
            f"Thật: {true_lbl} | Đoán: {pred_lbl}\n(Độ tin cậy: {conf:.1f}%)",
            fontsize=9.5,
            color="darkred",
            fontweight="bold",
        )
        axes[i].axis("off")

    for j in range(len(selected_indices), len(axes)):
        axes[j].axis("off")

    fig.suptitle("Phân tích lỗi: Các mẫu chữ số MNIST bị mô hình nhận dạng sai", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_cv_comparison(
    cv_summary_df,
    metric_cols: List[str] = ["Accuracy", "Macro_F1"],
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Vẽ biểu đồ cột so sánh kết quả 5-Fold Cross Validation giữa các mô hình kèm thanh sai số (std)."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(cv_summary_df))
    width = 0.35

    # Lấy giá trị mean và std
    acc_mean = cv_summary_df["CV_Accuracy_Mean"] * 100
    acc_std = cv_summary_df["CV_Accuracy_Std"] * 100
    f1_mean = cv_summary_df["CV_MacroF1_Mean"] * 100
    f1_std = cv_summary_df["CV_MacroF1_Std"] * 100

    rects1 = ax.bar(x - width / 2, acc_mean, width, yerr=acc_std, capsize=4, label="CV Accuracy (%)", color="#2b5c8f", alpha=0.9)
    rects2 = ax.bar(x + width / 2, f1_mean, width, yerr=f1_std, capsize=4, label="CV Macro-F1 (%)", color="#2a9d8f", alpha=0.9)

    ax.set_ylabel("Điểm số (%)", fontsize=11)
    ax.set_title("So sánh hiệu năng kiểm định chéo 5-Fold (Trung bình ± Độ lệch chuẩn)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(cv_summary_df["Model"], rotation=12, ha="right", fontsize=9.5)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)

    # Đánh số trên cột
    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h + 2), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h + 2), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_learning_curve(
    lc_df,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Vẽ đường cong học tập (Train & Val Accuracy ± Std) theo kích thước tập huấn luyện."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    models = list(dict.fromkeys(lc_df["Model"]))
    colors = ["#2b5c8f", "#d95f02"]
    y_min = max(50.0, float(min(lc_df["Train_Acc_Mean"].min(), lc_df["Val_Acc_Mean"].min())) * 100 - 2.0)

    for ax, model_name, color in zip(axes, models, colors):
        sub = lc_df[lc_df["Model"] == model_name].sort_values("Train_Size")
        sizes = sub["Train_Size"].to_numpy()
        tr_m = sub["Train_Acc_Mean"].to_numpy() * 100
        tr_s = sub["Train_Acc_Std"].to_numpy() * 100
        va_m = sub["Val_Acc_Mean"].to_numpy() * 100
        va_s = sub["Val_Acc_Std"].to_numpy() * 100

        ax.plot(sizes, tr_m, "o-", color=color, linewidth=2.0, label="Train Accuracy (%)")
        ax.fill_between(sizes, tr_m - tr_s, tr_m + tr_s, color=color, alpha=0.14)
        ax.plot(sizes, va_m, "s--", color="#2a9d8f", linewidth=2.0, label="Validation Accuracy (%)")
        ax.fill_between(sizes, va_m - va_s, va_m + va_s, color="#2a9d8f", alpha=0.16)

        ax.axhline(97.0, color="gray", linestyle=":", linewidth=1.2, label="Mốc mục tiêu (97,0%)")
        ax.set_title(model_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Số mẫu huấn luyện (ảnh)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="lower right", fontsize=8.8, frameon=True)

        for x_val, y_val in zip(sizes, va_m):
            ax.annotate(f"{y_val:.2f}%", (x_val, y_val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.3, color="#165952")

    axes[0].set_ylabel("Độ chính xác (%)", fontsize=10.5)
    axes[0].set_ylim(y_min, 100.8)
    fig.suptitle("Đường cong học tập (Learning Curve): So sánh trước và sau cải tiến tối ưu hóa", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_feature_comparison(
    feat_df,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """So sánh CV Accuracy ± Std và thời gian huấn luyện giữa các phương án đặc trưng."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9))
    labels = feat_df["Feature_Set"].tolist()
    y_pos = np.arange(len(labels))
    acc_m = feat_df["CV_Accuracy_Mean"].to_numpy() * 100
    acc_s = feat_df["CV_Accuracy_Std"].to_numpy() * 100
    times = feat_df["Fit_Time_Mean"].to_numpy()

    x1_min = max(50.0, float(np.min(acc_m - acc_s)) - 1.2)
    x1_max = min(101.2, float(np.max(acc_m + acc_s)) + 1.8)

    bars1 = ax1.barh(y_pos, acc_m, xerr=acc_s, capsize=4, color="#2b5c8f", alpha=0.88, height=0.55)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(x1_min, x1_max)
    ax1.set_xlabel("CV Accuracy 5-Fold (%)", fontsize=10)
    ax1.set_title("Độ chính xác theo phương án đặc trưng (TB ± ĐLC)", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.5)
    for bar, m_val, s_val in zip(bars1, acc_m, acc_s):
        ax1.text(m_val + s_val + 0.12, bar.get_y() + bar.get_height() / 2, f"{m_val:.2f}±{s_val:.2f}%", va="center", fontsize=8.8)

    bars2 = ax2.barh(y_pos, times, color="#e76f51", alpha=0.88, height=0.55)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(labels))
    ax2.invert_yaxis()
    ax2.set_xlim(0, float(np.max(times)) * 1.30)
    ax2.set_xlabel("Thời gian huấn luyện trung bình / fold (giây)", fontsize=10)
    ax2.set_title("Chi phí thời gian huấn luyện theo số chiều", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.5)
    for bar, t_val, n_f in zip(bars2, times, feat_df["N_Features"]):
        ax2.text(t_val + float(np.max(times)) * 0.02, bar.get_y() + bar.get_height() / 2, f"{t_val:.1f}s ({int(n_f)} chiều)", va="center", fontsize=8.8)

    fig.suptitle("Tác động của biến đổi dữ liệu và kỹ thuật đặc trưng (5-Fold CV)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_validation_curves(
    opt_df,
    l2_df,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Vẽ biểu đồ khảo sát bộ tối ưu/tốc độ học và đường cong kiểm định theo L2."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))

    # Subplot 1: So sánh Optimizer & Learning Rate
    x1 = np.arange(len(opt_df))
    acc_m = opt_df["Val_Acc_Mean"].to_numpy() * 100
    acc_s = opt_df["Val_Acc_Std"].to_numpy() * 100
    y1_min = max(50.0, float(np.min(acc_m - acc_s)) - 1.2)
    y1_max = min(100.5, float(np.max(acc_m + acc_s)) + 1.0)
    bars = ax1.bar(x1, acc_m, yerr=acc_s, capsize=4, color="#2a9d8f", alpha=0.9, width=0.58)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(opt_df["Label"].tolist(), rotation=22, ha="right", fontsize=8.8)
    ax1.set_ylim(y1_min, y1_max)
    ax1.set_ylabel("CV Accuracy (%)", fontsize=10)
    ax1.set_title("Khảo sát bộ tối ưu & tốc độ học (3-Fold CV)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    for bar, m_val, s_val in zip(bars, acc_m, acc_s):
        ax1.text(bar.get_x() + bar.get_width() / 2, m_val + s_val + 0.12, f"{m_val:.2f}%", ha="center", va="bottom", fontsize=8.4)

    # Subplot 2: Validation Curve theo hệ số L2
    x2 = np.arange(len(l2_df))
    tr_m = l2_df["Train_Acc_Mean"].to_numpy() * 100
    tr_s = l2_df["Train_Acc_Std"].to_numpy() * 100
    va_m = l2_df["Val_Acc_Mean"].to_numpy() * 100
    va_s = l2_df["Val_Acc_Std"].to_numpy() * 100
    y2_min = max(50.0, float(np.min(va_m - va_s)) - 1.2)
    y2_max = min(100.8, float(np.max(tr_m + tr_s)) + 0.8)

    ax2.plot(x2, tr_m, "o-", color="#2b5c8f", linewidth=2.0, label="Train Accuracy (%)")
    ax2.fill_between(x2, tr_m - tr_s, tr_m + tr_s, color="#2b5c8f", alpha=0.14)
    ax2.plot(x2, va_m, "s--", color="#e76f51", linewidth=2.0, label="Validation Accuracy (%)")
    ax2.fill_between(x2, va_m - va_s, va_m + va_s, color="#e76f51", alpha=0.16)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{v:g}" for v in l2_df["L2_Lambda"]], fontsize=9.5)
    ax2.set_xlabel("Hệ số chính quy hóa L2 (λ)", fontsize=10)
    ax2.set_ylabel("Độ chính xác (%)", fontsize=10)
    ax2.set_title("Đường cong kiểm định theo hệ số phạt L2", fontsize=11, fontweight="bold")
    ax2.set_ylim(y2_min, y2_max)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower left", fontsize=9, frameon=True)
    for xi, yi, si in zip(x2, va_m, va_s):
        ax2.annotate(f"{yi:.2f}%", (xi, yi - si), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8.4, color="#b5442a")

    fig.suptitle("Tối ưu hóa siêu tham số bằng kiểm định chéo trên tập huấn luyện", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_ablation_study(
    ablation_df,
    target_acc: float = 97.0,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Vẽ biểu đồ nghiên cứu loại trừ (Ablation Study) so sánh CV và Test Accuracy."""
    df_plot = ablation_df.copy()
    fig, ax = plt.subplots(figsize=(12.8, 6.4))
    y_pos = np.arange(len(df_plot))
    h = 0.36

    cv_m = df_plot["CV_Accuracy_Mean"].to_numpy() * 100
    cv_s = df_plot["CV_Accuracy_Std"].to_numpy() * 100
    te_m = df_plot["Test_Accuracy"].to_numpy() * 100

    x_min = max(50.0, float(min(np.min(cv_m - cv_s), np.min(te_m))) - 1.2)
    x_max = min(101.2, float(max(np.max(cv_m + cv_s), np.max(te_m))) + 1.4)

    bars1 = ax.barh(y_pos - h / 2, cv_m, height=h, xerr=cv_s, capsize=3, color="#2b5c8f", alpha=0.9, label="CV 5-Fold Accuracy (%)")
    bars2 = ax.barh(y_pos + h / 2, te_m, height=h, color="#2a9d8f", alpha=0.9, label="Test Accuracy (%)")

    ax.axvline(target_acc, color="#d62828", linestyle="--", linewidth=1.3, label=f"Mốc mục tiêu ({target_acc:.1f}%)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["Model"].tolist(), fontsize=9.3)
    ax.invert_yaxis()
    ax.set_xlim(x_min, x_max)
    ax.set_xlabel("Độ chính xác (%)", fontsize=10.5)
    ax.set_title("So sánh đóng góp từng bước cải tiến (Ablation Study) – Cùng dữ liệu & cách chia", fontsize=12, fontweight="bold", pad=30)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9.2, frameon=True)

    for b1, b2, c_v, c_s, t_v in zip(bars1, bars2, cv_m, cv_s, te_m):
        ax.text(c_v + c_s + 0.12, b1.get_y() + b1.get_height() / 2, f"{c_v:.2f}±{c_s:.2f}%", va="center", fontsize=8.2, color="#1d3f66")
        ax.text(t_v + 0.12, b2.get_y() + b2.get_height() / 2, f"{t_v:.2f}%", va="center", fontsize=8.2, color="#1b6b62")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_final_error_comparison(
    cm_final: np.ndarray,
    cm_bkt2: np.ndarray,
    final_name: str = "Mô hình cuối sau cải tiến",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Vẽ ma trận nhầm lẫn mô hình cuối và đối chiếu số mẫu đoán sai từng lớp so với BKT2."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    classes = [str(i) for i in range(10)]

    sns.heatmap(
        cm_final,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar=True,
        ax=ax1,
        linewidths=0.4,
    )
    ax1.set_title(f"Ma trận nhầm lẫn trên Test Set (10.000 ảnh)\n{final_name}", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Nhãn dự đoán", fontsize=10)
    ax1.set_ylabel("Nhãn thực tế", fontsize=10)

    err_bkt2 = cm_bkt2.sum(axis=1) - np.diag(cm_bkt2)
    err_final = cm_final.sum(axis=1) - np.diag(cm_final)
    x = np.arange(10)
    w = 0.38
    b1 = ax2.bar(x - w / 2, err_bkt2, width=w, color="#e76f51", alpha=0.88, label=f"BKT2 MLPNumPy (Tổng lỗi: {int(err_bkt2.sum())})")
    b2 = ax2.bar(x + w / 2, err_final, width=w, color="#2a9d8f", alpha=0.92, label=f"Mô hình cuối (Tổng lỗi: {int(err_final.sum())})")

    ax2.set_xticks(x)
    ax2.set_xticklabels(classes, fontsize=10)
    ax2.set_xlabel("Chữ số (0–9)", fontsize=10)
    ax2.set_ylabel("Số ảnh dự đoán sai (ảnh)", fontsize=10)
    ax2.set_title("So sánh số lỗi theo từng chữ số trên Test Set (Trước vs Sau cải tiến)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylim(0, max(int(err_bkt2.max()), int(err_final.max())) * 1.18)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=9, frameon=True)

    for rect in b1:
        v = int(rect.get_height())
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.6, str(v), ha="center", va="bottom", fontsize=8.2, color="#b5442a")
    for rect in b2:
        v = int(rect.get_height())
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.6, str(v), ha="center", va="bottom", fontsize=8.2, color="#1b6b62")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig

import sys

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    Normalizer
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

def load_iris_dataframe():
    """Tải tập dữ liệu Iris và chuyển đổi sang Pandas DataFrame."""
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['target'] = iris.target
    df['species'] = [iris.target_names[i] for i in iris.target]
    return iris, df

def compare_scalers_on_iris():
    iris, df = load_iris_dataframe()
    X = df[iris.feature_names]
    y = df['target']

    print("=================================================================")
    print("1. DỮ LIỆU GỐC TẬP IRIS (TRƯỚC KHI CHUẨN HÓA)")
    print("=================================================================")
    stats = pd.DataFrame({
        'Min': X.min(),
        'Max': X.max(),
        'Mean': X.mean(),
        'Std': X.std()
    })
    print(stats.round(2))
    print("\n5 dòng đầu tiên của dữ liệu gốc:")
    print(X.head())

    # Khởi tạo 4 bộ scaler phổ biến trong sklearn.preprocessing
    scalers = {
        'StandardScaler (Z-score)': StandardScaler(),
        'MinMaxScaler ([0, 1])': MinMaxScaler(),
        'RobustScaler (Median & IQR)': RobustScaler(),
        'Normalizer (L2 Norm = 1)': Normalizer()
    }

    print("\n=================================================================")
    print("2. SO SÁNH CÁC PHƯƠNG PHÁP CHUẨN HÓA TRÊN TẬP IRIS")
    print("=================================================================")
    for name, scaler in scalers.items():
        scaled_X = scaler.fit_transform(X)
        scaled_df = pd.DataFrame(scaled_X, columns=iris.feature_names)
        
        print(f"\n--- {name} ---")
        summary = pd.DataFrame({
            'Min': scaled_df.min(),
            'Max': scaled_df.max(),
            'Mean': scaled_df.mean(),
            'Std': scaled_df.std()
        })
        print(summary.round(2))
        print("Mẫu 2 dòng đầu sau khi chuẩn hóa:")
        print(scaled_df.head(2).round(3))

def evaluate_with_and_without_scaling():
    print("\n=================================================================")
    print("3. SO SÁNH HIỆU SUẤT MÔ HÌNH (TRƯỚC VÀ SAU CHUẨN HÓA)")
    print("=================================================================")
    iris, df = load_iris_dataframe()
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # 1. KNN không chuẩn hóa
    knn_raw = KNeighborsClassifier(n_neighbors=5)
    knn_raw.fit(X_train, y_train)
    acc_raw = accuracy_score(y_test, knn_raw.predict(X_test))

    # 2. KNN với StandardScaler qua Pipeline (Chuẩn thực hành tránh Data Leakage)
    knn_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsClassifier(n_neighbors=5))
    ])
    knn_pipeline.fit(X_train, y_train)
    acc_std = accuracy_score(y_test, knn_pipeline.predict(X_test))

    # 3. KNN với MinMaxScaler qua Pipeline
    knn_minmax = Pipeline([
        ('scaler', MinMaxScaler()),
        ('knn', KNeighborsClassifier(n_neighbors=5))
    ])
    knn_minmax.fit(X_train, y_train)
    acc_minmax = accuracy_score(y_test, knn_minmax.predict(X_test))

    print(f"- KNN (Không chuẩn hóa)             : Độ chính xác = {acc_raw * 100:.2f}%")
    print(f"- KNN (Chuẩn hóa với StandardScaler): Độ chính xác = {acc_std * 100:.2f}%")
    print(f"- KNN (Chuẩn hóa với MinMaxScaler)  : Độ chính xác = {acc_minmax * 100:.2f}%")

def export_visualization():
    """Tạo biểu đồ trực quan hóa so sánh phân phối trước và sau chuẩn hóa."""
    iris, df = load_iris_dataframe()
    feature = 'sepal length (cm)'
    
    std_scaler = StandardScaler()
    minmax_scaler = MinMaxScaler()
    
    val_raw = df[[feature]]
    val_std = std_scaler.fit_transform(val_raw)
    val_minmax = minmax_scaler.fit_transform(val_raw)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    axes[0].hist(val_raw, bins=15, color='royalblue', edgecolor='black')
    axes[0].set_title(f'Gốc: {feature}')
    axes[0].set_xlabel('Giá trị gốc')

    axes[1].hist(val_std, bins=15, color='coral', edgecolor='black')
    axes[1].set_title('Sau StandardScaler (Mean ≈ 0, Std = 1)')
    axes[1].set_xlabel('Z-Score')

    axes[2].hist(val_minmax, bins=15, color='mediumseagreen', edgecolor='black')
    axes[2].set_title('Sau MinMaxScaler ([0, 1])')
    axes[2].set_xlabel('Khoảng [0, 1]')

    plt.tight_layout()
    output_path = 'iris_scaling_chart.png'
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"\n=> Đã xuất biểu đồ so sánh: {output_path}")

if __name__ == "__main__":
    compare_scalers_on_iris()
    evaluate_with_and_without_scaling()
    export_visualization()

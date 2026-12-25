import sys

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    MaxAbsScaler,
    Normalizer
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def demo_scaling_methods():
    print("==================================================")
    print("1. SO SÁNH CÁC PHƯƠNG PHÁP CHUẨN HÓA TRONG SCIKIT-LEARN")
    print("==================================================")
    
    # Dữ liệu giả lập gồm 4 mẫu, đặc trưng thứ 2 có outlier (100.0)
    data = np.array([
        [1.0, 10.0],
        [2.0, 12.0],
        [3.0, 11.0],
        [4.0, 100.0]  # Outlier
    ])
    df_raw = pd.DataFrame(data, columns=["Feature_1", "Feature_2 (có Outlier)"])
    print("\n--- Dữ liệu gốc ---")
    print(df_raw)

    # 1. StandardScaler (Z-Score: mean=0, std=1)
    std_scaler = StandardScaler()
    scaled_std = std_scaler.fit_transform(data)
    print("\n--- 1. StandardScaler (Đưa về mean=0, std=1) ---")
    print(np.round(scaled_std, 2))

    # 2. MinMaxScaler (Đưa về khoảng [0, 1])
    minmax_scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_minmax = minmax_scaler.fit_transform(data)
    print("\n--- 2. MinMaxScaler (Đưa về khoảng [0, 1]) ---")
    print(np.round(scaled_minmax, 2))

    # 3. RobustScaler (Dùng Median và IQR - Chống chịu Outlier)
    robust_scaler = RobustScaler()
    scaled_robust = robust_scaler.fit_transform(data)
    print("\n--- 3. RobustScaler (Dùng Trung vị & IQR - ít bị ảnh hưởng bởi Outlier) ---")
    print(np.round(scaled_robust, 2))

    # 4. Normalizer (Chuẩn hóa từng dòng/vector có norm L2 = 1)
    normalizer = Normalizer(norm='l2')
    scaled_norm = normalizer.fit_transform(data)
    print("\n--- 4. Normalizer (Chuẩn hóa theo vector từng mẫu - L2 norm = 1) ---")
    print(np.round(scaled_norm, 2))

def demo_pipeline_standardization():
    print("\n==================================================")
    print("2. CÁCH DÙNG CHUẨN TRÁNH DATA LEAKAGE: DÙNG PIPELINE")
    print("==================================================")
    from sklearn.datasets import load_iris

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # Xây dựng Pipeline: Tự động fit scaler trên tập train, rồi transform cho cả train và test
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=200))
    ])

    pipeline.fit(X_train, y_train)
    acc = accuracy_score(y_test, pipeline.predict(X_test))
    print(f"Độ chính xác của Logistic Regression qua Pipeline: {acc * 100:.2f}%\n")

if __name__ == "__main__":
    demo_scaling_methods()
    demo_pipeline_standardization()

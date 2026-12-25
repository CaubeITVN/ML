import sys

# Ensure UTF-8 output for Windows console
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def main():
    print("=== KIỂM TRA MÔI TRƯỜNG MACHINE LEARNING ===")
    
    # 1. Load dataset
    iris = load_iris()
    X, y = iris.data, iris.target
    print(f"1. Tải dữ liệu Iris: {X.shape[0]} mẫu, {X.shape[1]} đặc trưng.")
    
    # 2. Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 3. Model Training
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    # 4. Evaluation
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"2. Huấn luyện mô hình Random Forest thành công!")
    print(f"3. Độ chính xác (Accuracy): {acc * 100:.2f}%\n")
    print("Báo cáo phân loại:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))
    print("=> Môi trường ảo đã sẵn sàng và hoạt động hoàn hảo!")

if __name__ == "__main__":
    main()

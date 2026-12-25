# KẾ HOẠCH CHI TIẾT THỰC HIỆN TIỂU LUẬN HỌC MÁY

## ĐỀ TÀI: NHẬN DẠNG CHỮ SỐ VIẾT TAY TRÊN BỘ DỮ LIỆU MNIST

* **Học phần:** Học máy
* **Giảng viên hướng dẫn:** Thầy Nguyễn Tuấn Anh (CNTT – KHMT)
* **Người thực hiện:** 	Lê Xuân Nhất

				      Nông Thị Hương

---

## 🎯 CÁC NHIỆM VỤ THEO YÊU CẦU CỦA GIẢNG VIÊN

1. **Nghiên cứu lý thuyết:** Cấu trúc mạng nơ-ron nhiều lớp (MLP), các hàm kích hoạt (Sigmoid, ReLU, Softmax), hàm mất mát Cross-Entropy và thuật toán Lan truyền ngược (Backpropagation).
2. **Cài đặt NumPy from scratch:** Tự cài đặt MLP bằng NumPy (lan truyền tiến, lan truyền ngược, Mini-batch SGD) và huấn luyện trên MNIST.
3. **Khảo sát thực nghiệm & Gradient Checking:** Khảo sát ảnh hưởng của số lớp ẩn, số nơ-ron, tốc độ học, chính quy hóa L2 và early stopping; kiểm tra gradient bằng phương pháp sai phân hữu hạn.
4. **Đánh giá & So sánh:** So sánh với `MLPClassifier` của Scikit-learn và `LogisticRegression` (Softmax) theo Accuracy và đường cong mất mát; phân tích các mẫu nhận dạng sai.

---

## 📁 CẤU TRÚC DỰ ÁN TRONG THƯ MỤC `Du_an/`

```text
Du_an/
│
├── KE_HOACH_THUC_HIEN.md              # File kế hoạch này
├── README.md                          # Hướng dẫn chạy cục bộ và Google Colab
├── BANG_PHAN_CONG.md                  # Phân công & nhật ký đóng góp
│
├── src/                               # Toàn bộ mã nguồn Python
│   ├── __init__.py
│   ├── data_loader.py                 # Tải, chuẩn hóa và chia tập dữ liệu MNIST
│   ├── mlp_numpy.py                   # Class MLP tự viết bằng NumPy (SGD, Momentum, Adam, LR Decay)
│   ├── gradient_check.py              # Kiểm tra gradient bằng sai phân hữu hạn (< 1e-7)
│   ├── train_and_evaluate.py          # Quy trình huấn luyện & đối chứng BKT2
│   ├── bkt3_experiments.py            # Quy trình 5 thí nghiệm tối ưu hóa BKT3
│   ├── visualize.py                   # Vẽ toàn bộ biểu đồ BKT2 & BKT3
│   └── demo.py                        # Chương trình minh họa suy diễn cuối kỳ
│
├── notebooks/                         # Sổ tay thực nghiệm (cục bộ & Google Colab riêng)
│   ├── BKT1_MNIST_EDA_TienXuLy.ipynb
│   ├── BKT2_HuanLuyen_DanhGia.ipynb
│   ├── BKT2_Colab_HuanLuyen_DanhGia.ipynb
│   ├── BKT3_ToiUu_CaiTien.ipynb
│   └── BKT3_Colab_ToiUu_CaiTien.ipynb
│
├── experiments/                       # Bảng CSV, biểu đồ PNG và best_mlp_model.npz
└── report/                            # Báo cáo tiểu luận Word theo mẫu ICTU
    └── Nhom 04.docx
```

---

## 🚀 CHECKLIST TIẾN ĐỘ THỰC HIỆN

### Giai đoạn 1: Chuẩn bị & Dữ liệu

- [X] Thiết lập môi trường và cấu trúc thư mục `Du_an/src`
- [X] Tải dữ liệu MNIST (dùng `fetch_openml('mnist_784')`) → `src/data_loader.py`
- [X] Chuẩn hóa điểm ảnh về $[0, 1]$ và One-Hot Encoding cho nhãn → `notebooks/BKT1_MNIST_EDA_TienXuLy.ipynb` (Bài kiểm tra 1)

### Giai đoạn 2: Lập trình Mô hình MLP bằng NumPy

- [X] Cài đặt hàm kích hoạt ReLU, Sigmoid, Softmax và đạo hàm tương ứng
- [X] Cài đặt hàm tính Categorical Cross-Entropy có tính đến hệ số L2 Regularization
- [X] Cài đặt Lan truyền tiến (Forward Pass)
- [X] Cài đặt Lan truyền ngược (Backward Pass) tính ma trận đạo hàm $dW, db$
- [X] Cài đặt Mini-batch SGD kèm xáo trộn dữ liệu (Shuffle)

### Giai đoạn 3: Kiểm tra Gradient & Tinh chỉnh tham số

- [X] Viết hàm tính đạo hàm số học (Numerical Gradient) bằng sai phân hữu hạn:
  $$
  \frac{\partial J}{\partial \theta} \approx \frac{J(\theta + \epsilon) - J(\theta - \epsilon)}{2\epsilon}
  $$
- [X] So sánh sai số tương đối giữa đạo hàm giải tích và số học ($< 10^{-7}$)
- [X] Thử nghiệm các mức tốc độ học (Learning Rate $\alpha$): $0.001, 0.01, 0.1$
- [X] Thử nghiệm số lớp ẩn và số nơ-ron: [784 -> 128 -> 10], [784 -> 128 -> 64 -> 10]
- [X] Thử nghiệm bật/tắt chính quy hóa L2 và kỹ thuật Early Stopping

### Giai đoạn 4: Đối chiếu Scikit-Learn & Phân tích lỗi

- [X] Huấn luyện mô hình cơ sở `LogisticRegression` (Softmax) bằng Scikit-Learn
- [X] Huấn luyện `MLPClassifier` của Scikit-Learn cùng kiến trúc
- [X] Lập bảng so sánh Accuracy, Macro F1, thời gian huấn luyện
- [X] Vẽ biểu đồ đường cong mất mát (Loss Curve) theo từng epoch
- [X] Vẽ Ma trận nhầm lẫn (Confusion Matrix)
- [X] Trực quan hóa các mẫu chữ số bị nhận dạng sai (Error Analysis) và nhận xét nguyên nhân

### Giai đoạn 5: Tối ưu hóa (BKT3), Demo & Hoàn thiện Báo cáo Tiểu luận

- [X] Phân tích hạn chế qua Learning Curve và đề xuất bảng giải pháp
- [X] Thử nghiệm cải tiến dữ liệu & đặc trưng (Pixel gốc, StandardScaler, PCA-150, Pixel + Sobel 913 chiều)
- [X] Tối ưu hóa bộ tối ưu (SGD+Momentum, Adam, LR Decay), L2 và kiến trúc bằng CV
- [X] Đối chứng `ExtraTreesClassifier`, `Soft Voting Ensemble (3× MLPNumPy)` và lập bảng Ablation Study
- [X] Xây dựng chương trình minh họa suy diễn cuối kỳ (`src/demo.py`) & tách riêng notebook Google Colab
- [X] Hoàn thiện nội dung báo cáo tiểu luận `Du_an/report/Nhom 04.docx` (Mục 3.7–3.9, Kết luận, Phụ lục A)
- [ ] Sinh viên tự điền nhật ký công việc thật vào `Du_an/BANG_PHAN_CONG.md` và Phụ lục B của báo cáo trước khi nộp

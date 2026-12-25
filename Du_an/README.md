# Nhóm 04 – Tiểu luận Học máy (HK1 2026–2027)

**Đề tài:** Nhận dạng chữ số viết tay trên bộ dữ liệu MNIST bằng mạng nơ-ron nhiều lớp (MLP) cài đặt từ đầu bằng NumPy; đối chiếu `MLPClassifier` và `LogisticRegression` (Softmax) của Scikit-learn.

* **Thành viên:** Lê Xuân Nhất (`DTC235210041`), Nông Thị Hương (`DTC235200382`)
* **Giảng viên hướng dẫn:** TS. Nguyễn Tuấn Anh (CNTT – KHMT, ICTU)

---

## Cấu trúc nội dung trong `Du_an/`
* **Mã nguồn dùng lại (`Du_an/src/`):**
  * `data_loader.py`: nạp dữ liệu MNIST, chia chuẩn 60.000/10.000, one-hot và khôi phục ảnh 28×28.
  * `mlp_numpy.py`: cài đặt hoàn toàn bằng NumPy (ReLU, Sigmoid, Softmax, Cross-Entropy + L2, SGD, SGD + Momentum, Adam, LR Decay, Early Stopping, lưu/nạp trọng số `.npz`).
  * `gradient_check.py`: kiểm tra đạo hàm bằng sai phân trung tâm hữu hạn (`< 1e-7` khi tắt và bật L2).
  * `train_and_evaluate.py`: quy trình huấn luyện, 5-Fold CV và đối chứng BKT2.
  * `bkt3_experiments.py`: quy trình 5 thí nghiệm tối ưu hóa BKT3 (Learning Curve, Sobel/StandardScaler/PCA, tìm kiếm siêu tham số trên CV, Ablation Study, đánh giá đa seed).
  * `visualize.py`: sinh toàn bộ biểu đồ chuẩn cho BKT2 và BKT3.
  * `demo.py`: chương trình minh họa suy diễn cuối kỳ (CLI, ảnh ngoài, giao diện Tkinter).
  * `web_demo.py`: Web Demo cục bộ thuần Python stdlib (không thêm thư viện), nhận dạng tổng quát 1 hoặc nhiều chữ số trên 1 dòng.
* **Notebook thực nghiệm cục bộ (`Du_an/notebooks/`):**
  * `BKT1_MNIST_EDA_TienXuLy.ipynb`: phát biểu bài toán, EDA, chất lượng & tiền xử lý dữ liệu (đã chạy, 0 lỗi).
  * `BKT2_HuanLuyen_DanhGia.ipynb`: cài đặt MLP NumPy, gradient check, 5-Fold CV, đối chứng Scikit-learn và phân tích lỗi (đã chạy, 0 lỗi).
  * `BKT3_ToiUu_CaiTien.ipynb`: phân tích hạn chế, cải tiến đặc trưng Sobel, tối ưu siêu tham số trên CV, Ablation Study và đánh giá tổng quát hóa (đã chạy, 0 lỗi).
* **Notebook tách riêng cho Google Colab (`Du_an/notebooks/`):**
  * `BKT2_Colab_HuanLuyen_DanhGia.ipynb`: bản tự chứa cho Bài kiểm tra 2.
  * `BKT3_Colab_ToiUu_CaiTien.ipynb`: bản tự chứa cho Bài kiểm tra 3.
* **Dữ liệu (`Du_an/data/`):** `mnist_raw.npz` (70.000 ảnh gốc) và `mnist_prepared.npz` (tự sinh lại khi chạy BKT1).
* **Kết quả thực nghiệm (`Du_an/experiments/`):** toàn bộ bảng CSV (`bkt1_*`, `bkt2_*`, `bkt3_*`), các biểu đồ PNG và mô hình đã huấn luyện `best_mlp_model.npz`.
* **Báo cáo tiểu luận (`Du_an/report/Nhom 04.docx`):** báo cáo hoàn chỉnh theo mẫu ICTU (từ Chương 1 đến Chương 3, Kết luận, Tài liệu tham khảo và Phụ lục A).

---

## Hướng dẫn chạy lại trên máy cục bộ
Yêu cầu Python 3.10 và các thư viện trong `requirements.txt` (cố định `SEED = 42`; giao diện vẽ tay `--gui` dùng `tkinter` có sẵn trong bộ cài Python trên Windows/macOS, trên Linux cài thêm gói `python3-tk` nếu thiếu):
```powershell
pip install -r requirements.txt
```
1. **Chuẩn bị dữ liệu (`mnist_prepared.npz`):** Nếu giải nén từ gói nộp bài (chỉ kèm `mnist_raw.npz`), chạy `Du_an/notebooks/BKT1_MNIST_EDA_TienXuLy.ipynb` từ đầu đến cuối trước để sinh lại `Du_an/data/mnist_prepared.npz`.
2. **Kiểm tra đạo hàm (Gradient Check):**
   ```powershell
   python -X utf8 Du_an/src/gradient_check.py
   ```
3. **Chạy lại thực nghiệm BKT2 / BKT3 từ mã nguồn (nếu muốn tái huấn luyện từ đầu):**
   ```powershell
   python -X utf8 Du_an/src/train_and_evaluate.py
   python -X utf8 Du_an/src/bkt3_experiments.py
   ```
   *(Có thể thêm `--quick` để chạy kiểm thử nhanh trên tập con.)*
4. **Chạy Demo minh họa suy diễn cuối kỳ (cần `mnist_prepared.npz` và `best_mlp_model.npz`):**
   ```powershell
   # Chế độ Web Demo cục bộ (thuần stdlib): nhận dạng tổng quát 1 hoặc nhiều chữ số trên 1 dòng (vd: "7" hoặc "2026")
   python -X utf8 Du_an/src/web_demo.py

   # Chế độ giao diện vẽ tay trực tiếp (Tkinter): vẽ chữ số hoặc mở ảnh chụp giấy (1 chữ số 0–9)
   python -X utf8 Du_an/src/demo.py --gui

   # Chế độ dòng lệnh: suy diễn trên mẫu tập Test và xuất hình minh họa
   python -X utf8 Du_an/src/demo.py --n 12 --seed 42

   # Chế độ nhận dạng 1 ảnh chữ số viết tay từ bên ngoài (tự khử bóng đổ & ngưỡng Otsu)
   python -X utf8 Du_an/src/demo.py --image duong_dan_anh.png --show
   ```
5. **Mở hoặc chạy lại các Notebook cục bộ (`Du_an/notebooks/`):**
   ```powershell
   cd Du_an/notebooks
   jupyter notebook
   ```

---

## Hướng dẫn chạy trên Google Colab (tích hợp Google Drive)
Hai file `BKT2_Colab_HuanLuyen_DanhGia.ipynb` và `BKT3_Colab_ToiUu_CaiTien.ipynb` được thiết kế **tự chứa (self-contained)** và đồng bộ trực tiếp với cây thư mục Google Drive của nhóm:
```text
/content/drive/MyDrive/ML/
├── data/       # Chứa mnist_prepared.npz hoặc mnist_raw.npz (tự tải từ OpenML nếu chưa có)
├── notebook/   # Chứa các file *_Colab_*.ipynb
└── result/     # Tự động lưu toàn bộ bảng CSV, biểu đồ PNG và best_mlp_model.npz
```
**Cách chạy:**
1. Đưa các file `BKT2_Colab_HuanLuyen_DanhGia.ipynb`, `BKT3_Colab_ToiUu_CaiTien.ipynb` vào `MyDrive/ML/notebook/` và (tùy chọn) đưa `mnist_raw.npz` hoặc `mnist_prepared.npz` vào `MyDrive/ML/data/`.
2. Mở notebook bằng Google Colab, giữ **Runtime CPU** mặc định (NumPy & Scikit-learn chạy trên CPU, không tốn quota GPU). Đặt `QUICK = True` nếu muốn chạy thử nhanh trong 1–2 phút, hoặc giữ `QUICK = False` để chạy đủ 60.000 ảnh train và 10.000 ảnh test.
3. Chọn **Runtime → Run all** và cấp quyền mount Google Drive; toàn bộ kết quả sẽ tự động lưu vào `MyDrive/ML/result/`.

---

## Trích dẫn nguồn dữ liệu & Khai báo sử dụng AI
* **Nguồn dữ liệu:** Y. LeCun, L. Bottou, Y. Bengio, P. Haffner (1998), *"Gradient-based learning applied to document recognition"*, Proceedings of the IEEE; bộ dữ liệu OpenML `mnist_784` (version 1, dataset ID 554).
* **Khai báo phạm vi sử dụng AI:** Trong quá trình thực hiện đề tài, nhóm có sử dụng công cụ AI tạo sinh ở mức độ hỗ trợ tra cứu tài liệu, rà soát lỗi kỹ thuật, gợi ý trình bày biểu đồ và biên tập văn phong báo cáo. Các thành viên trong nhóm trực tiếp kiểm tra, thực thi toàn bộ mã nguồn, đối chiếu kết quả thực nghiệm và chịu trách nhiệm giải thích mọi nội dung đã nộp.

# Tài liệu ôn tập bảo vệ cuối kỳ – Nhóm 04 (MNIST / MLP NumPy)

- **Thành viên:** Lê Xuân Nhất (`DTC235210041`), Nông Thị Hương (`DTC235200382`)
- **Đề tài:** Nhận dạng chữ số viết tay trên bộ dữ liệu MNIST bằng mạng nơ-ron nhiều lớp (**MLP** – *Multi-Layer Perceptron*) cài đặt từ đầu bằng NumPy; đối chiếu `LogisticRegression` (Softmax), `MLPClassifier` (Scikit-learn) và `ExtraTreesClassifier`.
- **Ứng dụng minh họa:** Web Demo cục bộ **DigitLab** (`Du_an/src/web_demo.py`, chạy offline tại `http://127.0.0.1:8000/`) và bản desktop Tkinter dự phòng (`Du_an/src/demo.py --gui`).

---

## 1. Dự án có phù hợp môn Học máy không?

**Hoàn toàn phù hợp**, vì đi đủ toàn bộ quy trình học máy chuẩn của học phần:
1. Phát biểu bài toán, khảo sát dữ liệu (EDA), kiểm tra chất lượng và tiền xử lý (**BKT1**).
2. Tự cài đặt mô hình **MLP bằng NumPy** (không dùng PyTorch/TensorFlow/autograd), kiểm tra đạo hàm giải tích (**gradient check**), xây baseline và đối chứng mô hình Scikit-learn (**BKT2**).
3. Phân tích hạn chế, cải tiến đặc trưng (**Sobel**), tinh chỉnh siêu tham số trên kiểm định chéo, **ablation study**, đánh giá ổn định đa seed (**BKT3**).
4. Hoàn thiện báo cáo, mã nguồn chạy lại được và **demo trực tiếp** (**Thi cuối**).

---

## 2. Dữ liệu, tiền xử lý và chống rò rỉ dữ liệu

### 2.1. Các quyết định đã chốt ở BKT1
- **Chia tập chuẩn (`official_split`):** `60.000` ảnh huấn luyện (`train`) / `10.000` ảnh kiểm tra (`test`, khác người viết).
- **Kiểm định chéo:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` **chỉ nằm trong 60.000 ảnh train**; mỗi fold giữ nguyên tỉ lệ 10 chữ số `0–9`.
- **Tập kiểm tra `10.000` ảnh:** chỉ dùng **một lần cuối** để báo cáo kết quả, tuyệt đối không dùng để chọn siêu tham số.
- **Lọc đặc trưng hằng số:** dùng `VarianceThreshold(0)` **chỉ `fit` trên tập train** → loại **`67` pixel** luôn bằng `0` ở viền ảnh, giảm **`784 → 717` chiều** (không mất thông tin trên MNIST).
- **Chuẩn hóa cường độ sáng:** chia cho hằng số `255` (đưa về `[0, 1]`).
- **Chỉ số đánh giá:** `Accuracy` (chỉ số chính, vì 10 lớp gần cân bằng – tỉ lệ lớp đông/ít nhất `1,244` trên train) + `Macro-F1` + ma trận nhầm lẫn + Cross-Entropy theo epoch.

### 2.2. Vì sao không bị rò rỉ dữ liệu?
1. Tách `train / test` ngay sau khi nạp dữ liệu gốc.
2. `VarianceThreshold(0)` chỉ `fit` trên `train`, sau đó mới `transform` cho `test` và ảnh ngoài.
3. Trong BKT3, các phép biến đổi có học tham số như `StandardScaler` và `PCA` đều chỉ **`fit` bên trong từng fold train**.
4. Đặc trưng **Sobel** chuẩn hóa theo `max` của **từng ảnh độc lập** (*stateless*) nên không nhìn thấy dữ liệu của ảnh khác.
5. Toàn bộ lựa chọn đặc trưng, bộ tối ưu, hệ số `L2` và kiến trúc đều chọn trên `5-Fold CV`.

### 2.3. Cắt biên `67` pixel và cắt khung `28×28` có hợp lý với dataset khác không?
Cần phân biệt rõ **hai bước khác nhau**:
- **Bỏ `67` pixel bằng `VarianceThreshold(0)`:** hợp lý với MNIST vì 67 điểm ảnh rìa luôn bằng `0` trên cả `60.000` ảnh train. Nếu sang **dataset khác**, **không** dùng cứng mặt nạ `67` pixel cũ mà phải **`fit` lại `VarianceThreshold(0)`** trên tập train mới (nếu chữ sát mép, nó sẽ tự giữ lại toàn bộ pixel có biến thiên).
- **Cắt khung bao → co cạnh lớn nhất `20 px` → đặt vào `28×28` → căn trọng tâm `(14, 14)` (trên web demo):** hợp lý vì ảnh MNIST gốc (LeCun et al., 1998) vốn được chuẩn hóa đúng như vậy, nên ảnh người dùng vẽ/chụp phải đưa về cùng phân bố. Với dataset khác (như ảnh số nhà SVHN, chữ nhiều dòng, ảnh tự nhiên), **không** áp công thức cứng này mà phải tiền xử lý theo đúng đặc thù dataset đó hoặc dùng CNN kèm tăng cường dữ liệu.

---

## 3. Kiến trúc mạng MLP (Multi-Layer Perceptron) thuần NumPy

**MLP** (*Multi-Layer Perceptron*) là mạng nơ-ron truyền thẳng gồm nhiều tầng kết nối đầy đủ (*fully connected*): mọi nơ-ron của tầng trước nối với mọi nơ-ron của tầng sau.

```mermaid
flowchart LR
  IN["Đầu vào: 913 chiều<br/>(717 pixel + 196 Sobel)"] --> H1["Lớp ẩn 1: 256 nơ-ron<br/>(ReLU)"]
  H1 --> H2["Lớp ẩn 2: 128 nơ-ron<br/>(ReLU)"]
  H2 --> OUT["Đầu ra: 10 lớp<br/>(Softmax: 0–9)"]
```

- **Kiến trúc mô hình lưu cuối (`best_mlp_model.npz`):** `[913, 256, 128, 10]`, hàm kích hoạt **`ReLU`**, đầu ra **`Softmax`**, hàm mất mát **`Cross-Entropy + L2`**, kiểu số `float32`.
- **Tổng số tham số học được:**
  - Tầng 1: `913 × 256 + 256 = 233.984`
  - Tầng 2: `256 × 128 + 128 = 32.896`
  - Tầng 3: `128 × 10 + 10 = 1.290`
  - **Tổng cộng: `268.170` tham số** (so với BKT2 `[717, 128, 10]` có `93.194` tham số).
- **Kiểm tra đạo hàm (`gradient_check.py`, sai phân trung tâm `ε = 1e-7`, `float64`):**
  - Tắt L2 (`l2_lambda = 0,0`): sai số tương đối **`4,67e-09`** (`< 1e-7` – PASS).
  - Bật L2 (`l2_lambda = 0,1`): sai số tương đối **`5,10e-09`** (`< 1e-7` – PASS).

### 3.1. Có dùng Dropout không? Chống quá khớp bằng cách nào?
**Không dùng Dropout** — trong `MLPNumPy` (`Du_an/src/mlp_numpy.py`), mọi nơ-ron đều hoạt động bình thường khi huấn luyện lẫn suy diễn. Để chống quá khớp, nhóm dùng **hai cơ chế** kết hợp với kiểm định chéo:
1. **Chính quy hóa L2 (*weight decay*, `l2_lambda`):** cộng thêm hình phạt `(λ / 2m) × Σ(W²)` vào hàm mất mát và `(λ / m) × W` vào đạo hàm trọng số `dW` (**không phạt bias `b`**). Nhờ vậy trọng số được giữ nhỏ và phân bố đều hơn, tránh phụ thuộc cực đoan vào vài điểm ảnh.
2. **Dừng sớm (*Early Stopping*, `patience`):** theo dõi loss trên tập kiểm định (`val`) sau mỗi epoch; nếu loss không cải thiện sau `patience` epoch liên tiếp thì dừng và **khôi phục bộ trọng số tốt nhất**.

*(Ngoài ra có `LR Decay`: `lr_t = learning_rate / (1 + lr_decay × (epoch - 1))`, khởi tạo He cho ReLU, và bộ tối ưu SGD, SGD + Momentum hoặc Adam thuần NumPy.)*

### 3.2. `StratifiedKFold(5)` hoạt động thế nào?
Chia `60.000` ảnh huấn luyện thành **`5` phần bằng nhau** (`12.000` ảnh/phần), giữ **đồng đều tỉ lệ 10 chữ số** ở cả 5 phần. Mô hình huấn luyện `5` lần: mỗi lần lấy `4` phần (`48.000` ảnh) để học và `1` phần (`12.000` ảnh) để kiểm định, sau đó báo cáo **Trung bình ± Độ lệch chuẩn** để phản ánh trung thực cả độ chính xác lẫn độ ổn định.

---

## 4. Trích xuất đặc trưng biên độ cạnh Sobel (`717 → 913` chiều)

Cài đặt trong `extract_sobel_pooled_features` (`Du_an/src/bkt3_experiments.py`, dòng 52–75) gồm **4 bước**:
1. **Khôi phục ảnh `28 × 28` và đệm viền:** đặt `717` pixel hợp lệ lại vào lưới `28 × 28` (`67` pixel rìa = `0`), rồi bọc thêm viền `1` pixel `0` để tính cạnh sát mép.
2. **Tính hai đạo hàm `Gx` và `Gy` bằng mặt nạ `3 × 3`:**

| `Gx` (bắt cạnh dọc: thân số `1`, `4`) | `Gy` (bắt cạnh ngang: thanh số `2`, `5`, `7`) |
|---|---|
| `[-1,  0, +1]`<br>`[-2,  0, +2]`<br>`[-1,  0, +1]` | `[-1, -2, -1]`<br>`[ 0,  0,  0]`<br>`[+1, +2, +1]` |

3. **Tính biên độ cạnh và chuẩn hóa riêng từng ảnh:** `grad_mag = sqrt(Gx² + Gy²)`, chia cho giá trị lớn nhất của chính ảnh đó về `[0, 1]`. Không dùng thống kê toàn tập ⇒ **không rò rỉ dữ liệu**.
4. **Gộp trung bình `2 × 2` (*average pooling*) rồi ghép:** thu bản đồ `28 × 28` thành **`14 × 14 = 196` chiều** (giảm chiều, bớt nhạy dịch chuyển nhẹ `1 px`), ghép ngang với `717` pixel ⇒ **`717 + 196 = 913` chiều**.

### 4.1. Khác biệt cốt lõi giữa Sobel và CNN
Cả hai đều **trượt bộ lọc `3 × 3` trên ma trận ảnh**, nhưng khác nhau ở bản chất:

| Tiêu chí | Sobel + MLP (dự án này) | CNN (*Convolutional Neural Network*) |
|---|---|---|
| Hệ số bộ lọc `3 × 3` | **Cố định**, do con người thiết kế sẵn (`Gx`, `Gy`) | **Tự học** từ dữ liệu qua lan truyền ngược |
| Số tầng & số bộ lọc | `1` tầng cố định (`2` bộ lọc → gộp biên độ) | Nhiều tầng, hàng chục đến hàng trăm bộ lọc từ cạnh đơn giản đến hình khối phức tạp |
| Khả năng bất biến vị trí | Hạn chế (sau pooling vẫn đưa vào MLP nối dày theo vị trí cố định) | Mạnh hơn nhờ chia sẻ trọng số và các tầng convolution/pooling nối tiếp |

**Câu trả lời ngắn khi bảo vệ:** *"Về thao tác trượt mặt nạ thì Sobel giống một lớp tích chập, nhưng hệ số của Sobel cố định và chỉ có một tầng; còn CNN tự học nhiều tầng bộ lọc từ dữ liệu. Vì vậy, thay MLP bằng CNN là hướng phát triển chính của nhóm."*

---

## 5. Kết quả thực nghiệm (BKT2 → BKT3)

*(Số liệu trích từ `Du_an/experiments/bkt2_bang_so_sanh_mo_hinh.csv`, `bkt3_bang_ablation.csv`, `bkt3_bang_on_dinh_test.csv`.)*

| Mô hình / Bước cải tiến | 5-Fold CV Accuracy | Test Accuracy | Test Macro-F1 | Thời gian fit cuối (s) |
|---|---:|---:|---:|---:|
| Baseline lớp đa số | `11,24 % ± 0,00 %` | `11,35 %` | `0,0204` | `0,01` |
| `LogisticRegression` (Softmax) | `92,04 % ± 0,15 %` | `92,49 %` | `0,9238` | `26,18` |
| MLPNumPy BKT2 `[717-128-10]` (SGD thuần) | `97,07 % ± 0,12 %` | `97,50 %` | `0,9748` | `58,35` |
| MLPNumPy BKT2 `[717-128-64-10]` | `97,39 % ± 0,09 %` | `97,57 %` | `0,9755` | `64,99` |
| `ExtraTreesClassifier` (200 cây, đối chứng) | `97,16 % ± 0,15 %` | `97,27 %` | `0,9725` | `27,77` |
| `MLPClassifier` Scikit-learn `[717-128-10]` | `97,82 % ± 0,16 %` | `98,19 %` | `0,9818` | `77,89` |
| + Cải tiến tối ưu (`SGD, lr = 0,1`, `[717-128-10]`) | `97,80 % ± 0,13 %` | `97,70 %` | `0,9769` | `13,76` |
| + Đặc trưng Sobel (`913` chiều, `[913-128-10]`) | `97,91 % ± 0,09 %` | `97,93 %` | `0,9791` | `11,25` |
| **MLPNumPy tối ưu `[913-256-128-10]` (dùng cho demo)** | **`98,26 % ± 0,11 %`** | **`98,47 %`** | **`0,9846`** | **`44,51`** |
| Soft Voting Ensemble (`3× MLPNumPy`) | `98,45 % ± 0,10 %` | `98,62 %` | `0,9861` | `124,65` |

- **Đánh giá ổn định 3 seed (`[913-256-128-10]`):** seed `42`: **`98,47 %`**, seed `123`: **`98,44 %`**, seed `2026`: **`98,45 %`**.
- **Lưu ý quan trọng tránh nói nhầm:** riêng **thêm Sobel** (giữ nguyên `[128]`) tăng Test từ **`97,70 %` → `97,93 %`**. Con số vượt `98 %` (**`98,47 %`**) đến từ việc **kết hợp Sobel + mở rộng kiến trúc `[913-256-128-10]` + tối ưu siêu tham số**.
- **Vì sao demo chọn mô hình đơn `98,47 %` thay vì Ensemble `98,62 %`?** Chênh `0,15` điểm % nhưng mô hình đơn huấn luyện nhanh gần gấp `3` lần (`44,5 s` vs `124,6 s`) và độ trễ batch thấp hơn gần `4` lần (`~0,0056 ms/ảnh` vs `~0,0212 ms/ảnh`), gọn nhẹ cho triển khai thực tế.

### 5.1. Phân tích lỗi và hạn chế thực tế
- **Các cặp dễ nhầm (trên Ensemble BKT3):** `4 → 9` (`9` mẫu), `7 → 2` (`6`), `7 → 9` (`6`), `9 → 4` (`6`), `5 → 3` (`5`), `5 → 6` (`5`).
- **Độ nhạy dịch chuyển / xoay của MLP (đo trực tiếp trên `100` ảnh Test):** dịch `±4 px` tụt từ `100 %` xuống **`37–44 %`**; xoay `±20°` còn **`89–90 %`**.
- **Ví dụ chữ số `7` gạch ngang thấp bị đoán thành `2` (`96,6 %` trên UI):** do vạch ngang nằm thấp ở **hàng `17–19`** (trên `28` hàng) và thân sổ thẳng đứng. Trên `60.000` ảnh train MNIST (chữ viết kiểu Mỹ), mật độ nét trung bình vùng thấp (hàng `17–21`) của lớp **`2`** là **`0,314`**, lớp **`7`** chỉ **`0,117`**, còn ảnh vẽ là **`0,250`** ⇒ trùng khớp vị trí đáy ngang của số `2`.
- **Hạn chế khi tách chữ số:** tách bằng thành phần liên thông (`ndimage.label`) có thể tách/gộp sai nếu hai số viết dính nhau hoặc nét kẻ dọc ô ly cắt trùng cạnh thẳng của số `4`/`1`/`7`.

---

## 6. Giao diện Demo DigitLab & kết quả kiểm thử

- **Lệnh chạy từ `D:\Tren_lop\ML`:**
  ```powershell
  & ".\.venv\Scripts\python.exe" -B -X utf8 ".\Du_an\src\web_demo.py" --port 8000
  ```
- **Kiểm thử thực tế ngày `22/12/2026`:** `11/11` ca tương tác trình duyệt đạt, `0` lỗi console/JS, `12/12` request `/api/*` trả `200 OK`, không tràn ngang trên `1920×1080`, `1366×768` và `390×844` (ảnh lưu tại `Document/DigitLab/Anh/`).
- **Bảo toàn ML:** đã đối chiếu AST xác nhận chỉ thay giao diện `_build_html_page` và docstring; mô hình, trọng số, dữ liệu, tiền xử lý/phân đoạn và API giữ nguyên.
- **Tài liệu & bản sao lưu:** xem `Document/DigitLab/` (`Huong_dan.md`, `Kiem_thu.md`, `Thiet_ke_UI_UX.md`, `Changelog.md`, `Backup/`).

---

## 7. Kịch bản báo cáo (~5,5 phút) & câu hỏi vấn đáp `[CN]`

### 7.1. Bố cục trình bày và chia vai
1. **Bài toán, dữ liệu, tiền xử lý & chống rò rỉ (~1,5 phút)** — *Nông Thị Hương*
2. **MLP NumPy, gradient check & bảng tiến hóa BKT2 → BKT3 (~2 phút)** — *Lê Xuân Nhất*
3. **Phân tích lỗi, hạn chế & đánh đổi chọn mô hình (~1 phút)** — *Nông Thị Hương*
4. **Demo trực tiếp trên DigitLab (~1 phút):** ví dụ `2026` → vẽ dãy số mới + **Hoàn tác** + `Enter` → chọn từng ô xem `28×28` & Softmax → **Mẫu MNIST** — *cả hai cùng phối hợp*

*(Lưu ý tiêu chí cá nhân `[CN]`: cả hai thành viên đều phải nắm và trả lời được cả phần của bạn kia.)*

### 7.2. 10 câu hỏi vấn đáp nhanh cần nhớ
1. **Vì sao không dùng `784` pixel mà dùng `717` (rồi `913`)?** → Bỏ `67` pixel hằng số ở rìa bằng `VarianceThreshold(0)` fit trên train để bỏ biến dư thừa; sau đó ghép thêm `196` chiều cạnh Sobel (`14×14`) thành `913`.
2. **Vì sao chọn `Accuracy` làm chỉ số chính nhưng vẫn kèm `Macro-F1`?** → MNIST gần cân bằng (tỉ lệ `1,244` trên train) nên `Accuracy` dễ diễn giải; `Macro-F1` kiểm tra đều từng chữ số và tránh bỏ sót lớp yếu.
3. **Tại sao phải dùng `gradient check`?** → Đảm bảo đạo hàm giải tích viết tay trong lan truyền ngược không bị sai công thức hay lệch dấu (đạt `< 1e-7` cả khi tắt và bật L2).
4. **Mô hình có Dropout không? Chống quá khớp bằng gì?** → Không dùng Dropout; dùng phạt L2 (*weight decay*, chỉ phạt `W`, không phạt `b`) kết hợp *Early Stopping* theo loss tập kiểm định.
5. **Sobel khác CNN ở điểm nào?** → Sobel dùng bộ lọc `3×3` cố định 1 tầng; CNN tự học nhiều tầng bộ lọc từ dữ liệu qua lan truyền ngược.
6. **Vì sao `MLPNumPy` có lúc đoán sai `7` gạch ngang kiểu Việt Nam thành `2`?** → Do *domain gap*: MNIST là chữ số Mỹ (hiếm `7` gạch ngang), còn nét ngang đặt thấp (hàng `17–19`) trùng vùng đáy ngang của số `2`.
7. **Vì sao demo chọn mô hình đơn `98,47 %` thay vì Ensemble `98,62 %`?** → Chênh `0,15` điểm % nhưng huấn luyện nhanh gần `3×` và suy diễn nhẹ gần `4×`.
8. **Chống rò rỉ dữ liệu ở bước chuẩn hóa và BKT3 như thế nào?** → `VarianceThreshold`, `StandardScaler`, `PCA` chỉ `fit` trên tập train (trong từng fold); Sobel xử lý độc lập từng ảnh; tập Test `10.000` ảnh chỉ dùng đánh giá cuối.
9. **Độ tin cậy `100 %` trên UI có nghĩa mô hình đúng `100 %` không?** → Không. Đó chỉ là xác suất Softmax mô hình gán cho 1 ảnh cụ thể (MLP vẫn có thể quá tự tin khi gặp ảnh ngoài phân bố như `2` số dính nhau), khác với Test Accuracy `98,47 %`.
10. **Nếu phát triển tiếp, nhóm sẽ làm gì?** → Chuyển sang CNN, tăng cường dữ liệu xoay/dịch, thu thập thêm chữ số viết tay kiểu Việt Nam và nâng cấp bước tách chữ số khi dính nét.

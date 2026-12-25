# Học máy – hướng dẫn cho agent (D:\Tren_lop\ML)

Làm việc bằng **tiếng Việt**. Môn Học máy HK1 2026–2027, GV Nguyễn Tuấn Anh (CNTT – KHMT).
**Nhóm 04**: Lê Xuân Nhất (DTC235210041) – người dùng chính, Nông Thị Hương (DTC235200382).
**Đề tài**: nhận dạng chữ số viết tay MNIST bằng MLP cài đặt từ đầu bằng NumPy; đối chiếu `MLPClassifier` và `LogisticRegression` (Softmax) của Scikit-learn. Nhiệm vụ và checklist: `Du_an/KE_HOACH_THUC_HIEN.md`.

## Bản đồ thư mục (hook `kiem_tra_vi_tri.py` chặn ghi sai chỗ)
| Thư mục | Lưu gì |
|---|---|
| `Du_an/` | Mọi thứ của tiểu luận: `src/` (mã dùng lại), `notebooks/` (BKT…), `data/` (`mnist_raw.npz`, `mnist_prepared.npz`), `experiments/` (hình, bảng kết quả), `report/`, kế hoạch, README, `BANG_PHAN_CONG.md` |
| `Document/` | Slide, tài liệu, danh sách chủ đề, **`Tiêu chí chấm.md`** (nguồn sự thật để chấm) |
| `Thuc_hanh/` | Bài tập nhỏ làm trên lớp, không thuộc dự án |
| Gốc | Chỉ `requirements.txt`, `.gitignore`, `GEMINI.md`, `README.md` và các thư mục `.venv/`, `.vscode/`, `.agents/` |

- File tạm, script dựng notebook, hình xem thử → **scratchpad**. Không tạo thư mục mới ở gốc (vd `Nop/`).
- Người dùng hay sửa tay (kể cả trình định dạng Markdown tự sửa khi lưu): luôn đọc lại file trước khi sửa; xóa/chuyển file chỉ khi được yêu cầu.

## Trạng thái các mốc (cập nhật khi xong mốc)
| Mốc | Tuần | Trọng tâm | Trạng thái |
|---|---|---|---|
| BKT1 | 4 | Bài toán, EDA, chất lượng & tiền xử lý dữ liệu, chia tập, chiến lược/chỉ số | Xong – `Du_an/notebooks/BKT1_MNIST_EDA_TienXuLy.ipynb`, hạn 07:00 27/10/2026 |
| BKT2 | 6 | ≥2 thuật toán + baseline, Pipeline, CV (TB ± ĐLC), chỉ số + công cụ bổ trợ, phân tích lỗi; **cài MLP NumPy + gradient check** | Hoàn thành – `Du_an/notebooks/BKT2_HuanLuyen_DanhGia.ipynb` |
| BKT3 | 8 | Hạn chế → cải tiến (đặc trưng, thuật toán, siêu tham số bằng CV), ablation, learning curve | Hoàn thành – `Du_an/notebooks/BKT3_ToiUu_CaiTien.ipynb` (+ bản Colab `BKT3_Colab_ToiUu_CaiTien.ipynb`) |
| Thi cuối | 9 | Hoàn thiện, README/requirements chạy lại được, báo cáo theo mẫu, demo | Hoàn thành mã/demo/báo cáo (`src/demo.py`, `report/Nhom 04.docx`, `README.md`) – chờ sinh viên điền nhật ký đóng góp & đóng gói nộp |

Điểm cá nhân [N] = MIN(điểm nhóm, mức hiểu) ⇒ viết mã/nhận xét **đơn giản, có chú thích, giải thích được**.

## Dữ kiện đã chốt ở BKT1 (dùng nhất quán về sau)
- Chia chuẩn 60.000 train / 10.000 test (`src.data_loader.official_split`); kiểm định `StratifiedKFold(5, shuffle=True, random_state=42)` trong train.
- Tiền xử lý: `VarianceThreshold(0)` fit trên train (784 → 717 chiều, loại 67 điểm ảnh hằng số), chia 255, nhãn one-hot. Dữ liệu sẵn: `Du_an/data/mnist_prepared.npz` (Xtr, Xte, ytr, yte, Ytr, Yte, mask); khôi phục ảnh 28×28 bằng `src.data_loader.reconstruct_image(X, mask)`.
- EDA chỉ tính trên 60.000 ảnh train (tách test ngay sau `load_raw()`); 70k chỉ dùng cho quy mô, so sánh nhãn train–test, kiểm tra trùng train ∩ test.
- Chỉ số: Accuracy (chính, lớp gần cân bằng – tỉ lệ 1,24 trên train) + Macro-F1 + ma trận nhầm lẫn + Cross-Entropy theo epoch. Baseline lớp đa số: 11,35 % test.
- Mục tiêu: Accuracy ≥ 97 %, Macro-F1 ≥ 0,97, gradient check < 1e-7, chênh `MLPClassifier` ≤ 0,5 điểm %.
- Cặp dễ nhầm dự báo: 4–9, 7–9, 5–8, 3–5 (kiểm chứng ở phân tích lỗi BKT2).

## Quy tắc chi tiết (tự nạp theo file đang làm)
- `.agents/rules/ml-chuan-ky-thuat.md` – rò rỉ dữ liệu, đánh giá trung thực, nhận xét kèm số (mọi file trong `Du_an/`).
- `.agents/rules/mlp-numpy.md` – yêu cầu cài đặt MLP, gradient check (`Du_an/src/`).
- `.agents/rules/notebook.md` – quy ước notebook, cách thực thi (`*.ipynb`).

## Skill và agent của dự án
| Khi nào | Dùng |
|---|---|
| Bắt đầu / trước khi nộp một mốc | skill `kiem-tra-moc` – tự chấm 10 tiêu chí, lập việc cần làm |
| Sau khi tạo/sửa notebook | skill `chay-notebook` – chạy, đọc output, đối chiếu nhận xét với số thật |
| Nộp bài | skill `nop-bai` – kiểm tra cuối + `dong_goi.ps1` → `Downloads\Nhom 04.zip` |
| Chuẩn bị chấm [CN] | skill `on-van-dap` – câu hỏi + thực hành tại chỗ, hỏi thử |
| Tạo/chuẩn hóa mẫu báo cáo | skill `bao-cao-latex-ictu` – biên dịch & kiểm tra mẫu LaTeX theo chuẩn ICTU |
| Soát độc lập trước khi nộp | subagent `ml-reviewer` (chỉ đọc) – **chỉ gọi khi người dùng yêu cầu** |

## Môi trường
- Python: `.venv\Scripts\python.exe` (3.10). Lệnh Python đọc dữ liệu ngoài dùng `-I`; in tiếng Việt dùng `-X utf8`. Thêm thư viện → ghi vào `requirements.txt` (gốc).
- Notebook phải chạy bằng kernel `.venv`. Ô thiết lập dùng `DU_AN = Path.cwd().parent` (notebook luôn ở `Du_an/notebooks/`, chạy với thư mục làm việc là thư mục notebook) – không viết hàm dò tìm đường dẫn; nếu output lưu có `ModuleNotFoundError: src` thì notebook đã bị chạy bằng kernel khác → chạy lại bằng nbconvert.
- Chưa có git; không tạo repo hay đẩy lên dịch vụ ngoài khi chưa được yêu cầu.

## Liêm chính và nộp bài
- Nộp Google Classroom: `Nhom 04.zip` chứa thư mục `Nhom 04`. Không nộp được sau hạn.
- README/báo cáo ghi rõ phạm vi dùng AI. Trích dẫn nguồn dữ liệu (LeCun et al., 1998; OpenML `mnist_784`).
- `BANG_PHAN_CONG.md`: nhật ký do người dùng tự điền đúng thực tế; agent không điền thay (hook hỏi lại khi sửa file này).
- Báo cáo trung thực: không sửa số, không chỉ báo lần chạy tốt nhất. Kết thúc mỗi mốc nhắc chuẩn bị vấn đáp [CN].

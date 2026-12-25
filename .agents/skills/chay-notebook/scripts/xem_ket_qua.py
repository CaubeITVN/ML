"""In output dạng văn bản của notebook và xuất các hình ra thư mục để xem lại.

Dùng: python -I -X utf8 xem_ket_qua.py <notebook.ipynb> [thu_muc_hinh]
- In theo thứ tự ô: [chỉ số ô] stdout / bảng / lỗi.
- Hình PNG lưu thành fig_<chỉ số ô>_<k>.png trong thu_muc_hinh (nếu có).
- Mã thoát 1 nếu notebook có ô lỗi.
"""
import base64
import sys
from pathlib import Path

import nbformat

MAX = 2500  # cắt bớt output quá dài


def main():
    nb_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    nb = nbformat.read(nb_path, as_version=4)
    n_err = n_fig = 0
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        for k, o in enumerate(cell.get("outputs", [])):
            t = o.get("output_type")
            if t == "stream":
                print(f"--[{i}] {o.get('name')}:\n{o['text'][:MAX]}")
            elif t == "error":
                n_err += 1
                print(f"!![{i}] LỖI {o['ename']}: {o['evalue']}")
            elif t in ("display_data", "execute_result"):
                data = o.get("data", {})
                if "image/png" in data:
                    n_fig += 1
                    if out_dir:
                        f = out_dir / f"fig_{i}_{k}.png"
                        f.write_bytes(base64.b64decode(data["image/png"]))
                        print(f"--[{i}] hình → {f}")
                    else:
                        print(f"--[{i}] (hình)")
                elif "text/plain" in data:
                    print(f"--[{i}]\n{data['text/plain'][:MAX]}")
    print(f"\n== {nb_path.name}: {len(nb.cells)} ô, {n_fig} hình, {n_err} ô lỗi")
    sys.exit(1 if n_err else 0)


if __name__ == "__main__":
    main()

"""Web Demo cục bộ (thuần Python stdlib + HTML/CSS/JS offline) cho mô hình MLPNumPy MNIST.

Giữ nguyên giao diện/bảng màu sạch đẹp như demo Tkinter (demo.py) và chạy thống nhất
chế độ nhận dạng tổng quát 1 hoặc nhiều chữ số trên 1 dòng (ví dụ "7" hoặc "2026"):
- Vẽ tay trực tiếp trên bảng 560x220 hoặc mở ảnh chụp giấy (tự khử bóng đổ, ngưỡng Otsu, xoay EXIF).
- Tự tách từng chữ số theo thành phần liên thông, gộp các nét đứt theo trục ngang,
  chuẩn hóa từng số về 28x28 và suy diễn theo thứ tự trái -> phải.
- Bấm vào từng ô chữ số đã tách để xem xác suất Softmax 10 lớp tương ứng.
"""
import argparse
import base64
import io
import json
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

SRC_DIR = Path(__file__).resolve().parent
DU_AN_DIR = SRC_DIR.parent
for p in (str(SRC_DIR), str(DU_AN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.data_loader import reconstruct_image
from src.demo import _extract_foreground, load_demo_assets, predict_single_28x28

MAX_BODY_BYTES = 12 * 1024 * 1024  # Giới hạn 12 MB cho ảnh tải lên


def _crop_to_mnist_28x28(patch: np.ndarray, thicken_thin: bool) -> np.ndarray:
    """Chuẩn hóa một vùng ảnh nét chữ đã tách về khung 28x28 chuẩn MNIST."""
    coords = np.argwhere(patch > 0.0)
    if coords.size == 0:
        return np.zeros((28, 28), dtype=np.float32)

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    cropped = patch[y0:y1, x0:x1].copy()

    nonzero = cropped[cropped > 0.0]
    ref_val = float(np.percentile(nonzero, 95)) if nonzero.size > 0 else 0.0
    if ref_val > 0.0:
        cropped = np.clip(cropped * (255.0 / ref_val), 0.0, 255.0)

    h, w = cropped.shape
    max_side = max(h, w)
    if thicken_thin and max_side >= 45:
        ink_density = float(np.mean(cropped > 100.0))
        if ink_density < 0.13:
            k = max(3, min(7, int(round(max_side / 45.0))))
            if k % 2 == 0:
                k += 1
            padded = np.pad(cropped, k // 2 + 1, mode="constant", constant_values=0.0)
            cropped = ndimage.maximum_filter(padded, size=k)
            h, w = cropped.shape
            max_side = max(h, w)

    scale = 20.0 / float(max_side)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    resized = np.asarray(
        Image.fromarray(cropped.astype(np.uint8)).resize((new_w, new_h), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )

    canvas = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized

    if float(canvas.sum()) > 0.0:
        cy, cx = ndimage.center_of_mass(canvas)
        canvas = ndimage.shift(canvas, shift=(14.0 - cy, 14.0 - cx), order=1, mode="constant", cval=0.0)

    return np.clip(canvas / 255.0, 0.0, 1.0).astype(np.float32)


def _merge_broken_boxes(boxes: List[List[int]]) -> List[List[int]]:
    """Gộp các thành phần nét bị đứt thuộc cùng một chữ số (ví dụ số 4, 5 hoặc nét vẽ đứt)."""
    if len(boxes) <= 1:
        return boxes

    merged = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        merged.sort(key=lambda b: (b[0], b[1]))
        out: List[List[int]] = []
        for b in merged:
            if not out:
                out.append(b)
                continue
            prev = out[-1]
            pw, ph = prev[2] - prev[0], prev[3] - prev[1]
            bw, bh = b[2] - b[0], b[3] - b[1]
            overlap_x = min(prev[2], b[2]) - max(prev[0], b[0])
            min_w = max(1, min(pw, bw))
            max_h = max(ph, bh)
            gap_y = max(0, max(prev[1] - b[3], b[1] - prev[3]))
            prev_cx = 0.5 * (prev[0] + prev[2])
            curr_cx = 0.5 * (b[0] + b[2])
            # Hai mảnh nằm chồng theo chiều ngang (hoặc tâm rất sát) và không quá xa nhau theo chiều dọc
            if (overlap_x >= 0.3 * min_w or abs(prev_cx - curr_cx) <= 0.35 * max(pw, bw)) and gap_y <= 0.35 * max_h:
                prev[0] = min(prev[0], b[0])
                prev[1] = min(prev[1], b[1])
                prev[2] = max(prev[2], b[2])
                prev[3] = max(prev[3], b[3])
                changed = True
            else:
                out.append(b)
        merged = out
    return merged


def _segment_line_boxes(fg: np.ndarray) -> List[List[int]]:
    """Tìm các khung bao chữ số theo thứ tự từ trái sang phải trên ảnh một dòng (dùng 8-lân cận)."""
    labeled, num_feat = ndimage.label(fg > 0.0, structure=np.ones((3, 3), dtype=np.int8))
    if num_feat == 0:
        return []

    slices = ndimage.find_objects(labeled)
    raw_boxes: List[List[int]] = []
    areas: List[int] = []
    for idx, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sy, sx = sl
        area = int(np.sum(labeled[sy, sx] == idx))
        if area < 8:
            continue
        raw_boxes.append([int(sx.start), int(sy.start), int(sx.stop), int(sy.stop)])
        areas.append(area)

    if not raw_boxes:
        return []

    min_area = max(10, int(round(0.02 * float(max(areas)))))
    kept = [b for b, a in zip(raw_boxes, areas) if a >= min_area]
    merged = _merge_broken_boxes(kept)

    # Lọc bỏ các mảnh quá nhỏ sau khi gộp (bụi hoặc dấu chấm vô tình)
    heights = [b[3] - b[1] for b in merged]
    med_h = float(np.median(heights)) if heights else 0.0
    final_boxes = [b for b in merged if (b[3] - b[1]) >= max(8.0, 0.28 * med_h)]
    final_boxes.sort(key=lambda b: b[0])
    return final_boxes


def _array_28_to_data_url(img_28: np.ndarray, scale: int = 4) -> str:
    """Mã hóa ảnh 28x28 thành chuỗi data URL PNG nền đen chữ trắng."""
    img_u8 = (np.clip(img_28, 0.0, 1.0) * 255.0).astype(np.uint8)
    size = 28 * scale
    pil_out = Image.fromarray(img_u8, mode="L").resize((size, size), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    pil_out.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _decode_data_url_image(data_url: str) -> Image.Image:
    """Giải mã ảnh PNG/JPG gửi dưới dạng data URL base64 và tự xoay đúng hướng EXIF."""
    if "," in data_url:
        _, b64_part = data_url.split(",", 1)
    else:
        b64_part = data_url
    raw = base64.b64decode(b64_part)
    img = Image.open(io.BytesIO(raw))
    return ImageOps.exif_transpose(img)


def _prepare_gray_for_inference(pil_img: Image.Image, auto_invert: bool, max_dim: int = 1024) -> Tuple[np.ndarray, int, int]:
    """Chuyển ảnh PIL sang ảnh xám float32 (có thu nhỏ nếu ảnh chụp quá lớn)."""
    pil_gray = pil_img.convert("L")
    w0, h0 = pil_gray.size
    if auto_invert and max(w0, h0) > max_dim:
        scale_in = float(max_dim) / float(max(w0, h0))
        new_size = (max(1, int(round(w0 * scale_in))), max(1, int(round(h0 * scale_in))))
        pil_gray = pil_gray.resize(new_size, Image.Resampling.LANCZOS)
    gray = np.asarray(pil_gray, dtype=np.float32)
    return gray, gray.shape[1], gray.shape[0]


def predict_image_payload(
    pil_img: Image.Image,
    auto_invert: bool,
    model: Any,
    mask: np.ndarray,
    exp_dir: Path,
) -> Dict[str, Any]:
    """Tách và suy diễn tổng quát 1 hoặc nhiều chữ số trên 1 dòng từ trái sang phải."""
    gray, img_w, img_h = _prepare_gray_for_inference(pil_img, auto_invert=auto_invert, max_dim=1024)
    fg = _extract_foreground(gray, auto_invert=auto_invert)

    if float(fg.max()) <= 0.0:
        return {
            "image_width": img_w,
            "image_height": img_h,
            "text": "",
            "avg_confidence": 0.0,
            "total_ms": 0.0,
            "items": [],
        }

    boxes = _segment_line_boxes(fg)
    items: List[Dict[str, Any]] = []
    total_ms = 0.0
    digits: List[str] = []
    confs: List[float] = []

    for x0, y0, x1, y1 in boxes:
        patch = fg[y0:y1, x0:x1]
        img_28 = _crop_to_mnist_28x28(patch, thicken_thin=auto_invert)
        if float(img_28.max()) <= 0.0:
            continue
        pred, probs, elapsed_ms = predict_single_28x28(img_28, model, mask, exp_dir)
        conf = float(probs[pred])
        digits.append(str(pred))
        confs.append(conf)
        total_ms += float(elapsed_ms)
        items.append(
            {
                "digit": int(pred),
                "confidence": conf,
                "elapsed_ms": float(elapsed_ms),
                "probs": [float(v) for v in probs],
                "bbox": [int(x0), int(y0), int(x1), int(y1)],
                "preview": _array_28_to_data_url(img_28, scale=4),
            }
        )

    return {
        "image_width": img_w,
        "image_height": img_h,
        "text": "".join(digits),
        "avg_confidence": float(np.mean(confs)) if confs else 0.0,
        "total_ms": total_ms,
        "items": items,
    }


def _build_html_page(layer_sizes: List[int], feature_mode: str) -> str:
    """Sinh giao diện HTML/CSS/JS offline theo đúng bảng màu bản Tkinter."""
    arch_str = str(layer_sizes)
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Demo Nhận dạng Chữ số Viết tay – MLPNumPy {arch_str}</title>
<style>
  :root {{
    --navy: #1d3557;
    --blue: #457b9d;
    --green: #1b7f4b;
    --red: #c1121f;
    --bg: #f5f7fa;
    --card: #ffffff;
    --border: #d0d7e2;
    --text: #222222;
    --muted: #5b6573;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
  }}
  header {{
    background: var(--navy);
    color: #fff;
    padding: 13px 24px;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.12);
  }}
  header h1 {{
    margin: 0;
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 0.2px;
  }}
  header p {{
    margin: 3px 0 0;
    font-size: 12.5px;
    color: #dbe7f5;
  }}
  main {{
    max-width: 1060px;
    margin: 18px auto;
    padding: 0 18px 24px;
  }}
  .layout {{
    display: grid;
    grid-template-columns: minmax(0, 564px) 1fr;
    gap: 20px;
    align-items: start;
  }}
  .left-pane {{
    max-width: 564px;
    width: 100%;
  }}
  @media (max-width: 900px) {{
    .layout {{ grid-template-columns: 1fr; }}
  }}
  .section-title {{
    margin: 0 0 8px;
    font-size: 14px;
    font-weight: 700;
    color: var(--navy);
  }}
  .canvas-wrap {{
    position: relative;
    display: inline-block;
    border: 2px solid var(--blue);
    background: #000;
    line-height: 0;
    border-radius: 4px;
    overflow: hidden;
    max-width: 100%;
  }}
  canvas {{
    display: block;
    touch-action: none;
  }}
  #drawCanvas {{
    cursor: crosshair;
    background: #000;
    max-width: 100%;
    height: auto;
  }}
  #overlayCanvas {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }}
  .btn-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-top: 10px;
  }}
  .btn {{
    border: none;
    color: #fff;
    font-size: 13px;
    font-weight: 600;
    padding: 9px 12px;
    border-radius: 4px;
    cursor: pointer;
    transition: opacity 0.15s, transform 0.05s;
  }}
  .btn:hover {{ opacity: 0.92; }}
  .btn:active {{ transform: translateY(1px); }}
  .btn-green {{ background: var(--green); }}
  .btn-red {{ background: var(--red); }}
  .btn-blue {{ background: var(--blue); font-weight: 500; }}
  .btn-navy {{ background: var(--navy); font-weight: 500; }}
  .hint {{
    margin: 8px 0 0;
    font-size: 12px;
    color: var(--muted);
    max-width: 560px;
    line-height: 1.45;
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 12px 14px;
  }}
  .top-right {{
    display: flex;
    gap: 12px;
    align-items: stretch;
    margin-bottom: 12px;
  }}
  .preview-box {{
    width: 140px;
    text-align: center;
    flex-shrink: 0;
  }}
  .preview-box .lbl {{
    font-size: 12px;
    font-weight: 700;
    color: #333;
    line-height: 1.3;
    margin-bottom: 6px;
  }}
  .preview-box img {{
    width: 112px;
    height: 112px;
    background: #000;
    image-rendering: pixelated;
    border: 1px solid #222;
    display: block;
    margin: 0 auto;
  }}
  .result-box {{
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    min-height: 162px;
  }}
  .result-label {{
    font-size: 12px;
    font-weight: 700;
    color: var(--blue);
    letter-spacing: 0.4px;
  }}
  .result-digit {{
    font-size: 44px;
    line-height: 1.15;
    font-weight: 700;
    color: var(--green);
    margin: 4px 0;
    letter-spacing: 4px;
    word-break: break-all;
  }}
  .result-info {{
    font-size: 13px;
    font-weight: 600;
    color: var(--text);
  }}
  .result-time {{
    font-size: 12px;
    color: var(--muted);
    margin-top: 3px;
  }}
  .prob-title {{
    font-size: 13px;
    font-weight: 700;
    color: var(--navy);
    margin: 0 0 8px;
  }}
  .prob-row {{
    display: grid;
    grid-template-columns: 20px 1fr 56px;
    align-items: center;
    gap: 8px;
    margin: 4px 0;
    font-family: Consolas, "Courier New", monospace;
    font-size: 12.5px;
  }}
  .prob-digit {{
    font-weight: 700;
    text-align: center;
  }}
  .bar-bg {{
    height: 14px;
    background: #edf2f7;
    border-radius: 2px;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    width: 0%;
    background: var(--blue);
    transition: width 0.14s ease-out;
  }}
  .bar-fill.top {{
    background: var(--green);
  }}
  .prob-pct {{
    text-align: right;
  }}
  .seq-panel {{
    margin-top: 14px;
  }}
  .seq-grid {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 8px;
  }}
  .seq-item {{
    background: #fff;
    border: 2px solid var(--border);
    border-radius: 4px;
    padding: 6px;
    width: 84px;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.15s;
  }}
  .seq-item.selected {{
    border-color: var(--green);
    background: #f2fbf6;
  }}
  .seq-item img {{
    width: 56px;
    height: 56px;
    background: #000;
    image-rendering: pixelated;
    display: block;
    margin: 0 auto 4px;
  }}
  .seq-item .sd {{
    font-size: 18px;
    font-weight: 700;
    color: var(--green);
    line-height: 1.1;
  }}
  .seq-item .sc {{
    font-size: 11px;
    color: var(--muted);
  }}
  .status-err {{
    color: var(--red);
  }}
  .status-warn {{
    color: #b45309;
    font-size: 12px;
    margin-top: 3px;
  }}
  input[type="file"] {{ display: none; }}
</style>
</head>
<body>
<header>
  <h1>DEMO NHẬN DẠNG CHỮ SỐ VIẾT TAY (MNIST – MLP NumPy)</h1>
  <p>Mô hình: MLPNumPy {arch_str} | Đặc trưng: {feature_mode} | Tự tách 1 hoặc nhiều chữ số trên 1 dòng (chạy offline)</p>
</header>

<main>
  <div class="layout">
    <section class="left-pane">
      <h2 class="section-title">Bảng vẽ chữ số (1 số hoặc cả dòng, ví dụ: 2026)</h2>
      <div class="canvas-wrap">
        <canvas id="drawCanvas" width="560" height="220"></canvas>
        <canvas id="overlayCanvas" width="560" height="220"></canvas>
      </div>
      <div class="btn-grid">
        <button id="predictBtn" class="btn btn-green" type="button">Dự đoán</button>
        <button id="clearBtn" class="btn btn-red" type="button">Xóa bảng</button>
        <button id="openImgBtn" class="btn btn-blue" type="button">Mở ảnh ngoài...</button>
        <button id="randomBtn" class="btn btn-navy" type="button">Mẫu Test ngẫu nhiên</button>
      </div>
      <input id="fileInput" type="file" accept="image/*">
      <p class="hint">
        Vẽ 1 chữ số hoặc nhiều chữ số <strong>cách nhau nhẹ</strong> từ trái sang phải (vd: <code>7</code> hoặc <code>2026</code>), hoặc bấm <strong>Mở ảnh ngoài...</strong> để nhận dạng ảnh chụp giấy (tự xoay EXIF, khử bóng đổ &amp; ngưỡng Otsu).
      </p>
    </section>

    <section>
      <div class="top-right">
        <div class="card preview-box">
          <div class="lbl">Chữ số đang xem<br>(28×28 đã căn giữa)</div>
          <img id="previewImg" alt="Ảnh 28x28 đã chuẩn hóa">
        </div>
        <div class="card result-box">
          <div class="result-label">KẾT QUẢ DỰ ĐOÁN</div>
          <div id="predText" class="result-digit">–</div>
          <div id="predInfo" class="result-info">Hãy vẽ 1 hoặc nhiều chữ số trên 1 dòng</div>
          <div id="predWarn" class="status-warn"></div>
          <div id="predTime" class="result-time"></div>
        </div>
      </div>

      <div class="card">
        <div class="prob-title" id="probTitle">Xác suất Softmax theo 10 lớp (0–9)</div>
        <div id="probBars"></div>
      </div>

      <div class="card seq-panel" id="seqPanel">
        <div class="prob-title">Các chữ số đã tách theo thứ tự trái → phải (bấm vào từng ô để xem xác suất)</div>
        <div id="seqGrid" class="seq-grid"></div>
      </div>
    </section>
  </div>
</main>

<script>
const drawCanvas = document.getElementById("drawCanvas");
const drawCtx = drawCanvas.getContext("2d");
const overlayCanvas = document.getElementById("overlayCanvas");
const overlayCtx = overlayCanvas.getContext("2d");

const previewImg = document.getElementById("previewImg");
const predText = document.getElementById("predText");
const predInfo = document.getElementById("predInfo");
const predWarn = document.getElementById("predWarn");
const predTime = document.getElementById("predTime");
const probTitle = document.getElementById("probTitle");
const probBars = document.getElementById("probBars");
const seqGrid = document.getElementById("seqGrid");
const fileInput = document.getElementById("fileInput");

let drawing = false;
let lastPos = null;
let trueLabel = null;
let lastExternalDataUrl = null;
let lastImageRect = null;
let lastItems = [];
const brushRadius = 7;

// Dựng 10 thanh xác suất Softmax
const barEls = [];
const pctEls = [];
for (let d = 0; d < 10; d++) {{
  const row = document.createElement("div");
  row.className = "prob-row";
  row.innerHTML = `<span class="prob-digit">${{d}}</span><div class="bar-bg"><div class="bar-fill"></div></div><span class="prob-pct">  0.0%</span>`;
  probBars.appendChild(row);
  barEls.push(row.querySelector(".bar-fill"));
  pctEls.push(row.querySelector(".prob-pct"));
}}

const blankPreview = (() => {{
  const c = document.createElement("canvas");
  c.width = 28;
  c.height = 28;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, 28, 28);
  return c.toDataURL("image/png");
}})();

function updateBars(probs, topDigit) {{
  for (let d = 0; d < 10; d++) {{
    const p = probs ? probs[d] : 0;
    barEls[d].style.width = `${{(p * 100).toFixed(1)}}%`;
    barEls[d].classList.toggle("top", d === topDigit);
    pctEls[d].textContent = `${{(p * 100).toFixed(1).padStart(5, " ")}}%`;
  }}
}}

function clearOverlay() {{
  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
}}

function resetOutputs() {{
  previewImg.src = blankPreview;
  predText.textContent = "–";
  predInfo.classList.remove("status-err");
  predInfo.textContent = "Hãy vẽ 1 hoặc nhiều chữ số trên 1 dòng (vd: 2026)";
  predWarn.textContent = "";
  predTime.textContent = "";
  probTitle.textContent = "Xác suất Softmax theo 10 lớp (0–9)";
  updateBars(null, -1);
  seqGrid.innerHTML = "";
  lastItems = [];
}}

function clearCanvas() {{
  drawCtx.fillStyle = "#000";
  drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  clearOverlay();
  trueLabel = null;
  lastExternalDataUrl = null;
  lastImageRect = null;
  resetOutputs();
}}

function getPointerPos(evt) {{
  const rect = drawCanvas.getBoundingClientRect();
  return {{
    x: (evt.clientX - rect.left) * (drawCanvas.width / rect.width),
    y: (evt.clientY - rect.top) * (drawCanvas.height / rect.height),
  }};
}}

function drawStroke(p1, p2) {{
  drawCtx.fillStyle = "#fff";
  drawCtx.strokeStyle = "#fff";
  drawCtx.lineCap = "round";
  drawCtx.lineJoin = "round";
  drawCtx.lineWidth = brushRadius * 2;
  if (p1) {{
    drawCtx.beginPath();
    drawCtx.moveTo(p1.x, p1.y);
    drawCtx.lineTo(p2.x, p2.y);
    drawCtx.stroke();
  }}
  drawCtx.beginPath();
  drawCtx.arc(p2.x, p2.y, brushRadius, 0, Math.PI * 2);
  drawCtx.fill();
}}

drawCanvas.addEventListener("pointerdown", (e) => {{
  if (e.button !== 0 && e.pointerType === "mouse") return;
  drawing = true;
  trueLabel = null;
  lastExternalDataUrl = null;
  lastImageRect = null;
  clearOverlay();
  drawCanvas.setPointerCapture(e.pointerId);
  const pos = getPointerPos(e);
  drawStroke(null, pos);
  lastPos = pos;
}});

drawCanvas.addEventListener("pointermove", (e) => {{
  if (!drawing) return;
  const pos = getPointerPos(e);
  drawStroke(lastPos, pos);
  lastPos = pos;
}});

function finishStroke() {{
  if (!drawing) return;
  drawing = false;
  lastPos = null;
  predictFromCanvas();
}}

drawCanvas.addEventListener("pointerup", finishStroke);
drawCanvas.addEventListener("pointercancel", finishStroke);

function selectSeqItem(index) {{
  const item = lastItems[index];
  if (!item) return;
  previewImg.src = item.preview;
  updateBars(item.probs, item.digit);
  if (lastItems.length === 1) {{
    probTitle.textContent = `Xác suất Softmax theo 10 lớp (đoán: ${{item.digit}}, ${{(item.confidence * 100).toFixed(1)}}%)`;
  }} else {{
    probTitle.textContent = `Xác suất Softmax – chữ số thứ ${{index + 1}} (đoán: ${{item.digit}}, ${{(item.confidence * 100).toFixed(1)}}%)`;
  }}
  document.querySelectorAll(".seq-item").forEach((el, i) => {{
    el.classList.toggle("selected", i === index);
  }});
}}

function drawBoxesOnOverlay(data) {{
  clearOverlay();
  if (!data.items || data.items.length === 0) return;
  const rect = lastImageRect || {{ ox: 0, oy: 0, dw: overlayCanvas.width, dh: overlayCanvas.height }};
  const sx = rect.dw / data.image_width;
  const sy = rect.dh / data.image_height;
  overlayCtx.lineWidth = 2;
  overlayCtx.font = "bold 14px Segoe UI, sans-serif";
  data.items.forEach((item) => {{
    const [x0, y0, x1, y1] = item.bbox;
    const rx = rect.ox + x0 * sx;
    const ry = rect.oy + y0 * sy;
    const rw = (x1 - x0) * sx;
    const rh = (y1 - y0) * sy;
    overlayCtx.strokeStyle = "#36d37f";
    overlayCtx.strokeRect(rx, ry, rw, rh);
    const tag = String(item.digit);
    const tx = Math.max(2, rx);
    const ty = Math.max(16, ry - 4);
    overlayCtx.fillStyle = "rgba(27, 127, 75, 0.9)";
    overlayCtx.fillRect(tx - 1, ty - 14, 18, 17);
    overlayCtx.fillStyle = "#fff";
    overlayCtx.fillText(tag, tx + 4, ty - 1);
  }});
}}

function renderPrediction(data) {{
  lastItems = data.items || [];
  if (lastItems.length === 0) {{
    resetOutputs();
    predInfo.textContent = "Không phát hiện nét chữ nào";
    return;
  }}

  predInfo.classList.remove("status-err");
  predText.textContent = data.text;
  const wideCount = lastItems.filter((it) => {{
    const [x0, y0, x1, y1] = it.bbox;
    return (x1 - x0) > 1.35 * Math.max(1, y1 - y0);
  }}).length;
  predWarn.textContent = wideCount > 0
    ? `Lưu ý: có ${{wideCount}} hộp khá rộng (kiểm tra ảnh 28×28 xem 2 số có bị dính nhau không)`
    : "";
  if (lastItems.length === 1 && trueLabel !== null) {{
    const item = lastItems[0];
    const ok = item.digit === trueLabel ? "ĐÚNG" : "SAI";
    predInfo.textContent = `Tin cậy: ${{(item.confidence * 100).toFixed(1)}}% | Thật: ${{trueLabel}} (${{ok}})`;
  }} else if (lastItems.length === 1) {{
    predInfo.textContent = `Tách được 1 chữ số | Độ tin cậy: ${{(lastItems[0].confidence * 100).toFixed(1)}}%`;
  }} else {{
    predInfo.textContent = `Tách được ${{lastItems.length}} chữ số | Tin cậy TB: ${{(data.avg_confidence * 100).toFixed(1)}}%`;
  }}
  predTime.textContent = `Thời gian suy diễn: ${{data.total_ms.toFixed(3)}} ms`;

  seqGrid.innerHTML = "";
  lastItems.forEach((item, idx) => {{
    const card = document.createElement("div");
    card.className = "seq-item";
    card.innerHTML = `<img src="${{item.preview}}" alt="Chữ số ${{item.digit}}"><div class="sd">${{item.digit}}</div><div class="sc">${{(item.confidence * 100).toFixed(1)}}%</div>`;
    card.addEventListener("click", () => selectSeqItem(idx));
    seqGrid.appendChild(card);
  }});
  selectSeqItem(0);
  drawBoxesOnOverlay(data);
}}

async function sendPredict(imageDataUrl, autoInvert) {{
  try {{
    const res = await fetch("/api/predict", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{
        image: imageDataUrl,
        auto_invert: autoInvert,
      }}),
    }});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Lỗi suy diễn");
    renderPrediction(data);
  }} catch (err) {{
    predInfo.classList.add("status-err");
    predInfo.textContent = `Lỗi: ${{err.message}}`;
  }}
}}

function predictFromCanvas() {{
  if (lastExternalDataUrl) {{
    sendPredict(lastExternalDataUrl, true);
    return;
  }}
  sendPredict(drawCanvas.toDataURL("image/png"), false);
}}

document.getElementById("predictBtn").addEventListener("click", predictFromCanvas);
document.getElementById("clearBtn").addEventListener("click", clearCanvas);
document.getElementById("openImgBtn").addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", () => {{
  const file = fileInput.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {{
    const dataUrl = reader.result;
    const img = new Image();
    img.onload = () => {{
      trueLabel = null;
      lastExternalDataUrl = dataUrl;
      clearOverlay();
      const scale = Math.min(drawCanvas.width / img.width, drawCanvas.height / img.height);
      const dw = img.width * scale;
      const dh = img.height * scale;
      const ox = (drawCanvas.width - dw) / 2;
      const oy = (drawCanvas.height - dh) / 2;
      lastImageRect = {{ ox, oy, dw, dh }};
      drawCtx.fillStyle = "#111";
      drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
      drawCtx.drawImage(img, ox, oy, dw, dh);
      sendPredict(dataUrl, true);
    }};
    img.src = dataUrl;
  }};
  reader.readAsDataURL(file);
  fileInput.value = "";
}});

document.getElementById("randomBtn").addEventListener("click", async () => {{
  try {{
    const res = await fetch("/api/random-test");
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Không nạp được mẫu Test");
    trueLabel = data.true_label;
    lastExternalDataUrl = null;
    clearOverlay();
    const img = new Image();
    img.onload = () => {{
      const side = drawCanvas.height;
      const ox = (drawCanvas.width - side) / 2;
      lastImageRect = {{ ox, oy: 0, dw: side, dh: side }};
      drawCtx.imageSmoothingEnabled = false;
      drawCtx.fillStyle = "#000";
      drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
      drawCtx.drawImage(img, ox, 0, side, side);
      drawCtx.imageSmoothingEnabled = true;
      renderPrediction(data.prediction);
      predTime.textContent += ` | Mẫu Test #${{data.index}}`;
    }};
    img.src = data.preview;
  }} catch (err) {{
    predInfo.classList.add("status-err");
    predInfo.textContent = `Lỗi: ${{err.message}}`;
  }}
}});

clearCanvas();
</script>
</body>
</html>
"""


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Khởi tạo máy chủ HTTP cục bộ nạp sẵn mô hình và tập Test MNIST."""
    model, Xte, yte, mask, exp_dir = load_demo_assets()
    rng = np.random.default_rng()
    html_bytes = _build_html_page(model.layer_sizes, model.feature_mode).encode("utf-8")

    class DemoHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if path == "/api/health":
                self._send_json({"ok": True, "layer_sizes": model.layer_sizes, "feature_mode": model.feature_mode})
                return

            if path == "/api/random-test":
                idx = int(rng.integers(0, len(Xte)))
                img_28 = reconstruct_image(Xte[idx : idx + 1], mask)[0]
                true_lbl = int(yte[idx])
                pred, probs, elapsed_ms = predict_single_28x28(img_28, model, mask, exp_dir)
                preview_url = _array_28_to_data_url(img_28, scale=4)
                # Tính khung bao thật trong ảnh 28x28 để hộp xanh ôm đúng chữ số
                coords = np.argwhere(img_28 > 0.05)
                if coords.size > 0:
                    y0, x0 = coords.min(axis=0)
                    y1, x1 = coords.max(axis=0) + 1
                    bbox = [int(x0), int(y0), int(x1), int(y1)]
                else:
                    bbox = [0, 0, 28, 28]
                self._send_json(
                    {
                        "index": idx,
                        "true_label": true_lbl,
                        "preview": preview_url,
                        "prediction": {
                            "image_width": 28,
                            "image_height": 28,
                            "text": str(pred),
                            "avg_confidence": float(probs[pred]),
                            "total_ms": float(elapsed_ms),
                            "items": [
                                {
                                    "digit": int(pred),
                                    "confidence": float(probs[pred]),
                                    "elapsed_ms": float(elapsed_ms),
                                    "probs": [float(v) for v in probs],
                                    "bbox": bbox,
                                    "preview": preview_url,
                                }
                            ],
                        },
                    }
                )
                return

            self._send_json({"error": "Không tìm thấy đường dẫn"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/api/predict":
                self._send_json({"error": "Không tìm thấy đường dẫn"}, status=HTTPStatus.NOT_FOUND)
                return

            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json({"error": "Kích thước dữ liệu gửi lên không hợp lệ"}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                image_data = body.get("image", "")
                auto_invert = bool(body.get("auto_invert", False))
                pil_img = _decode_data_url_image(image_data)
                result = predict_image_payload(pil_img, auto_invert, model, mask, exp_dir)
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": f"Không xử lý được ảnh: {exc}"}, status=HTTPStatus.BAD_REQUEST)

        def log_message(self, format: str, *args: Any) -> None:
            # Gọn log terminal khi trình diễn
            return

    return ThreadingHTTPServer((host, port), DemoHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy Web Demo cục bộ cho mô hình MLPNumPy MNIST.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Địa chỉ lắng nghe (mặc định 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Cổng HTTP cục bộ (mặc định 8000).")
    parser.add_argument("--no-open", action="store_true", help="Không tự mở trình duyệt khi khởi động.")
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}/"
    print("=" * 70)
    print(f" WEB DEMO MNIST (MLPNumPy) ĐANG CHẠY TẠI: {url}")
    print(" Nhấn Ctrl+C trong cửa sổ này để dừng máy chủ.")
    print("=" * 70)

    if not args.no_open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng máy chủ Web Demo.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

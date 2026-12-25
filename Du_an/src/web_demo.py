"""DigitLab – Web Demo cục bộ cho mô hình MLPNumPy nhận dạng chữ số viết tay MNIST.

Thuần Python stdlib (http.server) + HTML/CSS/JS hoạt động hoàn toàn offline.
Bảo toàn nguyên vẹn mô hình, trọng số, dữ liệu, thuật toán tiền xử lý/phân đoạn
và các API /, /api/health, /api/random-test, /api/predict.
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
    from html import escape
    page = r"""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DigitLab · Nhận dạng chữ số</title>
<style>
*{box-sizing:border-box}
:root{--violet:#6446e9;--line:#e4e5ef;--gray:#626b82}
body{margin:0;background:#f5f6fb;color:#191c37;font:15px/1.45 "Segoe UI",Arial,sans-serif;overflow-x:hidden}
main,nav{width:min(1190px,calc(100% - 32px));margin:auto}
header{background:white;border-bottom:1px solid var(--line)}
nav,.row,button,.brand,.pair{display:flex;align-items:center;gap:10px}
nav,.row{justify-content:space-between}
nav{height:60px}
.brand{font-size:23px;font-weight:750;letter-spacing:-1px}
.brand span{color:var(--violet)}
svg{width:19px;height:19px;fill:none;stroke:currentColor;stroke-width:1.85;stroke-linecap:round;stroke-linejoin:round}
.brand svg{width:36px;height:36px}
small,.muted{color:var(--gray);font-size:14px}
#state{font-size:13px;font-weight:600}
#state:before{content:"";display:inline-block;background:#999;width:8px;height:8px;border-radius:50%;margin-right:9px}
#state.ok:before{background:#15b388;box-shadow:0 0 0 4px #dff9ef}
h1{font-size:clamp(24px,2.8vw,34px);letter-spacing:-1.1px;margin:0 0 2px;line-height:1.2}
.hero{margin:16px 0 14px}
#net{width:230px;height:70px;stroke-width:1}
.layout{display:grid;grid-template-columns:1.43fr 1fr;gap:20px}
section{min-width:0;padding:20px;background:white;border:1px solid var(--line);border-radius:20px;box-shadow:0 4px 14px #20204105}
h2,h3{margin:0;font-size:19px;letter-spacing:-.4px;display:flex;align-items:center;gap:9px}
h2 svg,h3 svg{color:var(--violet);width:22px;height:22px}
h3{font-size:16px}
button{font:600 14px "Segoe UI",Arial;color:#343852;cursor:pointer;border:1px solid #dcdeeb;border-radius:10px;background:white;justify-content:center;padding:0 14px;height:42px;transition:background .15s,border-color .15s,color .15s,transform .08s}
button:focus-visible,input[type=range]:focus-visible{outline:2px solid var(--violet);outline-offset:2px}
button:hover{background:#f3f1ff;border-color:#b4a9f9}
button:disabled{opacity:.4;cursor:default}
.tools button{padding:0 9px;height:34px;border:0;color:var(--gray)}
.tools{gap:4px;flex-wrap:wrap;justify-content:flex-end}
.brush-ctrl{display:flex;align-items:center;gap:6px;padding:0 8px;height:34px;border:1px solid var(--line);border-radius:9px;background:#fafaff;color:var(--gray);font-size:12px;font-weight:600}
.brush-ctrl input{width:76px;accent-color:var(--violet);cursor:pointer;margin:0}
.brush-ctrl output{min-width:30px;text-align:right;font-variant-numeric:tabular-nums;color:#191c37}
.board{position:relative;margin:13px 0;background:radial-gradient(#ffffff24 1px, transparent 1.2px) center / 20px 20px,#14172d;overflow:hidden;border-radius:14px;user-select:none;-webkit-user-select:none}
canvas{display:block;width:100%;touch-action:none;cursor:crosshair}
#overlay,#hint{position:absolute;inset:0;pointer-events:none}
#overlay{height:100%}
#hint{display:grid;place-content:center;color:#abb0c9;text-align:center;gap:10px}
#hint svg{margin:auto;width:34px;height:34px}
[hidden]{display:none!important}
.actions{display:grid;grid-template-columns:1fr 1fr 1.25fr;gap:10px}
.actions button{height:44px;padding:0 6px}
.primary{background:var(--violet);color:white;border:0;box-shadow:0 4px 10px #6446e92a}
.primary:hover{background:#5133cc}
hr{border:none;border-top:1px solid var(--line);margin:16px 0 13px}
#digits{display:flex;gap:10px;overflow:auto;margin-top:10px;min-height:84px}
#digits:empty:before{content:"Các chữ số sẽ xuất hiện sau khi dự đoán.";color:var(--gray);font-size:14px;margin:auto}
.tile{flex:none;display:grid;gap:3px;height:auto;width:74px;padding:6px;font-size:12px}
.tile img{width:50px;border-radius:6px}
.tile[aria-pressed=true]{border-color:var(--violet);background:#f1eeff;color:#5132c4;box-shadow:inset 0 0 0 1px var(--violet)}
.summary{background:linear-gradient(110deg,#f1eeff,#f6f5ff);padding:14px 18px;margin:13px 0;border-radius:14px;display:grid;grid-template-columns:1fr 1fr;gap:10px}
#answer{grid-column:1/-1;font:bold 42px/1.1 Consolas,monospace;letter-spacing:4px;color:#593ad6;overflow-wrap:anywhere}
.summary b{display:block;font-size:17px}
.summary div:last-child{border-left:1px solid #dad6f3;padding-left:18px}
#preview{width:58px;height:58px;border-radius:10px;image-rendering:pixelated;background:#14172d}
.prob{display:grid;grid-template-columns:20px 1fr 61px;align-items:center;gap:8px;font:13.5px Consolas,monospace;height:23px;text-align:right;color:var(--gray)}
.prob b{text-align:left}
.track{background:#eff0f6;border-radius:8px;overflow:hidden}
.fill{height:9px;background:#aaa0ee;border-radius:8px;transition:width .22s ease-out}
.best{font-weight:bold;color:var(--violet)}
.best .fill{background:var(--violet)}
#bars{margin-top:9px}
#msg{font-size:13.5px;margin-top:8px;color:#924514}
footer{margin:12px auto 14px;color:var(--gray);font-size:13px;text-align:center}
@media(max-width:940px){.layout{grid-template-columns:1fr}main,nav{max-width:710px}#net{display:none}}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
@media(max-width:560px){main,nav{width:calc(100% - 20px)}section{padding:14px;border-radius:16px}.hero{margin:14px 0 12px}.row{flex-wrap:wrap;gap:6px}.board-head{flex-direction:column;align-items:stretch;gap:8px}.tools{width:100%;justify-content:space-between;flex-wrap:nowrap;gap:6px}.tools button{font-size:12px;padding:0 8px;height:32px;flex:0 0 auto;white-space:nowrap}.brush-ctrl{flex:1;min-width:0;height:32px;padding:0 7px;justify-content:space-between}.brush-ctrl input{width:100%;max-width:90px;min-width:44px}.actions{grid-template-columns:1fr 1fr;gap:8px}.actions button{height:42px;font-size:13px;padding:0 8px;min-width:0}.primary{grid-column:1/-1}h2{font-size:17px}.optional{display:none}.summary{padding:12px 14px}.summary div:last-child{padding-left:12px}#answer{font-size:36px}small{font-size:12px}.brand{font-size:19px;gap:7px}.brand svg{width:30px;height:30px}#state{font-size:11.5px;white-space:nowrap}#state:before{margin-right:6px}#help{height:34px;padding:0 9px}nav{height:54px;gap:6px}.tile{width:64px}#digits{gap:8px}.pair{gap:6px}}
</style>
<header><nav><div class="brand"><svg viewBox="0 0 36 36"><rect width="36" height="36" rx="10" fill="#6446e9" stroke="none"/><path stroke="white" stroke-width="3" d="M10 13Q11 6 19 8C31 11 12 21 10 27H26"/><circle cx="26" cy="10" r="2" stroke="none" fill="#9cf5dc"/></svg><div>Digit<span>Lab</span></div></div>
<div class="pair"><span id="state">Đang kết nối</span><button id="help" aria-label="Hướng dẫn"><i data-i="help"></i><span class="optional">Hướng dẫn</span></button></div></nav></header>
<main>
<div class="row hero"><div><h1>Nhận dạng chữ số viết tay</h1><div class="muted">Học máy &nbsp; / &nbsp; MNIST &nbsp; · &nbsp; Mạng MLP với NumPy</div></div><svg id="net" viewBox="0 0 240 78" aria-hidden="true"></svg></div>
<div class="layout"><section>
<div class="row board-head"><h2><i data-i="pen"></i>Bảng vẽ</h2><div class="pair tools"><label class="brush-ctrl" for="brush" title="Kích thước nét vẽ"><span class="optional">Cỡ bút</span><input id="brush" type="range" min="12" max="36" step="1" value="23" aria-label="Kích thước nét vẽ"><output id="brushVal">23px</output></label><button id="undo"><i data-i="undo"></i>Hoàn tác</button><button id="clear"><i data-i="trash"></i>Xóa bảng</button></div></div>
<div class="board"><canvas id="pad" width="840" height="350" aria-label="Vẽ chữ số tại đây"></canvas><canvas id="overlay" width="840" height="350"></canvas><div id="hint"><i data-i="pen"></i>Viết một hoặc nhiều chữ số cách nhau</div></div>
<div class="actions"><button id="upload"><i data-i="upload"></i>Tải ảnh lên</button><button id="test"><i data-i="shuffle"></i>Mẫu MNIST</button><button class="primary" id="predict"><i data-i="scan"></i>Dự đoán</button></div><input type="file" accept="image/*" id="file" hidden>
<div id="msg" role="status"></div>
<hr><div class="row"><h3>Chữ số đã tách <span id="count"></span></h3><small>Chọn số để xem chi tiết</small></div><div id="digits"></div>
</section><section>
<div class="row"><h2><i data-i="result"></i>Kết quả dự đoán</h2><small id="label"></small></div>
<div class="summary" aria-live="polite"><div id="answer">—</div><div><small>Độ tin cậy TB</small><b id="confidence">—</b></div><div><small>Thời gian suy diễn</small><b id="time">—</b></div></div>
<div class="row"><div><h3>Phân bố xác suất Softmax</h3><small id="detail">10 lớp từ 0 đến 9</small></div><img id="preview" alt="Ảnh 28×28" hidden></div>
<div id="bars"></div></section></div>
<footer>MLP &nbsp; __ARCH__ &nbsp; · &nbsp; Đặc trưng __FEATURE__ &nbsp; · &nbsp; Xử lý cục bộ</footer></main>
<dialog id="guide" style="max-width:min(460px,92%);border:0;border-radius:18px;padding:26px;color:inherit"><h2>Cách sử dụng</h2><p>Ví dụ 2026 được vẽ sẵn khi mở trang. Viết nét đầu tiên để thay ví dụ. Viết trên một dòng và chừa khoảng trống giữa các số, sau đó bấm Dự đoán hoặc Enter.</p><p>Tải ảnh lên để nhận dạng ảnh chụp. Mẫu MNIST lấy ngẫu nhiên một ảnh kiểm thử có nhãn thật. Cả hai đều tự dự đoán.</p><p>Chọn từng ảnh đã tách để xem đầu vào 28×28 và xác suất của 10 lớp. Độ tin cậy là xác suất mô hình gán cho lớp được chọn, không phải độ chính xác trên tập kiểm thử.</p><form method="dialog"><button class="primary">Đã hiểu</button></form></dialog>
<script>
const $=id=>document.getElementById(id);
const icons={
 pen:'M4 16L17 3Q18 2 19 3L21 5Q22 6 21 7L8 20L3 21Z M14 6L18 10',
 undo:'M4 10H14A6 6 0 0 1 14 22 M9 5L4 10L9 15',
 trash:'M3 6H21M9 6V3H15V6M5 6L6 21H18L19 6M10 10V17M14 10V17',
 upload:'M4 15V21H20V15M12 16V3M6 9L12 3L18 9',
 shuffle:'M3 6H6C11 6 13 18 18 18H21M18 15L21 18L18 21M3 18H6L9 15M15 8L17 6H21M18 3L21 6L18 9',
 scan:'M3 9V4H8M16 4H21V9M3 15V20H8M16 20H21V15M6 12H18',
 result:'M4 20V12H7V20ZM11 20V4H14V20ZM18 20V9H21V20Z',
 help:'M22 12A10 10 0 1 1 2 12A10 10 0 1 1 22 12M9 9A3 3 0 1 1 13 12Q12 13 12 14M12 17V17.1'
};
document.querySelectorAll('[data-i]').forEach(i=>i.outerHTML='<svg aria-hidden="true" viewBox="0 0 24 24"><path d="'+icons[i.dataset.i]+'"/></svg>');
let lines='',nodes='',prev=[];
[3,5,4,2].forEach((n,i)=>{
 const col=Array.from({length:n},(_,j)=>[24+i*65,39+(j-(n-1)/2)*16]);
 for(const [x,y] of col){
  for(const [u,v] of prev)lines+='<path stroke="#c5bbfa" d="M'+u+' '+v+'L'+x+' '+y+'"/>';
  nodes+='<circle cx="'+x+'" cy="'+y+'" r="5" stroke="white" fill="'+['#aea0ff','#8269f5','#6244df','#28b8aa'][i]+'"/>';
 }
 prev=col;
});
$('net').innerHTML=lines+nodes;
const pad=$('pad'),ctx=pad.getContext('2d'),box=$('overlay').getContext('2d');
const W=pad.width,H=pad.height,pct=p=>(p*100).toFixed(1)+'%';
let strokes=[],source=null,active=null,version=0,brushSize=23;
$('brush').oninput=e=>{brushSize=Number(e.target.value);$('brushVal').textContent=brushSize+'px'};
function bars(item){
 $('bars').innerHTML=Array.from({length:10},(_,d)=>{
  const p=item?.probs[d]||0;
  return '<div class="prob '+(item?.digit===d?'best':'')+'"><b>'+d+'</b><div class="track"><div class="fill" style="width:'+p*100+'%"></div></div><span>'+(item?pct(p):'—')+'</span></div>';
 }).join('');
}
function reset(){
 version++;
 box.clearRect(0,0,W,H);
 for(const k of ['answer','time','confidence'])$(k).textContent='—';
 for(const k of ['digits','label','count','msg'])$(k).textContent='';
 $('preview').hidden=true;
 $('detail').textContent='10 lớp từ 0 đến 9';
 $('predict').disabled=false;
 bars();
}
function ink(entry){
 const p=entry.path||entry,w=entry.width||brushSize;
 ctx.strokeStyle='white';ctx.lineWidth=w;ctx.lineCap=ctx.lineJoin='round';ctx.stroke(p);
}
function refresh(){
 $('hint').hidden=!!source||!!strokes.length;
 $('undo').disabled=!strokes.length;
}
function clearBoard(){
 reset();source=null;active=null;strokes=[];ctx.clearRect(0,0,W,H);refresh();
}
$('clear').onclick=clearBoard;
$('undo').onclick=()=>{
 if(active!==null)return;
 reset();strokes.pop();ctx.clearRect(0,0,W,H);strokes.forEach(ink);refresh();
};
function point(e){
 const r=pad.getBoundingClientRect();
 return [(e.clientX-r.left)*W/r.width,(e.clientY-r.top)*H/r.height];
}
pad.onpointerdown=e=>{
 if(active!==null||e.button!==0)return;
 e.preventDefault();
 if(source)clearBoard();else reset();
 active=e.pointerId;pad.setPointerCapture(active);
 const [x,y]=point(e),path=new Path2D();
 path.moveTo(x,y);path.lineTo(x+.01,y);const entry={path,width:brushSize};strokes.push(entry);ink(entry);refresh();
};
pad.onpointermove=e=>{
 if(active!==e.pointerId)return;
 const entry=strokes.at(-1);entry.path.lineTo(...point(e));ink(entry);
};
pad.onlostpointercapture=pad.onpointercancel=pad.onpointerup=e=>{if(e.pointerId===active)active=null};
function result(data){
 const items=data.items;
 if(!items.length){$('msg').textContent='Không tìm thấy chữ số. Hãy thử viết lớn hơn.';return}
 $('answer').textContent=data.text;
 $('confidence').textContent=pct(data.avg_confidence);
 $('time').textContent=data.total_ms.toFixed(3)+' ms';
 $('count').textContent='('+items.length+')';
 if(items.some(({bbox:[x,y,u,v]})=>u-x>1.35*(v-y)))$('msg').textContent='Có thể có hai số dính nhau. Hãy kiểm tra ảnh đã tách.';
 if(source?.test)$('label').textContent='Nhãn thật '+source.test.true_label+' · '+(items[0].digit===source.test.true_label?'Đúng':'Sai');
 else if(source?.example)$('label').textContent='Ví dụ 2026';
 function select(index){
  const item=items[index];bars(item);
  $('preview').src=item.preview;$('preview').hidden=false;
  $('detail').textContent='Vị trí '+(index+1)+' · Số '+item.digit+' · Ảnh 28×28';
  box.clearRect(0,0,W,H);
  const [ox,oy,w,h]=source?.rect||[0,0,W,H],sx=w/data.image_width,sy=h/data.image_height;
  items.forEach(({bbox:[x,y,u,v],digit},i)=>{
   $('digits').children[i].setAttribute('aria-pressed',i===index);
   const color=i===index?'#58ebd0':'#ae9cff',left=x*sx+ox,top=y*sy+oy;
   box.strokeStyle=color;box.lineWidth=2;box.strokeRect(left,top,(u-x)*sx,(v-y)*sy);
   box.fillStyle=color;box.fillRect(left,Math.max(0,top-25),26,25);
   box.font='bold 18px Arial';box.fillStyle='#14172d';box.fillText(digit,left+8,Math.max(0,top-25)+19);
  });
 }
 items.forEach((item,i)=>{
  const tile=document.createElement('button');tile.className='tile';
  const img=new Image();img.src=item.preview;img.alt='Số '+item.digit+', vị trí '+(i+1);
  tile.append(img,pct(item.confidence));tile.onclick=()=>select(i);$('digits').append(tile);
 });select(0);
}
async function request(test=false,file=null){
 reset();const ticket=version;
 $('predict').disabled=true;$('msg').textContent='Đang xử lý…';
 try{
  if(test||file){
   let sample,url;
   if(test){
    const res=await fetch('/api/random-test');sample=await res.json();
    if(!res.ok)throw Error(sample.error);url=sample.preview;
   }else{
    if(file.size>8*1024*1024)throw Error('Vui lòng chọn ảnh dưới 8 MB.');
    url=await new Promise((resolve,reject)=>{
     const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=()=>reject(Error('Không đọc được tệp'));reader.readAsDataURL(file);
    });
   }
   const img=new Image();img.src=url;await img.decode();if(ticket!==version)return;
   const s=Math.min(W/img.width,H/img.height),w=img.width*s,h=img.height*s;
   source={test:sample,url,rect:[(W-w)/2,(H-h)/2,w,h]};strokes=[];
   ctx.clearRect(0,0,W,H);ctx.imageSmoothingEnabled=!test;ctx.drawImage(img,...source.rect);refresh();
  }
  let data=source?.test?.prediction;
  if(!data){
   const copy=document.createElement('canvas');copy.width=W;copy.height=H;
   const c=copy.getContext('2d');c.fillStyle='black';c.fillRect(0,0,W,H);c.drawImage(pad,0,0);
   const res=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:source?.url||copy.toDataURL(),auto_invert:!!source?.url})});
   data=await res.json();if(!res.ok)throw Error(data.error);
  }
  if(ticket===version){$('msg').textContent='';result(data)}
 }catch(e){if(ticket===version)$('msg').textContent='Không thể xử lý. '+e.message}
 finally{if(ticket===version)$('predict').disabled=false}
}
$('help').onclick=()=>$('guide').showModal();
$('upload').onclick=()=>$('file').click();
$('file').onchange=e=>{const f=e.target.files[0];if(f)request(false,f);e.target.value=''};
$('test').onclick=()=>request(true);
$('predict').onclick=()=>{
 if(!source&&!strokes.length){$('msg').textContent='Hãy viết chữ số hoặc chọn ảnh trước.';return}
 request();
};
document.onkeydown=e=>{if(e.key==='Enter'&&(e.target===document.body||e.target===$('brush')))$('predict').click()};
fetch('/api/health').then(r=>r.json()).then(v=>{
 if(!v.ok)throw Error();$('state').className='ok';$('state').textContent='Mô hình sẵn sàng';
}).catch(()=>$('state').textContent='Mất kết nối');
clearBoard();
source={example:true};
const two='M117 125 C145 55 250 69 210 142 Q190 178 105 248 Q164 237 222 251';
ink({path:new Path2D(two),width:23});
ink({path:new Path2D('M334 88 C253 74 218 278 313 261 C380 250 404 69 334 88'),width:23});
ctx.save();ctx.translate(320,3);ink({path:new Path2D(two),width:23});ctx.restore();
ink({path:new Path2D('M699 88 C629 57 540 255 641 260 C723 263 741 124 599 191'),width:23});
refresh();request();
</script></html>"""
    return page.replace("__ARCH__", " → ".join(map(str, layer_sizes))).replace("__FEATURE__", escape(feature_mode))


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

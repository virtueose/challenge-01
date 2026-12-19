"""YOLOv8 (Ultralytics) on-/son-isleme yardimcilari.

Hem PC'de (derleme / test) hem kartta (cikarim) ayni kod kullanilir, boylece
kalibrasyon ve cikarim on-islemesi birebir aynidir.

Model, export_yolov8_tidl.py ile "ham" cikislarla disa aktarilir: her olcek
(stride 8/16/32) icin bir tensor, sekli (1, 4*reg_max + nc, H, W).
Kanal sirasi: once 4*reg_max kutu (DFL) kanali, sonra nc sinif logit'i.
Kutu cozme (DFL + anchor) ve NMS burada numpy ile CPU'da yapilir.
"""
import json
import os
import sys
import time

import numpy as np


# ---------------------------------------------------------------- C7x kilidi
# Kartta ayni anda yalnizca TEK surec TIDLExecutionProvider acabilir; ikincisi /dev/rpmsg'yi kilitler ve kart
# ancak guc kesilerek duzelir. C7x'i acan her betik InferenceSession'dan ONCE c7x_kilitle() cagirir.
C7X_KILIT_YOLU = "/run/c7x_tidl.lock"
_c7x_fd = None


class C7xMesgul(RuntimeError):
    """C7x'i baska bir surec kullaniyor; TIDL oturumu acilmamali."""


def c7x_kilitle(bekle_s=0.0, yol=C7X_KILIT_YOLU):
    """C7x'i bu surec icin ayirir; bekle_s icinde alinamazsa C7xMesgul firlatir.

    Kilit (flock) surec yasadigi surece tutulur; surec nasil olurse olsun cekirdek onu birakir.
    """
    global _c7x_fd
    if _c7x_fd is not None:
        return
    import fcntl  # yalnizca Linux (bu modul Windows'ta da ice aktariliyor)

    fd = os.open(yol, os.O_RDWR | os.O_CREAT, 0o600)
    son = time.monotonic() + bekle_s
    duyuruldu = False
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            sahip = os.pread(fd, 200, 0).decode("utf-8", "replace").strip() or "bilinmeyen surec"
            if time.monotonic() >= son:
                os.close(fd)
                raise C7xMesgul(f"C7x kullanimda: {sahip}") from None
            if not duyuruldu:
                print(f"C7x kullanimda ({sahip}); en cok {bekle_s:.0f} sn bekleniyor", flush=True)
                duyuruldu = True
            time.sleep(0.25)
    os.ftruncate(fd, 0)
    os.pwrite(fd, f"pid {os.getpid()} {os.path.basename(sys.argv[0])}\n".encode(), 0)
    _c7x_fd = fd


# ---------------------------------------------------------------- meta
def load_meta(path):
    with open(path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    names = meta.get("names")
    if isinstance(names, dict):  # {"0": "kisi", ...} -> liste
        meta["names"] = [names[k] for k in sorted(names, key=lambda k: int(k))]
    return meta


# ---------------------------------------------------------------- on-isleme
def letterbox(img_bgr, size, color=114):
    """Ultralytics tarzi: oran korunur, kalan alan gri (114) ile doldurulur."""
    import cv2

    h, w = img_bgr.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    if (nh, nw) != (h, w):
        img_bgr = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas = np.full((size, size, 3), color, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = img_bgr
    return canvas, r, (left, top)


def preprocess(img_bgr, size, input_type="tensor(float)"):
    """BGR uint8 goruntu -> (1,3,size,size) RGB + geri donusum bilgisi.

    input_type: modelin giris tipi (sess.get_inputs()[0].type). uint8 girisli modelde /255
    modelin icindedir ve goruntu 0..255 olarak verilir; float girisli eski modelde [0,1].
    """
    lb, r, pad = letterbox(img_bgr, size)
    x = lb[:, :, ::-1].transpose(2, 0, 1)[None]
    if "uint8" not in input_type:
        x = x.astype(np.float32) / 255.0
    return np.ascontiguousarray(x), r, pad


# ---------------------------------------------------------------- son-isleme
def _softmax(x, axis):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def decode(outputs, meta, conf_thres=0.25):
    """Ham olcek cikislarini (letterbox koordinatlarinda) kutulara cevirir.

    Iki cikis duzenini de otomatik destekler (sira onemsiz):
    - 3 cikis: her biri (1, 4*reg_max+nc, H, W)
    - 6 cikis: her olcek icin ayri box (1, 4*reg_max, H, W) ve cls (1, nc, H, W)
    Donus: boxes (N,4) xyxy, scores (N,), classes (N,)
    """
    reg_max = int(meta["reg_max"])
    nc = int(meta["nc"])
    imgsz = int(meta["imgsz"])
    box_ch = 4 * reg_max
    proj = np.arange(reg_max, dtype=np.float32)[None, :, None]

    # (H, W) boyutuna gore grupla; 6-cikisli modelde box ve cls ayni (H, W) altinda eslesir
    by_hw = {}
    for raw in outputs:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 4:
            arr = arr[0]
        c, h, w = arr.shape
        by_hw.setdefault((h, w), []).append(arr)

    all_boxes, all_scores, all_cls = [], [], []
    for (h, w), tensors in by_hw.items():
        if len(tensors) == 1:
            out = tensors[0]
            if out.shape[0] != box_ch + nc:
                raise ValueError(
                    f"Beklenmeyen kanal sayisi {out.shape[0]} (beklenen {box_ch}+{nc}={box_ch + nc})")
            box_raw = out[:box_ch]
            cls_raw = out[box_ch:]
        elif len(tensors) == 2:
            t0, t1 = tensors
            if t0.shape[0] == box_ch and t1.shape[0] == nc:
                box_raw, cls_raw = t0, t1
            elif t1.shape[0] == box_ch and t0.shape[0] == nc:
                box_raw, cls_raw = t1, t0
            else:
                raise ValueError(
                    f"Beklenmeyen 6-cikis kanal cifti ({t0.shape[0]}, {t1.shape[0]}), beklenen ({box_ch}, {nc})")
        else:
            raise ValueError(f"({h}, {w}) olcegi icin beklenmeyen cikis sayisi: {len(tensors)}")

        stride = imgsz / h  # 8, 16, 32

        cls_scores = _sigmoid(cls_raw.reshape(nc, h * w))  # (nc, HW)
        best_cls = cls_scores.argmax(0)
        best_score = cls_scores[best_cls, np.arange(h * w)]
        keep = best_score > conf_thres
        if not keep.any():
            continue

        box = box_raw.reshape(4, reg_max, h * w)[:, :, keep]  # (4, reg_max, K)
        if reg_max > 1:
            dist = (_softmax(box, 1) * proj).sum(1)  # (4, K) l,t,r,b
        else:
            dist = box[:, 0, :]

        idx = np.nonzero(keep)[0]
        ys, xs = np.divmod(idx, w)
        cx = xs.astype(np.float32) + 0.5
        cy = ys.astype(np.float32) + 0.5
        x1 = (cx - dist[0]) * stride
        y1 = (cy - dist[1]) * stride
        x2 = (cx + dist[2]) * stride
        y2 = (cy + dist[3]) * stride

        all_boxes.append(np.stack([x1, y1, x2, y2], 1))
        all_scores.append(best_score[keep])
        all_cls.append(best_cls[keep])

    if not all_boxes:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)
    return (np.concatenate(all_boxes).astype(np.float32),
            np.concatenate(all_scores).astype(np.float32),
            np.concatenate(all_cls).astype(np.int64))


def nms(boxes, scores, iou_thres=0.45):
    """Klasik greedy NMS. Donus: tutulan indeksler (skora gore azalan)."""
    if len(boxes) == 0:
        return np.zeros((0,), np.int64)
    x1, y1, x2, y2 = boxes.T
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thres]
    return np.array(keep, dtype=np.int64)


def postprocess(outputs, meta, ratio, pad, orig_shape,
                conf_thres=0.25, iou_thres=0.45, max_det=300):
    """Ham cikislar -> orijinal goruntu koordinatlarinda tespitler.

    Donus: (N,6) dizi: x1, y1, x2, y2, skor, sinif
    """
    boxes, scores, classes = decode(outputs, meta, conf_thres)
    if len(boxes) == 0:
        return np.zeros((0, 6), np.float32)

    # sinif bazli NMS: her sinifi ayri bir bolgeye kaydir
    offset = classes[:, None].astype(np.float32) * 4096.0
    keep = nms(boxes + offset, scores, iou_thres)[:max_det]
    boxes, scores, classes = boxes[keep], scores[keep], classes[keep]

    # letterbox -> orijinal goruntu
    left, top = pad
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / ratio
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / ratio
    h, w = orig_shape[:2]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return np.concatenate([boxes, scores[:, None], classes[:, None].astype(np.float32)], 1)


# ---------------------------------------------------------------- cizim
def draw(img_bgr, dets, names=None):
    import cv2

    out = img_bgr.copy()
    for x1, y1, x2, y2, score, cls in dets:
        cls = int(cls)
        color = tuple(int(c) for c in np.random.default_rng(cls).integers(60, 255, 3))
        label = names[cls] if names and cls < len(names) else str(cls)
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, color, 2)
        cv2.putText(out, f"{label} {score:.2f}", (p1[0], max(p1[1] - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return out


def format_dets(dets, names=None):
    lines = []
    for x1, y1, x2, y2, score, cls in dets:
        cls = int(cls)
        label = names[cls] if names and cls < len(names) else str(cls)
        lines.append(f"  {label:<15} {score:.2f}  [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")
    return "\n".join(lines) if lines else "  (tespit yok)"

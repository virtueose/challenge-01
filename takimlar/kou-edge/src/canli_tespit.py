#!/usr/bin/env python3
"""Canlı tehlikeli nesne tespiti: USB kamera -> C7x (TIDL) -> kutulu görüntü (HTTP MJPEG).

Kart üzerinde, internetsiz çalışır. Görüntüyü aynı ağdaki bir tarayıcıdan izlemek için:
    sudo python3 src/canli_tespit.py --kamera /dev/video0
    tarayıcı: http://<kart-ip>:8090/

Seçenekler:
    --kamera   V4L2 aygıtı (ör. /dev/video0) ya da sayı (0). USB UVC kameralar MJPEG 640x480 ile açılır.
    --conf     uyarı eşiği (varsayılan 0.50; test setindeki yanlış alarm taramasına göre seçildi)
    --port     HTTP portu (varsayılan 8090; 0 verilirse sunucu açılmaz, yalnızca terminale yazar)

Tespit edilen her nesne terminale de yazılır; böylece ekran ya da ağ olmadan da izlenebilir.
"""
import argparse
import http.server
import os
import socketserver
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yolo_tidl_common as ytc  # noqa: E402

KOK = Path(__file__).resolve().parent.parent
MODEL = KOK / "model" / "c6r_yolov8s_relu_tidl.onnx"
META = KOK / "model" / "c6r_yolov8s_relu_tidl.json"
ARTIFACTS = KOK / "model" / "artifacts"
RENKLER = {"firearm": (40, 40, 230), "knife": (0, 165, 255), "axe": (200, 60, 200), "baseball_bat": (230, 160, 30)}
ADLAR_TR = {"firearm": "ateşli silah", "knife": "bıçak", "axe": "balta", "baseball_bat": "beyzbol sopası"}

son_jpeg = None
kilit = threading.Lock()


class Isleyici(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/":
            sayfa = (b"<html><body style='background:#111;color:#eee;font-family:sans-serif'>"
                     b"<h3>T3-GEM-O1 C7x tehlikeli nesne tespiti</h3><img src='/akis' style='max-width:100%'>"
                     b"</body></html>")
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers(); self.wfile.write(sayfa); return
        if self.path != "/akis":
            self.send_error(404); return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
        self.end_headers()
        try:
            while True:
                with kilit:
                    jpg = son_jpeg
                if jpg is not None:
                    self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg))
                    self.wfile.write(jpg); self.wfile.write(b"\r\n")
                time.sleep(0.03)
        except (BrokenPipeError, ConnectionResetError):
            pass


class Sunucu(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def kamera_ac(kaynak: str):
    aygit = int(kaynak) if kaynak.isdigit() else kaynak
    cap = cv2.VideoCapture(aygit, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"HATA: kamera açılamadı: {kaynak}")
    return cap


def main() -> int:
    global son_jpeg
    ap = argparse.ArgumentParser()
    ap.add_argument("--kamera", default="/dev/video0")
    ap.add_argument("--conf", type=float, default=0.50)
    ap.add_argument("--port", type=int, default=8090)
    args = ap.parse_args()

    import onnxruntime as ort
    meta = ytc.load_meta(META)
    adlar = meta["names"]
    ytc.c7x_kilitle(bekle_s=30)
    secenekler = {"artifacts_folder": str(ARTIFACTS)}
    if os.environ.get("TIDL_CORE"):
        secenekler["core_number"] = int(os.environ["TIDL_CORE"])
    sess = ort.InferenceSession(str(MODEL), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                provider_options=[secenekler, {}])
    giris = sess.get_inputs()[0]
    cap = kamera_ac(args.kamera)
    if args.port:
        threading.Thread(target=Sunucu(("0.0.0.0", args.port), Isleyici).serve_forever, daemon=True).start()
        print(f"Görüntü: http://<kart-ip>:{args.port}/", flush=True)

    fps = 0.0
    while True:
        ok, kare = cap.read()
        if not ok:
            time.sleep(0.05); continue
        t0 = time.perf_counter()
        x, r, pad = ytc.preprocess(kare, int(meta["imgsz"]), giris.type)
        t1 = time.perf_counter()
        cikis = sess.run(None, {giris.name: x})
        t2 = time.perf_counter()
        tespit = ytc.postprocess(cikis, meta, r, pad, kare.shape, conf_thres=args.conf)
        sure = time.perf_counter() - t0
        fps = 0.9 * fps + 0.1 / max(sure, 1e-6) if fps else 1 / max(sure, 1e-6)

        for x1, y1, x2, y2, s, c in tespit:
            ad = adlar[int(c)]
            renk = RENKLER.get(ad, (0, 255, 0))
            cv2.rectangle(kare, (int(x1), int(y1)), (int(x2), int(y2)), renk, 2)
            cv2.putText(kare, f"{ad} {s:.2f}", (int(x1), max(int(y1) - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, renk, 2)
        cv2.putText(kare, f"C7x {1000 * (t2 - t1):.0f} ms | {fps:.1f} FPS", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if len(tespit):
            cv2.putText(kare, "UYARI: TEHLIKELI NESNE", (8, kare.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            print(time.strftime("%H:%M:%S"), ", ".join(f"{ADLAR_TR.get(adlar[int(c)], adlar[int(c)])} {s:.2f}"
                                                         for *_, s, c in tespit), flush=True)
        ok, jpg = cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with kilit:
                son_jpeg = jpg.tobytes()


if __name__ == "__main__":
    sys.exit(main())

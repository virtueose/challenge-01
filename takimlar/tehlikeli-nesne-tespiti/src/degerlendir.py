#!/usr/bin/env python3
"""Test setinde C7x (TIDL) çıkarımı yapar, mAP@0.5 ve hız ölçer, sonuc.json yazar.

Kullanım (degerlendir.sh bunu çağırır):
    python3 src/degerlendir.py --test-seti test-seti --sonuc cikti/sonuc.json

Model:   model/c6r_yolov8s_relu_tidl.onnx (YOLOv8s, saf ReLU, 640x640, 4 sınıf)
TIDL:    model/artifacts/ (165/165 düğüm C7x'te, tek alt grafik)
Ön/son işleme: src/yolo_tidl_common.py (letterbox, DFL kutu çözme, NMS; numpy ile CPU'da)
"""
import argparse
import json
import os
import sys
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


def oturum_ac(cpu: bool):
    import onnxruntime as ort

    saglayicilar = ort.get_available_providers()
    print("onnxruntime sağlayıcıları:", saglayicilar, flush=True)
    if cpu:
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(os.environ.get("CPU_IS_PARCACIGI", "0"))  # 0: ONNX Runtime varsayılanı
        return ort.InferenceSession(str(MODEL), so, providers=["CPUExecutionProvider"]), "CPU (Cortex-A53)"
    if "TIDLExecutionProvider" not in saglayicilar:
        raise SystemExit("HATA: TIDLExecutionProvider yok. Referans ortam (t3-gem-o1-edgeai 11.0) "
                         "ve edgeai-apps overlay'i gerekli; CPU ile denemek için --cpu verin.")
    # Aynı anda tek süreç C7x açabilir; başka bir süreç kullanıyorsa açıkça hata ver.
    ytc.c7x_kilitle(bekle_s=float(os.environ.get("C7X_BEKLE_SN", "30")))
    secenekler = {"artifacts_folder": str(ARTIFACTS)}
    # Varsayılan C7x çekirdeği 1'dir; TIDL_CORE ortam değişkeniyle 2. çekirdek seçilebilir.
    if os.environ.get("TIDL_CORE"):
        secenekler["core_number"] = int(os.environ["TIDL_CORE"])
    sess = ort.InferenceSession(str(MODEL), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                provider_options=[secenekler, {}])
    return sess, f"TIDL C7x (çekirdek {secenekler.get('core_number', 1)})"


def etiket_oku(yol: Path, w: int, h: int) -> np.ndarray:
    """YOLO txt (sınıf xc yc gw gh, normalize) -> (N,5) piksel: x1 y1 x2 y2 sınıf."""
    satirlar = [s.split() for s in yol.read_text(encoding="utf-8").splitlines() if s.strip()] if yol.is_file() else []
    out = []
    for s in satirlar:
        c, xc, yc, gw, gh = int(s[0]), *map(float, s[1:5])
        out.append([(xc - gw / 2) * w, (yc - gh / 2) * h, (xc + gw / 2) * w, (yc + gh / 2) * h, c])
    return np.array(out, np.float32).reshape(-1, 5)


def iou_matrisi(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    kesisim = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    alan_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); alan_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return kesisim / (alan_a[:, None] + alan_b[None, :] - kesisim + 1e-9)


def eslestir(tahmin: np.ndarray, gercek: np.ndarray, iou_esik: float) -> np.ndarray:
    """Her tahmin için doğru pozitif mi (aynı sınıf, IoU >= eşik, gerçek kutu bir kez)."""
    dp = np.zeros(len(tahmin), bool)
    if len(tahmin) == 0 or len(gercek) == 0:
        return dp
    iou = iou_matrisi(tahmin[:, :4], gercek[:, :4])
    iou[tahmin[:, 5][:, None] != gercek[:, 4][None, :]] = 0
    kullanildi = np.zeros(len(gercek), bool)
    for i in np.argsort(-tahmin[:, 4]):
        j = int(np.argmax(np.where(kullanildi, 0, iou[i])))
        if iou[i, j] >= iou_esik and not kullanildi[j]:
            dp[i] = True
            kullanildi[j] = True
    return dp


def ap_hesapla(geri_cagirma: np.ndarray, kesinlik: np.ndarray) -> float:
    """101 noktalı enterpolasyonlu AP (COCO / Ultralytics ile aynı yöntem)."""
    r = np.concatenate(([0.0], geri_cagirma, [1.0]))
    p = np.concatenate(([1.0], kesinlik, [0.0]))
    p = np.flip(np.maximum.accumulate(np.flip(p)))
    x = np.linspace(0, 1, 101)
    trapez = getattr(np, "trapezoid", None) or np.trapz
    return float(trapez(np.interp(x, r, p), x))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", type=Path, required=True)
    ap.add_argument("--sonuc", type=Path, required=True)
    ap.add_argument("--cpu", action="store_true", help="karşılaştırma için yalnız CPU'da çalıştır")
    ap.add_argument("--conf", type=float, default=0.50, help="kesinlik/geri çağırma için çalışma eşiği")
    ap.add_argument("--iou", type=float, default=0.50)
    args = ap.parse_args()
    if os.environ.get("ZORLA_CPU") == "1":  # yalnızca düzenek denemesi için; jüri ortamında tanımlı değil
        args.cpu = True

    meta = ytc.load_meta(META)
    adlar = meta["names"]
    imgsz = int(meta["imgsz"])
    test_adlari = [s.strip() for s in (args.test_seti / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    if test_adlari != adlar:
        raise SystemExit(f"HATA: siniflar.txt {test_adlari} model sınıflarıyla {adlar} aynı sırada değil")

    sess, cihaz = oturum_ac(args.cpu)
    giris = sess.get_inputs()[0]
    print(f"Model: {MODEL.name}  giriş {giris.name} {giris.type}  cihaz: {cihaz}", flush=True)

    goruntuler = sorted(p for p in (args.test_seti / "goruntuler").iterdir() if p.suffix.lower() in (".jpg", ".png"))
    # Isınma (ilk çağrılar ölçüme katılmaz)
    bos = np.full((imgsz, imgsz, 3), 114, np.uint8)
    for _ in range(3):
        x, _, _ = ytc.preprocess(bos, imgsz, giris.type)
        sess.run(None, {giris.name: x})

    tum_tahmin, tum_dp, gercek_sayisi = [], [], np.zeros(len(adlar), int)
    cikarim_ms, uctan_uca_ms = [], []
    bos_goruntu = bos_alarm = 0
    calisma_dp = calisma_yp = 0
    kayitlar = []
    for yol in goruntuler:
        img = cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        x, r, pad = ytc.preprocess(img, imgsz, giris.type)
        t1 = time.perf_counter()
        cikis = sess.run(None, {giris.name: x})
        t2 = time.perf_counter()
        tespit = ytc.postprocess(cikis, meta, r, pad, img.shape, conf_thres=0.001, iou_thres=0.6)
        t3 = time.perf_counter()
        cikarim_ms.append((t2 - t1) * 1000)
        uctan_uca_ms.append((t3 - t0) * 1000)

        gercek = etiket_oku(args.test_seti / "etiketler" / (yol.stem + ".txt"), w, h)
        for c in gercek[:, 4].astype(int):
            gercek_sayisi[c] += 1
        dp = eslestir(tespit, gercek, args.iou)
        tum_tahmin.append(tespit); tum_dp.append(dp)

        calisan = tespit[:, 4] >= args.conf
        calisma_dp += int(dp[calisan].sum()); calisma_yp += int((~dp[calisan]).sum())
        if len(gercek) == 0:
            bos_goruntu += 1
            bos_alarm += int(calisan.any())
        kayitlar.append({"goruntu": yol.name, "tespitler": [
            {"sinif": adlar[int(d[5])], "skor": round(float(d[4]), 3), "kutu": [round(float(v), 1) for v in d[:4]]}
            for d in tespit[calisan]]})

    tahmin = np.concatenate(tum_tahmin) if tum_tahmin else np.zeros((0, 6), np.float32)
    dp = np.concatenate(tum_dp) if tum_dp else np.zeros(0, bool)
    ap50 = {}
    for c, ad in enumerate(adlar):
        if gercek_sayisi[c] == 0:
            continue
        m = tahmin[:, 5] == c
        sira = np.argsort(-tahmin[m, 4])
        dpc = dp[m][sira]
        tp = np.cumsum(dpc); fp = np.cumsum(~dpc)
        ap50[ad] = ap_hesapla(tp / gercek_sayisi[c], tp / np.maximum(tp + fp, 1e-9)) if len(dpc) else 0.0
    map50 = float(np.mean(list(ap50.values()))) if ap50 else 0.0
    toplam_gercek = int(gercek_sayisi.sum())
    kesinlik = calisma_dp / max(calisma_dp + calisma_yp, 1)
    geri = calisma_dp / max(toplam_gercek, 1)

    sonuc = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(map50, 4),
        "fps": round(1000 / float(np.mean(uctan_uca_ms)), 2),
        "gecikme_ort_ms": round(float(np.mean(uctan_uca_ms)), 2),
        "gecikme_p95_ms": round(float(np.percentile(uctan_uca_ms, 95)), 2),
        "ornek_sayisi": len(goruntuler),
        "ek_metrikler": {
            **{f"AP50_{ad}": round(v, 4) for ad, v in ap50.items()},
            f"kesinlik_conf{args.conf:.2f}": round(kesinlik, 4),
            f"geri_cagirma_conf{args.conf:.2f}": round(geri, 4),
            "nesnesiz_goruntu_yanlis_alarm_orani": round(bos_alarm / bos_goruntu, 4) if bos_goruntu else 0.0,
            "model_cikarim_ort_ms": round(float(np.mean(cikarim_ms)), 2),
            "model_cikarim_p95_ms": round(float(np.percentile(cikarim_ms, 95)), 2),
            "nesne_sayisi": toplam_gercek,
        },
    }
    args.sonuc.parent.mkdir(parents=True, exist_ok=True)
    args.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.sonuc.parent / "tahminler.json").write_text(
        json.dumps({"cihaz": cihaz, "conf": args.conf, "kayitlar": kayitlar}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    print(f"cihaz: {cihaz}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

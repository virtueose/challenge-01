#!/usr/bin/env python3
"""C6R eğitimi: YOLOv8s, tüm aktivasyonlar saf ReLU (TIDL/C7x için), 640 px, 4 sınıf.

Ortam: Google Colab, NVIDIA L4 GPU, ultralytics==8.3.228 (pip install ultralytics==8.3.228 onnx onnxsim).
Veri: YOLO biçiminde V5 veri seti (images/{train,val,test}, labels/{...}, data.yaml); README'deki "Model" başlığına bakın.
Kullanım: python3 c6r_egit.py --veri /yol/master_dataset_v5 --cikti ./c6r_cikti
Çıktılar: best.pt, metrikler.json, kalibrasyon_c6r.zip (TIDL kalibrasyonu için val'den 64 görsel),
          c6r_yolov8s_relu_tidl.onnx + .json (TIDL'e uygun opset 11, uint8 giriş, 6 ham çıkış).
Not: Bu dosya, eğitimin yapıldığı Colab defterinin hücrelerinden (Drive bağlama kısımları çıkarılarak) üretilmiştir.
"""
import argparse, json, random, shutil, time, types, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np, torch, torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("--veri", type=Path, required=True)
ap.add_argument("--cikti", type=Path, default=Path("c6r_cikti"))
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()

EPOCHS, PATIENCE, IMGSZ, LR0, LRF, SEED = 60, 18, 640, 0.0008, 0.01, 42
RESUME = False
CIKTI_ADI = "C6R_yolov8s_relu_v5"
CLASSES = ["firearm", "knife", "axe", "baseball_bat"]
BATCH, WORKERS = a.batch, a.workers
DATA_DIR = a.veri
DATA_YAML = DATA_DIR / "data.yaml"
OUT_DIR = a.cikti; OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = OUT_DIR / "checkpoints"; CKPT_DIR.mkdir(exist_ok=True)

# === YOLOv8s + saf ReLU EGITIMI (C6 hiperparametreleri) ===
import ultralytics.nn.modules.conv as uconv
from ultralytics import YOLO
uconv.Conv.default_act = nn.ReLU(inplace=True)

def _force_relu(mod):
    n = 0
    for m in mod.modules():
        if hasattr(m, "act") and isinstance(m.act, nn.SiLU):
            m.act = nn.ReLU(inplace=True); n += 1
    return n

def on_pretrain_end(trainer):
    n1 = _force_relu(trainer.model)
    n2 = _force_relu(trainer.ema.ema) if getattr(trainer, "ema", None) and trainer.ema.ema else 0
    kalan = sum(1 for m in trainer.model.modules() if isinstance(m, nn.SiLU))
    print(f"[C7x ReLU] degisen={n1}, ema={n2}, kalan_SiLU={kalan}")
    assert kalan == 0, f"Modelde hala {kalan} SiLU var!"

def on_epoch_backup(trainer):
    ep = trainer.epoch + 1
    if ep % 5 == 0 or ep == trainer.epochs:
        w = Path(trainer.save_dir) / "weights"
        for fn in ("best.pt", "last.pt"):
            if (w / fn).is_file(): shutil.copyfile(w / fn, CKPT_DIR / fn)
        for fn in ("results.csv", "args.yaml"):
            if (Path(trainer.save_dir) / fn).is_file(): shutil.copyfile(Path(trainer.save_dir) / fn, OUT_DIR / fn)
        print(f"[yedek] epoch {ep}/{trainer.epochs} -> {CKPT_DIR}")

WORK = OUT_DIR / "runs"
LOCAL_RUN = WORK / CIKTI_ADI
t0 = time.time()
if RESUME and (CKPT_DIR / "last.pt").is_file():
    LOCAL_RUN.joinpath("weights").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CKPT_DIR / "last.pt", LOCAL_RUN / "weights" / "last.pt")
    yolo = YOLO(str(LOCAL_RUN / "weights" / "last.pt"))
    yolo.add_callback("on_pretrain_routine_end", on_pretrain_end)
    yolo.add_callback("on_fit_epoch_end", on_epoch_backup)
    yolo.train(resume=True)
else:
    yolo = YOLO("yolov8s.pt")
    yolo.add_callback("on_pretrain_routine_end", on_pretrain_end)
    yolo.add_callback("on_fit_epoch_end", on_epoch_backup)
    yolo.train(
        data=str(DATA_YAML), epochs=EPOCHS, patience=PATIENCE, imgsz=IMGSZ, batch=BATCH, seed=SEED,
        optimizer="AdamW", lr0=LR0, lrf=LRF, weight_decay=0.0005, warmup_epochs=3.0, cos_lr=True, amp=True,
        degrees=18.0, translate=0.10, scale=0.55, fliplr=0.50, hsv_v=0.50,
        mosaic=1.0, mixup=0.05, copy_paste=0.05, erasing=0.20, cls=0.75, box=7.5, close_mosaic=15,
        device=0, workers=WORKERS, project=str(WORK), name=CIKTI_ADI, exist_ok=True,
        plots=True, save=True, deterministic=True,
    )
print(f"Egitim bitti: {(time.time() - t0) / 60:.1f} dk")
BEST_PT = LOCAL_RUN / "weights" / "best.pt"
assert BEST_PT.is_file()
shutil.copyfile(BEST_PT, OUT_DIR / "best.pt")
for fn in ("results.png", "results.csv", "confusion_matrix.png", "confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png", "args.yaml"):
    if (LOCAL_RUN / fn).is_file(): shutil.copyfile(LOCAL_RUN / fn, OUT_DIR / fn)


# === VAL + TEST METRIKLERI () ===
best = YOLO(str(BEST_PT))
assert sum(1 for m in best.model.modules() if isinstance(m, nn.SiLU)) == 0
ozet = {"model": "yolov8s_relu", "imgsz": IMGSZ, "veri": "master_dataset_v5"}
for sp in ("val", "test"):
    r = best.val(data=str(DATA_YAML), split=sp, imgsz=IMGSZ, device=0, plots=False)
    ozet[sp] = {"map50": round(float(r.box.map50), 4), "map50_95": round(float(r.box.map), 4),
                "precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4),
                "sinif_ap50": {r.names[i]: round(float(v), 4) for i, v in enumerate(r.box.ap50)}}
(OUT_DIR / "metrikler.json").write_text(json.dumps(ozet, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(ozet, indent=2, ensure_ascii=False))


# === TIDL KALIBRASYON SETI: val'den sinif basina 16 gorsel (dengeli 64) ===
random.seed(42)
per = defaultdict(list)
for lb in sorted((DATA_DIR / "labels" / "val").glob("*.txt")):
    ids = {int(l.split()[0]) for l in lb.read_text().splitlines() if l.strip()}
    img = DATA_DIR / "images" / "val" / (lb.stem + ".jpg")
    if len(ids) == 1 and img.is_file():
        per[ids.pop()].append(img)
secim = []
for c in range(4):
    random.shuffle(per[c]); secim += per[c][:16]
kz = OUT_DIR / "kalibrasyon_c6r.zip"
with zipfile.ZipFile(kz, "w") as zf:
    for p in secim: zf.write(p, f"kalibrasyon_c6r/{p.name}")
print(f"Kalibrasyon: {len(secim)} gorsel ->", kz, {CLASSES[c]: min(16, len(per[c])) for c in range(4)})


# === GEMSTONE TIDL ONNX (opset 11, 6 cikis, 2x3x3 MaxPool, uint8 giris) ===
import onnx
from onnx import TensorProto, helper, numpy_helper
TARGET_DIR = OUT_DIR
# === HEDEFE OZEL EXPORT (GEMSTONE TIDL OPSET 11 veya PC OPSET 17) ===
import types
import onnx
from onnx import TensorProto, helper, numpy_helper

if True:
    print("Gemstone O1 (AM67A C7x) icin 6-Conv + 2x3x3 MaxPool + uint8 Opset 11 ONNX uretiliyor...")
    exp_yolo = YOLO(str(BEST_PT))
    m = exp_yolo.model.float().eval()
    try:
        m = m.fuse()
    except Exception:
        pass
    assert sum(1 for mod in m.modules() if isinstance(mod, nn.SiLU)) == 0

    det = m.model[-1]
    def raw_detect_forward(self, x):
        outs = []
        for i in range(self.nl):
            outs.append(self.cv2[i](x[i]))
            outs.append(self.cv3[i](x[i]))
        return tuple(outs)
    det.forward = types.MethodType(raw_detect_forward, det)
    for p in m.parameters():
        p.requires_grad_(False)

    strides = [int(s) for s in det.stride.tolist()]
    out_names = [n for s in strides for n in (f"box_s{s}", f"cls_s{s}")]
    onnx_out = TARGET_DIR / "c6r_yolov8s_relu_tidl.onnx"
    meta_out = TARGET_DIR / "c6r_yolov8s_relu_tidl.json"

    dummy = torch.zeros(1, 3, IMGSZ, IMGSZ)
    torch.onnx.export(m, dummy, str(onnx_out), input_names=["images"], output_names=out_names, opset_version=11, do_constant_folding=True, dynamo=False)
    try:
        from onnxsim import simplify
        om, ok = simplify(onnx.load(str(onnx_out)))
        if ok:
            onnx.save(om, str(onnx_out))
    except Exception:
        pass

    # SPPF 5x5 -> 2 x 3x3 MaxPool
    om = onnx.load(str(onnx_out))
    g = om.graph
    def _mp_info(node):
        if node.op_type != "MaxPool":
            return None
        a = {x.name: helper.get_attribute_value(x) for x in node.attribute}
        if list(a.get("strides", [1, 1])) != [1, 1]:
            return None
        return list(a.get("kernel_shape", [])), list(a.get("pads", [0, 0, 0, 0]))
    consumers = defaultdict(list)
    for n in g.node:
        for i in n.input:
            consumers[i].append(n)
    def _two_3x3(src, dst, name):
        mid = f"{dst}_mp3a"
        return [
            helper.make_node("MaxPool", [src], [mid], name=f"{name}_3a", kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]),
            helper.make_node("MaxPool", [mid], [dst], name=f"{name}_3b", kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]),
        ]
    new_nodes, skip, swapped_mp = [], set(), 0
    for n in g.node:
        if id(n) in skip:
            continue
        k = _mp_info(n)
        if k == ([5, 5], [2, 2, 2, 2]):
            new_nodes += _two_3x3(n.input[0], n.output[0], n.name)
            swapped_mp += 1
            continue
        if k == ([1, 5], [0, 2, 0, 2]):
            nxt = consumers.get(n.output[0], [])
            if len(nxt) == 1 and _mp_info(nxt[0]) == ([5, 1], [2, 0, 2, 0]):
                new_nodes += _two_3x3(n.input[0], nxt[0].output[0], n.name)
                skip.add(id(nxt[0]))
                swapped_mp += 1
                continue
        new_nodes.append(n)
    if swapped_mp:
        del g.node[:]
        g.node.extend(new_nodes)

    # uint8 giris + 1/255 olcekleme
    inp = g.input[0]
    if inp.type.tensor_type.elem_type != TensorProto.UINT8:
        nm = inp.name
        inner = f"{nm}_f32"
        for n in g.node:
            for idx_i, x in enumerate(n.input):
                if x == nm:
                    n.input[idx_i] = inner
        sc = numpy_helper.from_array(np.array(1.0 / 255.0, dtype=np.float32), f"{nm}_scale")
        g.initializer.append(sc)
        g.node.insert(0, helper.make_node("Mul", [f"{nm}_cast", sc.name], [inner], name="input_scale"))
        g.node.insert(0, helper.make_node("Cast", [nm], [f"{nm}_cast"], name="input_cast", to=TensorProto.FLOAT))
        inp.type.tensor_type.elem_type = TensorProto.UINT8

    del g.value_info[:]
    om = onnx.shape_inference.infer_shapes(om)
    onnx.checker.check_model(om)
    onnx.save(om, str(onnx_out))

    meta = {
        "nc": int(det.nc),
        "reg_max": int(det.reg_max),
        "imgsz": IMGSZ,
        "strides": strides,
        "input_name": "images",
        "output_names": out_names,
        "names": list(CLASSES),
    }
    meta_out.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[GEMSTONE HAZIR] {onnx_out.name} ({onnx_out.stat().st_size/(1024*1024):.1f} MB) + kalibrasyon_c6r.zip")
    print("WSL Ubuntu-22.04'te TIDL ile derleyip /home/gemstone/yolo/ altina atabilirsin.")


"""YOLOv8 ham-cikisli ONNX modelini AM67A (J722S) TIDL icin derler.

x86 Ubuntu'da (WSL olur), edgeai-tidl-tools ortami icinde calistirilir:
    cd edgeai-tidl-tools && source ./scripts/setup/setup_env.sh J722S
    python3 compile_tidl.py best_tidl.onnx --calib-dir ./kalibrasyon --test-image ornek.jpg

- onnxruntime: edgeai-tidl-tools setup'inin kurdugu TI fork'u olmali
  (TIDLCompilationProvider / TIDLExecutionProvider icerir; pip'teki standart surum ICERMEZ).
- Kalibrasyon: kendi veri setinden 20-50 temsili goruntu (.jpg/.png) iceren bir klasor.
- On-isleme kartta kullanilanla birebir aynidir (yolo_tidl_common.preprocess).

Cikti: --artifacts klasoru (varsayilan ./artifacts). Bunu .onnx ve .json ile birlikte
karta kopyala. tempDir/runtimes_visualization.svg modelin ne kadarinin hizlandiricida
calistigini gosterir (tek renkli blok = tamami).
"""
import argparse
import glob
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yolo_tidl_common import draw, format_dets, load_meta, postprocess, preprocess  # noqa: E402


def list_images(folder, limit):
    files = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.JPEG", "*.PNG"):
        files += glob.glob(os.path.join(folder, ext))
    files = sorted(set(files))
    return files[:limit]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="export_yolov8_tidl.py ile uretilen .onnx")
    ap.add_argument("--meta", default=None, help="Meta .json (varsayilan: modelle ayni adda .json)")
    ap.add_argument("--calib-dir", required=True, help="Kalibrasyon goruntuleri klasoru")
    ap.add_argument("--num", type=int, default=20, help="Kalibrasyon goruntu sayisi (varsayilan 20)")
    ap.add_argument("--iters", type=int, default=50, help="Kalibrasyon iterasyonu (varsayilan 50)")
    ap.add_argument("--bits", type=int, default=8, choices=[8, 16, 32],
                    help="8 (hizli, varsayilan), 16 (daha dogru), 32 (sadece PC'de referans; kartta CALISMAZ)")
    ap.add_argument("--artifacts", default="./artifacts", help="Cikti klasoru (varsayilan ./artifacts)")
    ap.add_argument("--force", action="store_true", help="Artifacts klasoru doluysa sil ve yeniden olustur")
    ap.add_argument("--deny", default=None,
                    help="CPU'da kalacak ONNX op turleri, or. 'Softmax, MatMul' (sorun cikarsa)")
    ap.add_argument("--c7x-fw", default=None,
                    help="Opsiyonel advanced_options:c7x_firmware_version (varsayilan: bos, arac surumu kullanilir)")
    ap.add_argument("--debug-level", type=int, default=0)
    ap.add_argument("--test-image", default=None,
                    help="Derlemeden sonra PC'de (TIDL emulasyonu) bu goruntuyle test et")
    args = ap.parse_args()

    import cv2
    import onnxruntime as ort

    providers = ort.get_available_providers()
    if "TIDLCompilationProvider" not in providers:
        sys.exit("Bu onnxruntime TI fork'u degil (TIDLCompilationProvider yok).\n"
                 f"Mevcut provider'lar: {providers}\n"
                 "edgeai-tidl-tools setup.sh'in kurdugu ortami kullan ve setup_env.sh'i source et.")

    tools = os.environ.get("TIDL_TOOLS_PATH")
    if not tools or not os.path.isdir(tools):
        sys.exit("TIDL_TOOLS_PATH ayarli degil. Once: source ./scripts/setup/setup_env.sh J722S")

    meta_path = args.meta or os.path.splitext(args.model)[0] + ".json"
    meta = load_meta(meta_path)
    imgsz = int(meta["imgsz"])

    art = os.path.abspath(args.artifacts)
    if os.path.isdir(art) and os.listdir(art):
        if not args.force:
            sys.exit(f"{art} bos degil. Silip yeniden olusturmak icin --force ekle.")
        shutil.rmtree(art)
    os.makedirs(art, exist_ok=True)

    calib = list_images(args.calib_dir, args.num)
    if not calib:
        sys.exit(f"{args.calib_dir} icinde goruntu bulunamadi")
    if len(calib) < args.num:
        print(f"Uyari: {args.num} yerine {len(calib)} kalibrasyon goruntusu bulundu")

    opts = {
        "tidl_tools_path": tools,
        "artifacts_folder": art,
        "tensor_bits": args.bits,
        "accuracy_level": 1,
        "debug_level": args.debug_level,
        "advanced_options:calibration_frames": len(calib),
        "advanced_options:calibration_iterations": args.iters,
        "advanced_options:quantization_scale_type": 4,
        "advanced_options:high_resolution_optimization": 0,
        "advanced_options:pre_batchnorm_fold": 1,
        "advanced_options:activation_clipping": 1,
        "advanced_options:weight_clipping": 1,
        "advanced_options:bias_calibration": 1,
        "advanced_options:add_data_convert_ops": 3,
    }
    if args.c7x_fw:
        opts["advanced_options:c7x_firmware_version"] = args.c7x_fw
    if args.deny:
        opts["deny_list:layer_type"] = args.deny

    print("Derleme ayarlari:")
    for k, v in opts.items():
        print(f"  {k}: {v}")

    so = ort.SessionOptions()
    sess = ort.InferenceSession(args.model, sess_options=so,
                                providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                provider_options=[opts, {}])
    inp = sess.get_inputs()[0].name
    in_type = sess.get_inputs()[0].type

    t0 = time.time()
    for i, path in enumerate(calib, 1):
        img = cv2.imread(path)
        if img is None:
            print(f"  atlandi (okunamadi): {path}")
            continue
        x, _, _ = preprocess(img, imgsz, in_type)
        sess.run(None, {inp: x})
        print(f"  kalibrasyon {i}/{len(calib)}: {os.path.basename(path)}")
    del sess  # artifacts dosyalari oturum kapanirken tamamlanir
    print(f"Derleme bitti ({time.time() - t0:.0f} sn). Artifacts: {art}")

    produced = sorted(os.listdir(art))
    print("Uretilen dosyalar:", ", ".join(produced) if produced else "(YOK - derleme basarisiz olmus olabilir)")
    nets = [f for f in produced if f.endswith("_tidl_net.bin")]
    if len(nets) > 1:
        print(f"Not: {len(nets)} alt-grafik var; bazi katmanlar CPU'da calisacak. "
              "tempDir/runtimes_visualization.svg dosyasina bak.")

    if args.test_image:
        test(args.model, art, meta, args.test_image)


def test(model, art, meta, image_path):
    import cv2
    import onnxruntime as ort

    img = cv2.imread(image_path)
    if img is None:
        sys.exit(f"Test goruntusu okunamadi: {image_path}")
    sess = ort.InferenceSession(model, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                provider_options=[{"artifacts_folder": art}, {}])
    x, r, pad = preprocess(img, int(meta["imgsz"]), sess.get_inputs()[0].type)
    outs = sess.run(None, {sess.get_inputs()[0].name: x})
    dets = postprocess(outs, meta, r, pad, img.shape)
    print("\n[PC - TIDL emulasyonu] tespitler:")
    print(format_dets(dets, meta.get("names")))
    out_path = os.path.splitext(image_path)[0] + "_tidl.jpg"
    cv2.imwrite(out_path, draw(img, dets, meta.get("names")))
    print(f"Cizilmis sonuc: {out_path}")


if __name__ == "__main__":
    main()

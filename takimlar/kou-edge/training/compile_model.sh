#!/bin/bash
# Parametreli TIDL 8-bit derleme ve ayri surecte PC emulasyon dogrulamasi (WSL Ubuntu-22.04, root)
# Kullanim:
#   bash ./scripts/compile_model.sh <onnx_dosya_adi> <artifacts_klasor_adi> [calib_num] [calib_iters] [test_gorsel] [calisma_adi] [kalibrasyon_klasoru]
# Ornek:
#   bash ./scripts/compile_model.sh b1_bes_sinif_tidl.onnx artifacts_m_b1 40 12 ornek.jpg m_b1
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Kullanim: $0 <onnx_dosya_adi> <artifacts_klasor_adi> [calib_num=40] [calib_iters=12] [test_gorsel=ornek.jpg] [calisma_adi=model]" >&2
    exit 2
fi

ONNX_NAME="$1"
OUT_ART_NAME="$2"
CALIB_NUM="${3:-40}"
CALIB_ITERS="${4:-12}"
TEST_IMG="${5:-ornek.jpg}"
WORK_TAG="${6:-model}"
CALIB_SRC="${7:-kalibrasyon}"

JSON_NAME="${ONNX_NAME%.onnx}.json"
STEM="${ONNX_NAME%.onnx}"

. /root/tidl-venv/bin/activate
export SOC=am67a
export TIDL_TOOLS_PATH=/root/edgeai-tidl-tools/tools/AM67A_11_00_06_00/tidl_tools  # kart: 0x20250429
export LD_LIBRARY_PATH="$TIDL_TOOLS_PATH:${LD_LIBRARY_PATH:-}"

SRC="$(cd "$(dirname "$0")/.." && pwd)"
W="/root/work/tidl_${WORK_TAG}"

if [ ! -f "$SRC/$ONNX_NAME" ]; then
    echo "HATA: ONNX bulunamadi: $SRC/$ONNX_NAME" >&2
    exit 1
fi
if [ ! -f "$SRC/$JSON_NAME" ]; then
    echo "HATA: Meta JSON bulunamadi: $SRC/$JSON_NAME" >&2
    exit 1
fi
if [ ! -d "$SRC/$CALIB_SRC" ]; then
    echo "HATA: kalibrasyon klasoru bulunamadi: $SRC/$CALIB_SRC" >&2
    exit 1
fi

echo "[TIDL] Kaynak klasor : $SRC"
echo "[TIDL] Bosluksuz yol : $W"
echo "[TIDL] Model         : $ONNX_NAME ($JSON_NAME)"
echo "[TIDL] Kalibrasyon   : $CALIB_SRC (num=$CALIB_NUM, iters=$CALIB_ITERS)"

rm -rf "$W" && mkdir -p "$W"
cp "$SRC/$ONNX_NAME" "$SRC/$JSON_NAME" "$SRC/compile_tidl.py" "$SRC/yolo_tidl_common.py" "$W/"
cp -r "$SRC/$CALIB_SRC" "$W/kalibrasyon"
if [ -f "$SRC/$TEST_IMG" ]; then
    cp "$SRC/$TEST_IMG" "$W/"
fi

cd "$W"
# TIDLCompilationProvider oturum kapanisinda segfault verebilir (artefaktlar yazildiktan sonra)
python3 compile_tidl.py "$ONNX_NAME" \
    --calib-dir kalibrasyon \
    --num "$CALIB_NUM" \
    --iters "$CALIB_ITERS" \
    --artifacts artifacts \
    --force || true

if [ ! -f artifacts/subgraph_0_tidl_net.bin ]; then
    echo "HATA: Derleme basarisiz - artifacts/subgraph_0_tidl_net.bin olusmadi!" >&2
    exit 1
fi

# Tek subgraph ve 0x20250429 ag surumu dogrulamasi
python3 - <<'PY'
import glob, os, struct, sys

net_bins = sorted(glob.glob("artifacts/*_tidl_net.bin"))
print(f"[TIDL] Uretilen alt-grafik sayisi: {len(net_bins)} ({', '.join(os.path.basename(p) for p in net_bins)})")
if len(net_bins) != 1:
    print("UYARI: Model 1'den fazla alt-grafige bolunmus; bazi katmanlar CPU'da kalabilir!", file=sys.stderr)

hdr = open("artifacts/subgraph_0_tidl_net.bin", "rb").read(16)
vals = struct.unpack("<4I", hdr)
ver = vals[0]
print(f"[TIDL] subgraph_0_tidl_net.bin boyutu={os.path.getsize('artifacts/subgraph_0_tidl_net.bin')} B, baslik=0x{ver:08x}")
if ver != 0x20250429:
    print(f"HATA: Beklenen kart TIDL surumu 0x20250429, uretilen 0x{ver:08x}!", file=sys.stderr)
    sys.exit(1)
PY

# PC TIDL emulasyonu ayri bir Python surecinde calisir (kapanis segfault'unu onler)
if [ -f "$TEST_IMG" ]; then
    python3 - "$ONNX_NAME" "$JSON_NAME" "$TEST_IMG" "${STEM}_ornek_tidl.jpg" <<'PY'
import os, sys, cv2, onnxruntime as ort
from yolo_tidl_common import load_meta, preprocess, postprocess, format_dets, draw

onnx_name, json_name, test_img, out_img = sys.argv[1:5]
meta = load_meta(json_name)
img = cv2.imread(test_img)
if img is None:
    sys.exit(f"HATA: Test gorseli okunamadi: {test_img}")
sess = ort.InferenceSession(
    onnx_name,
    providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
    provider_options=[{"artifacts_folder": os.path.abspath("artifacts")}, {}],
)
inp = sess.get_inputs()[0]
x, r, pad = preprocess(img, int(meta["imgsz"]), inp.type)
dets = postprocess(sess.run(None, {inp.name: x}), meta, r, pad, img.shape)
print("\n[PC - TIDL emulasyonu] tespitler:\n" + format_dets(dets, meta.get("names")))
cv2.imwrite(out_img, draw(img, dets, meta.get("names")))
PY
fi

rm -rf "$SRC/$OUT_ART_NAME" && mkdir -p "$SRC/$OUT_ART_NAME"
cp artifacts/*.bin artifacts/*.txt "$SRC/$OUT_ART_NAME/"
if [ -f artifacts/tempDir/runtimes_visualization.svg ]; then
    cp artifacts/tempDir/runtimes_visualization.svg "$SRC/$OUT_ART_NAME/"
fi
if [ -f "${STEM}_ornek_tidl.jpg" ]; then
    cp "${STEM}_ornek_tidl.jpg" "$SRC/"
fi

echo "DERLEME_BITTI: $OUT_ART_NAME"

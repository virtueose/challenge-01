#!/usr/bin/env bash
# Değerlendirme betiği: olcum/calistir.py bu dosyayı takım klasöründe, internetsiz çalıştırır.
# Modeli (C6R, YOLOv8s-ReLU, TIDL C7x) test-seti/ üzerinde çalıştırıp $CIKTI_DIZINI/sonuc.json yazar.
# Tanımlı ortam değişkenleri: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI (olcum/README.md).
set -euo pipefail

cd "${TAKIM_DIZINI:-$(dirname "$0")}"
python3 src/degerlendir.py --test-seti "${TEST_SETI:-test-seti}" --sonuc "${CIKTI_DIZINI:-cikti}/sonuc.json"

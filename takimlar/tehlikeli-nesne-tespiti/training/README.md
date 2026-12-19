# training/

Bu klasördeki betikler kartta değil, eğitim ve derleme ortamında çalışır.

| Dosya | Ortam | Görev |
|---|---|---|
| `c6r_egit.py` | Google Colab, NVIDIA L4 GPU, `ultralytics==8.3.228` | YOLOv8s'i saf ReLU ile eğitir, metrikleri yazar, 64 görsellik kalibrasyon setini ayırır, TIDL'e uygun ONNX'i (opset 11, uint8 giriş, 6 ham çıkış, SPPF'de 2×3×3 MaxPool) üretir. |
| `compile_model.sh` | WSL Ubuntu 22.04, TI edgeai-tidl-tools `AM67A_11_00_06_00` | ONNX'i INT8 TIDL'e derler (`compile_tidl.py`), tek alt grafik ve `0x20250429` sürüm başlığını denetler, PC'de TIDL emülasyonuyla örnek bir görselde çıkarım yapar. |
| `compile_tidl.py` | aynı | `TIDLCompilationProvider` ile derleme. Ön işleme için `src/yolo_tidl_common.py`'yi kullanır (kalibrasyonla kart aynı kodu çalıştırır). |

Derleme örneği (bu projedeki çağrı):

```bash
bash compile_model.sh c6r_yolov8s_relu_tidl.onnx artifacts_m_c6r 64 12 ornek.jpg m_c6r kalibrasyon_c6r
```

Çıktı klasörünün içeriği `model/artifacts/`'a kopyalanmıştır. Eğitim verisi bu repoda değildir; niteliği ana README'nin "Model" başlığındadır.

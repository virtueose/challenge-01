# model/

- `c6r_yolov8s_relu_tidl.onnx`: YOLOv8s-ReLU, opset 11, giriş `images` (1×3×640×640, uint8, RGB), 6 ham çıkış (`box_s8/16/32`, `cls_s8/16/32`).
- `c6r_yolov8s_relu_tidl.json`: sınıf adları, `reg_max`, ölçekler (son işleme bunu okur).
- `artifacts/`: TIDL derleme çıktıları (`subgraph_0_tidl_net.bin`, `subgraph_0_tidl_io_1.bin`, `allowedNode.txt`, `onnxrtMetaData.txt`). 165/165 düğüm C7x'te, tek alt grafik. `runtimes_visualization.svg` düğümlerin nerede çalıştığını gösterir.

SHA-256 (ONNX): `296e8602869cd360c553c136fbc15c131b1d60f550708995cc046e14ead34860`

# Benchmark report

Machine: macOS-27.2-arm64-arm-64bit · arm

## Model runtimes (model call only)

| Runtime | Precision | Batch | Latency p50 (ms) | p95 (ms) | ms / frame | FPS |
|---|---|---|---|---|---|---|
| openvino | int8 | 1 | 30.8 | 37.0 | 30.8 | 32.5 |
| openvino | int8 | 2 | 58.2 | 80.8 | 29.1 | 34.4 |
| openvino | int8 | 4 | 108.6 | 123.9 | 27.1 | 36.8 |
| openvino | int8 | 8 | 213.6 | 281.0 | 26.7 | 37.5 |
| openvino | int8 | 16 | 417.5 | 528.1 | 26.1 | 38.3 |
| openvino | fp16 | 1 | 19.7 | 36.8 | 19.7 | 50.8 |
| openvino | fp16 | 2 | 35.8 | 47.5 | 17.9 | 55.9 |
| openvino | fp16 | 4 | 68.4 | 73.5 | 17.1 | 58.5 |
| openvino | fp16 | 8 | 134.7 | 163.6 | 16.8 | 59.4 |
| openvino | fp16 | 16 | 265.2 | 310.2 | 16.6 | 60.3 |
| openvino | fp32 | 1 | 23.1 | 44.2 | 23.1 | 43.3 |
| openvino | fp32 | 2 | 39.4 | 44.9 | 19.7 | 50.8 |
| openvino | fp32 | 4 | 68.9 | 77.1 | 17.2 | 58.1 |
| openvino | fp32 | 8 | 146.2 | 184.0 | 18.3 | 54.7 |
| openvino | fp32 | 16 | 257.7 | 287.1 | 16.1 | 62.1 |
| onnxruntime | int8 | 1 | 33.9 | 85.1 | 33.9 | 29.5 |
| onnxruntime | int8 | 2 | 65.7 | 108.0 | 32.9 | 30.4 |
| onnxruntime | int8 | 4 | 153.9 | 222.8 | 38.5 | 26.0 |
| onnxruntime | int8 | 8 | 274.4 | 354.2 | 34.3 | 29.2 |
| onnxruntime | int8 | 16 | 520.2 | 607.3 | 32.5 | 30.8 |
| onnxruntime | fp32 | 1 | 52.3 | 63.8 | 52.3 | 19.1 |
| onnxruntime | fp32 | 2 | 174.1 | 212.0 | 87.0 | 11.5 |
| onnxruntime | fp32 | 4 | 260.1 | 293.9 | 65.0 | 15.4 |
| onnxruntime | fp32 | 8 | 425.1 | 560.9 | 53.1 | 18.8 |
| onnxruntime | fp32 | 16 | 576.2 | 698.5 | 36.0 | 27.8 |
| onnxruntime | fp16 | 1 | 53.5 | 71.9 | 53.5 | 18.7 |
| onnxruntime | fp16 | 2 | 197.0 | 242.9 | 98.5 | 10.2 |
| onnxruntime | fp16 | 4 | 280.7 | 371.3 | 70.2 | 14.3 |
| onnxruntime | fp16 | 8 | 427.4 | 472.1 | 53.4 | 18.7 |
| onnxruntime | fp16 | 16 | 694.7 | 878.8 | 43.4 | 23.0 |
| pytorch | fp32 | 1 | 55.1 | 58.8 | 55.1 | 18.1 |
| pytorch | fp32 | 2 | 95.8 | 106.6 | 47.9 | 20.9 |
| pytorch | fp32 | 4 | 141.4 | 164.0 | 35.4 | 28.3 |
| pytorch | fp32 | 8 | 289.7 | 331.6 | 36.2 | 27.6 |
| pytorch | fp32 | 16 | 534.5 | 568.5 | 33.4 | 29.9 |

## gRPC end-to-end: one DetectBatch vs N concurrent Detect calls

| Model | Batch | DetectBatch p50 (ms) | p95 (ms) | FPS | N x Detect p50 (ms) | FPS |
|---|---|---|---|---|---|---|
| best_fp16_openvino_model | 1 | 21.9 | 32.1 | 45.7 | 23.5 | 42.6 |
| best_fp16_openvino_model | 2 | 38.3 | 42.9 | 52.2 | 46.7 | 42.8 |
| best_fp16_openvino_model | 4 | 69.8 | 93.0 | 57.3 | 85.0 | 47.1 |
| best_fp16_openvino_model | 8 | 150.0 | 186.3 | 53.3 | 175.5 | 45.6 |
| best_fp16_openvino_model | 16 | 272.8 | 324.6 | 58.7 | 345.9 | 46.3 |

## 8-camera pipeline

| Model | Client batch size | Avg batch | Throughput (FPS) | Frame latency p50 (ms) | p95 (ms) | Dropped |
|---|---|---|---|---|---|---|
| best_fp16_openvino_model | 1 | 1.0 | 41.52 | 179.7 | 229.7 | 694 |
| best_fp16_openvino_model | 8 | 7.95 | 54.45 | 300.1 | 350.3 | 425 |

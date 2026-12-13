# Export report

| Format | Precision | Size (MB) | Weights (MB) | vs FP32 same format | mAP50 | mAP50-95 | Export (s) |
|---|---|---|---|---|---|---|---|
| pytorch | fp32 | 5.48 | 5.48 | 1.00x | 0.969 | 0.8421 | – |
| onnx | fp32 | 10.67 | 10.67 | 1.00x | 0.969 | 0.8421 | 4.2 |
| onnx | fp16 | 5.89 | 5.89 | 0.55x | 0.969 | 0.84 | 3.2 |
| onnx | int8 | 3.85 | 3.85 | 0.36x | 0.9647 | 0.8144 | 46.2 |
| openvino | fp32 | 9.97 | 9.56 | 1.00x | 0.9691 | 0.8384 | 3.2 |
| openvino | fp16 | 5.32 | 4.78 | 0.50x | 0.9691 | 0.8384 | 2.9 |
| openvino | int8 | 3.27 | 2.45 | 0.26x | 0.9679 | 0.8331 | 51.8 |

PyTorch `best.pt` reference: 5.48 MB.

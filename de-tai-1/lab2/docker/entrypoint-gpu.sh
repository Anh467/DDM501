#!/usr/bin/env bash
# Build the TensorRT engine for *this* GPU on first start, then serve.
set -euo pipefail
if [ ! -f "${MODELS_DIR}/best_fp16.engine" ]; then
  echo "building TensorRT FP16 engine for $(nvidia-smi --query-gpu=name --format=csv,noheader)..."
  python export_accelerated.py --format engine --precision fp16 --device 0
fi
exec python -m inference_service.server_accelerated

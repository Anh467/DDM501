# Lab 2 – Production Inference Acceleration & Batch Processing (YOLO26)

**Course:** DDM501 · **Weight:** 15% · **Format:** team lab (3–4 members)
**Topic (Đề tài 1):** Traffic Sign Detection and Recognition
**Builds on:** Lab 1 (`../lab1`, fine-tuned YOLO26n `best.pt`, mAP50 0.969)

Lab 1 served one frame per gRPC call with PyTorch. Lab 2 makes the system
production-ready for **8 simultaneous cameras**:

1. **Compile** the model to optimized runtimes: ONNX Runtime, OpenVINO and TensorRT.
   Each is exported at FP32, FP16 and INT8, with a dynamic batch axis.
2. **Batch on the server:** a new `DetectBatch` RPC runs N frames in one forward pass. The
   server **picks the fastest model it can run** on the current hardware.
3. **Batch on the client:** 8 virtual cameras feed a buffer that groups their frames
   into batches (size **or** time limit, round-robin fairness).
4. **Measure** latency and throughput against batch size, runtime and precision. The
   results are checked by pytest benchmark tests and shown as tables and a plot.

![8 virtual cameras, one batched model](docs/eight_cameras.jpg)

## Team

| Role | Name | Student ID | Responsibility |
|---|---|---|---|
| Team lead | Nguyễn Anh Việt | 25MS33082 | Export & integration |
| Member | Phan Gia Bảo | 25MS33061 | Batched server |
| Member | Nguyễn Nhật Anh | 25MS33063 | Batched ingestion |
| Member | Trần Văn Bảo Thắng | 25MS33078 | Benchmark & Docker |

## 1. Hardware and platform choice (Task 1)

| | Development / benchmark machine |
|---|---|
| Machine | MacBook Pro, **Apple M1 Pro** (8 CPU cores: 6 performance + 2 efficiency), 32 GB RAM |
| OS | macOS 27.2 (arm64) |
| GPU | Apple integrated GPU: **no NVIDIA GPU, no CUDA** |
| Docker | Docker Desktop 29.6, Linux arm64 VM with 8 vCPU / 8 GB |
| Python | 3.11, Ultralytics 8.4, OpenVINO 2026.5, ONNX Runtime 1.32 |

**Chosen platform: CPU with OpenVINO and ONNX Runtime** (`Dockerfile.cpu`).

TensorRT needs an NVIDIA GPU with CUDA, and NVIDIA ships no TensorRT for macOS or Apple
Silicon. So TensorRT is covered three ways:

- `export_accelerated.py --format engine` builds the engine.
- `notebooks/export_tensorrt_kaggle.ipynb` builds and benchmarks it on a **Kaggle T4 GPU**.
- `Dockerfile.gpu` + compose profile `gpu` serves it.

The GPU path is written but **was not run on our hardware**; section 9 says this plainly.

Runtime bindings:

```bash
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt   # ultralytics, onnxruntime, openvino, nncf, grpc, pytest, ...
# NVIDIA machines only: pip install tensorrt-cu12 onnxruntime-gpu
```

## 2. Architecture

```mermaid
flowchart LR
    subgraph SI[StreamIngestion · ingest_batched.py]
        C[8 virtual cameras<br/>demo.mp4 @ 8 offsets<br/>or RTSP sources]
        R[Thread 1 x8 · FrameReceiver<br/>decode · resize 960 · JPEG]
        B[(BatchBuffer<br/>per-camera ring buffers<br/>round-robin)]
        D[Thread 2 · BatchDispatcher<br/>flush at BATCH_SIZE<br/>or MAX_WAIT_MS]
        Q2[(queue 2)]
        V[Thread 3 · Renderer<br/>MP4 + MJPEG web UI :8080]
        C --> R --> B --> D
        D --> Q2 --> V
    end
    subgraph IS[Inference · server_accelerated.py :50051]
        S[DetectBatch / Detect /<br/>DetectStream / GetModelInfo]
        M[AcceleratedDetector<br/>auto-selected engine<br/>OpenVINO FP16 on CPU]
        S --> M
    end
    D -- "BatchRequest (N JPEG frames)" --> S
    S -- "BatchResponse (N FrameResults)" --> D
```

The Lab 1 thread design (receiver → queue 1 → prediction → queue 2 → renderer) is
kept. Queue 1 becomes a **batch buffer**, and the prediction worker sends one
`DetectBatch` per batch instead of one `Detect` per frame.

## 3. Project structure

```
de-tai-1/lab2/
├── export_accelerated.py          # Task 2: export ONNX/OpenVINO/TensorRT x FP32/FP16/INT8
├── benchmark.py                   # Task 5: load test → reports/benchmark.{md,json}, plot
├── protos/detector.proto          # Task 1: + DetectBatch, BatchRequest/Response, FrameResult
├── inference_service/
│   ├── detector_accelerated.py    # Task 3: engine discovery/selection, batched detector
│   ├── server_accelerated.py      # Task 3: batched gRPC server (validation, health)
│   ├── detector.py, server.py     # Lab 1 (reused: image validation, Detect/DetectStream)
│   └── healthcheck.py
├── stream_ingestion/
│   ├── ingest_batched.py          # Task 4: virtual cameras, BatchBuffer, BatchDispatcher
│   ├── ingest.py, render.py       # Lab 1 (reused: FrameReceiver with reconnect, renderer)
├── models/
│   ├── best.pt                    # Lab 1 PyTorch checkpoint
│   ├── best_{fp32,fp16,int8}.onnx
│   ├── best_{fp32,fp16,int8}_openvino_model/   # .xml + .bin
│   └── export_log.json            # export log (size, time, mAP per model)
├── reports/
│   ├── export_report.md           # FP32 vs FP16 vs INT8: size and accuracy
│   ├── benchmark.md / .json       # latency / FPS tables
│   └── fps_vs_batch.png           # throughput and latency vs batch size
├── notebooks/export_tensorrt_kaggle.ipynb
├── tests/
│   ├── test_batch_server.py       # 26 functional tests (server, selection, buffer, pipeline)
│   └── test_benchmark.py          # 18 benchmark tests with the real models
├── Dockerfile.cpu                 # Task 5: OpenVINO + ONNX Runtime image (2 targets)
├── Dockerfile.gpu                 # TensorRT image (untested, see §9)
├── docker-compose.yml
└── requirements*.txt
```

## 4. Model export: FP32 vs FP16 vs INT8 (Task 2)

```bash
python export_accelerated.py --format onnx openvino --precision fp32 fp16 int8 --validate
python export_accelerated.py --format engine --precision fp16 --device 0   # NVIDIA only
```

Every export uses `imgsz=960` (the Lab 1 training size: signs are small) and a
**dynamic batch axis up to 16**. The model is end-to-end (NMS-free), so batching
needs no NMS plugin.

- **FP16** halves every weight from 4 to 2 bytes.
- **INT8** is post-training quantization (OpenVINO NNCF / ONNX Runtime). It is
  calibrated on 25% of the training images.

`--validate` re-runs the 300-image validation split with each exported model. Each
export is appended to `models/export_log.json`, and the table is written to
`reports/export_report.md`:

| Format | Precision | File size (MB) | Weights (MB) | vs FP32 | mAP50 | mAP50-95 | Export time (s) |
|---|---|---|---|---|---|---|---|
| PyTorch `best.pt` | (fp16 storage) | 5.48 | 5.48 | – | 0.969 | 0.842 | – |
| ONNX | FP32 | 10.67 | 10.67 | 1.00x | 0.969 | 0.842 | 4.2 |
| ONNX | **FP16** | **5.89** | 5.89 | **0.55x** | 0.969 | 0.840 | 3.2 |
| ONNX | INT8 | 3.85 | 3.85 | 0.36x | 0.965 | 0.814 | 46.2 |
| OpenVINO | FP32 | 9.97 | 9.56 | 1.00x | 0.969 | 0.838 | 3.2 |
| OpenVINO | **FP16** | **5.32** | 4.78 | **0.50x** | 0.969 | 0.838 | 2.9 |
| OpenVINO | INT8 | 3.27 | 2.45 | 0.26x | 0.968 | 0.833 | 51.8 |

**What the table shows:**

- **FP16 is half the size with no accuracy loss.**
  - mAP50 is identical (0.969).
  - mAP50-95 changes by at most 0.002.
  - Traffic-sign confidences are high, so the rounding error of FP16 never flips a
    detection.
- **INT8 is the smallest file but loses accuracy.**
  - ONNX INT8: −0.028 mAP50-95.
  - OpenVINO INT8: −0.005.
  - Small "danger" signs suffer most.
  - INT8 is therefore **opt-in** (`ALLOW_INT8=1`), and (see §6) it is also *slower* on this
    ARM CPU.
- **Why `best.pt` is only 5.48 MB:** Ultralytics already stores checkpoint weights
  in FP16. ONNX FP32 is the true 4-byte baseline.
- **Why ONNX FP16 is 0.55x rather than 0.50x:** the graph keeps a few FP32 tensors at
  the input and output casts.

## 5. Batched gRPC server and engine selection (Task 3)

### 5.1 Contract (`protos/detector.proto`)

```protobuf
rpc DetectBatch (BatchRequest) returns (BatchResponse);

message BatchRequest  { repeated FrameRequest frames = 1; string batch_id = 2; float conf_threshold = 3; }
message FrameResult   { string camera_id = 1; int64 frame_id = 2; int64 timestamp_ms = 3;
                        FrameStatus status = 4; string error = 5;
                        repeated Detection detections = 6; int32 image_width = 7; int32 image_height = 8; }
message BatchResponse { string batch_id = 1; repeated FrameResult results = 2; int32 batch_size = 3;
                        float inference_ms = 4; float preprocess_ms = 5; string model_version = 6; }
```

- The Lab 1 RPCs (`Detect`, `DetectStream`) are unchanged, so old clients still work.
- `GetModelInfo` now also reports `runtime`, `precision`, `max_batch_size` and
  `weights_path`.
- Regenerate the Python stubs with
  `python -m grpc_tools.protoc -I . --python_out=. --pyi_out=. --grpc_python_out=. protos/detector.proto`.

### 5.2 Validation and error handling

| Situation | Result |
|---|---|
| Batch without frames | `INVALID_ARGUMENT` "batch contains no frames" |
| More than `MAX_BATCH_SIZE` (16) frames | `INVALID_ARGUMENT` |
| `conf_threshold` outside [0, 1) | `INVALID_ARGUMENT` |
| Request above 64 MB | `RESOURCE_EXHAUSTED` (gRPC limit) |
| **One** frame empty / corrupted / too small / too large | `OK`: that frame gets `status=FRAME_INVALID` and an error message; **the other frames are still processed** |
| Model crash | `INTERNAL`, no internal details leaked |

One bad camera never makes the other seven lose their results. The frames are
decoded and validated first (Lab 1 `decode_image`: 8 MiB, 32–4096 px), and only
the valid ones go to the model, in one call.

**Mixed frame sizes.** When frames in a batch have different shapes, Ultralytics
pads all of them to a 960×960 square instead of a tight 960×544 rectangle. This
happens even when two cameras differ by a single pixel, and it made a batch of 8
**65% slower** (27 ms vs 16.5 ms per frame).

`pad_to_common_shape` fixes this by padding frames on the right and bottom to the
largest size in the batch. Box coordinates stay valid, and boxes are clipped back
to each frame. The test `test_mixed_shapes_do_not_slow_batch` guards this fix.

### 5.3 Automatic selection of the fastest engine

`detector_accelerated.select_model()` lists the models in `models/` that this machine can
run (`runtime_available()`):

- **TensorRT** needs `tensorrt` installed and `torch.cuda.is_available()`.
- **OpenVINO** needs `openvino` importable.
- **ONNX Runtime** needs `onnxruntime` importable.

It then picks the first model in a priority list based on the measurements in §6:

```
TensorRT FP16 > [TensorRT INT8] > TensorRT FP32
  > OpenVINO FP16 > OpenVINO FP32 > [OpenVINO INT8]
  > [ONNX INT8] > ONNX FP32 > ONNX FP16 > PyTorch
[...] = only considered with ALLOW_INT8=1
```

| Env variable | Effect |
|---|---|
| `MODEL_SELECT=priority` (default) | pick by the measured priority list |
| `MODEL_SELECT=benchmark` | time every available candidate on a dummy batch at start-up and keep the fastest (slower start, adapts to unknown hardware) |
| `MODEL_PATH=models/best_fp32.onnx` | force one model |
| `ALLOW_INT8=1` | allow INT8 models |
| `MAX_BATCH_SIZE` / `MODEL_IMGSZ` / `CONF_THRESHOLD` | batch limit / input size / default confidence |

On the M1 Pro (and in Docker) the server picks **OpenVINO FP16**:

```
INFO serving best_fp16_openvino_model runtime=openvino precision=fp16 classes=[...] max_batch=16
```

On a CUDA machine with `best_fp16.engine` it picks TensorRT automatically.
`tests/test_batch_server.py` covers each case of the selection logic.

## 6. Benchmark results (Task 5)

`python benchmark.py` runs three experiments. It writes `reports/benchmark.md`,
`reports/benchmark.json` and `reports/fps_vs_batch.png`. All numbers below are from the
M1 Pro CPU, natively (no Docker), using real 960×564 frames from the demo video.

![Throughput and latency vs batch size](reports/fps_vs_batch.png)

### 6.1 Runtime × precision × batch size (model call only)

Batch latency p50 / p95 in ms, and throughput in frames/s:

| Runtime | Precision | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |
|---|---|---|---|---|---|---|
| **OpenVINO** | **FP16** | 19.7 / 36.8 · **50.8 FPS** | 35.8 / 47.5 · 55.9 | 68.4 / 73.5 · 58.5 | 134.7 / 163.6 · **59.4** | 265.2 / 310.2 · 60.3 |
| OpenVINO | FP32 | 23.1 / 44.2 · 43.3 | 39.4 / 44.9 · 50.8 | 68.9 / 77.1 · 58.1 | 146.2 / 184.0 · 54.7 | 257.7 / 287.1 · 62.1 |
| OpenVINO | INT8 | 30.8 / 37.0 · 32.5 | 58.2 / 80.8 · 34.4 | 108.6 / 123.9 · 36.8 | 213.6 / 281.0 · 37.5 | 417.5 / 528.1 · 38.3 |
| ONNX Runtime | FP32 | 52.3 / 63.8 · 19.1 | 174.1 / 212.0 · 11.5 | 260.1 / 293.9 · 15.4 | 425.1 / 560.9 · 18.8 | 576.2 / 698.5 · 27.8 |
| ONNX Runtime | FP16 | 53.5 / 71.9 · 18.7 | 197.0 / 242.9 · 10.2 | 280.7 / 371.3 · 14.3 | 427.4 / 472.1 · 18.7 | 694.7 / 878.8 · 23.0 |
| ONNX Runtime | INT8 | 33.9 / 85.1 · 29.5 | 65.7 / 108.0 · 30.4 | 153.9 / 222.8 · 26.0 | 274.4 / 354.2 · 29.2 | 520.2 / 607.3 · 30.8 |
| PyTorch (Lab 1) | FP32 | 55.1 / 58.8 · 18.1 | 95.8 / 106.6 · 20.9 | 141.4 / 164.0 · 28.3 | 289.7 / 331.6 · 27.6 | 534.5 / 568.5 · 29.9 |

FP32 vs FP16 in the format the lab asks for (selected runtime, OpenVINO):

| Precision | Batch size | Latency p50 (ms) | Latency p95 (ms) | Throughput (FPS) |
|---|---|---|---|---|
| FP32 | 1 | 23.1 | 44.2 | 43.3 |
| FP32 | 4 | 68.9 | 77.1 | 58.1 |
| FP32 | 8 | 146.2 | 184.0 | 54.7 |
| FP16 | 1 | 19.7 | 36.8 | 50.8 |
| FP16 | 4 | 68.4 | 73.5 | 58.5 |
| FP16 | 8 | 134.7 | 163.6 | 59.4 |

File size: FP32 **9.97 MB** → FP16 **5.32 MB** (OpenVINO); FP32 **10.67 MB** → FP16 **5.89 MB** (ONNX).

### 6.2 End-to-end gRPC: one `DetectBatch` vs N concurrent `Detect` calls

The same frames go through a real gRPC server (OpenVINO FP16), including JPEG
decoding, protobuf and HTTP/2:

| Frames | `DetectBatch` p50 / p95 (ms) | FPS | N parallel `Detect` p50 (ms) | FPS | Gain |
|---|---|---|---|---|---|
| 1 | 21.9 / 32.1 | 45.7 | 23.5 | 42.6 | – |
| 2 | 38.3 / 42.9 | 52.2 | 46.7 | 42.8 | +22% |
| 4 | 69.8 / 93.0 | 57.3 | 85.0 | 47.1 | +22% |
| 8 | 150.0 / 186.3 | 53.3 | 175.5 | 45.6 | +17% |
| 16 | 272.8 / 324.6 | 58.7 | 345.9 | 46.3 | +27% |

### 6.3 Full pipeline: 8 cameras → BatchBuffer → server

Each run lasted 20 s. The cameras offer 8 × 10 FPS = 80 FPS, which is more than the server
can process, so the buffer has to drop frames:

| Client batch size | Average batch sent | Throughput (FPS) | Frame age p50 / p95 (ms) | Frames dropped |
|---|---|---|---|---|
| 1 (Lab 1 style) | 1.0 | 41.5 | 180 / 230 | 694 |
| **8** | 7.95 | **54.5 (+31%)** | 300 / 350 | 425 |

### 6.4 Interpretation

- **Choice of runtime matters most.**
  - OpenVINO FP16 is **2.8x faster than PyTorch** at batch 1 (19.7 vs 55.1 ms).
  - It is **2.6x faster than ONNX Runtime FP32**.
  - OpenVINO fuses Conv + BN + activation into one kernel and uses ARM NEON kernels.
    ONNX Runtime's default CPU provider on ARM is much less tuned.
- **Batching raises throughput, until the CPU is saturated.**
  - OpenVINO FP16 goes from 50.8 FPS (batch 1) to about 59–60 FPS (batch 8–16), which
    is **+17%**.
  - On a CPU, 8 cores are already busy at batch 1. Batching mainly saves per-call
    overhead (Python, pre/post-processing, thread synchronization), so the curve
    flattens after batch 4.
  - On a GPU, the gain is much larger, because one frame leaves most of the CUDA
    cores idle.
- **Batching costs latency.**
  - A frame waits for the batch to fill (≤ `MAX_WAIT_MS`) and for 7 other frames to be
    computed.
  - Latency per frame rises from about 180 ms to about 300 ms in the pipeline.
  - For traffic-sign recognition at 5 FPS per camera, 0.3 s is acceptable.
  - For a single urgent stream, use a small `BATCH_SIZE` (1–2) and a short `MAX_WAIT_MS`.
- **FP16 on this CPU.**
  - The OpenVINO FP16 and FP32 IRs run at nearly the same speed.
  - OpenVINO chooses the compute precision itself (`INFERENCE_PRECISION_HINT`). On ARM
    it is `float16` for **both** IRs, so the FP16 IR only changes the file size.
  - With ONNX Runtime (no FP16 kernels on CPU), the FP16 model is even slightly
    slower because of the casts.
  - On GPUs (TensorRT), FP16 is the main speed-up.
- **INT8 is slower here.**
  - Apple M1 has no INT8 dot-product kernels in these runtimes, so the
    quantize/dequantize steps cost more than they save.
  - INT8 would pay off on Intel CPUs with VNNI or on TensorRT, which is why it is
    exported but not selected by default.
- **Capacity.** 8 cameras × 5 FPS = 40 FPS fit comfortably in about 59 FPS. The
  batched pipeline sustains **54.5 FPS ≈ 6.8 FPS per camera**.

### 6.5 Tests

```bash
pytest -q                        # 44 tests, ~15 s
pytest -m benchmark -s           # only the 18 benchmark tests (prints the measurements)
pytest -m "not benchmark"        # only the 26 functional tests (no real model needed)
```

`tests/test_benchmark.py` (real models). The bounds are loose so that a slower
laptop still passes, but a broken or mis-selected model fails:

| Test | Assertion |
|---|---|
| `test_compiled_models_exist` | all 5 FP32/FP16 deliverables are present |
| `test_fp16_about_half_the_size` | FP16 weights are 45–60% of FP32 (ONNX and OpenVINO) |
| `test_accuracy_kept_after_export` | mAP50 drop ≤ 0.005 for FP16, ≤ 0.02 for INT8 |
| `test_same_detections_as_pytorch` | same classes, boxes within 3 px, confidence within 0.03 of `best.pt` |
| `test_single_frame_latency` | batch-1 **p95 < 100 ms** (measured: about 24 ms) |
| `test_batch8_throughput` | batch-8 throughput **≥ 25 FPS** (measured: about 60) |
| `test_batching_does_not_reduce_throughput` | per-frame cost at batch 8 ≤ batch 1 + 15% |
| `test_mixed_shapes_do_not_slow_batch` | mixed frame sizes in one batch stay within 25% of uniform |
| `test_compiled_beats_onnx_fp32` | the selected engine beats ONNX FP32 at batch 8 |
| `test_default_selection_on_this_machine` | without TensorRT, OpenVINO FP16 is chosen |

`tests/test_batch_server.py` (no real model needed, ~3 s):

- **Batched server**: happy path, isolation of bad frames, all-invalid batch, empty
  batch, oversized batch, invalid threshold, model crash, a 16-frame batch over real
  HTTP/2, the Lab 1 `Detect` RPC, and `GetModelInfo`.
- **Engine selection**: GPU, CPU-only, missing runtime, INT8 opt-in, `MODEL_PATH`,
  no model.
- **BatchBuffer**:
  - flushes when full or after `max_wait`;
  - round-robin fairness;
  - drops the oldest frame per camera;
  - stops on shutdown.
- **Virtual cameras**: distinct offsets, so cameras show different images.
- **Dispatcher**: tested over a `grpc_testing` mock channel.
- **Full pipeline**: 8 cameras → real server; asserts an average batch size above 4
  and 8 MP4 outputs.

## 7. Multi-stream ingestion (Task 4)

```bash
python -m stream_ingestion.ingest_batched --cameras 8 --video data/demo/demo.mp4 \
    --batch-size 8 --max-wait-ms 50 --fps 5 --ui-port 8080   # → http://localhost:8080
python -m stream_ingestion.ingest_batched --source cam1=rtsp://host:8554/cam1 --source ...
```

**Virtual cameras.** `virtual_camera_sources()` opens the demo video 8 times, each
starting at a different frame offset (0, 75, 150, …). At the end the video wraps
to frame 0, so each camera is an endless stream with its own content. Real
RTSP/file sources (`--source` / `SOURCES`) keep the Lab 1 behaviour: reconnect
with exponential backoff.

**`BatchBuffer`** sits between the cameras and the network.

- **Per-camera ring buffers** (default 2 frames). A camera that produces faster
  than the server can handle overwrites its own old frames. Memory stays bounded,
  frames do not go stale, and other cameras are not affected.
- **`collect(max_batch, max_wait_ms)`** returns as soon as `BATCH_SIZE` frames are
  waiting, or `MAX_WAIT_MS` after the *oldest* waiting frame arrived. At low load a
  lone frame is never stuck waiting for a full batch.
- **Round-robin**: frames are taken one camera at a time. A busy camera can never
  fill a whole batch and starve the others.

**`BatchDispatcher`**:

- Sends one `DetectBatch` per batch, with a deadline and `wait_for_ready`.
- Splits the `BatchResponse` back into per-camera predictions for the renderer.
- Counts invalid frames and RPC errors.
- Records batch size, round-trip time and end-to-end frame age.
- Several dispatchers (`--dispatchers 2`) can keep two batches in flight.

## 8. Docker and deployment (Task 5)

### 8.1 CPU (tested)

```bash
docker compose up --build      # inference (OpenVINO) + ingestion (8 virtual cameras)
open http://localhost:8080     # 8 annotated live streams
docker compose down
```

`Dockerfile.cpu` is a multi-stage build:

- **proto stage**: compiles the stubs.
- **`inference` target**: CPU-only PyTorch, ONNX Runtime, OpenVINO, `inference_service/`
  and `models/`. It runs as a non-root user, has a gRPC `HEALTHCHECK`, and is 2.78 GB.
- **`ingestion` target**: OpenCV and gRPC only, 491 MB.

The ingestion service waits until inference is `healthy`.

```bash
# build / run one service alone
docker build -f Dockerfile.cpu --target inference -t traffic-sign-inference-cpu .
docker run -p 50051:50051 -e MODEL_SELECT=benchmark traffic-sign-inference-cpu
docker run -p 50051:50051 -e MODEL_PATH=/app/models/best_fp32.onnx traffic-sign-inference-cpu
```

Verified on the M1 Pro:

- The container selects `best_fp16_openvino_model`.
- `GetModelInfo` returns `openvino fp16 16`.
- A batch with one valid and one corrupted frame returns `[OK, 2 signs]` and
  `[FRAME_INVALID, "image bytes are corrupted…"]`.
- An empty batch returns `INVALID_ARGUMENT`.
- All 8 cameras show detections in the web UI (screenshot at the top).

Inside Docker Desktop's Linux VM the model is about 3.5x slower than native (about 450 ms
per batch of 8, about 17 FPS), the same overhead seen in Lab 1. The buffer then drops
frames instead of building a backlog. On a native Linux x86 server, OpenVINO runs at
full speed; there, raise `TARGET_FPS` or lower it to match capacity.

**Hardware requirements (CPU deployment):**

- x86_64 with AVX2 (Intel/AMD, AVX-512/VNNI is faster), or arm64.
- 4+ cores and 2 GB RAM for the inference container.
- About 60 FPS on 8 M1 cores is enough for 8 cameras at 5 FPS.

### 8.2 NVIDIA GPU (written, not tested by the team)

```bash
docker compose --profile gpu up inference-gpu   # needs NVIDIA driver ≥ 550 + NVIDIA Container Toolkit
```

`Dockerfile.gpu` uses a CUDA 12.4 PyTorch image with `tensorrt-cu12` and `onnxruntime-gpu`.

- A TensorRT engine only works on the GPU model and TensorRT version that built it.
  So `docker/entrypoint-gpu.sh` **builds `best_fp16.engine` on first start** (a few
  minutes) and saves it to the mounted `models/` folder.
- The server then selects TensorRT automatically.
- To build and benchmark the engine without a local GPU, use
  `notebooks/export_tensorrt_kaggle.ipynb`:
  1. Import it into Kaggle.
  2. Set Accelerator = GPU T4 x2 and Internet = On.
  3. Run All, then download the results from the Output panel.

## 9. Limitations and honest notes

- **TensorRT was not run by the team.**
  - The team's only machine is an Apple M1 Pro, which has no NVIDIA GPU.
  - The TensorRT export code, the Dockerfile and the Kaggle notebook are provided.
  - The GPU benchmark table has to be filled in from the notebook output
    (`reports/benchmark_t4.json`).
- **Benchmarks are on a laptop.**
  - Other processes, power mode and thermal state cause ±10–15% variation between runs.
  - p95 values are the most affected.
- **The ONNX Runtime numbers use its default CPU execution provider** (what Ultralytics
  selects). Other providers, such as CoreML, were not benchmarked.
- **INT8 calibration uses only 25% of the train split** (about 150 images).
  - A larger calibration set could reduce the ONNX INT8 accuracy drop.

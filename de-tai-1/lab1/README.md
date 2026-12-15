# Lab 1 – Custom Object Detection with YOLO26 (Traffic Signs)

**Course:** DDM501 · **Weight:** 5% · **Format:** team lab (3–4 members)
**Topic (Đề tài 1):** Traffic Sign Detection and Recognition

A distributed traffic-sign detection system for low-power edge nodes. Two
microservices talk over gRPC:

1. **StreamIngestion**: reads IP-camera RTSP streams (or video files), decodes,
   downscales and JPEG-compresses frames, sends them for inference, and renders the
   results (annotated video files and a live web page).
2. **ObjectDetectionInference**: a gRPC server on port `50051` that hosts a fine-tuned
   **YOLO26-Nano** model (end-to-end, NMS-free) and returns class names, confidences
   and bounding boxes.

> The lab handout uses a parking-garage scenario. Our team topic is traffic signs, so
> the dataset and classes are traffic signs. The architecture, the gRPC contract and the
> grading items are the same as in the handout.

## Team

| Role | Name | Student ID | Responsibility |
|---|---|---|---|
| Team lead | Trần Văn Bảo Thắng | 25MS33078 | Data & training |
| Member | Phan Gia Bảo | 25MS33061 | |
| Member | Nguyễn Nhật Anh | 25MS33063 | |
| Member | Nguyễn Anh Việt | 25MS33082 | |

## 1. Architecture

```mermaid
flowchart LR
    subgraph Cameras
        C1[IP camera 1<br/>RTSP]
        C2[IP camera 2<br/>RTSP]
        C3[video file / webcam]
    end
    subgraph SI[StreamIngestion service]
        R[Thread 1 · FrameReceiver<br/>decode · resize · JPEG<br/>reconnect + backoff]
        Q1[(queue 1<br/>frames)]
        P[Thread 2 · PredictionWorker<br/>gRPC client]
        Q2[(queue 2<br/>frame + prediction)]
        V[Thread 3 · Renderer<br/>draw boxes]
    end
    subgraph INF[ObjectDetectionInference service :50051]
        S[gRPC server<br/>ObjectDetector]
        M[YOLO26n best.pt<br/>NMS-free]
    end
    UI[Live dashboard :8080<br/>JPEG / MJPEG]
    MP4[(output/*.mp4)]

    C1 & C2 & C3 --> R --> Q1 --> P
    P -- "Detect(FrameRequest)<br/>JPEG bytes · HTTP/2 · protobuf" --> S --> M
    S -- DetectionResponse --> P
    P --> Q2 --> V --> UI
    V --> MP4
```

- The ingestion service follows the design from class: thread 1 receives and resizes
  frames, thread 2 calls the prediction service over gRPC, thread 3 renders the video
  for the UI. The threads are joined by two queues.
- Both queues are bounded and **drop the oldest item** when full. A slow model therefore
  never makes the output fall behind the live stream.
- Only JPEG bytes travel over the network: a 960×564 frame is about 60–90 KB instead of
  1.6 MB raw.

### Docker Compose topology

```
camera-1 (ffmpeg) ─┐                ┌──────────── backend (bridge network) ───────────┐
camera-2 (ffmpeg) ─┴─RTSP─► rtsp-server (MediaMTX) ─RTSP─► ingestion ─gRPC─► inference
                                                             │ :8080 web UI    :50051
```

Two ffmpeg containers loop `data/demo/demo.mp4` as RTSP streams to simulate IP cameras.
GTSDB only has still photos, so `tools/make_demo_video.py` animates 50 validation photos
(never seen in training) with a slow zoom/pan towards the signs and cross-fades, at 20 fps.
The result is a smooth 125 s loop.
All services share the isolated `backend` bridge network.

## 2. Project structure

```
de-tai-1/lab1/
├── protos/
│   ├── detector.proto            # gRPC contract
│   └── detector_pb2*.py / .pyi   # compiled stubs (committed)
├── inference_service/
│   ├── detector.py               # YOLO26 loading, input validation, inference
│   ├── server.py                 # gRPC server, status codes, health service
│   └── healthcheck.py            # Docker HEALTHCHECK probe
├── stream_ingestion/
│   ├── ingest.py                 # receivers, queues, gRPC worker, pipeline, CLI
│   ├── render.py                 # renderer thread, web dashboard server
│   └── ui.html                   # live dashboard (cameras, KPIs, pipeline, detection log)
├── tools/
│   ├── prepare_gtsdb.py          # GTSDB -> COCO JSON -> YOLO labels
│   ├── coco_to_yolo.py           # COCO -> YOLO converter (for team-labelled data)
│   └── make_demo_video.py        # demo "camera" video from validation frames
├── data/
│   ├── dataset.yaml              # YOLO dataset config (4 classes)
│   ├── train/{images,labels}     # 600 frames (generated, not committed)
│   ├── val/{images,labels}       # 300 frames (generated, not committed)
│   └── demo/demo.mp4             # 125 s animated demo video for the RTSP simulator
├── models/
│   ├── best.pt                   # fine-tuned YOLO26n weights
│   └── metrics.json              # final validation metrics
├── runs/train, runs/val          # Ultralytics logs, curves, confusion matrix
├── notebooks/train_kaggle.ipynb  # the same training on a Kaggle GPU (T4 x2 / P100)
├── docs/demo_ui.jpg              # screenshot of the web UI
├── tests/                        # pytest suite (gRPC + ingestion + model)
├── train_yolo26.py
├── Dockerfile                    # multi-target: proto, base, inference, ingestion
├── docker-compose.yml
├── requirements*.txt             # full / inference / ingestion
└── README.md
```

## 3. Dataset (Task 2)

**Source:** [GTSDB](https://benchmark.ini.rub.de/gtsdb_dataset.html), the German Traffic
Sign Detection Benchmark. It has 900 real road frames (1360×800) with 1,213 labelled signs
of 43 types. We group the 43 types into the 4 standard GTSDB super-categories:

| id | Class | Signs | Train boxes | Val boxes |
|---|---|---|---|---|
| 0 | `prohibitory` | red circle: speed limits, no overtaking, no entry… | 396 | 161 |
| 1 | `danger` | red triangle: curves, children, road works… | 156 | 63 |
| 2 | `mandatory` | blue circle: turn right, keep left, roundabout… | 114 | 49 |
| 3 | `other` | priority road, give way, stop, end of restriction | 186 | 88 |

We use the official split: frames `00000–00599` for train and `00600–00899` for val.
Frames without signs are kept as background images, which reduces false positives.

**Labelling workflow.** As shown in class, the data goes through COCO first and is then
converted to YOLO:

```
gt.txt ──► data/annotations/instances_{train,val}.json (COCO) ──► tools/coco_to_yolo ──► data/*/labels/*.txt (YOLO)
```

In each YOLO label file, every line is `class_id x_center y_center width height`, with
values normalised to [0, 1] by the image width and height. If the team labels its own
50–100 photos (Label Studio, CVAT or Roboflow, exported as COCO), they use the same
converter:

```bash
python -m tools.coco_to_yolo --coco data/annotations/instances_train.json --labels-dir data/train/labels
```

Build the dataset:

```bash
mkdir -p datasets_raw
curl -L -o datasets_raw/FullIJCNN2013.zip \
  https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/FullIJCNN2013.zip   # 1.6 GB
python -m tools.prepare_gtsdb
```

## 4. Fine-tuning (Task 3)

`train_yolo26.py` starts from the COCO-pretrained `yolo26n.pt` and uses transfer learning:

- `freeze=10`: the backbone (layers 0–9) is frozen, so only the neck and the detection
  head learn. This suits a small dataset of 600 images.
- `imgsz=960`: signs are small (16–128 px on a 1360 px frame), and at 640 many would
  shrink below 10 px.
- AdamW is chosen automatically, early stopping uses `patience=20`, and the usual YOLO
  augmentations are on (mosaic, HSV, scale, horizontal flip).

```bash
python train_yolo26.py                         # auto device: CUDA > Apple MPS > CPU
python train_yolo26.py --device 0 --epochs 80  # e.g. on Kaggle
```

Kaggle: import `notebooks/train_kaggle.ipynb` (File → Import Notebook), set Accelerator = GPU T4 x2 and Internet = On, then Run All. Download `lab1_model.zip` from the Output panel.

Outputs: `runs/train/` (`results.csv`, `results.png`, PR/F1 curves, confusion matrix,
label statistics), `runs/val/` (final evaluation of `best.pt`), `models/best.pt` and
`models/metrics.json`.

### Results

Fine-tuned for 60 epochs on an Apple M1 Pro (MPS), about 50 min. The best weights come
from epoch 55. Final evaluation of `models/best.pt` on the 300 validation frames (361 signs):

| Metric | Value |
|---|---|
| **mAP50** | **0.969** (target ≥ 0.70 ✅) |
| **mAP50-95** | **0.842** |
| Precision | 0.988 |
| Recall | 0.949 |

| Class | mAP50 |
|---|---|
| prohibitory | 0.9996 |
| danger | 0.960 |
| mandatory | 0.952 |
| other | 0.964 |

mAP50 already reached 0.86 after 2 epochs and 0.97 after 7, thanks to the pretrained
backbone. The later epochs mainly made the boxes tighter: mAP50-95 rose from 0.68 to 0.84.

Inference speed of YOLO26n at 960 px: about **60 ms per frame** natively on the M1 CPU,
and about 250 ms inside Docker on the same laptop, where Docker Desktop limits the CPU.

Curves: `runs/train/results.png`, `runs/val/BoxPR_curve.png`,
`runs/val/confusion_matrix_normalized.png`. Predictions next to the ground truth:
`runs/val/val_batch*_pred.jpg` vs `val_batch*_labels.jpg`.

![training curves](runs/train/results.png)

## 5. gRPC contract (Task 4)

`protos/detector.proto`:

| RPC | Type | Purpose |
|---|---|---|
| `Detect(FrameRequest) → DetectionResponse` | unary | one JPEG/PNG frame in, detections out |
| `DetectStream(stream FrameRequest) → stream DetectionResponse` | bidirectional stream | continuous camera feed on one HTTP/2 stream, one answer per frame |
| `GetModelInfo(ModelInfoRequest) → ModelInfo` | unary | weights version, class names, input size |
| `grpc.health.v1.Health/Check` | unary | standard health check (used by Docker) |

`FrameRequest` carries `image` (bytes), `camera_id`, `frame_id`, `timestamp_ms` and an
optional `conf_threshold`. `DetectionResponse` echoes the ids and returns a list of
`Detection {class_id, class_name, confidence, box{x1,y1,x2,y2}}` in pixel coordinates of
the received image, plus `image_width`, `image_height`, `inference_ms` and
`model_version`.

### Error handling and status codes

| Situation | gRPC status |
|---|---|
| Valid frame | `OK` |
| Empty `image` | `INVALID_ARGUMENT` "image payload is empty" |
| Bytes that are not a JPEG/PNG, or a truncated file | `INVALID_ARGUMENT` "image bytes are corrupted…" |
| Image smaller than 32 px or larger than 4096 px on a side, or payload over 8 MiB | `INVALID_ARGUMENT` |
| `conf_threshold` outside [0, 1) | `INVALID_ARGUMENT` |
| gRPC message over 10 MiB | `RESOURCE_EXHAUSTED` (enforced by gRPC) |
| Unexpected model error | `INTERNAL` "inference failed" (no stack trace sent) |
| Server down or restarting | `UNAVAILABLE` on the client. The ingestion client uses `wait_for_ready` with a deadline, logs the error and continues with the next frame. |

### gRPC setup guide

```bash
# 1. Environment (Python 3.10+)
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Compile the contract (only needed after editing the .proto; stubs are committed)
python -m grpc_tools.protoc -I . --python_out=. --pyi_out=. --grpc_python_out=. protos/detector.proto

# 3. Start the inference server (loads models/best.pt)
python -m inference_service.server
#    env: MODEL_PATH, MODEL_IMGSZ=960, MODEL_DEVICE=cpu|mps|0, CONF_THRESHOLD=0.25, GRPC_PORT=50051

# 4. Start ingestion on a video file, an RTSP camera or a webcam
python -m stream_ingestion.ingest --source cam1=data/demo/demo.mp4 \
    --target localhost:50051 --fps 5 --ui-port 8080 --output-dir output
python -m stream_ingestion.ingest --source cam1=rtsp://user:pass@192.168.1.10:554/stream1
#    open http://localhost:8080 for the live annotated view
```

Calling the service from Python:

```python
import grpc
from protos import detector_pb2, detector_pb2_grpc

with grpc.insecure_channel("localhost:50051") as channel:
    stub = detector_pb2_grpc.ObjectDetectorStub(channel)
    reply = stub.Detect(
        detector_pb2.FrameRequest(
            image=open("data/val/images/gtsdb_00600.jpg", "rb").read(), camera_id="test"
        )
    )
    for d in reply.detections:
        print(d.class_name, round(d.confidence, 2), d.box)
```

Stream ingestion options: `--max-width` (downscale width, default 960),
`--jpeg-quality` (default 80), `--fps` (frames per second sent per camera), `--loop`
(loop video files), `--max-reconnects` (default: retry forever with exponential backoff
from 1 s up to 30 s), `--max-seconds`.

## 6. Docker (Task 5)

```bash
docker compose up --build        # builds both targets, starts 5 containers
open http://localhost:8080       # live annotated cameras + counters
docker compose logs -f ingestion # detections per frame
docker compose down
```

The `Dockerfile` has four stages:

- **`proto`** compiles the `.proto` with `grpcio-tools`.
- **`base`** has slim Python, gRPC, OpenCV, the code and the compiled stubs.
- **`inference`** adds CPU-only PyTorch, Ultralytics and `best.pt`, a gRPC `HEALTHCHECK`
  and a non-root user.
- **`ingestion`** is the base only, with no PyTorch, so the image stays small.

`ingestion` starts only after `inference` reports *healthy*.

![web UI](docs/demo_ui.jpg)

*Web UI from `docker compose up`: simulated RTSP camera → ingestion → gRPC → YOLO26n.*

Build a single target:

```bash
docker build --target inference -t traffic-sign-inference .
docker build --target ingestion -t traffic-sign-ingestion .
```

## 7. Tests

```bash
pytest -q
```

| Area | What is tested |
|---|---|
| gRPC server (pytest-grpc, in-process) | happy path (JPEG, PNG), empty payload, corrupted and truncated bytes, image too small, invalid threshold, threshold forwarding, model failure → `INTERNAL`, bidirectional stream (order, abort on bad frame), `GetModelInfo` |
| Real network server | health check `SERVING`, oversized message → `RESOURCE_EXHAUSTED`, no server → `UNAVAILABLE` |
| Client over a **mock gRPC channel** (`grpc_testing`) | the ingestion client sends the right request and parses the answer; error status is counted and the frame dropped |
| Real model (`models/best.pt`) | loads via the Ultralytics API with the 4 custom classes, finds signs in a validation frame with valid boxes, finds nothing in a blank frame |
| Ingestion | resize keeps aspect ratio, JPEG compression ratio, queue drops oldest, reconnect with backoff, give up after N attempts, worker survives a dead server, end-to-end video → gRPC → annotated MP4 |

Result: **32 passed** (including the 3 real-model tests with `models/best.pt`).

Lint: `ruff check . && ruff format --check .` (PEP 8, Google docstrings, type hints; see `ruff.toml`).

## 8. Submission

The repository contains the code, `models/best.pt`, `runs/train` and `runs/val`, the
compiled stubs and `data/demo/demo.mp4`. The dataset images are not committed: rebuild
them with `python -m tools.prepare_gtsdb`.

```bash
cd de-tai-1
zip -r lab1_submission.zip lab1 -x "lab1/venv/*" "lab1/datasets_raw/*" "lab1/data/train/*" \
    "lab1/data/val/*" "lab1/output/*" "*/__pycache__/*" "lab1/.pytest_cache/*" "lab1/.ruff_cache/*"
```

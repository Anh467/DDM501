# syntax=docker/dockerfile:1
# Multi-target Dockerfile (Task 5.1)
#
#   docker build --target inference -t traffic-sign-inference .
#   docker build --target ingestion -t traffic-sign-ingestion .
#
# Stages:
#   proto      compiles protos/detector.proto with grpcio-tools
#   base       slim Python + gRPC + OpenCV + project code + compiled stubs
#   inference  base + CPU-only PyTorch + Ultralytics + models/best.pt
#   ingestion  base only (no deep-learning libraries, small image)

ARG PYTHON_VERSION=3.11

# ---------------------------------------------------------------- proto stage
FROM python:${PYTHON_VERSION}-slim AS proto
WORKDIR /build
RUN pip install --no-cache-dir grpcio-tools==1.86.0
COPY protos/detector.proto protos/detector.proto
RUN python -m grpc_tools.protoc -I . --python_out=. --pyi_out=. --grpc_python_out=. \
        protos/detector.proto

# ----------------------------------------------------------------- base stage
FROM python:${PYTHON_VERSION}-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app
WORKDIR /app
COPY requirements-ingestion.txt .
RUN pip install -r requirements-ingestion.txt
COPY protos/__init__.py protos/detector.proto protos/
COPY --from=proto /build/protos/detector_pb2.py /build/protos/detector_pb2.pyi \
     /build/protos/detector_pb2_grpc.py protos/

# ------------------------------------------------------------ inference target
FROM base AS inference
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 \
    && rm -rf /var/lib/apt/lists/*
# CPU-only PyTorch: edge nodes have no GPU and the wheel is ~10x smaller.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements-inference.txt .
RUN pip install -r requirements-inference.txt
COPY inference_service/ inference_service/
COPY models/best.pt models/best.pt
ENV MODEL_PATH=/app/models/best.pt \
    MODEL_DEVICE=cpu \
    MODEL_IMGSZ=960 \
    GRPC_PORT=50051 \
    YOLO_CONFIG_DIR=/tmp/ultralytics
USER app
EXPOSE 50051
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=5 \
    CMD ["python", "-m", "inference_service.healthcheck"]
CMD ["python", "-m", "inference_service.server"]

# ------------------------------------------------------------ ingestion target
FROM base AS ingestion
COPY stream_ingestion/ stream_ingestion/
RUN mkdir -p /app/output && chown app:app /app/output
USER app
EXPOSE 8080
CMD ["python", "-m", "stream_ingestion.ingest"]

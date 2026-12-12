# Multi-target Dockerfile (Task 5.1): build target "inference" hoặc "ingestion"
# Build: docker build --target inference -t parking-inference .
#        docker build --target ingestion -t parking-ingestion .

FROM python:3.10-slim AS base
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -m grpc_tools.protoc -I protos --python_out=. --grpc_python_out=. protos/detector.proto

FROM base AS inference
EXPOSE 50051
CMD ["python", "-m", "inference_service.server"]

FROM base AS ingestion
CMD ["python", "-m", "stream_ingestion.ingest"]

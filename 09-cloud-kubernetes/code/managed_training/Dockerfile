# syntax=docker/dockerfile:1
# Not built yet. The shared image plus one command called "train".
# Build the shared image first, then this one, from the folder code/:
#   docker build --platform linux/amd64 -t model-service:v1 model_service
#   docker build --platform linux/amd64 -t trainer:v1 managed_training
ARG BASE=model-service:v1
FROM ${BASE}

# The service mounts its own folders, and they belong to root.
# Use this image for training jobs only, never to serve.
USER root
COPY --chmod=755 train.py /usr/local/bin/train

ENV PYTHONPATH=/app \
    MODEL_PATH=/opt/ml/model/model.json \
    CHECKPOINT_DIR=/opt/ml/checkpoints
CMD ["train"]

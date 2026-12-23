# syntax=docker/dockerfile:1
# Not built yet. The shared image of project 9.7, plus the AWS library and the worker.
# BASE is that image with its digest: docker build --build-arg BASE=$IMAGE .
ARG BASE
FROM ${BASE}

USER root
RUN pip install --no-cache-dir boto3==1.45.7
COPY worker.py ./
USER 10001:10001

CMD ["python", "worker.py"]

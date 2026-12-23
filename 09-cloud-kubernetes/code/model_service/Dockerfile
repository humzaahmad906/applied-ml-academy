# syntax=docker/dockerfile:1
# Not built yet. One image for three jobs: serve (default), train, score a file.
FROM python:3.13-slim-trixie

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# A user without rights, and the one folder that it may write to.
RUN groupadd --gid 10001 app \
 && useradd --uid 10001 --gid 10001 --no-create-home app \
 && mkdir /model && chown 10001:10001 /model

COPY model.py app.py batch.py ./

ENV MODEL_PATH=/model/model.json PORT=8080
USER 10001:10001
EXPOSE 8080
CMD ["python", "app.py"]

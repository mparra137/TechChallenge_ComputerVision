FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt requirements.txt
COPY requirements-image.txt requirements-image.txt

RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -r requirements-image.txt

COPY scripts scripts
COPY src src
COPY README.md README.md
COPY data data

CMD ["python", "scripts/run_tabular_pipeline.py"]
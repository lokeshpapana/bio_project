FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py ml_features.py ./
COPY frontend ./frontend
COPY artifacts/resistance_model.joblib ./artifacts/resistance_model.joblib
COPY artifacts/metrics.json ./artifacts/metrics.json
COPY artifacts/antibiotics.json ./artifacts/antibiotics.json

EXPOSE 8000

CMD ["python", "app.py"]


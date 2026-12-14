FROM python:3.11-slim
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY api/ ./api/
COPY data/documents/ ./data/documents/
COPY dashboard.py .

# The DB and fraud model are generated artifacts (gitignored), so build
# them here from the synthetic dev data — a fresh clone builds as-is:
#   generate prices -> regenerate fraud rows -> load SQLite -> train model
RUN python src/generate_synthetic_data.py \
 && python src/regen_fraud_data.py \
 && python src/setup_db.py \
 && python src/fraud_week34.py

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

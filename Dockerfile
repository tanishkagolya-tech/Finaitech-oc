FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir fastapi uvicorn pydantic pandas numpy scikit-learn scipy statsmodels joblib httpx plotly streamlit
COPY src/ ./src/
COPY api/ ./api/
COPY data/finsight.db ./data/finsight.db
COPY models/ ./models/
COPY data/documents/ ./data/documents/
COPY dashboard.py .
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Serves the precomputed recommendations. Run the pipeline first so artifacts/ exists.
FROM python:3.11-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src/ src/
COPY artifacts/recommendations.json artifacts/run_summary.json artifacts/
ENV PYTHONPATH=/app/src MEDIAMATCH_ARTIFACTS=/app/artifacts
EXPOSE 8000
CMD ["uvicorn", "mediamatch.api:app", "--host", "0.0.0.0", "--port", "8000"]

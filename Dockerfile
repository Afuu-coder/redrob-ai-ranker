FROM python:3.11-slim

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY rank.py .
COPY precompute.py .
COPY app.py .
COPY README.md .

# Copy pre-computed artifacts if they exist
COPY artifacts/ ./artifacts/

# Expose Streamlit port
EXPOSE 8501

# Default: run the ranker
# For Streamlit sandbox: docker run -p 8501:8501 redrob-ranker streamlit run app.py
ENTRYPOINT ["python", "rank.py"]
CMD ["--candidates", "./candidates.jsonl", "--artifacts", "./artifacts", "--out", "./submission.csv"]

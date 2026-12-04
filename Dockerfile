FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1

COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Download the reranker model now, so the container starts fast and without internet
RUN python -c "from flashrank import Ranker; Ranker('ms-marco-MiniLM-L-12-v2', cache_dir='models')"

COPY app ./app
COPY data ./data
COPY index ./index
COPY demo ./demo
COPY reports/latest.json ./reports/latest.json

RUN useradd --uid 1000 app
USER app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

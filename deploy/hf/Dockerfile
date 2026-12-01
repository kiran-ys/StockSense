# Hugging Face Space (Docker SDK) — StockSense online dashboard (read-only snapshot).
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TZ=Asia/Kolkata STOCKSENSE_READ_ONLY=1
RUN apt-get update && apt-get install -y --no-install-recommends gcc libhdf5-dev pkg-config tzdata \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt "huggingface_hub>=0.25"
COPY --chown=user . .
USER user
EXPOSE 7860
CMD ["bash", "deploy/hf/start.sh"]

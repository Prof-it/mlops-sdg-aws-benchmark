FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3-pip build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt
ENV PATH=/opt/venv/bin:$PATH PYTHONPATH=/app/src

COPY . .
RUN mkdir -p /app/logs /app/results
VOLUME ["/app/logs", "/app/results"]

ENTRYPOINT ["python", "src/sae/main.py"]
CMD ["--help"]

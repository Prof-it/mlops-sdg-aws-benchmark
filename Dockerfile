FROM ubuntu:24.04@sha256:2198e4c65076e9cb0b3d695219df667c0e3b0072da64ca3c2648aca17dcecaf5

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3-pip build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements_optimizer.txt .
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -r requirements_optimizer.txt
ENV PATH=/opt/venv/bin:$PATH PYTHONPATH=/app/src

COPY . .
RUN mkdir -p /app/logs /app/results
VOLUME ["/app/logs", "/app/results"]

ENTRYPOINT ["python", "src/sae/main.py"]
CMD ["--help"]

# Reproducible environment for TRACE-LS (pinned versions of the reference results)
#   docker build -t trace-ls .
#   docker run --rm -v "$PWD":/work -w /work trace-ls demo --dir demo
#   docker run --rm -v "$PWD":/work -w /work trace-ls run --config config/westjava.yaml
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends openssl nodejs \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/trace-ls
COPY requirements.txt pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir .
COPY tests ./tests
COPY verifier ./verifier
COPY scripts ./scripts
COPY config ./config
COPY gee ./gee
ENV PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ENTRYPOINT ["trace-ls"]
CMD ["--help"]

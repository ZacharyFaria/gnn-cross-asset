FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt pyproject.toml README.md LICENSE ./
COPY nexusalpha/ ./nexusalpha/
COPY configs/ ./configs/
COPY tests/ ./tests/

RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir -e . && \
    pytest -v

ENTRYPOINT ["crossgnn"]
CMD ["--help"]

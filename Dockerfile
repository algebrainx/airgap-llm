FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/algebrainx/airgap-llm"
LABEL org.opencontainers.image.licenses="MIT"

RUN useradd --create-home --uid 10001 app

COPY airgap.py /app/airgap.py

WORKDIR /work
USER app
ENTRYPOINT ["python", "/app/airgap.py"]

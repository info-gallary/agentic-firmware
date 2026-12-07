# Atlas Firmware -- companion-computer image (amd64 / arm64).
#   docker build -t atlasfw .
#   docker run --rm -it --network host atlasfw demo --no-mavlink
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY atlasfw ./atlasfw
COPY modules ./modules
COPY templates ./templates
COPY examples ./examples
RUN pip install --no-cache-dir -e ".[px4,vision]"

# Runs never run as root inside the container.
RUN useradd --create-home atlas && mkdir -p /app/runs && chown -R atlas /app/runs
USER atlas
ENTRYPOINT ["atlasfw"]
CMD ["--help"]

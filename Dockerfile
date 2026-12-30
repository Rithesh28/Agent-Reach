FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# Core dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    ffmpeg \
    nodejs \
    npm \
    net-tools \
    procps \
    libnspr4 \
    libnss3 \
    libatk1.0-0 \
    libatk-bridge2.0-0 \
    libcups2 \
    libatspi2.0-0 \
    libxcomposite1 \
    libxdamage1 \
    xvfb \
    x11vnc \
    novnc \
    websockify \
    fonts-noto-cjk \
    fonts-noto-core \
    fonts-liberation \
    fontconfig \
    && fc-cache -f \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Agent Reach installation
COPY pyproject.toml README.md constraints.txt ./
COPY agent_reach ./agent_reach

RUN python -m pip install --no-cache-dir -c constraints.txt .

# Local speech recognition
RUN python -m pip install --no-cache-dir \
    faster-whisper==1.2.1 \
    ctranslate2==4.9.5 \
    av==15.1.0 \
    && python -m pip check

# MCP server and visual processing dependencies
RUN python -m pip install --no-cache-dir \
    mcp==1.30.0 \
    Pillow==13.0.0 \
    && python -m pip check

# Runtime directories
RUN mkdir -p \
    /root/.agent-reach \
    /app/models \
    /app/media \
    /app/custom_integration

CMD ["sleep", "infinity"]

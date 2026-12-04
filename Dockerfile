FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    vim \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ARG REPO_URL=https://github.com/gdave44/heatherbot.git
# Pinned so a rebuild cannot silently deploy newer code.
# Bump REPO_REF deliberately to update.
ARG REPO_REF=e0c38f629cc2599bf7ab1af6a2fe423a251c3efb
RUN git init -q . && git remote add origin $REPO_URL \
    && git fetch -q --depth=1 origin $REPO_REF && git checkout -q FETCH_HEAD

RUN pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# 2026-11-06: torch/torchvision for the Falconsai NSFW classifier (transformers needs them;
# not in requirements.txt). cu128 wheels cover the RTX 5090 (sm_120).
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu128

VOLUME ["/app/data", "/app/config"]

CMD ["python", "heather_telegram_bot.py", "--monitoring"]

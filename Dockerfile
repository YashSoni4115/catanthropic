# Catanthropic holo table: browser Catan vs L2 and the catanatron bots.
# Build context needs the engine vendored first:  scripts/vendor_engine.sh  (git archive of the fork @ 4732786)
# Then:  docker compose up --build   ->  http://localhost:8765

# ---- stage 1: frontend
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/index.html web/tsconfig.json web/vite.config.ts ./
COPY web/src ./src
RUN npm run build

# ---- stage 2: python runtime
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"
COPY requirements-web.txt ./
RUN pip install -r requirements-web.txt
COPY docker/vendor/catanatron /opt/catanatron
RUN test "$(cut -c1-7 /opt/catanatron/.pinned_commit)" = "4732786" && pip install /opt/catanatron
COPY catan_rl ./catan_rl
COPY --from=web /web/dist ./web/dist
RUN useradd -m player && mkdir -p /app/runs/web_games && chown -R player /app/runs
USER player
ENV CATAN_WEB_HOST=0.0.0.0 CATAN_WEB_PORT=8765 CATAN_WEB_CHECKPOINT=checkpoints/ppo_FINAL.pt
EXPOSE 8765
CMD ["python", "-m", "catan_rl.web.app"]

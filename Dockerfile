# Catanthropic: browser Catan vs L2 and the catanatron bots.
# The catanatron engine (our fork, commit in engine/PINNED_COMMIT) lives in engine/.
# Then:  docker compose up --build   ->  http://localhost:8765

# ---- stage 1: frontend
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/index.html web/tsconfig.json web/vite.config.ts ./
COPY web/src ./src
# the 3D models (mountains, trees, alpacas, ships): without them the deployed board is bare
COPY web/public ./public
RUN npm run build

# ---- stage 2: python runtime
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"
COPY requirements-web.txt ./
RUN pip install -r requirements-web.txt
COPY engine /opt/catanatron
RUN pip install /opt/catanatron
COPY catan_rl ./catan_rl
COPY checkpoints/ppo_FINAL.pt ./checkpoints/ppo_FINAL.pt
COPY --from=web /web/dist ./web/dist
RUN useradd -m player && mkdir -p /app/runs/web_games && chown -R player /app/runs
USER player
# hosts that pick the port set PORT; the spoken voices and the MLX reply model are Mac-only, so both are off here
ENV CATAN_WEB_HOST=0.0.0.0 CATAN_WEB_CHECKPOINT=checkpoints/ppo_FINAL.pt CATAN_TTS=off CATAN_REPLY_MODEL=off
# no limit on who can play; only old saved games are cleaned up, since a host's disk may count against memory
ENV CATAN_MAX_GAMES=300
EXPOSE 8765
CMD ["python", "-m", "catan_rl.web.app"]

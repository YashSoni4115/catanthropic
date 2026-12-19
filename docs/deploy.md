# Deploying Catanthropic

One Docker image serves the whole app (API, built frontend, L2 weights). Voices are off; chat works.

Two rules for any host:

- **Run exactly one instance.** Games live in that process's memory and on its local disk.
- **Disk is usually temporary on free tiers.** A restart or redeploy loses games in progress.

The server reads `PORT` (or `CATAN_WEB_PORT`), default 8765.

## Google Cloud Run (usage-based, with a monthly free tier)

Needs a Google Cloud account with billing enabled. In a checkout of this repo:

```bash
gcloud auth login
gcloud config set project YOUR_PROJECT_ID
gcloud run deploy catanthropic --source . --region us-central1 --allow-unauthenticated \
  --port 8765 --cpu 1 --memory 1Gi --max-instances 1 --concurrency 40
```

It scales to zero when nobody is playing. Set a budget alert in the billing console.

## Render (free, no usage billing)

New > Web Service > connect this repo. Render detects the Dockerfile. Pick the Free instance type and deploy.
Free services sleep after about 15 idle minutes and take about a minute to wake.

## Your own machine or a VM

```bash
docker compose up --build -d     # http://localhost:8765
```

The compose file binds to 127.0.0.1. Put a reverse proxy (Caddy, nginx) or a tunnel in front to make it public.

## Before sharing a public link

There are no accounts. Nobody is limited by default. These env variables control the guards (0 or unset turns one off):

| Variable | Default | Meaning |
|---|---|---|
| `CATAN_NEW_GAMES_PER_HOUR` | off | new games per visitor address per hour |
| `CATAN_NEW_GAMES_PER_DAY` | off | new games in total per day |
| `CATAN_MAX_GAMES` | 300 (in the image) | games kept; the least recently played are deleted |

The counts reset when the server restarts. Set a budget alert with your host; none of these keep you inside a free tier.
Responses are gzipped.

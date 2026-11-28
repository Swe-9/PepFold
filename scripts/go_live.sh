#!/usr/bin/env bash
# Serve MiniFold from this Mac on a public https URL through a free Cloudflare quick tunnel.
#   bash scripts/go_live.sh          start (or restart) server + tunnel, print the public URL
#   bash scripts/go_live.sh stop     stop both
# The URL changes every time the tunnel restarts. Works only while this Mac is awake and online.
set -euo pipefail
cd "$(dirname "$0")/.."
CF=${CLOUDFLARED:-$HOME/.local/bin/cloudflared}
mkdir -p logs
pkill -f 'cloudflared tunnel' 2>/dev/null || true
pkill -f 'web/server.py --port 8000' 2>/dev/null || true
[ "${1:-start}" = stop ] && { echo "stopped"; exit 0; }
sleep 1
# MINIFOLD_EMBEDDED=1: session cookie SameSite=None; Secure (required behind https)
MINIFOLD_EMBEDDED=1 nohup .venv/bin/python web/server.py --port 8000 >> logs/web_server.log 2>&1 < /dev/null &
# http2: QUIC (the default) is blocked on some networks
nohup "$CF" tunnel --no-autoupdate --protocol http2 --url http://127.0.0.1:8000 > logs/tunnel.log 2>&1 < /dev/null &
for _ in $(seq 1 45); do grep -q 'Registered tunnel connection' logs/tunnel.log 2>/dev/null && break; sleep 2; done
URL=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' logs/tunnel.log | head -1)
echo "MiniFold is live at: ${URL:-<tunnel not ready, see logs/tunnel.log>}"

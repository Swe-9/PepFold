#!/usr/bin/env bash
# Upload MiniFold to the Oracle VM and (re)run setup.   bash deploy/oracle/deploy.sh <public-ip>
# Env: MINIFOLD_DOMAIN=name.duckdns.org MINIFOLD_HTTPS=1 for a fixed HTTPS name; SSH_KEY to override the key.
set -euo pipefail
cd "$(dirname "$0")/../.."
IP=${1:?usage: deploy.sh <public-ip>}
KEY=${SSH_KEY:-$HOME/.ssh/minifold_oracle}
SSH="ssh -i $KEY -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
# Only what the server needs: tracked files (code, web app, demo jobs, the two served checkpoints, ProteinMPNN).
git ls-files > /tmp/minifold_files.txt
rsync -az --info=stats1 --files-from=/tmp/minifold_files.txt -e "$SSH" ./ "ubuntu@$IP:minifold/"
$SSH "ubuntu@$IP" "cd minifold && MINIFOLD_DOMAIN='${MINIFOLD_DOMAIN:-}' MINIFOLD_HTTPS='${MINIFOLD_HTTPS:-0}' bash deploy/oracle/setup_server.sh"

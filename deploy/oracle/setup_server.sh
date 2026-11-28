#!/usr/bin/env bash
# One-time setup of MiniFold on an Oracle Cloud Always Free Ampere A1 VM (Ubuntu 22.04/24.04, aarch64).
# Run on the server as the default "ubuntu" user, from the uploaded app directory:
#   bash deploy/oracle/setup_server.sh
# Result: MiniFold runs as a systemd service on 127.0.0.1:8000 (restarts on crash and on reboot), and Caddy
# serves it publicly on port 80 (and on 443 with automatic HTTPS when MINIFOLD_DOMAIN is set).
set -euo pipefail
APP=${APP:-$HOME/minifold}
cd "$APP"

echo "== packages"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3-pip curl debian-keyring \
  debian-archive-keyring apt-transport-https iptables-persistent >/dev/null

# Python 3.11+ is needed (22.04 ships 3.10): use uv to fetch a managed 3.11.
if ! command -v uv >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
export PATH=$HOME/.local/bin:$PATH

echo "== python env"
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match -r requirements.txt

echo "== ESM-2 650M weights (~2.5 GB, one time)"
.venv/bin/python -c "import esm; esm.pretrained.esm2_t33_650M_UR50D()"

echo "== swap (safety margin for ESM-2 + relax)"
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile >/dev/null && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

echo "== systemd service"
sudo tee /etc/systemd/system/minifold.service >/dev/null <<EOF
[Unit]
Description=MiniFold web server
After=network-online.target
Wants=network-online.target

[Service]
User=$USER
WorkingDirectory=$APP
Environment=PYTHONUNBUFFERED=1
Environment=OMP_NUM_THREADS=4
Environment=MINIFOLD_EMBEDDED=${MINIFOLD_HTTPS:-0}
ExecStart=$APP/.venv/bin/python web/server.py --host 127.0.0.1 --port 8000
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now minifold

echo "== Caddy reverse proxy"
if ! command -v caddy >/dev/null; then
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | sudo gpg --dearmor --yes -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' | sudo tee /etc/apt/sources.list.d/caddy-stable.list >/dev/null
  sudo apt-get update -qq && sudo apt-get install -y -qq caddy >/dev/null
fi
SITE=${MINIFOLD_DOMAIN:-:80}
sudo tee /etc/caddy/Caddyfile >/dev/null <<EOF
$SITE {
    encode gzip
    reverse_proxy 127.0.0.1:8000
}
EOF
sudo systemctl restart caddy

echo "== open ports 80/443 in the VM firewall (Oracle images block them by default)"
for p in 80 443; do
  sudo iptables -C INPUT -p tcp --dport $p -j ACCEPT 2>/dev/null || sudo iptables -I INPUT 5 -p tcp --dport $p -j ACCEPT
done
sudo netfilter-persistent save >/dev/null

echo "== checks"
for _ in $(seq 1 60); do curl -fs -o /dev/null http://127.0.0.1:8000/ && break; sleep 2; done
curl -fs -o /dev/null -w "app %{http_code}\n" http://127.0.0.1:8000/
curl -fs -o /dev/null -w "proxy %{http_code}\n" http://127.0.0.1/
echo "done. Public: http://$(curl -fs https://ifconfig.me || echo '<public-ip>')/"

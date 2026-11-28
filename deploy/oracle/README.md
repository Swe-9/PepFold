# Free 24/7 hosting on Oracle Cloud (Always Free)

Oracle's Always Free tier includes Ampere A1 ARM compute: up to 4 OCPUs and 24 GB RAM in total, plus 200 GB of block
storage, with no time limit. A credit or debit card is checked at sign-up for identity but is not charged on Always Free
resources. Oracle may reclaim an Always Free instance that stays almost idle (CPU, network and memory all under 20 %) for
7 days.

## 1. Create the server (in the Oracle console, once)

1. Sign up at <https://www.oracle.com/cloud/free/>. Pick a home region close to your users (for example India South,
   Hyderabad, or India West, Mumbai). The home region cannot be changed later.
2. **Compute → Instances → Create instance**
   - Image: **Canonical Ubuntu 22.04** (or 24.04).
   - Shape: **Change shape → Ampere → VM.Standard.A1.Flex**, **4 OCPUs, 24 GB memory**. It is marked "Always Free-eligible".
     If it says "Out of capacity", try 2 OCPUs / 12 GB, or another availability domain, and retry later.
   - Networking: keep "Create new virtual cloud network" and **"Assign a public IPv4 address"**.
   - SSH keys: **Paste public keys**, then paste the key below.
   - Boot volume: 50 GB is enough.
3. **Open the web ports.** On the instance page, click the subnet, then **Security Lists → Default Security List → Add
   Ingress Rules**: Source CIDR `0.0.0.0/0`, IP protocol TCP, destination port range `80,443`.
4. Copy the instance's **Public IP address**.

## 2. Install PepFold (done from the Mac)

```sh
bash deploy/oracle/deploy.sh <public-ip>
```

This uploads the app and runs `setup_server.sh` on the server. That script creates the Python environment, downloads the
ESM-2 weights, installs a systemd service that restarts on crashes and reboots, and puts Caddy in front on port 80.
Later updates go through the same command; only changed files are uploaded.

## 3. Optional: a free fixed name with HTTPS

Point a free DuckDNS name (<https://www.duckdns.org>, for example `minifold.duckdns.org`) at the public IP, then run:

```sh
MINIFOLD_DOMAIN=minifold.duckdns.org MINIFOLD_HTTPS=1 bash deploy/oracle/deploy.sh <public-ip>
```

Caddy then fetches a Let's Encrypt certificate automatically.

#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu 22.04/24.04 server for StockSense (run as root or with sudo).
#   sudo bash server_setup.sh [domain] [dashboard-user]
# Without a domain it uses <public-ip>.sslip.io, which still gets a real HTTPS certificate.
set -euo pipefail
APP=/opt/stocksense
DOMAIN_ARG="${1:-}"
USER_ARG="${2:-stocksense}"

if ! command -v docker >/dev/null; then
  apt-get update -y && apt-get install -y ca-certificates curl ufw openssl
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
    > /etc/apt/sources.list.d/docker.list
  apt-get update -y && apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
fi
# Oracle Cloud Ubuntu images ship iptables rules that REJECT everything except SSH; open 80/443 there too.
if [ -f /etc/iptables/rules.v4 ]; then
  for port in 80 443; do
    iptables -C INPUT -p tcp --dport $port -j ACCEPT 2>/dev/null || iptables -I INPUT 6 -m state --state NEW -p tcp --dport $port -j ACCEPT
  done
  command -v netfilter-persistent >/dev/null && netfilter-persistent save >/dev/null
else
  ufw allow OpenSSH >/dev/null && ufw allow 80/tcp >/dev/null && ufw allow 443/tcp >/dev/null && ufw --force enable >/dev/null
fi
# Small servers: add 2 GB swap so model training never runs out of memory
if [ ! -f /swapfile ] && [ "$(free -m | awk '/Mem:/{print $2}')" -lt 4000 ]; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile && echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi
timedatectl set-timezone Asia/Kolkata || true
mkdir -p "$APP"

ENV="$APP/deploy/.env.prod"
if [ ! -f "$ENV" ]; then
  mkdir -p "$APP/deploy"
  IP=$(curl -fsS https://api.ipify.org || hostname -I | awk '{print $1}')
  DOMAIN="${DOMAIN_ARG:-${IP//./-}.sslip.io}"
  DASH_PASS=$(openssl rand -base64 18 | tr -d '/+=' | cut -c1-20)
  HASH=$(docker run --rm caddy:2.8 caddy hash-password --plaintext "$DASH_PASS")
  cat > "$ENV" <<ENVEOF
DOMAIN=$DOMAIN
POSTGRES_PASSWORD=$(openssl rand -hex 24)
BASIC_AUTH_USER=$USER_ARG
BASIC_AUTH_HASH=$HASH
API_KEY=$(openssl rand -hex 20)
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
ENVEOF
  chmod 600 "$ENV"
  printf '%s\n' "$DASH_PASS" > "$APP/deploy/.dashboard_password" && chmod 600 "$APP/deploy/.dashboard_password"
  echo "Created $ENV for https://$DOMAIN (user: $USER_ARG). Password saved in $APP/deploy/.dashboard_password"
fi
echo "Server ready."

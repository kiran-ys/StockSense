#!/usr/bin/env bash
# Deploy StockSense from this Mac to a server, with all current data.
#   deploy/deploy.sh user@server-ip [domain]
# First run: installs Docker, firewall and secrets on the server, uploads code + data, starts everything,
# and copies this Mac's database (prices, frozen signals, paper record, models) into the server's PostgreSQL.
# Later runs: upload new code and restart (data on the server is kept; pass COPY_DATA=1 to re-copy).
# Use a specific key with:  SSH_KEY=~/.ssh/stocksense_oracle deploy/deploy.sh ubuntu@IP
set -euo pipefail
SSH_OPTS=(-o StrictHostKeyChecking=accept-new ${SSH_KEY:+-i "$SSH_KEY"})
HOST="${1:?usage: deploy/deploy.sh user@server-ip [domain]}"
DOMAIN="${2:-}"
cd "$(dirname "$0")/.."
APP=/opt/stocksense
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

echo "→ Packaging code (git HEAD) and data"
.venv/bin/python -c "from src.utils.db import checkpoint; checkpoint()"
git archive --format=tar HEAD -o "$STAGE/code.tar"
tar -czf "$STAGE/data.tgz" models reports data/processed data/db/stocksense.db
scp -q "${SSH_OPTS[@]}" "$STAGE/code.tar" "$STAGE/data.tgz" deploy/server_setup.sh "$HOST:/tmp/"

echo "→ Server setup + start"
ssh "${SSH_OPTS[@]}" "$HOST" "sudo bash -s" <<REMOTE
set -euo pipefail
mkdir -p $APP && tar -xf /tmp/code.tar -C $APP
bash /tmp/server_setup.sh "$DOMAIN"
cd $APP/deploy
FIRST=0; docker compose -f docker-compose.prod.yml --env-file .env.prod ps -q db | grep -q . || FIRST=1
docker compose -f docker-compose.prod.yml --env-file .env.prod build -q
docker compose -f docker-compose.prod.yml --env-file .env.prod up -d db migrate
docker compose -f docker-compose.prod.yml --env-file .env.prod wait migrate >/dev/null 2>&1 || sleep 20
if [ "\$FIRST" = 1 ] || [ "${COPY_DATA:-0}" = 1 ]; then
  echo "→ Copying data into the server database and volumes"
  rm -rf /tmp/ss_import && mkdir -p /tmp/ss_import && tar -xzf /tmp/data.tgz -C /tmp/ss_import
  docker compose -f docker-compose.prod.yml --env-file .env.prod run --rm -v /tmp/ss_import:/import --user root worker \
    sh -c 'cp -r /import/models/. /app/models/ && cp -r /import/reports/. /app/reports/ && mkdir -p /app/data/processed \
           && cp -r /import/data/processed/. /app/data/processed/ && chown -R stocksense /app/models /app/reports /app/data \
           && python -m scripts.copy_db --source sqlite:////import/data/db/stocksense.db --force'
  rm -rf /tmp/ss_import
fi
docker compose -f docker-compose.prod.yml --env-file .env.prod up -d
rm -f /tmp/code.tar /tmp/data.tgz /tmp/server_setup.sh
. ./.env.prod; echo; echo "StockSense is live: https://\$DOMAIN   (user: \$BASIC_AUTH_USER)"
echo "Password: sudo cat $APP/deploy/.dashboard_password"
REMOTE
echo
echo "Done. The server now runs the daily update (18:45 IST) and watchdog (21:30 IST)."
echo "To avoid two systems scraping the same data, stop the Mac's own schedule:"
echo "  launchctl bootout gui/\$(id -u)/com.stocksense.daily; launchctl bootout gui/\$(id -u)/com.stocksense.watchdog"

#!/bin/bash
# Build and start Stock-Valuation. Run this ON THE SERVER, after updating the code:
#     cd /opt/stock-valuation && ./scripts/deploy-aws.sh
# Safe to run repeatedly. Does not touch the other apps or nginx.
set -euo pipefail
cd "$(dirname "$0")/.."

COMPOSE="docker compose -f docker-compose.aws.yml"

# Shared with nginx and every other app on this server.
docker network inspect apps >/dev/null 2>&1 || docker network create apps >/dev/null

$COMPOSE build
# --wait fails if the container does not become healthy.
if ! $COMPOSE up -d --wait --wait-timeout 90; then
    $COMPOSE logs --tail=50
    echo "✗ Stock-Valuation did not become healthy" >&2
    exit 1
fi
echo "Stock-Valuation is running"

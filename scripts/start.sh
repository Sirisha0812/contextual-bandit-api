#!/usr/bin/env bash
# start.sh — Full startup sequence for the Contextual Bandit API
# Usage: bash scripts/start.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; }

# ── Pre-flight checks ──────────────────────────────────────────────────────────

if ! command -v docker &> /dev/null; then
    error "Docker is not installed. Install Docker Desktop for Mac: https://docs.docker.com/desktop/install/mac-install/"
    exit 1
fi

if ! docker info &> /dev/null 2>&1; then
    error "Docker daemon is not running. Start Docker Desktop first."
    exit 1
fi

# ── Create .env if missing ─────────────────────────────────────────────────────

if [ ! -f .env ]; then
    info "Creating .env from .env.example..."
    cp .env.example .env
    info ".env created"
else
    info ".env already exists, skipping copy"
fi

# ── Build and start containers ─────────────────────────────────────────────────

info "Building and starting containers..."
docker compose up --build -d

info "Waiting for services to be healthy..."
RETRIES=30
until docker compose exec -T postgres pg_isready -U bandit -d bandit_recommendations > /dev/null 2>&1; do
    RETRIES=$((RETRIES - 1))
    if [ "$RETRIES" -le 0 ]; then
        error "PostgreSQL failed to start"
        docker compose logs postgres
        exit 1
    fi
    sleep 1
done
info "PostgreSQL is ready"

until docker compose exec -T redis redis-cli ping 2>/dev/null | grep -q PONG; do
    RETRIES=$((RETRIES - 1))
    if [ "$RETRIES" -le 0 ]; then
        error "Redis failed to start"
        docker compose logs redis
        exit 1
    fi
    sleep 1
done
info "Redis is ready"

# Wait for the FastAPI app to respond
RETRIES=30
until curl -sf http://localhost:8000/api/v1/health > /dev/null 2>&1; do
    RETRIES=$((RETRIES - 1))
    if [ "$RETRIES" -le 0 ]; then
        error "FastAPI app failed to start"
        docker compose logs app
        exit 1
    fi
    sleep 2
done
info "FastAPI app is ready"

# ── Bootstrap data ─────────────────────────────────────────────────────────────

info "Bootstrapping synthetic data (1,000 products, 100 users, 10,000 interactions)..."
docker compose exec -T app python -m scripts.bootstrap_data

# ── Verify ─────────────────────────────────────────────────────────────────────

echo ""
info "============================================"
info "  Contextual Bandit API is running!"
info "============================================"
echo ""
echo "  API:         http://localhost:8000"
echo "  Swagger UI:  http://localhost:8000/docs"
echo "  ReDoc:       http://localhost:8000/redoc"
echo "  Health:      http://localhost:8000/api/v1/health"
echo ""
echo "  Try it:"
echo "    curl -X POST http://localhost:8000/api/v1/recommend \\"
echo "      -H 'Content-Type: application/json' \\"
echo "      -d '{\"context\": {\"user_id\": \"user_0042\", \"age\": 28, \"device\": \"mobile\"}, \"num_recommendations\": 3}'"
echo ""
echo "  Stop:  docker compose down"
echo "  Logs:  docker compose logs -f app"
echo ""

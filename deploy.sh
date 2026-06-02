#!/bin/bash
set -e

echo "🚀 Deploying Competitor Insight API..."

cd "$(dirname "$0")"

# Pull latest code
echo "⬇️  Pulling latest code..."
git pull origin main

# Build and restart containers
echo "🐳 Building and restarting containers..."
docker compose -f docker-compose.prod.yml down
docker compose -f docker-compose.prod.yml up --build -d

# Cleanup old images
echo "🧹 Cleaning up old images..."
docker image prune -f

echo "✅ Deployment complete!"
echo "   API: http://<your-lightsail-ip>/"
echo "   Docs: http://<your-lightsail-ip>/docs"

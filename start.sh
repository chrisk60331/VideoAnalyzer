#!/bin/bash
set -e

cd "$(dirname "$0")"

echo "=== VideoAnalyzer ==="
echo ""

# Check prerequisites
if ! command -v uv &> /dev/null; then
    echo "Error: uv is not installed. Install: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

if ! command -v ffmpeg &> /dev/null; then
    echo "Error: ffmpeg is not installed. Install: brew install ffmpeg"
    exit 1
fi

# Check model file
if [ ! -f "models/yolo26n.pt" ]; then
    echo "Error: Model file not found at models/yolo26n.pt"
    exit 1
fi

# Check .env
if [ ! -f ".env" ]; then
    echo "Warning: .env not found. Creating from .env.example..."
    if [ -f ".env.example" ]; then
        cp .env.example .env
        echo "Please edit .env with your BACKBOARD_API_KEY before running again."
        exit 1
    else
        cat > .env << EOF
BACKBOARD_API_KEY=your_api_key_here
WHISPER_MODEL=base
FLASK_PORT=5050
EOF
        echo "Created .env — please set your BACKBOARD_API_KEY."
        exit 1
    fi
fi

source .env 2>/dev/null || true

if [ -z "$BACKBOARD_API_KEY" ] || [ "$BACKBOARD_API_KEY" = "your_api_key_here" ]; then
    echo "Error: BACKBOARD_API_KEY not set in .env"
    exit 1
fi

# Kill any existing instance
lsof -ti:${FLASK_PORT:-5050} 2>/dev/null | xargs kill -9 2>/dev/null || true

# Clear temp processing files
rm -rf tmp/*
mkdir -p tmp

# Sync dependencies
echo "Syncing dependencies..."
uv sync --quiet 2>/dev/null || uv sync

echo ""
echo "Starting on http://localhost:${FLASK_PORT:-5050}"
echo "Press Ctrl+C to stop"
echo ""

uv run python -m src.app

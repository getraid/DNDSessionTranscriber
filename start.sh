#!/bin/bash
# ─── D&D Session Transcriber – Quick Start (Linux/Mac) ───
set -e

echo "========================================"
echo " D&D Session Transcriber - Starting..."
echo "========================================"

# Check ffmpeg
if ! command -v ffmpeg &> /dev/null; then
    echo "ERROR: ffmpeg not found! Install it first."
    exit 1
fi

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python3 not found!"
    exit 1
fi

# Setup backend venv if needed
if [ ! -d "backend/venv" ]; then
    echo "Creating Python virtual environment..."
    cd backend
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    cd ..
else
    source backend/venv/bin/activate
fi

# Build frontend if needed
if [ ! -d "frontend/dist" ]; then
    echo "Building frontend..."
    cd frontend
    npm install
    npm run build
    cd ..
fi

# Start backend
echo "Starting server at http://localhost:8000 ..."
cd backend
python main.py

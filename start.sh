#!/bin/bash
# Vedra AI V6.2 - Linux/macOS Startup Script
# Usage: ./start.sh [--direct] [--port PORT]
echo "🚀 Vedra AI V6.2 starting..."
pip install -r requirements.txt -q
python start.py "$@"

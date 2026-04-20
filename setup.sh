#!/bin/bash
set -e

echo "=== AutoTabSwitcher Setup ==="
echo ""

echo "[1/2] Installing system dependencies (wmctrl, xdotool, x11-utils)..."
sudo apt-get install -y -qq wmctrl xdotool x11-utils

echo "[2/2] Installing Python dependencies..."
python3 -m pip install -r requirements.txt

echo ""
echo "Setup complete! Next steps:"
echo "  1. python main.py --calibrate   (look at each monitor to calibrate)"
echo "  2. python main.py               (start auto-switching)"

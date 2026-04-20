# AutoTabSwitcher

Automatic monitor focus switching based on gaze direction. Uses your front-facing camera to track where you're looking and activates the window on that monitor.

## Project Structure

```
AutoTabSwitcher/
├── main.py                  # Entry point (calibrate + run)
├── setup.sh                 # Installs system + Python deps
├── requirements.txt         # mediapipe, opencv, numpy
├── config/                  # Created at runtime for calibration data
└── src/
    ├── gaze_estimator.py    # MediaPipe Face Mesh + solvePnP head pose + iris tracking
    ├── monitor_detector.py  # Parses xrandr for monitor layout
    ├── calibration.py       # Stores gaze-to-monitor mapping, nearest-neighbor with dead zone
    ├── focus_switcher.py    # wmctrl/xprop window activation with dwell-time gating
    └── config.py            # Settings management
```

## How It Works

1. **Gaze Estimation** — MediaPipe Face Mesh (468 landmarks + iris) feeds `solvePnP` for head yaw/pitch, refined by iris position within the eye opening.
2. **Multi-User Handling** — Largest bounding box (closest to camera) is selected as the primary user; others are ignored.
3. **Calibration** — User looks at each monitor center and presses SPACE; 30 samples are averaged per monitor and saved to `config/calibration.json`.
4. **Gaze Mapping** — Nearest-neighbor match against calibration points; if distance exceeds the threshold (default 15 degrees), it's treated as a dead zone (no switch).
5. **Focus Switching** — After dwell time (default 500ms), `wmctrl` activates the topmost window on the target monitor (stacking order from `xprop`).

## Getting Started

```bash
# 1. Install dependencies
bash setup.sh

# 2. Calibrate (look at each monitor center and press SPACE)
python3 main.py --calibrate

# 3. Run the switcher
python3 main.py
```

## CLI Options

| Flag | Description |
|------|-------------|
| `--calibrate` | Run calibration procedure |
| `--camera N` | Camera device index (default: 0) |
| `--dwell N` | Dwell time in milliseconds (default: 500) |
| `--no-preview` | Disable camera preview window |
| `--dead-zone N` | Dead-zone threshold in degrees (default: 15) |

## Runtime Keys

- `q` / `ESC` — Quit
- `p` — Toggle camera preview

## Requirements

- Linux with X11 (Wayland has limited support)
- Python 3.8+
- System packages: `wmctrl`, `xdotool`, `x11-utils`
- A front-facing camera

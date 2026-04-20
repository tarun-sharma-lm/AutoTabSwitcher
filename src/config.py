import json
import os

CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config"
)
CALIBRATION_FILE = os.path.join(CONFIG_DIR, "calibration.json")
SETTINGS_FILE = os.path.join(CONFIG_DIR, "settings.json")

DEFAULTS = {
    "camera_index": 0,
    "dwell_time_ms": 500,
    "dead_zone_threshold": 15.0,
    "show_preview": True,
    "iris_weight": 0.3,
}


def load_settings():
    settings = DEFAULTS.copy()
    if os.path.exists(SETTINGS_FILE):
        with open(SETTINGS_FILE) as f:
            settings.update(json.load(f))
    return settings


def save_settings(settings):
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(SETTINGS_FILE, "w") as f:
        json.dump(settings, f, indent=2)

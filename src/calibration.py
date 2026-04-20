import json
import os

import numpy as np

from .config import CALIBRATION_FILE, CONFIG_DIR


class CalibrationData:
    """Stores per-monitor gaze calibration and maps live gaze to monitors."""

    def __init__(self):
        self.monitor_gaze_map = {}  # monitor_name -> (yaw, pitch)
        self.dead_zone_threshold = 15.0  # degrees

    def add_point(self, monitor_name, yaw, pitch):
        self.monitor_gaze_map[monitor_name] = (float(yaw), float(pitch))

    def save(self):
        os.makedirs(CONFIG_DIR, exist_ok=True)
        data = {
            "monitors": {
                name: {"yaw": y, "pitch": p}
                for name, (y, p) in self.monitor_gaze_map.items()
            },
            "dead_zone_threshold": self.dead_zone_threshold,
        }
        with open(CALIBRATION_FILE, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls):
        if not os.path.exists(CALIBRATION_FILE):
            return None
        with open(CALIBRATION_FILE) as f:
            data = json.load(f)
        cal = cls()
        cal.dead_zone_threshold = data.get("dead_zone_threshold", 15.0)
        for name, angles in data.get("monitors", {}).items():
            cal.monitor_gaze_map[name] = (angles["yaw"], angles["pitch"])
        return cal

    def map_gaze_to_monitor(self, yaw, pitch):
        """Return the monitor name closest to the given gaze, or None if in dead zone."""
        if not self.monitor_gaze_map:
            return None

        best_name = None
        best_dist = float("inf")

        for name, (cy, cp) in self.monitor_gaze_map.items():
            d = np.hypot(yaw - cy, pitch - cp)
            if d < best_dist:
                best_dist = d
                best_name = name

        if best_dist > self.dead_zone_threshold:
            return None

        return best_name

import re
import subprocess
import time


class FocusSwitcher:
    """Switches window focus and cursor to the target monitor.

    Remembers the last active window per monitor so switching back
    restores the window you were actually using.
    """

    def __init__(self, monitors, dwell_time_ms=500):
        self._monitors = {m.name: m for m in monitors}
        self._dwell_ms = dwell_time_ms
        self._gaze_target = None
        self._gaze_start = None
        self._active_monitor = None
        self._last_window_per_monitor = {}

    def update(self, target_monitor_name):
        if target_monitor_name is None:
            self._gaze_target = None
            self._gaze_start = None
            return None

        now = time.monotonic()

        if target_monitor_name != self._gaze_target:
            self._gaze_target = target_monitor_name
            self._gaze_start = now
            return None

        elapsed = (now - self._gaze_start) * 1000
        if elapsed >= self._dwell_ms and target_monitor_name != self._active_monitor:
            self._save_current_window()
            if self._switch_to_monitor(target_monitor_name):
                self._active_monitor = target_monitor_name
                return target_monitor_name

        return None

    def reset(self):
        self._gaze_target = None
        self._gaze_start = None
        self._active_monitor = None

    def _get_active_window_id(self):
        try:
            r = subprocess.run(
                ["xdotool", "getactivewindow"],
                capture_output=True, text=True, timeout=2,
            )
            if r.returncode == 0:
                return int(r.stdout.strip())
        except Exception:
            pass
        return None

    def _save_current_window(self):
        if not self._active_monitor:
            return
        wid = self._get_active_window_id()
        if wid:
            self._last_window_per_monitor[self._active_monitor] = wid
            print(f"    [saved] {self._active_monitor} -> window {hex(wid)}")

    def _move_cursor_to_monitor(self, monitor):
        cx, cy = monitor.center
        try:
            subprocess.run(
                ["xdotool", "mousemove", str(cx), str(cy)],
                capture_output=True, text=True, timeout=2,
            )
        except Exception:
            pass

    def _switch_to_monitor(self, monitor_name):
        monitor = self._monitors.get(monitor_name)
        if not monitor:
            return False

        self._move_cursor_to_monitor(monitor)

        saved = self._last_window_per_monitor.get(monitor_name)
        if saved and self._activate_by_id(saved):
            print(f"    [restore] {monitor_name} -> saved window {hex(saved)}")
            return True

        wid = self._find_best_window(monitor)
        if wid:
            self._last_window_per_monitor[monitor_name] = int(wid, 16)
            self._activate_by_id(int(wid, 16))
            print(f"    [fallback] {monitor_name} -> window {wid}")
            return True

        print(f"    [none] no window found on {monitor_name}")
        return False

    def _activate_by_id(self, wid_int):
        try:
            r = subprocess.run(
                ["xdotool", "windowactivate", str(wid_int)],
                capture_output=True, text=True, timeout=2,
            )
            return r.returncode == 0
        except Exception:
            return False

    def _find_best_window(self, monitor):
        result = subprocess.run(
            ["wmctrl", "-l", "-G"],
            capture_output=True, text=True, timeout=2,
        )
        if result.returncode != 0:
            return None

        stacking = self._stacking_order()
        candidates = {}

        for line in result.stdout.strip().split("\n"):
            parts = line.split(None, 7)
            if len(parts) < 7:
                continue
            wid_str = parts[0]
            wx, wy = int(parts[2]), int(parts[3])
            ww, wh = int(parts[4]), int(parts[5])
            if ww <= 0 or wh <= 0:
                continue
            if self._window_on_monitor(wx, wy, ww, wh, monitor):
                try:
                    candidates[int(wid_str, 16)] = wid_str
                except ValueError:
                    continue

        if not candidates:
            return None

        if stacking:
            for sid in reversed(stacking):
                if sid in candidates:
                    return candidates[sid]

        return list(candidates.values())[-1]

    @staticmethod
    def _window_on_monitor(wx, wy, ww, wh, monitor):
        overlap_x = max(0, min(wx + ww, monitor.x + monitor.width) - max(wx, monitor.x))
        overlap_y = max(0, min(wy + wh, monitor.y + monitor.height) - max(wy, monitor.y))
        overlap_area = overlap_x * overlap_y
        window_area = ww * wh
        if window_area <= 0:
            return False
        return overlap_area / window_area > 0.5

    @staticmethod
    def _stacking_order():
        try:
            result = subprocess.run(
                ["xprop", "-root", "_NET_CLIENT_LIST_STACKING"],
                capture_output=True, text=True, timeout=2,
            )
            if result.returncode == 0:
                ids = re.findall(r"0x[0-9a-fA-F]+", result.stdout)
                return [int(x, 16) for x in ids]
        except Exception:
            pass
        return []

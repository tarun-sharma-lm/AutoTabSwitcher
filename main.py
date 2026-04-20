#!/usr/bin/env python3
"""AutoTabSwitcher — automatic monitor focus switching based on gaze direction."""

import argparse
import os
import shutil
import sys
import time

import cv2
import numpy as np

from src.calibration import CalibrationData
from src.config import load_settings
from src.focus_switcher import FocusSwitcher
from src.gaze_estimator import GazeEstimator
from src.monitor_detector import get_monitors


def check_dependencies():
    missing = [t for t in ("xrandr", "wmctrl", "xdotool", "xprop") if not shutil.which(t)]
    if missing:
        print(f"Missing required tools: {', '.join(missing)}")
        print("Install with:  sudo apt-get install x11-utils wmctrl xdotool")
        return False
    session = os.environ.get("XDG_SESSION_TYPE", "").lower()
    if session == "wayland":
        print("WARNING: Wayland session detected. Window switching requires X11.")
        print("Run under Xorg, or use XWayland for partial support.\n")
    return True


def select_primary_face(faces):
    if not faces:
        return None
    return max(faces, key=lambda f: f["bbox_area"])


def draw_overlay(frame, faces, primary, target_monitor, monitors):
    for face in faces:
        x, y, w, h = face["bbox"]
        is_primary = face is primary
        color = (0, 255, 0) if is_primary else (100, 100, 100)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        if is_primary:
            cv2.putText(
                frame,
                f"Yaw:{face['yaw']:.1f}  Pitch:{face['pitch']:.1f}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

    label = f"-> {target_monitor}" if target_monitor else "dead zone"
    color = (0, 255, 255) if target_monitor else (0, 0, 255)
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    y_off = 60
    for m in monitors:
        cv2.putText(
            frame,
            f"{m.name} {m.width}x{m.height}+{m.x}+{m.y}",
            (10, y_off),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (180, 180, 180),
            1,
        )
        y_off += 18


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def run_calibration(settings):
    print("\n=== AutoTabSwitcher — Calibration ===\n")

    monitors = get_monitors()
    print(f"Detected {len(monitors)} monitor(s):")
    for m in monitors:
        tag = " (primary)" if m.is_primary else ""
        print(f"  {m.name}: {m.width}x{m.height} at +{m.x}+{m.y}{tag}")

    cap = cv2.VideoCapture(settings["camera_index"])
    if not cap.isOpened():
        sys.exit("Error: cannot open camera.")

    gaze = GazeEstimator(max_faces=1, iris_weight=settings["iris_weight"])
    cal = CalibrationData()
    cal.dead_zone_threshold = settings["dead_zone_threshold"]

    print("\nInstructions:")
    print("  For each monitor, look at its CENTER and press SPACE.")
    print("  Hold still while samples are collected (~1 s).")
    print("  Press ESC to skip a monitor.\n")

    num_samples = 30

    for idx, monitor in enumerate(monitors):
        print(
            f"[{idx + 1}/{len(monitors)}] Look at the center of '{monitor.name}' "
            f"then press SPACE..."
        )

        collecting = False
        samples_yaw, samples_pitch = [], []

        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            display, faces = gaze.process_frame(frame)
            primary = select_primary_face(faces)

            if primary:
                x, y, w, h = primary["bbox"]
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
                info = f"Yaw:{primary['yaw']:.1f}  Pitch:{primary['pitch']:.1f}"
                cv2.putText(
                    display, info, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
                )

            status = f"Monitor {idx + 1}/{len(monitors)}: {monitor.name}"
            cv2.putText(
                display, status, (10, display.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
            )

            if collecting and primary:
                samples_yaw.append(primary["yaw"])
                samples_pitch.append(primary["pitch"])
                progress = f"Collecting... {len(samples_yaw)}/{num_samples}"
                cv2.putText(
                    display, progress, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
                )
                if len(samples_yaw) >= num_samples:
                    avg_yaw = float(np.mean(samples_yaw))
                    avg_pitch = float(np.mean(samples_pitch))
                    cal.add_point(monitor.name, avg_yaw, avg_pitch)
                    print(f"  -> calibrated  yaw={avg_yaw:.2f}  pitch={avg_pitch:.2f}")
                    break

            cv2.imshow("Calibration", display)
            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC
                print("  -> skipped")
                break
            if key == 32 and not collecting:  # SPACE
                if primary:
                    collecting = True
                    samples_yaw.clear()
                    samples_pitch.clear()
                else:
                    print("  (no face detected — make sure you're visible)")

    cap.release()
    cv2.destroyAllWindows()
    gaze.close()

    if cal.monitor_gaze_map:
        cal.save()
        print(f"\nCalibration saved ({len(cal.monitor_gaze_map)} monitor(s)).")
        return True

    print("\nNo monitors calibrated.")
    return False


# ---------------------------------------------------------------------------
# Main switcher loop
# ---------------------------------------------------------------------------

def run_switcher(settings):
    print("\n=== AutoTabSwitcher ===\n")

    monitors = get_monitors()
    print(f"Monitors ({len(monitors)}):")
    for m in monitors:
        print(f"  {m.name}: {m.width}x{m.height}+{m.x}+{m.y}")

    cal = CalibrationData.load()
    if cal is None:
        sys.exit("No calibration found. Run:  python main.py --calibrate")

    current_names = {m.name for m in monitors}
    cal_names = set(cal.monitor_gaze_map.keys())
    missing = cal_names - current_names
    if missing:
        print(f"\nWarning: calibrated monitors no longer connected: {missing}")
    valid = cal_names & current_names
    if not valid:
        sys.exit("None of the calibrated monitors are connected. Re-calibrate.")

    print(f"Calibration loaded for: {', '.join(sorted(valid))}")

    cap = cv2.VideoCapture(settings["camera_index"])
    if not cap.isOpened():
        sys.exit("Error: cannot open camera.")

    gaze = GazeEstimator(max_faces=5, iris_weight=settings["iris_weight"])
    switcher = FocusSwitcher(monitors, dwell_time_ms=settings["dwell_time_ms"])
    show_preview = settings["show_preview"]

    print(
        f"\nRunning  (preview={'on' if show_preview else 'off'}, "
        f"dwell={settings['dwell_time_ms']}ms)"
    )
    print("Keys: q/ESC = quit, p = toggle preview\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            display, faces = gaze.process_frame(frame)
            primary = select_primary_face(faces)

            target = None
            if primary:
                target = cal.map_gaze_to_monitor(primary["yaw"], primary["pitch"])

            switched = switcher.update(target)
            if switched:
                print(f"  -> focus: {switched}")

            if show_preview:
                draw_overlay(display, faces, primary, target, monitors)
                cv2.imshow("AutoTabSwitcher", display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("p"):
                show_preview = not show_preview
                if not show_preview:
                    cv2.destroyAllWindows()

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        gaze.close()
        print("\nStopped.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="AutoTabSwitcher — gaze-based monitor focus switching"
    )
    ap.add_argument("--calibrate", action="store_true", help="run calibration")
    ap.add_argument("--camera", type=int, help="camera device index (default 0)")
    ap.add_argument("--dwell", type=int, help="dwell time in ms (default 500)")
    ap.add_argument("--no-preview", action="store_true", help="disable camera preview")
    ap.add_argument(
        "--dead-zone", type=float, help="dead-zone threshold in degrees (default 15)"
    )
    args = ap.parse_args()

    if not check_dependencies():
        sys.exit(1)

    settings = load_settings()
    if args.camera is not None:
        settings["camera_index"] = args.camera
    if args.dwell is not None:
        settings["dwell_time_ms"] = args.dwell
    if args.no_preview:
        settings["show_preview"] = False
    if args.dead_zone is not None:
        settings["dead_zone_threshold"] = args.dead_zone

    if args.calibrate:
        run_calibration(settings)
    else:
        run_switcher(settings)


if __name__ == "__main__":
    main()

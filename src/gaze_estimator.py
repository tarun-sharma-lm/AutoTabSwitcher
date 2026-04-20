import os
import urllib.request

import cv2
import numpy as np
import mediapipe as mp

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "face_landmarker.task")


def _ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"Downloading face landmarker model to {MODEL_PATH} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Download complete.")


class GazeEstimator:
    """Estimates gaze direction using MediaPipe FaceLandmarker with iris tracking.

    Combines head pose (via solvePnP) with iris position for accurate gaze.
    Supports mirrored (selfie) mode for natural camera preview.
    """

    _MODEL_POINTS = np.array(
        [
            (0.0, 0.0, 0.0),
            (0.0, -330.0, -65.0),
            (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0),
            (-150.0, -150.0, -125.0),
            (150.0, -150.0, -125.0),
        ],
        dtype=np.float64,
    )

    _POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]

    _LEFT_IRIS = 473
    _RIGHT_IRIS = 468
    _LEFT_EYE_CORNERS = (362, 263)
    _RIGHT_EYE_CORNERS = (33, 133)
    _LEFT_EYE_UPPER = 386
    _LEFT_EYE_LOWER = 374
    _RIGHT_EYE_UPPER = 159
    _RIGHT_EYE_LOWER = 145

    def __init__(self, max_faces=5, iris_weight=0.3, mirror=True):
        _ensure_model()
        self._iris_weight = iris_weight
        self._mirror = mirror

        base_options = mp.tasks.BaseOptions(model_asset_path=MODEL_PATH)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=max_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_facial_transformation_matrixes=False,
            output_face_blendshapes=False,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._frame_ts = 0

        if mirror:
            self._model_points = self._MODEL_POINTS.copy()
            self._model_points[:, 0] *= -1
        else:
            self._model_points = self._MODEL_POINTS

    def process_frame(self, frame):
        """Process a BGR frame.

        Returns (display_frame, faces) where display_frame is the
        (possibly mirrored) frame suitable for preview, and faces is
        a list of dicts with keys: bbox, bbox_area, yaw, pitch,
        head_yaw, head_pitch, iris_yaw, iris_pitch.
        """
        if self._mirror:
            frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._frame_ts += 33  # ~30 fps increment in ms
        result = self._landmarker.detect_for_video(mp_image, self._frame_ts)

        if not result.face_landmarks:
            return frame, []

        faces = []
        for face_lms in result.face_landmarks:
            head_yaw, head_pitch = self._head_pose(face_lms, w, h)
            iris_yaw, iris_pitch = self._iris_gaze(face_lms, w, h)

            yaw = head_yaw + self._iris_weight * iris_yaw
            pitch = head_pitch + self._iris_weight * iris_pitch
            bbox = self._face_bbox(face_lms, w, h)

            faces.append(
                {
                    "bbox": bbox,
                    "bbox_area": bbox[2] * bbox[3],
                    "yaw": yaw,
                    "pitch": pitch,
                    "head_yaw": head_yaw,
                    "head_pitch": head_pitch,
                    "iris_yaw": iris_yaw,
                    "iris_pitch": iris_pitch,
                }
            )

        return frame, faces

    def _head_pose(self, landmarks, w, h):
        image_points = np.array(
            [(landmarks[i].x * w, landmarks[i].y * h) for i in self._POSE_LANDMARKS],
            dtype=np.float64,
        )

        focal_length = w
        center = (w / 2.0, h / 2.0)
        camera_matrix = np.array(
            [
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1))

        ok, rvec, tvec = cv2.solvePnP(
            self._model_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return 0.0, 0.0

        forward = np.array([(0.0, 0.0, 1000.0)], dtype=np.float64)
        projected, _ = cv2.projectPoints(
            forward, rvec, tvec, camera_matrix, dist_coeffs
        )
        p = projected[0][0]

        nose_tip = image_points[0]
        dx = p[0] - nose_tip[0]
        dy = p[1] - nose_tip[1]

        yaw = np.degrees(np.arctan2(dx, focal_length))
        pitch = np.degrees(np.arctan2(dy, focal_length))

        return float(yaw), float(pitch)

    def _iris_gaze(self, landmarks, w, h):
        def ratio(iris_idx, ca, cb, upper, lower):
            ix = landmarks[iris_idx].x * w
            iy = landmarks[iris_idx].y * h
            ax = landmarks[ca].x * w
            bx = landmarks[cb].x * w
            uy = landmarks[upper].y * h
            ly = landmarks[lower].y * h

            eye_w = abs(bx - ax)
            eye_h = abs(ly - uy)
            mid_x = (ax + bx) / 2.0
            mid_y = (uy + ly) / 2.0

            rx = (ix - mid_x) / max(eye_w, 1.0)
            ry = (iy - mid_y) / max(eye_h, 1.0)
            return rx, ry

        lx, ly = ratio(
            self._LEFT_IRIS,
            *self._LEFT_EYE_CORNERS,
            self._LEFT_EYE_UPPER,
            self._LEFT_EYE_LOWER,
        )
        rx, ry = ratio(
            self._RIGHT_IRIS,
            *self._RIGHT_EYE_CORNERS,
            self._RIGHT_EYE_UPPER,
            self._RIGHT_EYE_LOWER,
        )

        avg_x = (lx + rx) / 2.0
        avg_y = (ly + ry) / 2.0
        return float(avg_x * 60.0), float(avg_y * 40.0)

    def _face_bbox(self, landmarks, w, h):
        xs = [lm.x * w for lm in landmarks]
        ys = [lm.y * h for lm in landmarks]
        x0, x1 = int(min(xs)), int(max(xs))
        y0, y1 = int(min(ys)), int(max(ys))
        return (x0, y0, x1 - x0, y1 - y0)

    def close(self):
        self._landmarker.close()

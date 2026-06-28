"""
Vedra AI V6.1 - Core Engine (v6_1_vector.py)
Updated: GPS location tracking, 500m attendance radius, best sample storage,
         graceful model loading (ignores missing model files), thread-safe DB
"""

import csv
import logging
import math
import os
import threading
import time
from datetime import datetime, timedelta

import cv2
import numpy as np

logger = logging.getLogger("VedraV6.1.Vector")

# Try importing TensorFlow Lite — skip gracefully if not installed
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    logger.warning("TensorFlow not available — AI features disabled")
    TF_AVAILABLE = False

# ─── Model paths (override via env vars for portability) ──────────────────────
DETECTION_MODEL_PATH = os.environ.get(
    "VEDRA_DETECTION_MODEL",
    r"C:\Users\gamet\Downloads\face-detection-tflite-0.6.0\face-detection-tflite-0.6.0\fdlite\data\face_detection_full_range.tflite"
)
LANDMARK_MODEL_PATH = os.environ.get(
    "VEDRA_LANDMARK_MODEL",
    r"C:\Users\gamet\Downloads\face-detection-tflite-0.6.0\face-detection-tflite-0.6.0\fdlite\data\face_landmark.tflite"
)
IRIS_MODEL_PATH = os.environ.get(
    "VEDRA_IRIS_MODEL",
    r"C:\Users\gamet\Downloads\face-detection-tflite-0.6.0\face-detection-tflite-0.6.0\fdlite\data\iris_landmark.tflite"
)
MOBILEFACENET_INT8_PATH = os.environ.get(
    "VEDRA_MFN_INT8",
    r"C:\Users\gamet\Downloads\Desktop Files\AI_ML model file\MobileFaceNet.tflite"
)
MOBILEFACENET_FLOAT32_PATH = os.environ.get(
    "VEDRA_MFN_FLOAT32",
    r"C:\Users\gamet\Downloads\Desktop Files\AI_ML model file\mobilefacenet_float32.tflite"
)

# ─── Data paths ───────────────────────────────────────────────────────────────
EMBEDDINGS_FILE   = "face_embeddings_v6.npz"
ATTENDANCE_CSV    = "attendance_v6.csv"
USER_ATTENDANCE_DIR = "csv"
USER_DATA_CSV     = "user_data_v6.csv"
ALL_DATA_CSV      = "all_data_v6.csv"
FACE_SAMPLES_DIR  = "face_samples"

# ─── Detection / recognition constants ───────────────────────────────────────
DET_SCORE           = 0.78
NMS_THRESHOLD       = 0.30
MIN_FACE_SIZE       = 50
ROI_EXPAND          = 1.32
LANDMARK_MIN_CONF   = 0.25
FRAME_SKIP          = 1
REGISTER_SAMPLES    = 5
REGISTER_INTERVAL   = 0.35
ATTENDANCE_CONFIRM_FRAMES = 4

BLUR_THRESHOLD                  = 60.0
MIN_LANDMARK_CONF_FOR_REGISTER  = 0.35
MIN_LANDMARK_CONF_FOR_ATTENDANCE= 0.25

LANDMARK_INDICES = {
    "left_eye":     [33, 133, 157, 158, 159, 160, 161, 173],
    "right_eye":    [362, 263, 387, 386, 385, 384, 398, 466],
    "nose_tip":     [1, 2, 4, 5, 195, 197],
    "mouth_corners":[61, 291, 308, 324],
    "mouth_center": [13, 14],
    "chin":         [152, 148, 176, 149, 150, 136, 169],
    "left_eyebrow": [70, 63, 105, 66, 107],
    "right_eyebrow":[300, 293, 334, 296, 336],
}

TARGET_POINTS_112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.6963],
    [56.0252, 63.7366],
    [41.5493, 82.3655],
    [70.7299, 82.3655],
    [56.0252, 92.3655],
    [56.0252, 40.6963],
], dtype=np.float32)

MODEL_RULES = {
    "mobilefacenet_float32": {"threshold": 0.65, "margin": 0.18},
    "mobilefacenet_int8":    {"threshold": 0.40, "margin": 0.15},
}
MIN_ACCEPTED_MODELS       = 2
MAX_ADAPTIVE_THRESHOLD    = 0.90
REGISTRATION_QUALITY_CHECK= True
REGISTRATION_MIN_VARIANCES= 3
MAX_SAMPLES_PER_USER      = 20

# Attendance geo-fence (metres)
ATTENDANCE_GEO_RADIUS_M   = 500


# ─── Math helpers ─────────────────────────────────────────────────────────────

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return distance in metres between two GPS coordinates."""
    R = 6_371_000  # Earth radius in metres
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi  = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def l2_normalize(x, eps=1e-10):
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x) + eps)


def cosine_distance(a, b):
    return float(1.0 - np.dot(l2_normalize(a), l2_normalize(b)))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def calculate_blur_score(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def is_face_clear(aligned_face, min_blur=BLUR_THRESHOLD):
    if aligned_face is None or aligned_face.size == 0:
        return False
    return calculate_blur_score(aligned_face) >= min_blur


def calculate_frame_quality(frame, face_roi=None):
    target = face_roi if face_roi is not None else frame
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    blur_score       = min(1.0, cv2.Laplacian(gray, cv2.CV_64F).var() / 100.0)
    brightness_score = 1.0 - min(1.0, abs(127 - np.mean(gray)) / 127)
    contrast_score   = min(1.0, np.std(gray) / 50.0)
    return blur_score * 0.4 + brightness_score * 0.3 + contrast_score * 0.3


# ─── Alignment helpers ────────────────────────────────────────────────────────

def get_alignment_points(landmarks_468):
    points = []
    for key in ("left_eye", "right_eye", "nose_tip"):
        pts = landmarks_468[LANDMARK_INDICES[key]]
        points.append(np.mean(pts[:, :2], axis=0))
    points.append(landmarks_468[LANDMARK_INDICES["mouth_corners"][0], :2])
    points.append(landmarks_468[LANDMARK_INDICES["mouth_corners"][1], :2])
    points.append(np.mean(landmarks_468[LANDMARK_INDICES["chin"]][:, :2], axis=0))
    brow = np.vstack([landmarks_468[LANDMARK_INDICES["left_eyebrow"]][:, :2],
                      landmarks_468[LANDMARK_INDICES["right_eyebrow"]][:, :2]])
    points.append(np.mean(brow, axis=0))
    return np.array(points, dtype=np.float32)


def align_face_similarity_transform(roi_image, source_points, target_size=112):
    src_pts = source_points.astype(np.float32)
    dst_pts = TARGET_POINTS_112.copy()
    M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None:
        M = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)[0]
    if M is None:
        return _fallback_alignment(roi_image, source_points, target_size)
    aligned = cv2.warpAffine(roi_image, M, (target_size, target_size),
                             flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    blurred = cv2.GaussianBlur(aligned, (0, 0), 1.0)
    return cv2.addWeighted(aligned, 1.5, blurred, -0.5, 0)


def _fallback_alignment(roi_image, source_points, target_size=112):
    src_5 = source_points[:5].copy()
    dst_5 = TARGET_POINTS_112[:5].copy()
    M = cv2.estimateAffine2D(src_5, dst_5)[0]
    if M is not None:
        return cv2.warpAffine(roi_image, M, (target_size, target_size),
                              flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    left_eye, right_eye = source_points[0], source_points[1]
    dx, dy = right_eye[0] - left_eye[0], right_eye[1] - left_eye[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return None
    desired = 0.35
    scale  = (1 - 2 * desired) * target_size / dist
    angle  = math.degrees(math.atan2(dy, dx))
    cx, cy = (left_eye[0] + right_eye[0]) / 2, (left_eye[1] + right_eye[1]) / 2
    M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    M[0, 2] += target_size * 0.5 - cx
    M[1, 2] += target_size * desired - cy
    return cv2.warpAffine(roi_image, M, (target_size, target_size),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)


def expand_to_square(x, y, w, h, fw, fh, scale):
    side = int(max(w, h) * scale)
    cx, cy = x + w // 2, y + h // 2
    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(fw, cx + side // 2)
    y2 = min(fh, cy + side // 2)
    return x1, y1, x2, y2


# ─── Anchor / box decoding ────────────────────────────────────────────────────

def _calculate_scale(min_s, max_s, idx, n):
    return (min_s + max_s) * 0.5 if n == 1 else min_s + (max_s - min_s) * idx / (n - 1.0)


def generate_anchors(input_size, num_boxes):
    if num_boxes not in (896, 2304):
        raise ValueError(f"Unsupported detector output: {num_boxes}")
    if num_boxes == 2304:
        stride = 4
        fm = int(math.ceil(input_size / stride))
        return np.array([[(x + .5) / fm, (y + .5) / fm, 1., 1.]
                         for y in range(fm) for x in range(fm)], dtype=np.float32)
    num_layers, min_s, max_s = 4, 0.1484375, 0.75
    strides = [8, 16, 16, 16]
    anchors, layer_id = [], 0
    while layer_id < num_layers:
        scales, last = [], layer_id
        while last < num_layers and strides[last] == strides[layer_id]:
            s = _calculate_scale(min_s, max_s, last, num_layers)
            nxt = _calculate_scale(min_s, max_s, last + 1, num_layers) if last < num_layers - 1 else s
            scales.extend([s, math.sqrt(s * nxt)])
            last += 1
        fm = int(math.ceil(input_size / strides[layer_id]))
        anchors += [[(x + .5) / fm, (y + .5) / fm, 1., 1.]
                    for y in range(fm) for x in range(fm) for _ in scales]
        layer_id = last
    return np.array(anchors, dtype=np.float32)


def decode_boxes(raw_boxes, anchors, input_size):
    xc = raw_boxes[:, 0] / input_size * anchors[:, 2] + anchors[:, 0]
    yc = raw_boxes[:, 1] / input_size * anchors[:, 3] + anchors[:, 1]
    w  = raw_boxes[:, 2] / input_size * anchors[:, 2]
    h  = raw_boxes[:, 3] / input_size * anchors[:, 3]
    return np.stack([xc - w/2, yc - h/2, xc + w/2, yc + h/2], axis=-1)


# ─── Preprocessors ────────────────────────────────────────────────────────────

def preprocess_detector(frame, size):
    img = cv2.resize(frame, (size, size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.expand_dims(((img.astype(np.float32) - 127.5) / 127.5), 0).astype(np.float32)


def preprocess_landmark(face_bgr, input_hw, dtype):
    ih, iw = input_hw
    img = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (iw, ih), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0 if dtype == np.float32 else img.astype(dtype)
    return np.expand_dims(img, 0)


def preprocess_mfn_float32(face_img):
    img = cv2.resize(face_img, (112, 112))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    return np.expand_dims((img - 127.5) / 127.5, 0).astype(np.float32)


def preprocess_mfn_int8(face_img, input_details):
    img = cv2.resize(face_img, (112, 112))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    scale, zero = input_details[0]["quantization"]
    img = np.clip(np.round((img / scale) + float(zero)), -128, 127).astype(np.int8)
    return np.expand_dims(img, 0)


def decode_landmarks(output, roi_w, roi_h, model_w, model_h):
    points = output.reshape(-1)[:1404].reshape(468, 3).astype(np.float32)
    max_xy = float(np.max(np.abs(points[:, :2])))
    if max_xy <= 1.5:
        points[:, 0] *= roi_w; points[:, 1] *= roi_h
    elif max_xy <= max(model_w, model_h) * 2.0:
        points[:, 0] = points[:, 0] / model_w * roi_w
        points[:, 1] = points[:, 1] / model_h * roi_h
    return points


def draw_landmarks_on_frame(frame, landmarks_468, roi_offset_x, roi_offset_y, color=(0, 255, 0)):
    if landmarks_468 is None:
        return frame
    h, w = frame.shape[:2]
    eye_idx = set(LANDMARK_INDICES["left_eye"] + LANDMARK_INDICES["right_eye"])
    nose_idx = set(LANDMARK_INDICES["nose_tip"])
    mouth_idx = set(LANDMARK_INDICES["mouth_corners"])
    chin_idx = set(LANDMARK_INDICES["chin"])
    for i, pt in enumerate(landmarks_468):
        x, y = int(pt[0] + roi_offset_x), int(pt[1] + roi_offset_y)
        if not (0 <= x < w and 0 <= y < h):
            continue
        if i in eye_idx:   cv2.circle(frame, (x, y), 2, (255, 0, 0), -1)
        elif i in nose_idx: cv2.circle(frame, (x, y), 2, (0, 255, 255), -1)
        elif i in mouth_idx:cv2.circle(frame, (x, y), 2, (255, 0, 255), -1)
        elif i in chin_idx: cv2.circle(frame, (x, y), 2, (255, 255, 0), -1)
        else:               cv2.circle(frame, (x, y), 1, color, -1)
    for pt in get_alignment_points(landmarks_468):
        x, y = int(pt[0] + roi_offset_x), int(pt[1] + roi_offset_y)
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(frame, (x, y), 5, (0, 0, 255), 2)
    return frame


# ─── Face Sample Manager ─────────────────────────────────────────────────────

class FaceSampleManager:
    """Manages saving / loading of face sample images to disk."""

    def __init__(self, base_dir=FACE_SAMPLES_DIR):
        self.base_dir = base_dir
        os.makedirs(base_dir, exist_ok=True)

    def _safe_name(self, name: str) -> str:
        safe = "".join(c for c in name if c.isalnum() or c in (' ', '-', '_')).strip()
        return safe.replace(' ', '_')

    def get_user_dir(self, name: str) -> str:
        d = os.path.join(self.base_dir, self._safe_name(name))
        os.makedirs(d, exist_ok=True)
        return d

    def save_all_samples(self, name: str, samples_with_faces: list) -> list:
        """Save all samples; also persist the single best-quality image as best_sample.jpg."""
        user_dir = self.get_user_dir(name)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = os.path.join(user_dir, f"registration_{ts}")
        os.makedirs(session_dir, exist_ok=True)

        saved_paths = []
        best_score, best_img = -1.0, None

        for idx, sample_data in enumerate(samples_with_faces, 1):
            aligned_face = sample_data.get('aligned_face')
            if aligned_face is None:
                continue
            fpath = os.path.join(session_dir, f"sample_{idx:02d}.jpg")
            cv2.imwrite(fpath, aligned_face)
            saved_paths.append(fpath)

            meta = sample_data.get('metadata', {})
            blur   = float(meta.get('blur_score', 0))
            lm_c   = float(meta.get('landmark_confidence', 0))
            score  = blur * 0.6 + lm_c * 100 * 0.4
            if score > best_score:
                best_score, best_img = score, aligned_face.copy()

            with open(fpath.replace('.jpg', '_meta.txt'), 'w', encoding='utf-8') as f:
                f.write(f"sample_index: {idx}\ntimestamp: {datetime.now().isoformat()}\n")
                for k, v in meta.items():
                    f.write(f"{k}: {v}\n")

        # Save best sample at user root for easy preview
        if best_img is not None:
            cv2.imwrite(os.path.join(user_dir, "best_sample.jpg"), best_img)
            logger.info(f"🌟 Best sample saved for {name} (score={best_score:.1f})")

        # Registration info file
        with open(os.path.join(session_dir, "registration_info.txt"), 'w', encoding='utf-8') as f:
            f.write(f"User Name: {name}\nRegistration Date: {datetime.now().isoformat()}\n"
                    f"Total Samples: {len(saved_paths)}\n")
            if samples_with_faces and 'user_data' in samples_with_faces[0]:
                for k, v in samples_with_faces[0]['user_data'].items():
                    f.write(f"{k}: {v}\n")

        logger.info(f"💾 {len(saved_paths)} samples saved for {name} in {session_dir}")
        return saved_paths

    def get_best_sample_path(self, name: str):
        p = os.path.join(self.get_user_dir(name), "best_sample.jpg")
        return p if os.path.exists(p) else None

    def get_sample_count(self, name: str) -> int:
        user_dir = self.get_user_dir(name)
        count = 0
        for root, _, files in os.walk(user_dir):
            count += sum(1 for f in files if f.endswith('.jpg') and 'sample' in f.lower())
        return count

    def list_all_sample_paths(self, name: str) -> list:
        user_dir = self.get_user_dir(name)
        paths = []
        for root, _, files in os.walk(user_dir):
            for f in sorted(files):
                if f.endswith('.jpg') and 'sample' in f.lower():
                    paths.append(os.path.join(root, f))
        return paths


# ─── CSV Manager ─────────────────────────────────────────────────────────────

class CSVManager:
    """All CSV file operations with face_id included in every report."""

    def __init__(self, base_dir="csv"):
        self.base_dir = base_dir
        for sub in ["", "user_wise_attendance", "daily_attendance", "monthly_report"]:
            os.makedirs(os.path.join(base_dir, sub) if sub else base_dir, exist_ok=True)

    def _path(self, filename, sub=""):
        return os.path.join(self.base_dir, sub, filename) if sub else os.path.join(self.base_dir, filename)

    def _append_row(self, filepath, fieldnames, row):
        exists = os.path.exists(filepath) and os.path.getsize(filepath) > 0
        with open(filepath, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            if not exists:
                w.writeheader()
            w.writerow(row)

    def save_registration_data(self, user_data: dict):
        fields = ["type", "name", "face_id", "location", "registered_lat", "registered_lng",
                  "role", "country", "mobile", "email", "registered_at"]
        row = {"type": "registration", **{k: user_data.get(k, "") for k in fields[1:]}}
        self._append_row(self._path("registration_data.csv"), fields, row)

    def save_user_list(self, user_data: dict):
        filepath = self._path("user_list.csv")
        fields = ["name", "face_id", "location", "registered_lat", "registered_lng",
                  "role", "country", "mobile", "email", "registered_at"]
        existing = {}
        if os.path.exists(filepath):
            with open(filepath, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    existing[r.get("name", "")] = r
        existing[user_data.get("name", "")] = {k: user_data.get(k, "") for k in fields}
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            for u in existing.values():
                w.writerow(u)

    def save_attendance_all(self, session: dict, user_data: dict):
        fields = ["type", "name", "face_id", "location", "role", "country",
                  "date", "in_time", "out_time", "hours_worked",
                  "attendance_lat", "attendance_lng", "distance_from_office_m",
                  "mobile", "email", "registered_at"]
        row = {
            "type": "attendance",
            "name": session.get("name", ""),
            "face_id": user_data.get("face_id", ""),
            "location": user_data.get("location", ""),
            "role": user_data.get("role", ""),
            "country": user_data.get("country", ""),
            "date": session["in_time"].strftime("%d-%m-%Y"),
            "in_time": session["in_time"].strftime("%H:%M:%S"),
            "out_time": session["out_time"].strftime("%H:%M:%S") if session.get("out_time") else "",
            "hours_worked": round(session.get("hours_worked", 0), 2),
            "attendance_lat": session.get("attendance_lat", ""),
            "attendance_lng": session.get("attendance_lng", ""),
            "distance_from_office_m": session.get("distance_m", ""),
            "mobile": user_data.get("mobile", ""),
            "email": user_data.get("email", ""),
            "registered_at": user_data.get("registered_at", ""),
        }
        self._append_row(self._path("attendance_all.csv"), fields, row)

    def save_user_wise_attendance(self, session: dict, user_data: dict):
        name = user_data.get("name", "").replace(" ", "_")
        fields = ["name", "face_id", "role", "country", "date",
                  "in_time", "out_time", "hours_worked",
                  "attendance_lat", "attendance_lng", "distance_from_office_m",
                  "mobile", "email"]
        row = {
            "name": user_data.get("name", ""),
            "face_id": user_data.get("face_id", ""),
            "role": user_data.get("role", ""),
            "country": user_data.get("country", ""),
            "date": session["in_time"].strftime("%d-%m-%Y"),
            "in_time": session["in_time"].strftime("%H:%M:%S"),
            "out_time": session["out_time"].strftime("%H:%M:%S") if session.get("out_time") else "",
            "hours_worked": round(session.get("hours_worked", 0), 2),
            "attendance_lat": session.get("attendance_lat", ""),
            "attendance_lng": session.get("attendance_lng", ""),
            "distance_from_office_m": session.get("distance_m", ""),
            "mobile": user_data.get("mobile", ""),
            "email": user_data.get("email", ""),
        }
        self._append_row(self._path(f"{name}.csv", "user_wise_attendance"), fields, row)

    def save_daily_attendance(self, date, records: list):
        filepath = self._path(f"{date.strftime('%d-%m-%Y')}.csv", "daily_attendance")
        fields = ["name", "face_id", "role", "in_time", "out_time",
                  "hours_worked", "distance_from_office_m", "status"]
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(records)

    def save_monthly_report(self, year_month: str, data: list):
        filepath = self._path(f"{year_month}.csv", "monthly_report")
        fields = ["name", "face_id", "role", "total_days", "total_hours",
                  "avg_hours_per_day", "mobile", "email"]
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(data)

    def save_daily_summary(self, date, present: int, absent: int, total: int):
        fields = ["date", "present_count", "absent_count", "total_users", "attendance_percentage"]
        pct = round(present / total * 100, 2) if total > 0 else 0
        self._append_row(self._path("daily_summary.csv"), fields, {
            "date": date.strftime("%d-%m-%Y"),
            "present_count": present, "absent_count": absent,
            "total_users": total, "attendance_percentage": pct
        })

    def save_monthly_summary(self, year_month: str, summary: dict):
        fields = ["month", "total_days", "total_attendance_records",
                  "total_hours_worked", "average_daily_attendance"]
        self._append_row(self._path("monthly_summary.csv"), fields, summary)

    def generate_daily_report_from_sessions(self, system, date) -> tuple:
        records, present_names = [], set()
        for key, sess in system.attendance_sessions.items():
            if not key.endswith(f"_{date}"):
                continue
            name = sess.get("name")
            if name and sess.get("out_time"):
                present_names.add(name)
                ud = system.db.get(name, {}).get("user_data", {})
                records.append({
                    "name": name,
                    "face_id": ud.get("face_id", ""),
                    "role": ud.get("role", ""),
                    "in_time": sess["in_time"].strftime("%H:%M:%S"),
                    "out_time": sess["out_time"].strftime("%H:%M:%S"),
                    "hours_worked": round(sess.get("hours_worked", 0), 2),
                    "distance_from_office_m": sess.get("distance_m", ""),
                    "status": "PRESENT"
                })
        for name, data in system.db.items():
            if name not in present_names:
                ud = data.get("user_data", {})
                records.append({
                    "name": name, "face_id": ud.get("face_id", ""),
                    "role": ud.get("role", ""), "in_time": "", "out_time": "",
                    "hours_worked": 0, "distance_from_office_m": "", "status": "ABSENT"
                })
        total = len(system.db)
        present = len(present_names)
        self.save_daily_attendance(date, records)
        self.save_daily_summary(date, present, total - present, total)
        return present, total - present


# ─── Main AI Engine ───────────────────────────────────────────────────────────

class AttendanceV6:
    """Thread-safe attendance engine. Gracefully handles missing model files."""

    def __init__(self):
        self._lock = threading.Lock()
        self.models_ready = False

        # ── Detection model ──
        self.detector = None
        self.det_in = self.det_out = None
        self.det_size = 192
        self.anchors = None
        if TF_AVAILABLE:
            try:
                self.detector = tf.lite.Interpreter(model_path=DETECTION_MODEL_PATH)
                self.detector.allocate_tensors()
                self.det_in  = self.detector.get_input_details()
                self.det_out = self.detector.get_output_details()
                self.det_size = int(self.det_in[0]["shape"][1])
                self.anchors = generate_anchors(self.det_size, int(self.det_out[0]["shape"][1]))
                logger.info("✅ Detection model loaded")
            except Exception as e:
                logger.warning(f"⚠️ Detection model not loaded (ignored): {e}")

        # ── Landmark model ──
        self.landmark = None
        self.lm_in = self.lm_out = None
        self.lm_h = self.lm_w = 192
        if TF_AVAILABLE:
            try:
                self.landmark = tf.lite.Interpreter(model_path=LANDMARK_MODEL_PATH)
                self.landmark.allocate_tensors()
                self.lm_in  = self.landmark.get_input_details()
                self.lm_out = self.landmark.get_output_details()
                self.lm_h   = int(self.lm_in[0]["shape"][1])
                self.lm_w   = int(self.lm_in[0]["shape"][2])
                logger.info("✅ Landmark model loaded")
            except Exception as e:
                logger.warning(f"⚠️ Landmark model not loaded (ignored): {e}")

        # ── Recognition models ──
        self.recognizers: dict = {}
        self._load_recognizers()
        if not self.recognizers:
            logger.warning("⚠️ No recognition models loaded — face matching disabled")
        else:
            self.models_ready = True
            logger.info(f"✅ Recognition models loaded: {list(self.recognizers.keys())}")

        self.db: dict = self._load_db()
        self.attendance_sessions: dict = {}
        self.csv_manager       = CSVManager()
        self.face_sample_manager = FaceSampleManager()

    # ── Internal loaders ────────────────────────────────────────────────────

    def _load_recognizers(self):
        if not TF_AVAILABLE:
            return
        for path, key in [
            (MOBILEFACENET_FLOAT32_PATH, "mobilefacenet_float32"),
            (MOBILEFACENET_INT8_PATH,    "mobilefacenet_int8"),
        ]:
            try:
                m = tf.lite.Interpreter(model_path=path)
                m.allocate_tensors()
                self.recognizers[key] = (m, m.get_input_details(), m.get_output_details())
                logger.info(f"✅ Recognizer loaded: {key}")
            except Exception as e:
                logger.warning(f"⚠️ Recognizer '{key}' not loaded (ignored): {e}")

    def _load_db(self) -> dict:
        if not os.path.exists(EMBEDDINGS_FILE):
            return {}
        try:
            with np.load(EMBEDDINGS_FILE, allow_pickle=True) as data:
                return data['db'].item()
        except Exception as e:
            logger.warning(f"DB load error: {e}")
            return {}

    def save_db(self):
        with self._lock:
            np.savez_compressed(EMBEDDINGS_FILE, db=self.db)

    # ── Detection / alignment ────────────────────────────────────────────────

    def detect_faces(self, frame) -> list:
        if self.detector is None:
            return []
        inp = preprocess_detector(frame, self.det_size)
        with self._lock:
            self.detector.set_tensor(self.det_in[0]["index"], inp)
            self.detector.invoke()
            raw_boxes  = self.detector.get_tensor(self.det_out[0]["index"])[0]
            raw_scores = self.detector.get_tensor(self.det_out[1]["index"])[0]
        scores = sigmoid(raw_scores[:, 0])
        boxes  = decode_boxes(raw_boxes, self.anchors, self.det_size)
        h, w   = frame.shape[:2]
        cands, cscores = [], []
        for i, s in enumerate(scores):
            if s < DET_SCORE:
                continue
            xmin, ymin, xmax, ymax = boxes[i]
            l, t = max(0, int(xmin * w)), max(0, int(ymin * h))
            r, b = min(w - 1, int(xmax * w)), min(h - 1, int(ymax * h))
            bw, bh = r - l, b - t
            if bw < MIN_FACE_SIZE or bh < MIN_FACE_SIZE:
                continue
            cands.append([l, t, bw, bh])
            cscores.append(float(s))
        if not cands:
            return []
        keep = cv2.dnn.NMSBoxes(cands, cscores, DET_SCORE, NMS_THRESHOLD)
        return [{"bbox": tuple(cands[int(i)]), "score": cscores[int(i)]}
                for i in np.asarray(keep).reshape(-1)] if len(keep) else []

    def align_from_landmarks(self, frame, bbox, min_conf=LANDMARK_MIN_CONF):
        if self.landmark is None:
            return None, 0.0, None
        x, y, bw, bh = bbox
        x1, y1, x2, y2 = expand_to_square(x, y, bw, bh, frame.shape[1], frame.shape[0], ROI_EXPAND)
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return None, 0.0, None
        inp = preprocess_landmark(roi, (self.lm_h, self.lm_w), self.lm_in[0]["dtype"])
        with self._lock:
            self.landmark.set_tensor(self.lm_in[0]["index"], inp)
            self.landmark.invoke()
            lm_raw = self.landmark.get_tensor(self.lm_out[0]["index"])
            conf_raw = self.landmark.get_tensor(self.lm_out[1]["index"]) if len(self.lm_out) > 1 else None
        landmarks_468 = decode_landmarks(lm_raw, roi.shape[1], roi.shape[0], self.lm_w, self.lm_h)
        conf = float(conf_raw.reshape(-1)[0]) if conf_raw is not None else 1.0
        if conf < min_conf:
            return None, conf, landmarks_468
        src_pts = get_alignment_points(landmarks_468)
        aligned = align_face_similarity_transform(roi, src_pts, 112)
        return aligned, conf, landmarks_468

    # ── Embedding ────────────────────────────────────────────────────────────

    def embeddings_multi_crop(self, aligned_face) -> dict:
        out = {}
        h, w = aligned_face.shape[:2]
        crops = [aligned_face]
        for dx, dy in [(0.05, 0.05), (0.05, -0.05), (-0.05, 0.05), (-0.05, -0.05)]:
            x1 = int(abs(dx) * w) if dx > 0 else 0
            y1 = int(abs(dy) * h) if dy > 0 else 0
            x2 = w - int(abs(dx) * w) if dx < 0 else w
            y2 = h - int(abs(dy) * h) if dy < 0 else h
            crop = aligned_face[y1:y2, x1:x2]
            if crop.size > 0:
                crops.append(cv2.resize(crop, (112, 112)))
        for key, (model, inp, otp) in self.recognizers.items():
            embs = []
            for crop in crops:
                x = preprocess_mfn_float32(crop) if key == "mobilefacenet_float32" else preprocess_mfn_int8(crop, inp)
                with self._lock:
                    model.set_tensor(inp[0]["index"], x)
                    model.invoke()
                    emb = model.get_tensor(otp[0]["index"])[0]
                if key == "mobilefacenet_int8":
                    scale, zero = otp[0]["quantization"]
                    emb = (emb.astype(np.float32) - float(zero)) * scale
                embs.append(l2_normalize(emb))
            out[key] = l2_normalize(np.mean(embs, axis=0)).astype(np.float32)
        return out

    # ── Recognition ─────────────────────────────────────────────────────────

    def check_duplicate_face(self, embeddings: dict, threshold=0.3):
        for person in self.db:
            for model_name in self.recognizers:
                if model_name in embeddings and model_name in self.db[person].get("prototypes", {}):
                    dist = cosine_distance(embeddings[model_name], self.db[person]["prototypes"][model_name])
                    if dist < threshold:
                        return person
        return None

    def prototype(self, name: str, model_name: str):
        entry = self.db.get(name, {})
        proto = entry.get("prototypes", {}).get(model_name)
        if proto is not None:
            return proto
        vectors = [s[model_name] for s in entry.get("samples", [])
                   if isinstance(s, dict) and model_name in s]
        return None if not vectors else l2_normalize(np.mean(np.vstack(vectors), axis=0)).astype(np.float32)

    def threshold_for(self, name: str, model_name: str) -> float:
        t = self.db.get(name, {}).get("thresholds", {}).get(model_name)
        return float(t) if t is not None else MODEL_RULES[model_name]["threshold"]

    def recognize_with_quality(self, embeddings: dict, frame_quality_score: float = 1.0):
        no_result = {m: {"accepted": False, "name": "Unknown", "score": None} for m in self.recognizers}
        if not self.db:
            return "Unknown", False, no_result
        model_results = {}
        accepted_names = []
        for model_name in self.recognizers:
            scores = []
            for person in self.db:
                p = self.prototype(person, model_name)
                if p is None:
                    continue
                scores.append((person, cosine_distance(embeddings[model_name], p)))
            if not scores:
                model_results[model_name] = {"accepted": False, "name": "Unknown", "score": None}
                continue
            scores.sort(key=lambda x: x[1])
            best_name, best = scores[0]
            second_dist = scores[1][1] if len(scores) > 1 else 1.5
            rule = MODEL_RULES[model_name]
            dyn_thresh = min(0.85, self.threshold_for(best_name, model_name) + 0.15 * (1 - frame_quality_score))
            margin_ok = (second_dist - best) >= rule["margin"] if len(scores) > 1 else True
            ok = best <= dyn_thresh and margin_ok
            model_results[model_name] = {"accepted": ok, "name": best_name if ok else "Unknown", "score": best}
            if ok:
                accepted_names.append(best_name)
        consensus = len(accepted_names) >= MIN_ACCEPTED_MODELS and len(set(accepted_names)) == 1
        return (accepted_names[0] if consensus else "Unknown"), consensus, model_results

    # ── Registration ─────────────────────────────────────────────────────────

    def register(self, name: str, samples: list, user_data: dict, face_samples=None) -> bool:
        good = [s for s in samples if isinstance(s, dict) and s.get("quality", {}).get("is_clear", False)]
        if len(good) < REGISTRATION_MIN_VARIANCES:
            logger.warning(f"Only {len(good)} good samples for {name}")
            return False
        if self.check_duplicate_face(good[0]):
            logger.warning(f"Duplicate face for {name}")
            return False
        if face_samples:
            self.face_sample_manager.save_all_samples(name, face_samples)
        entry = {
            "samples": good,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "prototypes": {},
            "thresholds": {},
            "user_data": user_data,
            "history": []
        }
        for model_name in self.recognizers:
            vectors = [s[model_name] for s in good if model_name in s]
            if not vectors:
                continue
            proto = l2_normalize(np.mean(np.vstack(vectors), axis=0)).astype(np.float32)
            entry["prototypes"][model_name] = proto
            dists = [cosine_distance(v, proto) for v in vectors]
            mean_d, std_d = float(np.mean(dists)), float(np.std(dists))
            entry["thresholds"][model_name] = max(
                MODEL_RULES[model_name]["threshold"],
                min(MAX_ADAPTIVE_THRESHOLD, mean_d + 1.5 * std_d + 0.02)
            )
        self.db[name] = entry
        self.save_db()
        self.csv_manager.save_registration_data(user_data)
        self.csv_manager.save_user_list(user_data)
        self._cleanup_old_samples()
        return True

    def _cleanup_old_samples(self):
        for name in self.db:
            samples = self.db[name].get("samples", [])
            if len(samples) <= MAX_SAMPLES_PER_USER:
                continue
            samples.sort(
                key=lambda s: s.get("quality", {}).get("blur_score", 0) +
                              s.get("quality", {}).get("lm_conf", 0) * 100,
                reverse=True
            )
            self.db[name]["samples"] = samples[:MAX_SAMPLES_PER_USER]
            for model_name in self.recognizers:
                vectors = [s[model_name] for s in self.db[name]["samples"] if model_name in s]
                if vectors:
                    self.db[name]["prototypes"][model_name] = l2_normalize(
                        np.mean(np.vstack(vectors), axis=0))
        self.save_db()

    # ── Attendance (geo-fenced) ───────────────────────────────────────────────

    def mark_attendance_in_out(self, name: str,
                                att_lat: float = None, att_lng: float = None):
        """
        Returns: (status_str, in_time, out_time, distance_m_or_None)
        status_str values: "IN", "OUT", "ALREADY_OUT", "WAIT (Ns)",
                           "OUT_OF_RANGE (Xm)", "NO_LOCATION_DATA"
        """
        # ── Geo-fence check ──
        user_data = self.db.get(name, {}).get("user_data", {})
        reg_lat = user_data.get("registered_lat")
        reg_lng = user_data.get("registered_lng")
        distance_m = None

        if reg_lat and reg_lng and att_lat is not None and att_lng is not None:
            try:
                distance_m = haversine_distance(float(reg_lat), float(reg_lng),
                                                float(att_lat), float(att_lng))
                if distance_m > ATTENDANCE_GEO_RADIUS_M:
                    return (f"OUT_OF_RANGE ({distance_m:.0f}m)",
                            None, None, distance_m)
            except Exception as e:
                logger.warning(f"Geo-fence calc error for {name}: {e}")

        COOLDOWN_SECONDS = 180
        now = datetime.now()
        session_key = f"{name}_{now.date()}"

        if session_key not in self.attendance_sessions:
            self.attendance_sessions[session_key] = {
                "name": name,
                "in_time": now,
                "out_time": None,
                "hours_worked": 0.0,
                "status": "IN",
                "last_action_time": now,
                "attendance_lat": att_lat,
                "attendance_lng": att_lng,
                "distance_m": round(distance_m, 1) if distance_m is not None else "",
            }
            return "IN", now, None, distance_m

        session = self.attendance_sessions[session_key]
        if session["out_time"] is None:
            elapsed = (now - session["in_time"]).total_seconds()
            if elapsed < COOLDOWN_SECONDS:
                remaining = int(COOLDOWN_SECONDS - elapsed)
                return f"WAIT ({remaining}s)", session["in_time"], None, distance_m
            session["out_time"] = now
            session["last_action_time"] = now
            session["hours_worked"] = (now - session["in_time"]).total_seconds() / 3600.0
            session["status"] = "OUT"
            return "OUT", session["in_time"], now, distance_m
        else:
            return "ALREADY_OUT", session["in_time"], session["out_time"], distance_m

    def save_attendance_session(self, session_key: str):
        session = self.attendance_sessions.get(session_key)
        if not session or session.get("out_time") is None:
            return
        name = session["name"]
        user_data = self.db.get(name, {}).get("user_data", {})
        self.csv_manager.save_attendance_all(session, user_data)
        self.csv_manager.save_user_wise_attendance(session, user_data)
        if name in self.db:
            self.db[name].setdefault("history", []).append({
                "date": session["in_time"].date().isoformat(),
                "in_time": session["in_time"].strftime("%H:%M:%S"),
                "out_time": session["out_time"].strftime("%H:%M:%S"),
                "hours_worked": round(session["hours_worked"], 2),
                "distance_from_office_m": session.get("distance_m", ""),
            })
            self.save_db()
        self.csv_manager.generate_daily_report_from_sessions(self, session["in_time"].date())
        self._generate_monthly_report(session["in_time"].year, session["in_time"].month)
        today = datetime.now().date()
        for k in [k for k in self.attendance_sessions if not k.endswith(f"_{today}")]:
            del self.attendance_sessions[k]

    def _generate_monthly_report(self, year: int, month: int):
        month_start = datetime(year, month, 1)
        month_end = datetime(year + 1, 1, 1) if month == 12 else datetime(year, month + 1, 1)
        total_days = (month_end - month_start).days
        monthly_data = []
        for name, data in self.db.items():
            ud = data.get("user_data", {})
            days, hours = 0, 0.0
            for rec in data.get("history", []):
                rd = datetime.strptime(rec["date"], "%Y-%m-%d")
                if rd.year == year and rd.month == month:
                    days  += 1
                    hours += rec.get("hours_worked", 0)
            monthly_data.append({
                "name": name, "face_id": ud.get("face_id", ""),
                "role": ud.get("role", ""),
                "total_days": days, "total_hours": round(hours, 2),
                "avg_hours_per_day": round(hours / days, 2) if days else 0,
                "mobile": ud.get("mobile", ""), "email": ud.get("email", ""),
            })
        ym = f"{year}-{month:02d}"
        self.csv_manager.save_monthly_report(ym, monthly_data)
        total_records = sum(len(d.get("history", [])) for d in self.db.values())
        total_hours   = sum(
            sum(r.get("hours_worked", 0) for r in d.get("history", []))
            for d in self.db.values()
        )
        self.csv_manager.save_monthly_summary(ym, {
            "month": ym, "total_days": total_days,
            "total_attendance_records": total_records,
            "total_hours_worked": round(total_hours, 2),
            "average_daily_attendance": round(total_records / total_days, 2) if total_days else 0,
        })

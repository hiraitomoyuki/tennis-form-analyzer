import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
import uuid
import urllib.request
import numpy as np
from collections import deque

FRAMES_DIR = os.path.join(os.path.dirname(__file__), "temp_frames")
os.makedirs(FRAMES_DIR, exist_ok=True)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "pose_landmarker_full.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]

LM_LEFT_WRIST   = 15
LM_RIGHT_WRIST  = 16
LM_LEFT_ELBOW   = 13
LM_RIGHT_ELBOW  = 14
LM_LEFT_SHOULDER = 11
LM_RIGHT_SHOULDER = 12
LM_LEFT_HIP = 23
LM_RIGHT_HIP = 24
LM_LEFT_KNEE = 25
LM_RIGHT_KNEE = 26
TRAIL_LEN = 15

# BGR colors for wrist trails
# Left wrist  → cyan  (RGB: 0, 200, 255)
# Right wrist → orange (RGB: 255, 120, 0)
COLOR_LEFT  = (255, 200, 0)
COLOR_RIGHT = (0, 120, 255)

# Dark navy background for skeleton-only frames (BGR of #0f172a)
BG_DARK = (42, 23, 15)

KEYPOINT_INDICES = {
    "left_shoulder": LM_LEFT_SHOULDER,
    "right_shoulder": LM_RIGHT_SHOULDER,
    "left_elbow": LM_LEFT_ELBOW,
    "right_elbow": LM_RIGHT_ELBOW,
    "left_wrist": LM_LEFT_WRIST,
    "right_wrist": LM_RIGHT_WRIST,
    "left_hip": LM_LEFT_HIP,
    "right_hip": LM_RIGHT_HIP,
    "left_knee": LM_LEFT_KNEE,
    "right_knee": LM_RIGHT_KNEE,
}


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("ポーズ推定モデルをダウンロード中... (~25MB)")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("ダウンロード完了")


def clear_frames():
    for f in os.listdir(FRAMES_DIR):
        try:
            os.remove(os.path.join(FRAMES_DIR, f))
        except OSError:
            pass


def _draw_skeleton(canvas, landmarks, h, w):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for s, e in POSE_CONNECTIONS:
        if s < len(pts) and e < len(pts):
            cv2.line(canvas, pts[s], pts[e], (255, 255, 255), 3, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(canvas, pt, 6, (0, 255, 255), -1, cv2.LINE_AA)


def _draw_trail(canvas, trail, color):
    if len(trail) < 2:
        return
    n = len(trail)
    for i in range(1, n):
        alpha = i / n
        c = tuple(int(ch * alpha) for ch in color)
        cv2.line(canvas, trail[i - 1], trail[i], c, 3, cv2.LINE_AA)
    for i, pt in enumerate(trail):
        alpha = (i + 1) / n
        r = max(3, int(9 * alpha))
        c = tuple(int(ch * alpha) for ch in color)
        cv2.circle(canvas, pt, r, c, -1, cv2.LINE_AA)


def _landmark_to_dict(landmark):
    return {
        "x": round(landmark.x, 4),
        "y": round(landmark.y, 4),
        "visibility": round(getattr(landmark, "visibility", 0.0), 4),
    }


def _extract_keypoints(landmarks):
    return {
        name: _landmark_to_dict(landmarks[idx])
        for name, idx in KEYPOINT_INDICES.items()
    }


def _emit_progress(callback, stage, current, total):
    if not callback:
        return
    callback(stage, current, total)


def get_video_stats(video_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = total_frames / fps if fps > 0 else 0.0
    cap.release()
    return {
        "fps": fps,
        "total_frames": total_frames,
        "duration_sec": round(duration_sec, 2),
    }


def scan_video(video_path: str, interval_sec: float = 0.5, progress_callback=None) -> list[dict]:
    ensure_model()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = max(1, int(fps * interval_sec))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    total_samples = max(1, (total_frames + frame_interval - 1) // frame_interval) if total_frames else 1

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    results = []
    frame_idx = 0
    sample_idx = 0

    with vision.PoseLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                ts_ms = int((frame_idx / fps) * 1000)
                ts_sec = round(frame_idx / fps, 2)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                det = detector.detect_for_video(mp_image, ts_ms)

                lm_data = {
                    "left_wrist": None,
                    "right_wrist": None,
                    "right_elbow": None,
                    "keypoints": {},
                }

                if det.pose_landmarks:
                    lms = det.pose_landmarks[0]
                    keypoints = _extract_keypoints(lms)
                    lm_data = {
                        "left_wrist": keypoints["left_wrist"],
                        "right_wrist": keypoints["right_wrist"],
                        "right_elbow": keypoints["right_elbow"],
                        "keypoints": keypoints,
                    }

                results.append({
                    "sample_idx": sample_idx,
                    "source_frame_idx": frame_idx,
                    "timestamp": ts_sec,
                    **lm_data,
                })
                _emit_progress(progress_callback, "動画全体を走査中", sample_idx + 1, total_samples)
                sample_idx += 1

            frame_idx += 1

    cap.release()
    return results


def render_selected_samples(
    video_path: str,
    interval_sec: float = 0.5,
    selected_sample_idxs: list[int] | None = None,
    prefix: str = "",
    progress_callback=None,
) -> list[dict]:
    ensure_model()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = max(1, int(fps * interval_sec))
    selected_set = set(selected_sample_idxs or [])
    total_target = max(1, len(selected_set)) if selected_set else 1

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    results = []
    frame_idx = 0
    sample_idx = 0
    last_kept_sample_idx = None
    left_trail = deque(maxlen=TRAIL_LEN)
    right_trail = deque(maxlen=TRAIL_LEN)

    with vision.PoseLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                should_keep = not selected_set or sample_idx in selected_set
                if should_keep:
                    if last_kept_sample_idx is None or sample_idx - last_kept_sample_idx > 1:
                        left_trail.clear()
                        right_trail.clear()
                    last_kept_sample_idx = sample_idx

                    ts_ms = int((frame_idx / fps) * 1000)
                    ts_sec = round(frame_idx / fps, 2)
                    h, w = frame.shape[:2]

                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    det = detector.detect_for_video(mp_image, ts_ms)

                    lm_data = {
                        "left_wrist": None,
                        "right_wrist": None,
                        "right_elbow": None,
                        "keypoints": {},
                    }

                    if det.pose_landmarks:
                        lms = det.pose_landmarks[0]
                        lw = lms[LM_LEFT_WRIST]
                        rw = lms[LM_RIGHT_WRIST]

                        lw_pt = (int(lw.x * w), int(lw.y * h))
                        rw_pt = (int(rw.x * w), int(rw.y * h))
                        left_trail.append(lw_pt)
                        right_trail.append(rw_pt)

                        keypoints = _extract_keypoints(lms)
                        lm_data = {
                            "left_wrist": keypoints["left_wrist"],
                            "right_wrist": keypoints["right_wrist"],
                            "right_elbow": keypoints["right_elbow"],
                            "keypoints": keypoints,
                        }

                        ov = frame.copy()
                        _draw_skeleton(ov, lms, h, w)
                        _draw_trail(ov, list(left_trail), COLOR_LEFT)
                        _draw_trail(ov, list(right_trail), COLOR_RIGHT)

                        sk = np.full((h, w, 3), BG_DARK, dtype=np.uint8)
                        _draw_skeleton(sk, lms, h, w)
                        _draw_trail(sk, list(left_trail), COLOR_LEFT)
                        _draw_trail(sk, list(right_trail), COLOR_RIGHT)
                    else:
                        ov = frame.copy()
                        sk = np.full((h, w, 3), BG_DARK, dtype=np.uint8)

                    uid = f"{prefix}{uuid.uuid4().hex[:8]}"
                    fn_ov = f"ov_{uid}.jpg"
                    fn_sk = f"sk_{uid}.jpg"
                    fn_raw = f"rw_{uid}.jpg"
                    cv2.imwrite(os.path.join(FRAMES_DIR, fn_ov), ov)
                    cv2.imwrite(os.path.join(FRAMES_DIR, fn_sk), sk)
                    cv2.imwrite(os.path.join(FRAMES_DIR, fn_raw), frame)

                    results.append({
                        "sample_idx": sample_idx,
                        "source_frame_idx": frame_idx,
                        "fn_overlay": fn_ov,
                        "fn_skeleton": fn_sk,
                        "fn_raw": fn_raw,
                        "timestamp": ts_sec,
                        **lm_data,
                    })
                    _emit_progress(progress_callback, "スイング区間を描画中", len(results), total_target)
                sample_idx += 1

            frame_idx += 1

    cap.release()
    return results


def process_video(video_path: str, interval_sec: float = 0.5, prefix: str = "", progress_callback=None) -> list[dict]:
    """
    動画を処理して2種類のフレーム画像を生成する。
      - overlay   : 元映像 + 骨格 + 手首軌跡
      - skeleton  : 暗背景 + 骨格 + 手首軌跡（棒人間のみ）
    戻り値に fn_overlay, fn_skeleton, timestamp, left_wrist, right_wrist を含む。
    """
    ensure_model()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("動画ファイルを開けませんでした")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = max(1, int(fps * interval_sec))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    total_samples = max(1, (total_frames + frame_interval - 1) // frame_interval) if total_frames else 1

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    results = []
    frame_idx = 0
    left_trail  = deque(maxlen=TRAIL_LEN)
    right_trail = deque(maxlen=TRAIL_LEN)

    with vision.PoseLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                ts_ms  = int((frame_idx / fps) * 1000)
                ts_sec = round(frame_idx / fps, 2)
                h, w   = frame.shape[:2]

                rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                det      = detector.detect_for_video(mp_image, ts_ms)

                lm_data = {
                    "left_wrist": None,
                    "right_wrist": None,
                    "right_elbow": None,
                    "keypoints": {},
                }

                if det.pose_landmarks:
                    lms = det.pose_landmarks[0]
                    lw  = lms[LM_LEFT_WRIST]
                    rw  = lms[LM_RIGHT_WRIST]

                    lw_pt = (int(lw.x * w), int(lw.y * h))
                    rw_pt = (int(rw.x * w), int(rw.y * h))
                    left_trail.append(lw_pt)
                    right_trail.append(rw_pt)

                    keypoints = _extract_keypoints(lms)
                    lm_data = {
                        "left_wrist": keypoints["left_wrist"],
                        "right_wrist": keypoints["right_wrist"],
                        "right_elbow": keypoints["right_elbow"],
                        "keypoints": keypoints,
                    }

                    # ── overlay frame ──
                    ov = frame.copy()
                    _draw_skeleton(ov, lms, h, w)
                    _draw_trail(ov, list(left_trail),  COLOR_LEFT)
                    _draw_trail(ov, list(right_trail), COLOR_RIGHT)

                    # ── skeleton-only frame ──
                    sk = np.full((h, w, 3), BG_DARK, dtype=np.uint8)
                    _draw_skeleton(sk, lms, h, w)
                    _draw_trail(sk, list(left_trail),  COLOR_LEFT)
                    _draw_trail(sk, list(right_trail), COLOR_RIGHT)

                else:
                    ov = frame.copy()
                    sk = np.full((h, w, 3), BG_DARK, dtype=np.uint8)

                uid    = f"{prefix}{uuid.uuid4().hex[:8]}"
                fn_ov  = f"ov_{uid}.jpg"
                fn_sk  = f"sk_{uid}.jpg"
                fn_raw = f"rw_{uid}.jpg"
                cv2.imwrite(os.path.join(FRAMES_DIR, fn_ov),  ov)
                cv2.imwrite(os.path.join(FRAMES_DIR, fn_sk),  sk)
                cv2.imwrite(os.path.join(FRAMES_DIR, fn_raw), frame)  # 骨格なし生フレーム

                results.append({
                    "fn_overlay":  fn_ov,
                    "fn_skeleton": fn_sk,
                    "fn_raw":      fn_raw,
                    "timestamp":   ts_sec,
                    **lm_data,
                })
                _emit_progress(progress_callback, "フレームを描画中", len(results), total_samples)

            frame_idx += 1

    cap.release()
    return results

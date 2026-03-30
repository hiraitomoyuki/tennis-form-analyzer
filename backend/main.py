import math
import os
import shutil
import tempfile
import uuid

import cv2
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from analyzer import analyze_frames, compare_analyses
from processor import FRAMES_DIR, clear_frames, process_video


app = Flask(__name__, static_folder="../frontend", static_url_path="")
CORS(app)

MAX_UPLOAD_BYTES = 500 * 1024 * 1024
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".MP4", ".MOV", ".AVI"}
VIDEOS_DIR = os.path.join(os.path.dirname(__file__), "temp_videos")
os.makedirs(VIDEOS_DIR, exist_ok=True)


def save_upload(file):
    ext = os.path.splitext(file.filename)[1]
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"対応形式は MP4, MOV, AVI のみです: {ext}")

    path = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4().hex}{ext}")
    file.save(path)

    if os.path.getsize(path) > MAX_UPLOAD_BYTES:
        os.remove(path)
        raise ValueError("ファイルサイズが500MBを超えています")

    return path


def clear_videos():
    for filename in os.listdir(VIDEOS_DIR):
        try:
            os.remove(os.path.join(VIDEOS_DIR, filename))
        except OSError:
            pass


def persist_video(src_path, prefix=""):
    ext = os.path.splitext(src_path)[1]
    filename = f"{prefix}{uuid.uuid4().hex[:8]}{ext}"
    target = os.path.join(VIDEOS_DIR, filename)
    shutil.copy2(src_path, target)
    return filename


@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/frames/<path:filename>")
def serve_frame(filename):
    return send_from_directory(FRAMES_DIR, filename)


@app.route("/videos/<path:filename>")
def serve_video(filename):
    return send_from_directory(VIDEOS_DIR, filename)


@app.route("/api/process", methods=["POST"])
def api_process():
    if "video" not in request.files:
        return jsonify({"error": "動画ファイルが見つかりません"}), 400

    path = None
    try:
        path = save_upload(request.files["video"])
        interval = float(request.form.get("interval", 0.5))
        clear_frames()
        clear_videos()
        frames = process_video(path, interval_sec=interval, prefix="")
        analysis = analyze_frames(frames)
        video_filename = persist_video(path)
        return jsonify({
            "frames": frames,
            "count": len(frames),
            "analysis": analysis,
            "video_url": f"/videos/{video_filename}",
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"処理エラー: {exc}"}), 500
    finally:
        if path and os.path.exists(path):
            os.remove(path)


@app.route("/api/compare", methods=["POST"])
def api_compare():
    if "player" not in request.files or "pro" not in request.files:
        return jsonify({"error": "player と pro の動画が必要です"}), 400

    player_path = None
    pro_path = None
    try:
        player_path = save_upload(request.files["player"])
        pro_path = save_upload(request.files["pro"])
        interval = float(request.form.get("interval", 0.5))

        clear_frames()
        clear_videos()
        player_frames = process_video(player_path, interval_sec=interval, prefix="p1_")
        pro_frames = process_video(pro_path, interval_sec=interval, prefix="p2_")
        player_video = persist_video(player_path, prefix="player_")
        pro_video = persist_video(pro_path, prefix="pro_")

        player_analysis = analyze_frames(player_frames)
        pro_analysis = analyze_frames(pro_frames)

        return jsonify({
            "player": {
                "frames": player_frames,
                "count": len(player_frames),
                "analysis": player_analysis,
                "video_url": f"/videos/{player_video}",
            },
            "pro": {
                "frames": pro_frames,
                "count": len(pro_frames),
                "analysis": pro_analysis,
                "video_url": f"/videos/{pro_video}",
            },
            "comparison": compare_analyses(player_analysis, pro_analysis),
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"処理エラー: {exc}"}), 500
    finally:
        for path in (player_path, pro_path):
            if path and os.path.exists(path):
                os.remove(path)


@app.route("/api/detect_racket", methods=["POST"])
def api_detect_racket():
    from racket_detector import detect_racket_in_frames

    data = request.get_json()
    if not data or "frames" not in data:
        return jsonify({"error": "frames が必要です"}), 400

    try:
        trail = detect_racket_in_frames(data["frames"], FRAMES_DIR)
        detected = sum(1 for point in trail if not point["lost"])
        return jsonify({"trail": trail, "detected": detected, "total": len(trail)})
    except Exception as exc:
        return jsonify({"error": f"検出エラー: {exc}"}), 500


@app.route("/api/track_auto", methods=["POST"])
def api_track_auto():
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON が必要です"}), 400

    frames = data.get("frames", [])
    scale = float(data.get("scale", 0.9))
    start_idx = int(data.get("start_idx", 0))

    if not frames:
        return jsonify({"error": "フレーム情報が空です"}), 400

    for idx in range(start_idx, len(frames)):
        if frames[idx].get("right_wrist") and frames[idx].get("right_elbow"):
            start_idx = idx
            break
    else:
        return jsonify({"error": "右手首と右肘が見つかるフレームがありません"}), 400

    def estimate_head(frame_info, img_w, img_h):
        right_wrist = frame_info["right_wrist"]
        right_elbow = frame_info["right_elbow"]
        wrist_x, wrist_y = right_wrist["x"] * img_w, right_wrist["y"] * img_h
        elbow_x, elbow_y = right_elbow["x"] * img_w, right_elbow["y"] * img_h
        dx, dy = wrist_x - elbow_x, wrist_y - elbow_y
        arm_len = math.hypot(dx, dy) or 1
        head_x = wrist_x + dx / arm_len * arm_len * scale
        head_y = wrist_y + dy / arm_len * arm_len * scale
        return int(head_x), int(head_y)

    first_info = frames[start_idx]
    first_img = cv2.imread(os.path.join(FRAMES_DIR, first_info["fn_raw"]))
    if first_img is None:
        return jsonify({"error": "開始フレームの画像を読み込めません"}), 400

    img_h, img_w = first_img.shape[:2]
    box_size = max(40, int(min(img_w, img_h) * 0.06))

    def make_bbox(center_x, center_y):
        x1 = max(0, center_x - box_size // 2)
        y1 = max(0, center_y - box_size // 2)
        x1 = min(x1, img_w - box_size)
        y1 = min(y1, img_h - box_size)
        return (x1, y1, box_size, box_size)

    head_x, head_y = estimate_head(first_info, img_w, img_h)
    tracker = cv2.TrackerCSRT_create()
    tracker.init(first_img, make_bbox(head_x, head_y))

    trail = [{
        "idx": start_idx,
        "x": round(head_x / img_w, 5),
        "y": round(head_y / img_h, 5),
        "lost": False,
    }]

    consecutive_lost = 0
    max_lost = 3

    for idx in range(start_idx + 1, len(frames)):
        info = frames[idx]
        frame = cv2.imread(os.path.join(FRAMES_DIR, info["fn_raw"]))
        if frame is None:
            break

        ok, bbox = tracker.update(frame)
        if ok:
            consecutive_lost = 0
            next_x = bbox[0] + bbox[2] / 2
            next_y = bbox[1] + bbox[3] / 2
            trail.append({
                "idx": idx,
                "x": round(next_x / img_w, 5),
                "y": round(next_y / img_h, 5),
                "lost": False,
            })
            continue

        consecutive_lost += 1
        trail.append({"idx": idx, "x": None, "y": None, "lost": True})

        if consecutive_lost >= max_lost and info.get("right_wrist") and info.get("right_elbow"):
            reset_x, reset_y = estimate_head(info, img_w, img_h)
            tracker = cv2.TrackerCSRT_create()
            tracker.init(frame, make_bbox(reset_x, reset_y))
            consecutive_lost = 0
            trail[-1] = {
                "idx": idx,
                "x": round(reset_x / img_w, 5),
                "y": round(reset_y / img_h, 5),
                "lost": False,
            }

    return jsonify({"trail": trail, "start_idx": start_idx})


@app.route("/api/track", methods=["POST"])
def api_track():
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON が必要です"}), 400

    raw_frames = data.get("raw_frames", [])
    start_idx = int(data.get("start_idx", 0))
    click_x = float(data.get("click_x", 0))
    click_y = float(data.get("click_y", 0))

    if not raw_frames or start_idx >= len(raw_frames):
        return jsonify({"error": "フレーム情報が不正です"}), 400

    first_path = os.path.join(FRAMES_DIR, raw_frames[start_idx])
    first_frame = cv2.imread(first_path)
    if first_frame is None:
        return jsonify({"error": "開始フレームの画像を読み込めません"}), 400

    height, width = first_frame.shape[:2]
    box_w = max(30, int(width * 0.04))
    box_h = max(30, int(height * 0.04))
    center_x = int(click_x * width)
    center_y = int(click_y * height)
    x1 = max(0, min(center_x - box_w // 2, width - box_w))
    y1 = max(0, min(center_y - box_h // 2, height - box_h))

    tracker = cv2.TrackerCSRT_create()
    tracker.init(first_frame, (x1, y1, box_w, box_h))

    trail = [{"idx": start_idx, "x": click_x, "y": click_y, "lost": False}]

    for idx in range(start_idx + 1, len(raw_frames)):
        frame = cv2.imread(os.path.join(FRAMES_DIR, raw_frames[idx]))
        if frame is None:
            break

        ok, bbox = tracker.update(frame)
        if ok:
            next_x = (bbox[0] + bbox[2] / 2) / width
            next_y = (bbox[1] + bbox[3] / 2) / height
            trail.append({"idx": idx, "x": round(next_x, 5), "y": round(next_y, 5), "lost": False})
        else:
            trail.append({"idx": idx, "x": None, "y": None, "lost": True})

    return jsonify({"trail": trail})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

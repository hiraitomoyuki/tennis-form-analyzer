import math
import os
import shutil
import tempfile
import threading
import time
import uuid

import cv2
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from analyzer import analyze_frames, analyze_session, compare_analyses
from processor import (
    FRAMES_DIR,
    get_video_stats,
    process_video,
    render_selected_samples,
    scan_video,
)


app = Flask(__name__, static_folder="../frontend", static_url_path="")
CORS(app)

MAX_UPLOAD_BYTES = 4 * 1024 * 1024 * 1024
LONG_VIDEO_SAMPLE_THRESHOLD = 1500
SWING_PADDING_FRAMES = 2
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".MP4", ".MOV", ".AVI"}
VIDEOS_DIR = os.path.join(os.path.dirname(__file__), "temp_videos")
os.makedirs(VIDEOS_DIR, exist_ok=True)

JOBS = {}
JOB_LOCK = threading.Lock()


def save_upload(file):
    ext = os.path.splitext(file.filename)[1]
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"未対応の形式です。MP4 / MOV / AVI を使用してください: {ext}")

    path = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4().hex}{ext}")
    file.save(path)

    if os.path.getsize(path) > MAX_UPLOAD_BYTES:
        os.remove(path)
        raise ValueError("ファイルサイズが現在の上限 4GB を超えています。")

    return path


def persist_video(src_path, prefix=""):
    ext = os.path.splitext(src_path)[1]
    filename = f"{prefix}{uuid.uuid4().hex[:8]}{ext}"
    target = os.path.join(VIDEOS_DIR, filename)
    shutil.copy2(src_path, target)
    return filename


def estimate_sample_count(video_path, interval_sec):
    stats = get_video_stats(video_path)
    fps = stats["fps"] or 30.0
    frame_interval = max(1, int(fps * interval_sec))
    total_frames = stats["total_frames"] or 0
    if total_frames <= 0:
        return 0, stats
    sample_count = (total_frames + frame_interval - 1) // frame_interval
    return sample_count, stats


def select_swing_sample_indexes(session, total_samples, padding_frames=2):
    keep = set()
    for swing in session.get("swings", []):
        start_idx = max(0, swing["start_idx"] - padding_frames)
        end_idx = min(total_samples - 1, swing["end_idx"] + padding_frames)
        keep.update(range(start_idx, end_idx + 1))

    if not keep:
        keep.update(range(total_samples))

    return sorted(keep)


def remap_session_for_compact_view(session, kept_sample_idxs, original_count):
    index_map = {sample_idx: idx for idx, sample_idx in enumerate(kept_sample_idxs)}
    remapped_swings = []
    for swing in session.get("swings", []):
        remapped = dict(swing)
        remapped["start_idx"] = index_map.get(swing["start_idx"], 0)
        remapped["end_idx"] = index_map.get(swing["end_idx"], 0)
        remapped["peak_idx"] = index_map.get(swing["peak_idx"], remapped["start_idx"])
        remapped_swings.append(remapped)

    summary = dict(session.get("summary") or {})
    summary.update({
        "original_frame_count": original_count,
        "rendered_frame_count": len(kept_sample_idxs),
        "compacted": len(kept_sample_idxs) < original_count,
    })

    notes = list(session.get("notes") or [])
    if len(kept_sample_idxs) < original_count:
        notes.append("長時間動画モードでは、解析精度を維持したまま表示用に検出スイング区間だけを残しています。")

    return {
        "summary": summary,
        "highlights": list(session.get("highlights") or []),
        "notes": notes,
        "swings": remapped_swings,
    }


def _job_snapshot(job_id):
    with JOB_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return None
        return {
            "job_id": job_id,
            "status": job["status"],
            "progress": job["progress"],
            "message": job["message"],
            "result": job.get("result"),
            "error": job.get("error"),
        }


def create_job(kind):
    job_id = uuid.uuid4().hex
    with JOB_LOCK:
        JOBS[job_id] = {
            "kind": kind,
            "status": "queued",
            "progress": 0,
            "message": "待機中",
            "result": None,
            "error": None,
            "created_at": time.time(),
        }
    return job_id


def update_job(job_id, *, status=None, progress=None, message=None, result=None, error=None):
    with JOB_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        if status is not None:
            job["status"] = status
        if progress is not None:
            job["progress"] = max(0, min(100, int(progress)))
        if message is not None:
            job["message"] = message
        if result is not None:
            job["result"] = result
        if error is not None:
            job["error"] = error
        job["updated_at"] = time.time()


def make_progress_reporter(job_id):
    def report(progress, message):
        update_job(job_id, status="running", progress=progress, message=message)

    return report


def run_background_job(job_id, worker, *args):
    def _runner():
        try:
            update_job(job_id, status="running", progress=1, message="開始中")
            result = worker(job_id, *args)
            update_job(job_id, status="completed", progress=100, message="完了", result=result)
        except Exception as exc:
            update_job(job_id, status="failed", progress=100, message="失敗", error=str(exc))

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()


def build_single_analysis_payload(video_path, interval_sec, report_progress):
    report_progress(2, "動画情報を確認中")
    estimated_samples, video_stats = estimate_sample_count(video_path, interval_sec)
    compact_mode = estimated_samples > LONG_VIDEO_SAMPLE_THRESHOLD

    if compact_mode:
        scanned_frames = scan_video(
            video_path,
            interval_sec=interval_sec,
            progress_callback=lambda stage, current, total: report_progress(5 + (50 * current / max(1, total)), stage),
        )
        report_progress(58, "スイング区間を解析中")
        raw_session = analyze_session(scanned_frames)
        report_progress(65, "表示するスイング区間を選択中")
        keep_idxs = select_swing_sample_indexes(raw_session, len(scanned_frames), SWING_PADDING_FRAMES)
        frames = render_selected_samples(
            video_path,
            interval_sec=interval_sec,
            selected_sample_idxs=keep_idxs,
            prefix="",
            progress_callback=lambda stage, current, total: report_progress(68 + (24 * current / max(1, total)), stage),
        )
        report_progress(94, "表示用フレームを再解析中")
        analysis = analyze_frames(frames)
        session = remap_session_for_compact_view(raw_session, keep_idxs, len(scanned_frames))
    else:
        frames = process_video(
            video_path,
            interval_sec=interval_sec,
            prefix="",
            progress_callback=lambda stage, current, total: report_progress(5 + (85 * current / max(1, total)), stage),
        )
        report_progress(92, "スイングタイミングを解析中")
        analysis = analyze_frames(frames)
        session = analyze_session(frames, analysis)
        session["summary"] = dict(session.get("summary") or {})
        session["summary"].update({
            "original_frame_count": len(frames),
            "rendered_frame_count": len(frames),
            "compacted": False,
        })

    report_progress(98, "結果をまとめています")
    session["summary"]["video_duration_sec"] = video_stats["duration_sec"]
    session["summary"]["sampled_frame_count"] = estimated_samples or len(frames)

    return {
        "frames": frames,
        "count": len(frames),
        "analysis": analysis,
        "session": session,
    }


def process_single_job(job_id, video_path, interval_sec):
    report_progress = make_progress_reporter(job_id)
    try:
        payload = build_single_analysis_payload(video_path, interval_sec, report_progress)
        report_progress(99, "元動画を保存しています")
        video_filename = persist_video(video_path)
        payload["video_url"] = f"/videos/{video_filename}"
        return payload
    finally:
        if os.path.exists(video_path):
            os.remove(video_path)


def process_compare_job(job_id, player_path, pro_path, interval_sec):
    report_progress = make_progress_reporter(job_id)
    try:
        player_frames = process_video(
            player_path,
            interval_sec=interval_sec,
            prefix="p1_",
            progress_callback=lambda stage, current, total: report_progress(5 + (42 * current / max(1, total)), f"あなたの動画: {stage}"),
        )
        report_progress(48, "あなたの動画を解析中")
        player_analysis = analyze_frames(player_frames)

        pro_frames = process_video(
            pro_path,
            interval_sec=interval_sec,
            prefix="p2_",
            progress_callback=lambda stage, current, total: report_progress(52 + (42 * current / max(1, total)), f"お手本動画: {stage}"),
        )
        report_progress(95, "お手本動画を解析中")
        pro_analysis = analyze_frames(pro_frames)
        report_progress(98, "比較結果をまとめています")

        player_video = persist_video(player_path, prefix="player_")
        pro_video = persist_video(pro_path, prefix="pro_")

        return {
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
        }
    finally:
        for cleanup_path in (player_path, pro_path):
            if cleanup_path and os.path.exists(cleanup_path):
                os.remove(cleanup_path)


@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/frames/<path:filename>")
def serve_frame(filename):
    return send_from_directory(FRAMES_DIR, filename)


@app.route("/videos/<path:filename>")
def serve_video(filename):
    return send_from_directory(VIDEOS_DIR, filename)


@app.route("/api/jobs/<job_id>", methods=["GET"])
def api_job_status(job_id):
    snapshot = _job_snapshot(job_id)
    if not snapshot:
        return jsonify({"error": "ジョブが見つかりません。"}), 404
    return jsonify(snapshot)


@app.route("/api/process", methods=["POST"])
def api_process():
    if "video" not in request.files:
        return jsonify({"error": "動画ファイルが必要です。"}), 400

    try:
        path = save_upload(request.files["video"])
        interval = float(request.form.get("interval", 0.5))
        job_id = create_job("single")
        run_background_job(job_id, process_single_job, path, interval)
        return jsonify({"job_id": job_id}), 202
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"処理エラー: {exc}"}), 500


@app.route("/api/compare", methods=["POST"])
def api_compare():
    if "player" not in request.files or "pro" not in request.files:
        return jsonify({"error": "比較には自分の動画とお手本動画の両方が必要です。"}), 400

    try:
        player_path = save_upload(request.files["player"])
        pro_path = save_upload(request.files["pro"])
        interval = float(request.form.get("interval", 0.5))
        job_id = create_job("compare")
        run_background_job(job_id, process_compare_job, player_path, pro_path, interval)
        return jsonify({"job_id": job_id}), 202
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"比較エラー: {exc}"}), 500


@app.route("/api/detect_racket", methods=["POST"])
def api_detect_racket():
    from racket_detector import detect_racket_in_frames

    data = request.get_json()
    if not data or "frames" not in data:
        return jsonify({"error": "frames が必要です。"}), 400

    try:
        trail = detect_racket_in_frames(data["frames"], FRAMES_DIR)
        detected = sum(1 for point in trail if not point["lost"])
        return jsonify({"trail": trail, "detected": detected, "total": len(trail)})
    except Exception as exc:
        return jsonify({"error": f"ラケット検出エラー: {exc}"}), 500


@app.route("/api/track_auto", methods=["POST"])
def api_track_auto():
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON ボディが必要です。"}), 400

    frames = data.get("frames", [])
    scale = float(data.get("scale", 0.9))
    start_idx = int(data.get("start_idx", 0))

    if not frames:
        return jsonify({"error": "フレーム情報が必要です。"}), 400

    for idx in range(start_idx, len(frames)):
        if frames[idx].get("right_wrist") and frames[idx].get("right_elbow"):
            start_idx = idx
            break
    else:
        return jsonify({"error": "右手首と右肘の両方が取れているフレームが見つかりません。"}), 400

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
        return jsonify({"error": "先頭フレームの画像を読み込めませんでした。"}), 400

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
        return jsonify({"error": "JSON ボディが必要です。"}), 400

    raw_frames = data.get("raw_frames", [])
    start_idx = int(data.get("start_idx", 0))
    click_x = float(data.get("click_x", 0))
    click_y = float(data.get("click_y", 0))

    if not raw_frames or start_idx >= len(raw_frames):
        return jsonify({"error": "フレーム情報が不正です。"}), 400

    first_path = os.path.join(FRAMES_DIR, raw_frames[start_idx])
    first_frame = cv2.imread(first_path)
    if first_frame is None:
        return jsonify({"error": "先頭フレームの画像を読み込めませんでした。"}), 400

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

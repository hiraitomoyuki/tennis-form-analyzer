import math


def _point(frame, name):
    keypoints = frame.get("keypoints") or {}
    point = keypoints.get(name)
    if not point:
        return None
    x = point.get("x")
    y = point.get("y")
    if x is None or y is None:
        return None
    return {"x": float(x), "y": float(y)}


def _midpoint(a, b):
    if not a or not b:
        return None
    return {"x": (a["x"] + b["x"]) / 2, "y": (a["y"] + b["y"]) / 2}


def _distance(a, b):
    if not a or not b:
        return None
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def _joint_angle(a, b, c):
    if not a or not b or not c:
        return None
    abx = a["x"] - b["x"]
    aby = a["y"] - b["y"]
    cbx = c["x"] - b["x"]
    cby = c["y"] - b["y"]
    ab_len = math.hypot(abx, aby)
    cb_len = math.hypot(cbx, cby)
    if ab_len == 0 or cb_len == 0:
        return None
    cos_val = (abx * cbx + aby * cby) / (ab_len * cb_len)
    cos_val = max(-1.0, min(1.0, cos_val))
    return math.degrees(math.acos(cos_val))


def _trunk_tilt_deg(hip_center, shoulder_center):
    if not hip_center or not shoulder_center:
        return None
    dx = shoulder_center["x"] - hip_center["x"]
    dy = hip_center["y"] - shoulder_center["y"]
    if dx == 0 and dy == 0:
        return None
    return math.degrees(math.atan2(dx, dy))


def _round_or_none(value, digits=1):
    if value is None:
        return None
    return round(float(value), digits)


def _safe_ms(delta_sec):
    if delta_sec is None:
        return None
    return int(round(delta_sec * 1000))


def _select_peak(metrics, key):
    best = None
    for metric in metrics:
        value = metric.get(key)
        if value is None:
            continue
        if best is None or value > best[key]:
            best = metric
    return best


def _peak_time(metrics, key):
    peak = _select_peak(metrics, key)
    if not peak:
        return None, None
    return peak["idx"], peak["timestamp"]


def _format_tone(value, good_min=None, warn_min=None, inverse=False):
    if value is None:
        return "neutral"
    if inverse:
        if good_min is not None and value <= good_min:
            return "good"
        if warn_min is not None and value <= warn_min:
            return "warn"
        return "bad"
    if good_min is not None and value >= good_min:
        return "good"
    if warn_min is not None and value >= warn_min:
        return "warn"
    return "bad"


def _infer_dominant_axis(frames):
    wrist_points = [_point(frame, "right_wrist") for frame in frames]
    valid = [point for point in wrist_points if point]
    if len(valid) < 2:
        return "x"
    range_x = max(point["x"] for point in valid) - min(point["x"] for point in valid)
    range_y = max(point["y"] for point in valid) - min(point["y"] for point in valid)
    return "x" if range_x >= range_y else "y"


def _mean(values):
    valid = [value for value in values if value is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)


def _stddev(values):
    valid = [value for value in values if value is not None]
    if len(valid) < 2:
        return 0.0
    mean_value = sum(valid) / len(valid)
    variance = sum((value - mean_value) ** 2 for value in valid) / len(valid)
    return math.sqrt(variance)


def _percentile(values, ratio):
    valid = sorted(value for value in values if value is not None)
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0]
    pos = (len(valid) - 1) * ratio
    lower = int(math.floor(pos))
    upper = int(math.ceil(pos))
    if lower == upper:
        return valid[lower]
    weight = pos - lower
    return valid[lower] * (1 - weight) + valid[upper] * weight


def _moving_average(values, window_size=3):
    if not values:
        return []
    result = []
    radius = max(0, window_size // 2)
    for idx in range(len(values)):
        start = max(0, idx - radius)
        end = min(len(values), idx + radius + 1)
        chunk = [value for value in values[start:end] if value is not None]
        result.append(sum(chunk) / len(chunk) if chunk else 0.0)
    return result


def _collect_frame_metrics(frames, dominant_axis):
    metrics = []
    axis_key = "x" if dominant_axis == "x" else "y"

    for idx, frame in enumerate(frames):
        left_shoulder = _point(frame, "left_shoulder")
        right_shoulder = _point(frame, "right_shoulder")
        left_hip = _point(frame, "left_hip")
        right_hip = _point(frame, "right_hip")
        right_elbow = _point(frame, "right_elbow")
        right_wrist = _point(frame, "right_wrist")

        shoulder_center = _midpoint(left_shoulder, right_shoulder)
        hip_center = _midpoint(left_hip, right_hip)

        shoulder_width = _distance(left_shoulder, right_shoulder)
        hip_width = _distance(left_hip, right_hip)
        candidates = [value for value in (shoulder_width, hip_width) if value]
        body_scale = max(candidates) if candidates else None

        metric = {
            "idx": idx,
            "timestamp": frame.get("timestamp"),
            "dominant_axis_pos": shoulder_center[axis_key] if shoulder_center else None,
            "hip_axis_pos": hip_center[axis_key] if hip_center else None,
            "wrist_axis_pos": right_wrist[axis_key] if right_wrist else None,
            "body_scale": body_scale,
            "hip_speed": None,
            "shoulder_speed": None,
            "wrist_speed": None,
            "right_elbow_angle_deg": _joint_angle(right_shoulder, right_elbow, right_wrist),
            "trunk_tilt_deg": _trunk_tilt_deg(hip_center, shoulder_center),
        }
        metrics.append(metric)

    for idx in range(1, len(metrics)):
        prev_metric = metrics[idx - 1]
        metric = metrics[idx]
        dt = (metric["timestamp"] or 0) - (prev_metric["timestamp"] or 0)
        if dt <= 0:
            continue

        scale_values = [value for value in (metric["body_scale"], prev_metric["body_scale"]) if value]
        body_scale = sum(scale_values) / len(scale_values) if scale_values else None
        if not body_scale or body_scale < 0.03:
            body_scale = 0.03

        for pos_key, speed_key in (
            ("hip_axis_pos", "hip_speed"),
            ("dominant_axis_pos", "shoulder_speed"),
            ("wrist_axis_pos", "wrist_speed"),
        ):
            prev_value = prev_metric.get(pos_key)
            cur_value = metric.get(pos_key)
            if prev_value is None or cur_value is None:
                continue
            metric[speed_key] = abs(cur_value - prev_value) / dt / body_scale

    for metric in metrics:
        for key in ("hip_speed", "shoulder_speed", "wrist_speed", "right_elbow_angle_deg", "trunk_tilt_deg"):
            metric[key] = _round_or_none(metric[key], 1)

    return metrics


def _build_analysis(metrics, dominant_axis):
    hip_idx, hip_time = _peak_time(metrics, "hip_speed")
    shoulder_idx, shoulder_time = _peak_time(metrics, "shoulder_speed")
    wrist_idx, wrist_time = _peak_time(metrics, "wrist_speed")
    impact_idx = wrist_idx

    hip_to_shoulder_sec = None
    shoulder_to_wrist_sec = None
    if hip_time is not None and shoulder_time is not None:
        hip_to_shoulder_sec = shoulder_time - hip_time
    if shoulder_time is not None and wrist_time is not None:
        shoulder_to_wrist_sec = wrist_time - shoulder_time

    impact_metric = metrics[impact_idx] if impact_idx is not None else None

    transfer_ratio = None
    shoulder_peak = _select_peak(metrics, "shoulder_speed")
    wrist_peak = _select_peak(metrics, "wrist_speed")
    if shoulder_peak and wrist_peak and shoulder_peak["shoulder_speed"]:
        transfer_ratio = wrist_peak["wrist_speed"] / shoulder_peak["shoulder_speed"]

    sampling_interval = None
    timestamps = [metric.get("timestamp") for metric in metrics if metric.get("timestamp") is not None]
    if len(timestamps) >= 2:
        gaps = []
        for idx in range(1, len(timestamps)):
            gap = timestamps[idx] - timestamps[idx - 1]
            if gap > 0:
                gaps.append(gap)
        if gaps:
            sampling_interval = sum(gaps) / len(gaps)

    score = 100
    if hip_to_shoulder_sec is None or shoulder_to_wrist_sec is None:
        score -= 35
    else:
        if hip_to_shoulder_sec <= 0:
            score -= 30
        elif hip_to_shoulder_sec > 0.25:
            score -= 10

        if shoulder_to_wrist_sec <= 0:
            score -= 30
        elif shoulder_to_wrist_sec > 0.25:
            score -= 10

    if transfer_ratio is not None and transfer_ratio < 1.15:
        score -= 15

    impact_elbow_angle = impact_metric["right_elbow_angle_deg"] if impact_metric else None
    if impact_elbow_angle is not None and impact_elbow_angle < 145:
        score -= 10

    impact_trunk_tilt = impact_metric["trunk_tilt_deg"] if impact_metric else None
    if impact_trunk_tilt is not None and abs(impact_trunk_tilt) > 25:
        score -= 10

    score = max(0, min(100, int(round(score))))

    if (
        hip_to_shoulder_sec is not None
        and shoulder_to_wrist_sec is not None
        and hip_to_shoulder_sec > 0
        and shoulder_to_wrist_sec > 0
    ):
        sequence_label = "腰 -> 肩 -> 手首"
    elif hip_to_shoulder_sec is not None and hip_to_shoulder_sec <= 0:
        sequence_label = "上半身が先行"
    elif shoulder_to_wrist_sec is not None and shoulder_to_wrist_sec <= 0:
        sequence_label = "手打ち傾向"
    else:
        sequence_label = "シーケンス不明"

    notes = []
    if hip_to_shoulder_sec is None or shoulder_to_wrist_sec is None:
        notes.append("姿勢の時系列が十分に取れていないため、運動連鎖の判定は一部のみ有効です。")
    else:
        if hip_to_shoulder_sec <= 0:
            notes.append("肩のピークが腰より先に来ています。胸を開く前に下半身主導をもう少し早く作りましょう。")
        elif hip_to_shoulder_sec < 0.04:
            notes.append("腰から肩への分離はありますが短めです。ほどく前のタメをもう少し長く保てそうです。")
        else:
            notes.append("腰が肩より先に動き出しており、運動連鎖としては良い土台があります。")

        if shoulder_to_wrist_sec <= 0:
            notes.append("体幹の加速が終わる前にラケット側の腕が先に走っています。")
        elif shoulder_to_wrist_sec < 0.04:
            notes.append("肩から手首へのラグはありますが短めです。手のリリースをもう少し遅らせたいです。")
        else:
            notes.append("肩のあとに手首が加速していて、ラケット側への伝達ができています。")

    if transfer_ratio is not None:
        if transfer_ratio < 1.15:
            notes.append("肩のあとで手首速度があまり伸びていません。まだ手打ち寄りに見えます。")
        elif transfer_ratio >= 1.45:
            notes.append("体幹から手元へ速度がしっかり伝わっており、良い伝達パターンです。")

    if impact_elbow_angle is not None and impact_elbow_angle < 145:
        notes.append("インパクト時に打球側の腕がやや曲がっています。少し前へ届かせる意識が有効かもしれません。")

    if impact_trunk_tilt is not None and abs(impact_trunk_tilt) > 25:
        notes.append("インパクト付近で体幹の傾きが大きめです。横方向へのバランス崩れがないか確認したいです。")

    if sampling_interval is not None and sampling_interval > 0.25:
        notes.append("長時間動画では 0.1 秒か 0.25 秒間隔の方が連鎖タイミングを安定して見られます。")

    highlights = [
        {
            "label": "連鎖スコア",
            "value": score,
            "unit": "pt",
            "tone": _format_tone(score, good_min=80, warn_min=60),
        },
        {
            "label": "腰→肩のラグ",
            "value": _safe_ms(hip_to_shoulder_sec),
            "unit": "ms",
            "tone": _format_tone(_safe_ms(hip_to_shoulder_sec), good_min=40, warn_min=10),
        },
        {
            "label": "肩→手首のラグ",
            "value": _safe_ms(shoulder_to_wrist_sec),
            "unit": "ms",
            "tone": _format_tone(_safe_ms(shoulder_to_wrist_sec), good_min=40, warn_min=10),
        },
        {
            "label": "伝達率",
            "value": _round_or_none(transfer_ratio, 2),
            "unit": "x",
            "tone": _format_tone(transfer_ratio, good_min=1.45, warn_min=1.15),
        },
    ]

    summary = {
        "kinetic_chain_score": score,
        "sequence_label": sequence_label,
        "dominant_axis": dominant_axis,
        "hip_peak_time": _round_or_none(hip_time, 2),
        "shoulder_peak_time": _round_or_none(shoulder_time, 2),
        "wrist_peak_time": _round_or_none(wrist_time, 2),
        "impact_time": _round_or_none(wrist_time, 2),
        "hip_to_shoulder_ms": _safe_ms(hip_to_shoulder_sec),
        "shoulder_to_wrist_ms": _safe_ms(shoulder_to_wrist_sec),
        "transfer_ratio": _round_or_none(transfer_ratio, 2),
        "impact_elbow_angle_deg": _round_or_none(impact_elbow_angle, 1),
        "impact_trunk_tilt_deg": _round_or_none(impact_trunk_tilt, 1),
        "sampling_interval_sec": _round_or_none(sampling_interval, 2),
        "peak_wrist_speed": wrist_peak["wrist_speed"] if wrist_peak else None,
        "frame_count": len(metrics),
    }

    return {
        "summary": summary,
        "highlights": highlights,
        "notes": notes,
        "frame_metrics": metrics,
    }


def analyze_frames(frames):
    dominant_axis = _infer_dominant_axis(frames)
    metrics = _collect_frame_metrics(frames, dominant_axis)
    analysis = _build_analysis(metrics, dominant_axis)
    swing_type = _classify_swing(frames, analysis)
    analysis["summary"]["swing_type_code"] = swing_type["code"]
    analysis["summary"]["swing_type_label"] = swing_type["label"]
    analysis["summary"]["swing_type_confidence"] = swing_type["confidence"]
    return analysis


def _compact_analysis(analysis, include_frame_metrics=False):
    compact = {
        "summary": (analysis or {}).get("summary") or {},
        "highlights": (analysis or {}).get("highlights") or [],
        "notes": (analysis or {}).get("notes") or [],
    }
    if include_frame_metrics:
        compact["frame_metrics"] = (analysis or {}).get("frame_metrics") or []
    return compact


def _activity_score(metric):
    wrist = metric.get("wrist_speed") or 0.0
    shoulder = metric.get("shoulder_speed") or 0.0
    hip = metric.get("hip_speed") or 0.0
    return wrist + shoulder * 0.7 + hip * 0.4


def _sign(value, threshold=0.0):
    if value is None:
        return 0
    if value > threshold:
        return 1
    if value < -threshold:
        return -1
    return 0


def _path_distance(points):
    total = 0.0
    prev = None
    for point in points:
        if not point:
            continue
        if prev:
            total += _distance(prev, point) or 0.0
        prev = point
    return total


def _classify_swing(frames, analysis):
    metrics = (analysis or {}).get("frame_metrics") or []
    if not frames or not metrics:
        return {
            "code": "unknown",
            "label": "不明",
            "confidence": 0.0,
            "reasons": [],
        }

    wrist_points = [_point(frame, "right_wrist") for frame in frames]
    shoulder_pairs = [
        (_point(frame, "left_shoulder"), _point(frame, "right_shoulder"))
        for frame in frames
    ]
    shoulder_centers = [_midpoint(left, right) for left, right in shoulder_pairs]
    body_scales = [
        _distance(left, right) or _distance(_point(frame, "left_hip"), _point(frame, "right_hip"))
        for frame, (left, right) in zip(frames, shoulder_pairs)
    ]

    valid_wrist = [point for point in wrist_points if point]
    valid_scale = [scale for scale in body_scales if scale]
    if len(valid_wrist) < 2 or not valid_scale:
        return {
            "code": "unknown",
            "label": "不明",
            "confidence": 0.0,
            "reasons": [],
        }

    body_scale = _mean(valid_scale) or 0.18
    duration_sec = ((frames[-1].get("timestamp") or 0) - (frames[0].get("timestamp") or 0)) if len(frames) >= 2 else 0.0
    impact_metric = _select_peak(metrics, "wrist_speed") or metrics[min(len(metrics) - 1, len(metrics) // 2)]
    impact_idx = impact_metric["idx"]

    impact_wrist = wrist_points[impact_idx] if impact_idx < len(wrist_points) else None
    impact_shoulder_center = shoulder_centers[impact_idx] if impact_idx < len(shoulder_centers) else None
    impact_left_shoulder, impact_right_shoulder = shoulder_pairs[impact_idx]

    wrist_range_x = max(point["x"] for point in valid_wrist) - min(point["x"] for point in valid_wrist)
    wrist_range_y = max(point["y"] for point in valid_wrist) - min(point["y"] for point in valid_wrist)
    path_distance = _path_distance(wrist_points)

    max_shoulder_lift = 0.0
    for wrist, shoulder_center in zip(wrist_points, shoulder_centers):
        if wrist and shoulder_center:
            max_shoulder_lift = max(max_shoulder_lift, shoulder_center["y"] - wrist["y"])

    impact_offset_x = None
    if impact_wrist and impact_shoulder_center:
        impact_offset_x = impact_wrist["x"] - impact_shoulder_center["x"]

    dominant_side_sign = 0
    if impact_left_shoulder and impact_right_shoulder:
        dominant_side_sign = _sign(impact_right_shoulder["x"] - impact_left_shoulder["x"], body_scale * 0.05)
    if dominant_side_sign == 0:
        dominant_side_sign = 1

    same_side_contact = _sign(impact_offset_x, body_scale * 0.08) == dominant_side_sign if impact_offset_x is not None else False
    vertical_bias = wrist_range_y > wrist_range_x * 1.1
    compact_swing = duration_sec <= 0.55 and (path_distance / body_scale) <= 3.2
    high_contact = max_shoulder_lift >= body_scale * 0.45

    reasons = []
    if high_contact:
        reasons.append("打点が肩より高い")
    if vertical_bias:
        reasons.append("縦方向の移動が大きい")
    if compact_swing:
        reasons.append("動きがコンパクト")
    if same_side_contact:
        reasons.append("利き腕側で打点を取っている")
    elif impact_offset_x is not None:
        reasons.append("体の前を横切る打点")

    if high_contact and vertical_bias and duration_sec >= 0.45:
        confidence = min(0.96, 0.62 + (max_shoulder_lift / max(body_scale, 0.01)) * 0.18)
        return {
            "code": "serve",
            "label": "サーブ",
            "confidence": round(confidence, 2),
            "reasons": reasons,
        }

    if compact_swing:
        confidence = 0.62 + min(0.22, max(0.0, 0.55 - duration_sec))
        return {
            "code": "forehand_volley" if same_side_contact else "backhand_volley",
            "label": "フォアボレー" if same_side_contact else "バックボレー",
            "confidence": round(min(0.93, confidence), 2),
            "reasons": reasons,
        }

    confidence = 0.58 + min(0.24, abs(impact_offset_x or 0.0) / max(body_scale, 0.01))
    return {
        "code": "forehand" if same_side_contact else "backhand",
        "label": "フォアハンド" if same_side_contact else "バックハンド",
        "confidence": round(min(0.9, confidence), 2),
        "reasons": reasons,
    }


def detect_swings(frames, frame_metrics=None):
    if not frames:
        return []

    if frame_metrics is None:
        dominant_axis = _infer_dominant_axis(frames)
        frame_metrics = _collect_frame_metrics(frames, dominant_axis)

    raw_scores = [_activity_score(metric) for metric in frame_metrics]
    scores = _moving_average(raw_scores, window_size=3)
    valid_scores = [score for score in scores if score > 0]

    if len(valid_scores) < 3:
        return [{
            "start_idx": 0,
            "end_idx": len(frames) - 1,
            "peak_idx": max(range(len(scores)), key=scores.__getitem__) if scores else 0,
            "peak_score": max(scores) if scores else 0.0,
        }]

    peak_threshold = max(
        _percentile(valid_scores, 0.8) or 0.0,
        (_mean(valid_scores) or 0.0) + max(0.15, _stddev(valid_scores) * 0.35),
    )
    edge_threshold = max((peak_threshold * 0.45), (_percentile(valid_scores, 0.45) or 0.0))

    peak_indexes = []
    for idx, score in enumerate(scores):
        left = scores[idx - 1] if idx > 0 else -1
        right = scores[idx + 1] if idx + 1 < len(scores) else -1
        if score >= peak_threshold and score >= left and score >= right:
            peak_indexes.append(idx)

    if not peak_indexes:
        peak_indexes = [max(range(len(scores)), key=scores.__getitem__)]

    segments = []
    min_frames = min(3, len(frames))
    for peak_idx in peak_indexes:
        start_idx = peak_idx
        while start_idx > 0 and scores[start_idx - 1] >= edge_threshold:
            start_idx -= 1
        end_idx = peak_idx
        while end_idx + 1 < len(scores) and scores[end_idx + 1] >= edge_threshold:
            end_idx += 1

        start_idx = max(0, start_idx - 1)
        end_idx = min(len(frames) - 1, end_idx + 1)

        while end_idx - start_idx + 1 < min_frames and start_idx > 0:
            start_idx -= 1
        while end_idx - start_idx + 1 < min_frames and end_idx + 1 < len(frames):
            end_idx += 1

        segments.append({
            "start_idx": start_idx,
            "end_idx": end_idx,
            "peak_idx": peak_idx,
            "peak_score": scores[peak_idx],
        })

    merged = []
    for segment in sorted(segments, key=lambda item: item["start_idx"]):
        if not merged or segment["start_idx"] > merged[-1]["end_idx"] + 1:
            merged.append(segment)
            continue

        current = merged[-1]
        current["end_idx"] = max(current["end_idx"], segment["end_idx"])
        if segment["peak_score"] >= current["peak_score"]:
            current["peak_idx"] = segment["peak_idx"]
            current["peak_score"] = segment["peak_score"]

    for idx, segment in enumerate(merged, start=1):
        start_time = frames[segment["start_idx"]].get("timestamp")
        end_time = frames[segment["end_idx"]].get("timestamp")
        peak_time = frames[segment["peak_idx"]].get("timestamp")
        duration = None
        if start_time is not None and end_time is not None:
            duration = max(0.0, end_time - start_time)
        segment.update({
            "index": idx,
            "label": f"スイング {idx}",
            "start_time": _round_or_none(start_time, 2),
            "end_time": _round_or_none(end_time, 2),
            "peak_time": _round_or_none(peak_time, 2),
            "duration_sec": _round_or_none(duration, 2),
        })

    return merged


def analyze_session(frames, clip_analysis=None):
    clip_analysis = clip_analysis or analyze_frames(frames)
    segments = detect_swings(frames, clip_analysis.get("frame_metrics"))
    swings = []

    for segment in segments:
        swing_frames = frames[segment["start_idx"]: segment["end_idx"] + 1]
        swing_analysis = analyze_frames(swing_frames)
        swing_type = _classify_swing(swing_frames, swing_analysis)
        swing_analysis["summary"]["swing_type_code"] = swing_type["code"]
        swing_analysis["summary"]["swing_type_label"] = swing_type["label"]
        swing_analysis["summary"]["swing_type_confidence"] = swing_type["confidence"]
        swings.append({
            "index": segment["index"],
            "label": segment["label"],
            "start_idx": segment["start_idx"],
            "end_idx": segment["end_idx"],
            "peak_idx": segment["peak_idx"],
            "start_time": segment["start_time"],
            "end_time": segment["end_time"],
            "peak_time": segment["peak_time"],
            "duration_sec": segment["duration_sec"],
            "frame_count": len(swing_frames),
            "swing_type_code": swing_type["code"],
            "swing_type_label": swing_type["label"],
            "swing_type_confidence": swing_type["confidence"],
            "swing_type_reasons": swing_type["reasons"],
            "analysis": _compact_analysis(swing_analysis),
        })

    summaries = [swing["analysis"]["summary"] for swing in swings]
    avg_score = _mean([summary.get("kinetic_chain_score") for summary in summaries])
    avg_hip_lag = _mean([summary.get("hip_to_shoulder_ms") for summary in summaries])
    avg_arm_lag = _mean([summary.get("shoulder_to_wrist_ms") for summary in summaries])
    avg_transfer = _mean([summary.get("transfer_ratio") for summary in summaries])
    avg_elbow = _mean([summary.get("impact_elbow_angle_deg") for summary in summaries])
    avg_duration = _mean([swing.get("duration_sec") for swing in swings])
    good_sequence_count = sum(1 for summary in summaries if summary.get("sequence_label") == "腰 -> 肩 -> 手首")
    score_spread = _stddev([summary.get("kinetic_chain_score") for summary in summaries])

    best_swing = None
    if swings:
        best_swing = max(
            swings,
            key=lambda swing: swing["analysis"]["summary"].get("kinetic_chain_score") or -1,
        )

    swing_type_counts = {}
    for swing in swings:
        label = swing.get("swing_type_label") or "不明"
        swing_type_counts[label] = swing_type_counts.get(label, 0) + 1

    primary_swing_type = None
    if swing_type_counts:
        primary_swing_type = max(swing_type_counts.items(), key=lambda item: item[1])[0]

    session_notes = []
    if not swings:
        session_notes.append("スイング区間を検出できませんでした。0.1 秒など、より細かいフレーム間隔を試してください。")
    else:
        session_notes.append(f"動画全体から {len(swings)} 本のスイング区間を検出しました。")
        if avg_score is not None and avg_score < 70:
            session_notes.append("平均を見ると、速度が手元へ届く前に連鎖が切れやすい傾向があります。")
        if avg_score is not None and avg_score >= 80:
            session_notes.append("セッション平均は安定しています。下半身主導と手元加速の再現性があります。")
        if good_sequence_count and good_sequence_count < len(swings):
            session_notes.append(f"{len(swings)} 本中 {good_sequence_count} 本だけが、きれいな『腰→肩→手首』の順番になっています。")
        if score_spread >= 12:
            session_notes.append("スイングごとの差が大きく、最高値よりも再現性の改善が先です。")
        if best_swing:
            session_notes.append(
                f"ベストスイングは #{best_swing['index']}（{best_swing.get('peak_time') or best_swing.get('start_time')} 秒付近）です。"
            )

    session_summary = {
        "swing_count": len(swings),
        "average_kinetic_chain_score": _round_or_none(avg_score, 1),
        "average_hip_to_shoulder_ms": _round_or_none(avg_hip_lag, 0),
        "average_shoulder_to_wrist_ms": _round_or_none(avg_arm_lag, 0),
        "average_transfer_ratio": _round_or_none(avg_transfer, 2),
        "average_impact_elbow_angle_deg": _round_or_none(avg_elbow, 1),
        "average_duration_sec": _round_or_none(avg_duration, 2),
        "score_stddev": _round_or_none(score_spread, 1),
        "good_sequence_count": good_sequence_count,
        "best_swing_index": best_swing["index"] if best_swing else None,
        "best_swing_score": best_swing["analysis"]["summary"].get("kinetic_chain_score") if best_swing else None,
        "primary_swing_type": primary_swing_type,
        "swing_type_counts": swing_type_counts,
    }

    session_highlights = [
        {
            "label": "検出スイング数",
            "value": len(swings),
            "unit": "",
            "tone": "good" if len(swings) >= 3 else "warn" if len(swings) >= 1 else "bad",
        },
        {
            "label": "平均連鎖スコア",
            "value": _round_or_none(avg_score, 1),
            "unit": "pt",
            "tone": _format_tone(avg_score, good_min=80, warn_min=60),
        },
        {
            "label": "平均伝達率",
            "value": _round_or_none(avg_transfer, 2),
            "unit": "x",
            "tone": _format_tone(avg_transfer, good_min=1.45, warn_min=1.15),
        },
        {
            "label": "スコアのばらつき",
            "value": _round_or_none(score_spread, 1),
            "unit": "pt",
            "tone": _format_tone(score_spread, good_min=6, warn_min=12, inverse=True),
        },
    ]

    return {
        "summary": session_summary,
        "highlights": session_highlights,
        "notes": session_notes,
        "swings": swings,
    }


def compare_analyses(player_analysis, pro_analysis):
    player_summary = (player_analysis or {}).get("summary") or {}
    pro_summary = (pro_analysis or {}).get("summary") or {}

    cards = [
        {
            "label": "連鎖スコア",
            "player": player_summary.get("kinetic_chain_score"),
            "pro": pro_summary.get("kinetic_chain_score"),
            "unit": "pt",
        },
        {
            "label": "腰→肩のラグ",
            "player": player_summary.get("hip_to_shoulder_ms"),
            "pro": pro_summary.get("hip_to_shoulder_ms"),
            "unit": "ms",
        },
        {
            "label": "肩→手首のラグ",
            "player": player_summary.get("shoulder_to_wrist_ms"),
            "pro": pro_summary.get("shoulder_to_wrist_ms"),
            "unit": "ms",
        },
        {
            "label": "伝達率",
            "player": player_summary.get("transfer_ratio"),
            "pro": pro_summary.get("transfer_ratio"),
            "unit": "x",
        },
    ]

    notes = []
    player_score = player_summary.get("kinetic_chain_score")
    pro_score = pro_summary.get("kinetic_chain_score")
    if player_score is not None and pro_score is not None:
        diff = player_score - pro_score
        if diff <= -12:
            notes.append("連鎖スコアが基準動画よりかなり低めです。腕の速さより先に、タイミング差を整えたいです。")
        elif diff >= 8:
            notes.append("連鎖スコアは基準動画より高めです。大きく変える前に再現性を確認したいです。")

    player_hip_lag = player_summary.get("hip_to_shoulder_ms")
    pro_hip_lag = pro_summary.get("hip_to_shoulder_ms")
    if player_hip_lag is not None and pro_hip_lag is not None and player_hip_lag + 30 < pro_hip_lag:
        notes.append("腰の先行が基準動画より短めです。体幹が早く開きすぎている可能性があります。")

    player_arm_lag = player_summary.get("shoulder_to_wrist_ms")
    pro_arm_lag = pro_summary.get("shoulder_to_wrist_ms")
    if player_arm_lag is not None and pro_arm_lag is not None and player_arm_lag + 30 < pro_arm_lag:
        notes.append("手のリリースが基準動画より早く、手打ち寄りの終わり方になっています。")

    player_transfer = player_summary.get("transfer_ratio")
    pro_transfer = pro_summary.get("transfer_ratio")
    if player_transfer is not None and pro_transfer is not None and player_transfer + 0.2 < pro_transfer:
        notes.append("基準動画の方が手首への速度伝達ができています。手元が走る前の加速を増やしたいです。")

    player_type_code = player_summary.get("swing_type_code")
    pro_type_code = pro_summary.get("swing_type_code")
    player_type_label = player_summary.get("swing_type_label")
    pro_type_label = pro_summary.get("swing_type_label")
    if (
        player_type_code
        and pro_type_code
        and player_type_code != "unknown"
        and pro_type_code != "unknown"
        and player_type_code != pro_type_code
    ):
        notes.append(
            f"ショット種別が一致していません。あなたは {player_type_label}、お手本は {pro_type_label} と判定されています。"
        )

    return {
        "cards": cards,
        "notes": notes,
    }

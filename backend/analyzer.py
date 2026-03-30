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


def analyze_frames(frames):
    dominant_axis = _infer_dominant_axis(frames)
    metrics = _collect_frame_metrics(frames, dominant_axis)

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
    timestamps = [frame.get("timestamp") for frame in frames if frame.get("timestamp") is not None]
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

    if hip_to_shoulder_sec is not None and shoulder_to_wrist_sec is not None and hip_to_shoulder_sec > 0 and shoulder_to_wrist_sec > 0:
        sequence_label = "下半身 -> 体幹 -> 腕"
    elif hip_to_shoulder_sec is not None and hip_to_shoulder_sec <= 0:
        sequence_label = "上半身先行"
    elif shoulder_to_wrist_sec is not None and shoulder_to_wrist_sec <= 0:
        sequence_label = "腕先行"
    else:
        sequence_label = "連鎖が不安定"

    notes = []
    if hip_to_shoulder_sec is None or shoulder_to_wrist_sec is None:
        notes.append("骨格が途切れるフレームがあり、運動連鎖の判定精度が下がっています。")
    else:
        if hip_to_shoulder_sec <= 0:
            notes.append("腰より先に肩が動き始めています。上半身主導になりやすい流れです。")
        elif hip_to_shoulder_sec < 0.04:
            notes.append("腰の先行が短めです。股関節から動き始める意識を強める余地があります。")
        else:
            notes.append("腰の加速が肩より先に出ており、下半身主導の入りは作れています。")

        if shoulder_to_wrist_sec <= 0:
            notes.append("肩のあとに手先が加速しておらず、腕打ち気味です。")
        elif shoulder_to_wrist_sec < 0.04:
            notes.append("肩から手先への伝達が速すぎて、ラグが短くなっています。")
        else:
            notes.append("肩の加速のあとに手首が伸びており、末端への伝達は比較的きれいです。")

    if transfer_ratio is not None:
        if transfer_ratio < 1.15:
            notes.append("肩から手首へのスピード増幅が弱く、ラケットヘッドが走り切っていません。")
        elif transfer_ratio >= 1.45:
            notes.append("肩から手先へ十分にスピードが乗っており、ヘッド加速は良好です。")

    if impact_elbow_angle is not None and impact_elbow_angle < 145:
        notes.append("インパクト付近で肘が詰まり気味です。打点を少し前に取りたい状態です。")

    if impact_trunk_tilt is not None and abs(impact_trunk_tilt) > 25:
        notes.append("インパクト時の体幹の傾きが大きく、軸が流れています。")

    if sampling_interval is not None and sampling_interval > 0.25:
        notes.append("フレーム間隔が粗めです。0.1秒か0.25秒にすると連鎖判定が安定します。")

    highlights = [
        {
            "label": "運動連鎖スコア",
            "value": score,
            "unit": "pt",
            "tone": _format_tone(score, good_min=80, warn_min=60),
        },
        {
            "label": "腰 -> 肩のラグ",
            "value": _safe_ms(hip_to_shoulder_sec),
            "unit": "ms",
            "tone": _format_tone(_safe_ms(hip_to_shoulder_sec), good_min=40, warn_min=10),
        },
        {
            "label": "肩 -> 手首のラグ",
            "value": _safe_ms(shoulder_to_wrist_sec),
            "unit": "ms",
            "tone": _format_tone(_safe_ms(shoulder_to_wrist_sec), good_min=40, warn_min=10),
        },
        {
            "label": "末端加速比",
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
    }

    return {
        "summary": summary,
        "highlights": highlights,
        "notes": notes,
        "frame_metrics": metrics,
    }


def compare_analyses(player_analysis, pro_analysis):
    player_summary = (player_analysis or {}).get("summary") or {}
    pro_summary = (pro_analysis or {}).get("summary") or {}

    cards = [
        {
            "label": "運動連鎖スコア",
            "player": player_summary.get("kinetic_chain_score"),
            "pro": pro_summary.get("kinetic_chain_score"),
            "unit": "pt",
        },
        {
            "label": "腰 -> 肩のラグ",
            "player": player_summary.get("hip_to_shoulder_ms"),
            "pro": pro_summary.get("hip_to_shoulder_ms"),
            "unit": "ms",
        },
        {
            "label": "肩 -> 手首のラグ",
            "player": player_summary.get("shoulder_to_wrist_ms"),
            "pro": pro_summary.get("shoulder_to_wrist_ms"),
            "unit": "ms",
        },
        {
            "label": "末端加速比",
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
            notes.append("プロ動画より運動連鎖スコアが低く、連鎖の順序かラグの長さに差があります。")
        elif diff >= 8:
            notes.append("運動連鎖スコアはプロ動画に近いか上回っています。テンポ差より細部の姿勢差を見たい状態です。")

    player_hip_lag = player_summary.get("hip_to_shoulder_ms")
    pro_hip_lag = pro_summary.get("hip_to_shoulder_ms")
    if player_hip_lag is not None and pro_hip_lag is not None and player_hip_lag + 30 < pro_hip_lag:
        notes.append("プロより腰から肩への先行時間が短く、上半身が早く出ています。")

    player_arm_lag = player_summary.get("shoulder_to_wrist_ms")
    pro_arm_lag = pro_summary.get("shoulder_to_wrist_ms")
    if player_arm_lag is not None and pro_arm_lag is not None and player_arm_lag + 30 < pro_arm_lag:
        notes.append("プロより肩から手先までのラグが短く、手打ち寄りです。")

    player_transfer = player_summary.get("transfer_ratio")
    pro_transfer = pro_summary.get("transfer_ratio")
    if player_transfer is not None and pro_transfer is not None and player_transfer + 0.2 < pro_transfer:
        notes.append("プロより末端加速比が低く、ラケットヘッドの走りが不足しています。")

    return {
        "cards": cards,
        "notes": notes,
    }

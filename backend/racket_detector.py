"""
YOLOv8 によるテニスラケット検出モジュール。
COCO クラス 38 = tennis racket を使用。
モデル (yolov8s.pt ~22MB) は初回実行時に自動ダウンロード。
"""
from ultralytics import YOLO
import cv2
import os

MODEL_NAME = "yolov8s.pt"   # s=small: 速度と精度のバランスが良い
RACKET_CLASS = 38            # COCO class: tennis racket

_model = None


def _get_model():
    global _model
    if _model is None:
        print(f"YOLOv8モデルを読み込み中: {MODEL_NAME}")
        _model = YOLO(MODEL_NAME)
    return _model


def detect_racket_in_frames(frame_infos: list[dict], frames_dir: str) -> list[dict]:
    """
    各フレームでラケットを検出し、位置（正規化座標）を返す。

    frame_infos: processor.py の results リスト
                 各要素に fn_raw, timestamp が含まれる

    戻り値: [
        {
          "idx": i,
          "x": 0.52,        # bbox 中心 X（0〜1）
          "y": 0.38,        # bbox 中心 Y（0〜1）
          "head_x": 0.54,   # ラケットヘッド推定 X（手首から遠い端）
          "head_y": 0.31,   # ラケットヘッド推定 Y
          "conf": 0.87,
          "lost": False,
        },
        ...
    ]
    """
    model = _get_model()
    results = []

    for i, info in enumerate(frame_infos):
        img_path = os.path.join(frames_dir, info["fn_raw"])
        if not os.path.exists(img_path):
            results.append({"idx": i, "x": None, "y": None, "head_x": None, "head_y": None, "conf": 0, "lost": True})
            continue

        det = model(img_path, classes=[RACKET_CLASS], verbose=False, conf=0.25)[0]

        if len(det.boxes) == 0:
            results.append({"idx": i, "x": None, "y": None, "head_x": None, "head_y": None, "conf": 0, "lost": True})
            continue

        # 最も信頼度の高いボックスを使用
        box  = max(det.boxes, key=lambda b: float(b.conf))
        x1, y1, x2, y2 = map(float, box.xyxyn[0])   # 正規化済み座標
        conf = float(box.conf)

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        # ラケットヘッド推定:
        # 手首が検出されている場合は「手首から最も遠いbbox端点」をヘッドとする
        rw = info.get("right_wrist")
        if rw:
            # bbox の4頂点から手首に最も遠い点を選ぶ
            corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
            head = max(corners, key=lambda p: (p[0]-rw["x"])**2 + (p[1]-rw["y"])**2)
            head_x, head_y = head
        else:
            # 手首不明なら bbox の上端中央をヘッドとする
            head_x, head_y = cx, y1

        results.append({
            "idx":    i,
            "x":      round(cx,     5),
            "y":      round(cy,     5),
            "head_x": round(head_x, 5),
            "head_y": round(head_y, 5),
            "conf":   round(conf,   3),
            "lost":   False,
        })

    detected = sum(1 for r in results if not r["lost"])
    print(f"[DEBUG] YOLO検出: {detected}/{len(results)} フレームでラケット発見")
    return results

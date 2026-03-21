"""
YOLOv4-tiny vehicle detection.

detect_cars_stream(video_path, frame_queue)
  – processes every frame, puts JPEG-encoded frames into frame_queue
  – returns mean peak car count (float)
"""

import cv2 as cv
import numpy as np
from scipy.signal import find_peaks
from collections import deque
import time
import os

# ── model configuration ──────────────────────────────────────────────────────
_BASE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS  = os.path.join(_BASE, 'yolov4-tiny.weights')
CFG      = os.path.join(_BASE, 'yolov4-tiny.cfg')
CLASSES  = os.path.join(_BASE, 'classes.txt')

CONF_THRESHOLD = 0.4
NMS_THRESHOLD  = 0.4
INPUT_SIZE     = (416, 416)

VEHICLE_CLASSES = {'car', 'truck', 'bus', 'motorbike', 'bicycle'}
COLORS = [(0, 255, 0), (0, 0, 255), (255, 0, 0),
          (255, 255, 0), (255, 0, 255), (0, 255, 255)]


def _load_model():
    """Load YOLOv4-tiny, always use CPU backend (CUDA not required)."""
    net = cv.dnn.readNet(WEIGHTS, CFG)
    net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
    print("[YOLOv4] Using CPU backend")

    with open(CLASSES, 'r') as f:
        class_names = [c.strip() for c in f.readlines()]

    model = cv.dnn_DetectionModel(net)
    model.setInputParams(size=INPUT_SIZE, scale=1 / 255, swapRB=True)
    return model, class_names


def detect_cars_stream(video_path: str, frame_queue) -> float:
    """
    Process video_path with YOLOv4-tiny.
    Puts JPEG bytes into frame_queue for each processed frame.
    Returns mean peak vehicle count over a 30-second rolling window.
    """
    model, class_names = _load_model()

    cap = cv.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    car_counts: deque = deque()   # (timestamp, count) tuples
    start_time  = time.time()
    frame_no    = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_no += 1

        # ── detection ────────────────────────────────────────────────────────
        classes, scores, boxes = model.detect(frame, CONF_THRESHOLD, NMS_THRESHOLD)

        vehicle_count = 0
        for classid, score, box in zip(classes, scores, boxes):
            name = class_names[int(classid)]
            if name in VEHICLE_CLASSES:
                vehicle_count += 1
                color = COLORS[int(classid) % len(COLORS)]
                label = f"{name} {score:.2f}"
                cv.rectangle(frame, box, color, 2)
                cv.putText(frame, label, (box[0], box[1] - 10),
                           cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # ── rolling peak calculation ──────────────────────────────────────────
        now = time.time()
        car_counts.append((now, vehicle_count))
        while car_counts and car_counts[0][0] < now - 30:
            car_counts.popleft()

        values = [c for _, c in car_counts]
        peaks, _ = find_peaks(values)
        mean_peak = float(np.mean([values[p] for p in peaks])) if len(peaks) > 0 else 0.0

        # ── overlay text ──────────────────────────────────────────────────────
        elapsed = now - start_time
        fps = frame_no / elapsed if elapsed > 0 else 0
        cv.putText(frame, f"FPS: {fps:.1f}",
                   (12, 35), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv.putText(frame, f"Vehicles: {vehicle_count}",
                   (12, 70), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv.putText(frame, f"Mean Peak: {mean_peak:.1f}",
                   (12, 105), cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        # ── encode and push to queue ──────────────────────────────────────────
        _, jpeg = cv.imencode('.jpg', frame, [cv.IMWRITE_JPEG_QUALITY, 80])
        try:
            frame_queue.put(jpeg.tobytes(), timeout=5)
        except Exception:
            pass   # queue full / consumer gone – skip frame

    cap.release()

    # Final mean-peak calculation
    values = [c for _, c in car_counts]
    peaks, _ = find_peaks(values)
    if len(peaks) > 0:
        result = float(np.mean([values[p] for p in peaks]))
    elif values:
        result = float(np.mean(values))
    else:
        result = 0.0

    return result

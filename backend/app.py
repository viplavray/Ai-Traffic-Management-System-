from flask import Flask, request, jsonify, render_template, Response, stream_with_context
import os
import threading
import time
import json
import queue
from yolov4 import detect_cars_stream
from algo import optimize_traffic

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')

# ── Global processing state ──────────────────────────────────────────────────
processing_state = {
    'status': 'idle',          # idle | processing | done | error
    'current_video': -1,
    'result': None,
    'car_counts': [],
    'error': None,
}

# One MJPEG frame-queue per lane (North / South / West / East)
frame_queues = [queue.Queue(maxsize=30) for _ in range(4)]
state_lock   = threading.Lock()

LANE_LABELS = ['North', 'South', 'West', 'East']
LANE_ICONS  = ['⬆️', '⬇️', '⬅️', '➡️']


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html', lanes=list(zip(LANE_LABELS, LANE_ICONS)))


@app.route('/upload', methods=['POST'])
def upload_files():
    files = request.files.getlist('videos')
    if len(files) != 4:
        return jsonify({'error': 'Please upload exactly 4 videos'}), 400

    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    video_paths = []
    for i, file in enumerate(files):
        path = os.path.join(UPLOAD_FOLDER, f'video_{i}.mp4')
        file.save(path)
        video_paths.append(path)

    # Reset state
    with state_lock:
        processing_state.update({
            'status': 'processing',
            'current_video': -1,
            'result': None,
            'car_counts': [],
            'error': None,
        })

    # Flush old frames
    for q in frame_queues:
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                pass

    threading.Thread(target=_process_videos, args=(video_paths,), daemon=True).start()
    return jsonify({'status': 'started'})


@app.route('/video_feed/<int:idx>')
def video_feed(idx):
    """MJPEG stream for lane <idx>."""
    if not 0 <= idx <= 3:
        return 'Invalid lane index', 400

    def _gen():
        while True:
            try:
                frame = frame_queues[idx].get(timeout=60)
            except queue.Empty:
                break
            if frame is None:          # sentinel – stream finished
                break
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    return Response(_gen(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/status')
def status():
    """Server-Sent Events stream that pushes processing updates to the browser."""
    def _gen():
        last = None
        while True:
            with state_lock:
                data = {
                    'status':        processing_state['status'],
                    'current_video': processing_state['current_video'],
                    'result':        processing_state['result'],
                    'car_counts':    [round(float(c), 2) for c in processing_state['car_counts']],
                    'error':         processing_state['error'],
                }

            if data != last:
                yield f"data: {json.dumps(data)}\n\n"
                last = data

            if data['status'] in ('done', 'error'):
                break
            time.sleep(0.5)

    return Response(
        stream_with_context(_gen()),
        mimetype='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
    )


# ── Background processing ─────────────────────────────────────────────────────

def _process_videos(video_paths):
    car_counts = []
    try:
        for i, path in enumerate(video_paths):
            with state_lock:
                processing_state['current_video'] = i

            count = detect_cars_stream(path, frame_queues[i])
            car_counts.append(count)
            frame_queues[i].put(None)   # signal MJPEG stream to close

        result = optimize_traffic(car_counts)

        with state_lock:
            processing_state.update({
                'status':     'done',
                'result':     result,
                'car_counts': car_counts,
            })

    except Exception as exc:
        # Push sentinel to all queues so streams don't hang
        for q in frame_queues:
            q.put(None)
        with state_lock:
            processing_state.update({'status': 'error', 'error': str(exc)})
        import traceback
        traceback.print_exc()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.run(debug=True, threaded=True, host='0.0.0.0', port=5000)

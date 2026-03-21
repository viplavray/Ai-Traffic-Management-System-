# AI-Based Traffic Management System — SIH

> Final Year Project | Smart Adaptive Traffic Signal Control using Computer Vision & Genetic Algorithm

---

## Overview

An intelligent traffic management system that:
1. **Detects vehicles** in 4 lane videos using **YOLOv4-tiny** (OpenCV DNN)
2. **Streams the processed video feed** live to the browser (MJPEG)
3. **Optimises green-light durations** using a **Genetic Algorithm** to minimise total intersection delay
4. Serves the entire UI from a single **Python Flask** app — no Node.js/npm required

---

## Screenshots

![1](screenshots/1.png)
![2](screenshots/2.png)
![3](screenshots/3.png)

---

## Features

| Feature | Details |
|---|---|
| Vehicle Detection | YOLOv4-tiny via OpenCV DNN (CUDA or CPU fallback) |
| Live Video Streaming | MJPEG over Flask (`/video_feed/<idx>`) |
| Traffic Optimisation | Genetic Algorithm (Webster's delay model) |
| Real-time UI Updates | Server-Sent Events (`/status`) |
| Frontend | Jinja2 + vanilla HTML/CSS/JS — no npm |

---

## Project Structure

```
backend/
├── app.py               ← Flask app (serves frontend + API)
├── yolov4.py            ← YOLOv4 detection + MJPEG frame producer
├── algo.py              ← Genetic algorithm optimiser
├── classes.txt          ← COCO class names
├── yolov4-tiny.weights  ← Model weights (not in repo, download separately)
├── yolov4-tiny.cfg      ← Model config
├── requirements.txt
├── templates/
│   └── index.html       ← Single-page UI
└── static/
    └── styles.css
```

---

## Setup & Run

```bash
cd backend
pip install -r requirements.txt
python app.py
```

Open **http://localhost:5000** in your browser.

### Download YOLOv4-tiny weights (if missing)

```bash
cd backend
wget https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights
```

---

## Usage

1. Open `http://localhost:5000`
2. Choose one video per lane (North / South / West / East)
3. Click **Run Model**
4. Watch the detection feed stream live in the browser
5. Receive optimised green-light seconds for each lane

---

## How It Works

```
Upload 4 videos
      │
      ▼
YOLOv4-tiny detects vehicles frame-by-frame
      │  (frames → MJPEG stream → browser)
      ▼
Rolling 30-second peak average vehicle count per lane
      │
      ▼
Genetic Algorithm minimises Webster's delay formula
      │
      ▼
Optimal green-light durations displayed
```

---

## Tech Stack

- **Python 3.x** — backend language
- **Flask** — web framework (frontend + API)
- **OpenCV** — video I/O and YOLOv4-tiny inference
- **NumPy / SciPy** — numerical processing
- **Genetic Algorithm** — signal timing optimisation
- **Server-Sent Events** — real-time status push
- **MJPEG Streaming** — live annotated video in browser

---

## Acknowledgements

- [YOLOv4 — AlexeyAB/darknet](https://github.com/AlexeyAB/darknet)
- OpenCV DNN module
- Webster's delay model for traffic signal optimisation

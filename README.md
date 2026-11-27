# FireGuard — AI-Powered Fire & Smoke Detection System

FireGuard is a full-stack computer vision application for real-time **fire** and **smoke** detection. Built with a **FastAPI** inference backend, a **YOLOv8s** object detection model, and a **React + Vite** web interface, it supports image analysis, video processing, browser-based live webcam streaming, and dedicated **RTSP CCTV** camera monitoring.

---

## Key Capabilities

- **Image Detection (`POST /api/detect/image`)** — Upload JPEG, PNG, or WebP images (up to 10 MiB / 12 MP) to receive bounding boxes, class labels (`fire`, `smoke`), confidence scores, review priority, and an annotated JPEG preview.
- **Video Detection (`POST /api/detect/video`)** — Process MP4, MOV, AVI, or WebM clips (up to 50 MiB, 60 s, 3,600 frames) into annotated H.264 MP4 output (max edge 960 px) with frame-level fire and smoke counts in response headers.
- **Live Browser Camera (`WebSocket /api/detect/live`)** — Stream webcam frames directly from `/live` in a dedicated tab for low-latency frame-by-frame inference, complete with fullscreen mode and automatic stream cleanup.
- **RTSP CCTV Monitor (`WebSocket /api/detect/cctv`)** — Connect an IP camera or DVR/NVR RTSP stream on `/cctv` using background FFmpeg decoding (`imageio-ffmpeg`), or test the monitor using the built-in laptop demo mode.
- **Automated Review Priority** — Assigns **No detection**, **Low**, **Medium**, or **High** priority badges based on confidence thresholds and consecutive-frame persistence rules.

---

## Project Structure

```text
fire_smoke_detection/
├── backend/
│   ├── __init__.py
│   ├── main.py              # FastAPI app, REST & WebSocket endpoints
│   ├── detector.py          # YOLOv8 model loader, frame & image inference
│   ├── video.py             # Video validation, frame loop & MP4 encoding
│   ├── priority.py          # Review priority scoring (image & sequence rules)
│   ├── cctv.py              # Background RTSP stream decoder via FFmpeg
│   ├── requirements.txt     # Backend Python dependencies
│   └── weights/             # Trained model checkpoint directory (best.pt)
├── frontend/
│   ├── index.html
│   ├── package.json         # React & Vite dependencies
│   ├── vite.config.js       # Dev server & /api + WebSocket proxy config
│   └── src/
│       ├── main.jsx         # React UI (upload, /live, /cctv views)
│       └── style.css        # White & ember design system, 3D & responsive CSS
├── trained-models/          # Exported training configs, manifests & metrics
├── training-notebook/       # Model training & evaluation notebook
├── training-results/        # Evaluation figures & summary CSV tables
├── run_all.bat              # One-click launcher for backend + frontend
├── run_backend.bat          # Backend launcher (port 8000)
└── run_frontend.bat         # Frontend launcher (port 5173)
```

---

## Model Training & Evaluation

The detection model is trained from **`yolov8s.pt`** for **100 epochs** (batch size `64`, seed `42`) across two target classes (`smoke`, `fire`) with zero cross-split image overlap (`exact_cross_split_hashes: 0`):

- **Dataset Split:** `15,499` training images · `1,722` validation images · `4,306` held-out test images

### Validation Set Metrics (`1,722` images)

| Class | Precision (%) | Recall (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) |
| --- | :---: | :---: | :---: | :---: |
| **All** | 78.44 | 73.99 | 79.15 | 47.37 |
| **Smoke** | 83.75 | 81.26 | 85.12 | 55.24 |
| **Fire** | 73.13 | 66.72 | 73.18 | 39.50 |

### Held-Out Test Set Metrics (`4,306` images)

| Class | Precision (%) | Recall (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) |
| --- | :---: | :---: | :---: | :---: |
| **All** | 79.19 | 72.78 | 78.02 | 46.03 |
| **Smoke** | 84.11 | 79.61 | 84.02 | 53.17 |
| **Fire** | 74.28 | 65.95 | 72.02 | 38.88 |

Additional charts and tables are stored in `training-results/Figures/` and `training-results/Tables/`.

---

## Review Priority Rules

Every detection result includes a **Review Priority** (`No detection`, `Low`, `Medium`, or `High`) with an accompanying reason to help operators triage alerts (this summarizes visual detections and does not measure physical fire severity):

- **Images:** **Low** for detections below `65%` confidence; **Medium** at `65%` confidence or above.
- **Videos:** Reports the highest priority reached across the clip. **Medium** requires at least `3` consecutive frames of the same class spanning `>= 0.25s`. **High** requires at least `3` consecutive frames of the same class at `>= 65%` confidence spanning `>= 0.75s`. Isolated or brief detections are marked **Low**.
- **Live Camera / CCTV:** Applies the same consecutive-frame sequence rules over a rolling `2`-second window and resets when the stream stops or reconnects.

The image and live WebSocket payloads include `review_priority: { level, reason }`, while video responses expose `X-Review-Priority` and `X-Review-Reason` headers.

---

## Setup & Running Locally (Windows)

### Prerequisites
- **Python 3.11**
- **Node.js 20.19+ / 22.12+ / 24+**
- Trained model weights placed at `backend/weights/best.pt` *(the server can start without weights and will report setup status until `best.pt` is available)*

### Option A: One-Click Launcher
Double-click **`run_all.bat`** in the project root to launch both the FastAPI backend (`127.0.0.1:8000`) and the React/Vite frontend (`127.0.0.1:5173`) in separate terminal windows.

### Option B: Manual Terminal Setup

#### 1. Start the Backend (FastAPI)
Open PowerShell in `fire_smoke_detection/`:

```powershell
py -3.11 -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --ws-max-size 1048576 --reload
```

- Backend API Docs (Swagger): [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

#### 2. Start the Frontend (React + Vite)
In a second terminal:

```powershell
cd frontend
npm ci
npm run dev
```

*(If PowerShell blocks `npm.ps1`, use `npm.cmd ci` and `npm.cmd run dev`.)*

- Web Application: [http://127.0.0.1:5173](http://127.0.0.1:5173)

#### Production Build
```powershell
cd frontend
npm run build     # Outputs static bundle to frontend/dist
npm run preview   # Previews the production build on port 5173 with API proxy
```
For production hosting, serve `/`, `/live`, and `/cctv` via `frontend/dist/index.html` and reverse-proxy `/api` (including WebSocket upgrades) to the FastAPI server.

---

## API Reference

All detection endpoints accept an optional `confidence` query parameter (default: `0.25`). Each detected object returns `{ label, confidence, box }` where `box` is `[left, top, right, bottom]` in pixel coordinates.

| Endpoint | Method / Protocol | Description |
| --- | --- | --- |
| `/api/status` | `GET` | Reports model readiness and whether `best.pt` is available |
| `/api/cctv/status` | `GET` | Reports whether an RTSP CCTV stream URL is configured |
| `/api/detect/image` | `POST` (`multipart/form-data`) | Accepts `file`; returns `width`, `height`, `detections`, `review_priority`, and `annotated_image` (JPEG data URL) |
| `/api/detect/video` | `POST` (`multipart/form-data`) | Accepts `file` (one upload at a time); returns annotated MP4 with `X-Frames-Processed`, `X-Fire-Frames`, `X-Smoke-Frames`, `X-Review-Priority`, and `X-Review-Reason` headers |
| `/api/detect/live` | `WebSocket` | Receives binary JPEG frames (`<= 1 MiB`) and replies with `{ type: "detection", ... }` or `{ type: "error", detail }` |
| `/api/detect/cctv` | `WebSocket` | Streams annotated frames from the configured RTSP camera feed |

---

## CCTV Monitor & Environment Variables

Select **Open CCTV monitor** in the UI to open `/cctv` in a new tab. You can test immediately using **Laptop demo → Start demo** (browser webcam) or connect a network IP camera/DVR via RTSP.

To configure an RTSP camera, set `FIRE_CCTV_URL` in the backend terminal before starting Uvicorn (keep credentials out of source control and browser inputs):

```powershell
$env:FIRE_CCTV_URL = "rtsp://192.168.1.20:554/your-channel-path"
.\backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --ws-max-size 1048576
```

### Supported Environment Variables

| Variable | Description | Default |
| --- | --- | --- |
| `FIRE_MODEL_PATH` | Custom path to the YOLO `.pt` checkpoint | `backend/weights/best.pt` |
| `FIRE_DEVICE` | Inference device (`cpu` or CUDA device index such as `0`) | Auto |
| `FIRE_FRONTEND_ORIGINS` | Comma-separated list of allowed CORS origins | `http://127.0.0.1:5173`, `http://localhost:5173` |
| `FIRE_CCTV_URL` | `rtsp://` or `rtsps://` stream URL for the CCTV monitor | Unset |

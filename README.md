# 🔥 FireGuard · Fire & Smoke Detection

**YOLOv8s · React · FastAPI · OpenCV · FFmpeg · WebSockets**

FireGuard is a full-stack AI computer vision system that detects and localizes **fire** and **smoke** in uploaded images, videos, live browser webcam feeds, and RTSP CCTV streams. A single trained **YOLOv8s** detector inside a **FastAPI** backend powers all four input modes, paired with a responsive **React + Vite** web interface featuring live WebSocket streaming, background FFmpeg RTSP decoding, and explainable review priority badges.

**Live Demo:** [FireGuard · Fire & Smoke Detection](https://fire-smoke-detection-two.vercel.app/)

> **Note:** Live camera detection may feel slightly laggy on the hosted link due to Render's free-tier low RAM/CPU limits, whereas running locally or on a higher hosting plan provides smooth performance.

---

## Features

- **Image and video analysis** — Upload photos (`JPEG`, `PNG`, `WebP` up to 10 MiB) or video clips (`MP4`, `MOV`, `AVI`, `WebM` up to 50 MiB, 60 s, 3,600 frames) to see fire and smoke boxes and confidence scores. Choose **Normal · 1×** or **Fast · 2×** for smooth playback after processing, or **Live preview** for annotated frames while the clip is analyzed. All three modes provide the finished seekable H.264 MP4 (max edge 960 px) and frame counts. Switch between playback speeds without repeating analysis.
- **Detailed image scan** — Supports an optional `detailed=true` pass that checks overlapping 65% image regions after an initial miss using the same confidence threshold.
- **Live webcam and CCTV monitoring** — Dedicated fullscreen views at `/live` (browser webcam over WebSocket) and `/cctv` (network RTSP camera decoded via FFmpeg, plus a **Laptop demo** mode) complete with a **LIVE** indicator, camera channel, local timestamp, and session timer without recording streams to disk.
- **Explainable review priority** — Assigns **No detection**, **Low**, **Medium**, and **High** priority badges with clear explanations. Video and live feeds apply detection persistence across frames to help operators decide what to review first.

---

## Training Summary

The model was trained using **YOLOv8s** (`640×640`, batch size `64`, Adam optimizer, seed `42`) on the [D-Fire](https://github.com/gaia-solutions-on-demand/DFireDataset) dataset using **15,499 training images** and **1,722 validation images** with zero cross-split overlap. Training stopped early after **71 epochs** due to no improvement over **20 epochs** (`patience=20`), with the best checkpoint selected at **Epoch 51** and peak validation precision observed at **Epoch 62**. The final held-out test evaluated **4,298 images** (8 invalid test images skipped from the 4,306-image split).

### Training Graph

<p align="center">
  <img src="results/Figures/training_results.png" alt="YOLOv8s Training and Validation Curves" width="90%" />
</p>

### Final Validation & Test Results

<p align="center">
  <img src="results/Figures/figure_1_test_metrics.png" alt="Held-out Test Accuracy and Performance by Class" width="48%" />
  <img src="results/Figures/figure_2_validation_history.png" alt="Validation Precision, Recall, and mAP History" width="48%" />
</p>

### Validation Batch Samples (Labels vs. Predictions)

<p align="center">
  <img src="results/Figures/val_batch_labels.jpg" alt="Validation Batch Ground-Truth Labels" width="48%" />
  <img src="results/Figures/val_batch_pred.jpg" alt="Validation Batch Model Predictions" width="48%" />
</p>

#### Held-Out Test Performance (`4,298` images)

| Held-out test result | Precision | Recall | AP@50 | AP@50–95 |
|---|---:|---:|---:|---:|
| **Overall** | **79.19%** | **72.78%** | **78.02%** | **46.03%** |
| Fire | 74.28% | 65.95% | 72.02% | 38.88% |
| Smoke | 84.11% | 79.61% | 84.02% | 53.17% |

#### Validation Set Summary (`1,722` images)

| Split / Highlight | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|
| Validation overall (`best.pt`, Epoch 51) | 78.44% | 73.99% | 79.15% | 47.37% |
| Validation — Smoke | 83.75% | 81.26% | 85.12% | 55.24% |
| Validation — Fire | 73.13% | 66.72% | 73.18% | 39.50% |

### Comparison with the Earlier Model Run

| Run | Test images evaluated | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|
| Earlier FireGuard YOLOv8s run | 4,306 | 72.28% | 40.69% |
| **Final FireGuard YOLOv8s run** | **4,298** | **78.02%** | **46.03%** |

The final run’s reported scores were **5.74 percentage points higher in mAP@50** and **5.34 points higher in mAP@50–95**. The evaluated image sets differed slightly, so this is a comparison of reported runs. Fire remains the harder class, with **65.95% recall** compared with **79.61% for smoke**.

---

## Model Comparison · YOLOv8s vs. YOLO11m

I trained **YOLO11m** to test whether a larger detector would improve FireGuard’s performance. The experiment reused the saved D-Fire split and the standard test settings so both models could be compared on **4,298 held-out images**.

| Model | Epochs completed | Precision | Recall | mAP@50 | mAP@50–95 | Fire recall |
|---|---:|---:|---:|---:|---:|---:|
| **YOLOv8s · deployed** | 71 | **79.19%** | **72.78%** | 78.02% | 46.03% | **65.95%** |
| YOLO11m · comparison run | 57 | 78.7% | 71.3% | **78.7%** | **46.7%** | 64.1% |

YOLO11m improved both mAP measures by about **0.7 percentage points**, while fire recall fell by about **1.8 points**. I kept **YOLOv8s** in the app because it detected a higher share of labeled fires at the reported operating point. YOLO11m’s results are rounded as shown in the Kaggle log.

## Project Structure

```text
fire_smoke_detection/
├── backend/
│   ├── __init__.py
│   ├── main.py              # FastAPI app, REST & WebSocket endpoints
│   ├── detector.py          # YOLOv8 model loader, single-pass & detailed crop inference
│   ├── video.py             # Video validation, frame loop & H.264 MP4 encoding
│   ├── priority.py          # Review priority scoring (image & sequence persistence rules)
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
├── trained-models/          # Exported training configs, split manifest & metrics
├── training-notebook/       # Model training & evaluation notebook
├── results/                 # Evaluation figures, learning curves & summary CSV tables
├── run_all.bat              # One-click launcher for backend + frontend
├── run_backend.bat          # Backend launcher (port 8000)
└── run_frontend.bat         # Frontend launcher (port 5173)
```

---

## Review Priority Rules

Each result displays **No detection**, **Low**, **Medium**, or **High** alongside a concise explanation. This badge summarizes visual detections to assist triage and does not measure physical fire severity.

- **Images:** **Low** for any detection below `65%` confidence; **Medium** at `65%` confidence or above.
- **Videos:** Reports the highest priority reached anywhere in the clip. **Medium** requires at least `3` consecutive frames of the same class spanning `>= 0.25s`. **High** requires at least `3` consecutive frames of the same class at `>= 65%` confidence spanning `>= 0.75s`. Isolated or brief detections are **Low**.
- **Live camera & CCTV:** Applies the same sequence persistence rules over a rolling `2`-second window and resets when the stream stops or reconnects.

The image and WebSocket responses include `review_priority: { level, reason }`, while video responses expose `X-Review-Priority` and `X-Review-Reason` headers.

---

## Run Locally on Windows

### Prerequisites
- **Python 3.11**
- **Node.js 20.19+ / 22.12+ / 24+**

From the repository root (`fire_smoke_detection/`), install the dependencies:

```powershell
py -3.11 -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
npm --prefix frontend ci
```

*(If PowerShell execution policy blocks `npm.ps1`, use `npm.cmd --prefix frontend ci`.)*

### Quick Start
1. Place the trained `best.pt` checkpoint at `backend/weights/best.pt` *(the backend can start without weights and returns a setup message until `best.pt` is available)*.
2. Run **`run_all.bat`** and open [FireGuard](http://127.0.0.1:5173).
3. To demo CCTV detection, choose **Open CCTV monitor → Laptop demo → Start demo**.
4. To use an RTSP camera or recorder, set `FIRE_CCTV_URL` before starting the backend, then choose **RTSP camera → Connect CCTV**.

### Manual Terminal Launch & Production Build

- **Backend (FastAPI on port `8000`):**
  ```powershell
  .\backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --ws-max-size 1048576 --reload
  ```
  API docs (Swagger): [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

- **Frontend (React + Vite on port `5173`):**
  ```powershell
  cd frontend
  npm.cmd run dev
  ```

- **Production build:**
  ```powershell
  cd frontend
  npm.cmd run build     # Outputs static bundle to frontend/dist
  npm.cmd run preview   # Previews build on port 5173 with local API proxy
  ```
  For deployment, configure your web server to route `/`, `/live`, and `/cctv` to `frontend/dist/index.html` and reverse-proxy `/api` (with WebSocket upgrades) to FastAPI.

---

## API Reference

All detection modes accept an optional `confidence` query parameter (default: `0.25`). Each detected object returns `{ label, confidence, box }` with pixel coordinates `[left, top, right, bottom]`.

| Endpoint | Method / Protocol | Description |
| --- | --- | --- |
| `/api/status` | `GET` | Reports model readiness and whether `best.pt` is loaded/available |
| `/api/cctv/status` | `GET` | Reports whether `FIRE_CCTV_URL` is configured |
| `/api/detect/image` | `POST` (`multipart/form-data`) | Accepts `file` and optional `detailed` (`bool`); returns `width`, `height`, `detections`, `review_priority`, and `annotated_image` (JPEG data URL) |
| `/api/detect/video` | `POST` (`multipart/form-data`) | Accepts `file` (one upload at a time); returns annotated MP4 with `X-Frames-Processed`, `X-Fire-Frames`, `X-Smoke-Frames`, `X-Review-Priority`, and `X-Review-Reason` headers |
| `/api/detect/video?stream=true` | `POST` (`multipart/form-data`) | Streams frame progress and annotated JPEG previews as JSON lines, followed by the encoded MP4 and final counts. Set `preview_frames=false` to skip JPEG previews during processing. |
| `/api/detect/live` | `WebSocket` | Receives binary JPEG frames (`<= 1 MiB`) and replies with `{ type: "detection", ... }` or `{ type: "error", detail }` |
| `/api/detect/cctv` | `WebSocket` | Streams annotated frames from the configured RTSP camera feed |

---

## CCTV Monitor & Environment Variables

To connect a real IP camera or DVR/NVR, set `FIRE_CCTV_URL` in the same PowerShell terminal before starting FastAPI (keep complete camera URLs and credentials out of source control and browser inputs):

```powershell
$env:FIRE_CCTV_URL = "rtsp://192.168.1.20:554/your-channel-path"
.\backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --ws-max-size 1048576
```

| Variable | Description | Default |
| --- | --- | --- |
| `FIRE_MODEL_PATH` | Custom path to the YOLO `.pt` checkpoint | `backend/weights/best.pt` |
| `FIRE_DEVICE` | Inference device (`cpu` or CUDA device index such as `0`) | Auto |
| `FIRE_FRONTEND_ORIGINS` | Comma-separated list of allowed CORS origins | `http://127.0.0.1:5173`, `http://localhost:5173` |
| `FIRE_CCTV_URL` | `rtsp://` or `rtsps://` stream URL for the CCTV monitor | Unset |

---

## Verification and results

Real-model inference was verified for image uploads, video uploads, and live frames over WebSocket. The CCTV workflow was tested end to end with a local RTSP stream.

- [Training notebook](training-notebook/)
- [Evaluation tables](results/Tables/)
- [Figures and learning curves](results/Figures/)

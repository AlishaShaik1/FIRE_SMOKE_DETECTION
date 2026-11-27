# Fire and Smoke Detection

The FastAPI backend shares one YOLO detector across image uploads, video uploads and live camera frames.

## Run locally on Windows

Open PowerShell in this project folder and run the following commands with Python 3.11 available.

    py -3.11 -m venv backend\.venv
    .\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
    .\backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --ws-max-size 1048576

The exported Kaggle reports and original checkpoint are in `backend/fireguard-training-data/`. Place the trained checkpoint from Kaggle at `backend/weights/best.pt`. The model loads on the first detection request and reads class names from the checkpoint. The server can start while training runs. Detection returns a setup message until the weights are available. Set `FIRE_MODEL_PATH` to use a checkpoint in another location, or `FIRE_DEVICE` to select `cpu` or a CUDA device index.

Open [the local API docs](http://127.0.0.1:8000/docs) to try image and video uploads.

## Detection API

| Mode | Request | Response |
| --- | --- | --- |
| Image | `POST /api/detect/image` with multipart field `file` | JSON with image `width`, `height`, `detections` and a JPEG data URL in `annotated_image` |
| Video | `POST /api/detect/video` with multipart field `file` | Annotated H.264 MP4 with frame counts in `X-Frames-Processed`, `X-Fire-Frames` and `X-Smoke-Frames` |
| Live camera | WebSocket `/api/detect/live` with binary JPEG frames | A JSON reply per frame with `type: "detection"` and the image response fields, or `type: "error"` with `detail` |

Each detection has a `label`, a `confidence` score and a `box` in pixel coordinates ordered `[left, top, right, bottom]`. Each mode supports a `confidence` query parameter that defaults to `0.25`. `GET /api/status` reports whether the weights file is available.

Images support JPEG, PNG and WebP up to 10 MiB and 12 megapixels. Camera frames are limited to 1 MiB. The browser should wait for a reply before sending the next frame. Video supports MP4, MOV, AVI and WebM up to 50 MiB, 60 seconds and 3,600 frames. It returns a silent MP4 with a maximum edge length of 960 px. Video processing accepts one upload at a time.

React’s default development origins on port 5173 are enabled. Set `FIRE_FRONTEND_ORIGINS` to a comma-separated list if the frontend uses a different origin.

## React frontend

Requires Node.js 20.19+ or 22.12+ (Node 24 also works). Keep the backend running in the first terminal. In a second PowerShell terminal:

    cd C:\Users\Alisha\Desktop\FIRE_SMOKE_DETECTION\fire_smoke_detection\frontend
    npm ci
    npm run dev

Open http://127.0.0.1:5173 in your browser. The main page provides image and video uploads with annotated results. **Open live detection** opens `/live` in a new tab. Select **Start camera**, allow camera access, and use **Fullscreen** to hide browser chrome. **Stop camera** releases the camera and WebSocket connection.

The frontend uses React and Vite, with a white and ember design, CSS 3D animation, responsive layouts and reduced-motion support. `src/main.jsx` contains the application and `src/style.css` contains the styling. Vite forwards `/api` requests and WebSocket connections to the backend at port 8000. Camera access requires localhost or HTTPS.

Run `npm run build` to create `frontend/dist`. `npm run preview` previews that build on port 5173 with the same local API proxy. For deployment, configure the hosting server to serve `/live` and `/cctv` through `index.html` and proxy `/api` and WebSockets to FastAPI; the Vite proxy is for local development and preview.

Validation: production build and browser checks cover image/video upload and response handling, invalid file formats, responsive layout, the separate live tab, simulated camera frames over WebSocket and camera cleanup. Browser checks used simulated API responses; real model accuracy and your physical camera must be checked with the trained `best.pt` checkpoint. Temporary test scripts are not included in the project.

## Review priority

Each result shows **No detection**, **Low**, **Medium**, or **High**, with a short explanation. The badge helps decide which results to review first. It summarizes visual detections and does not measure fire severity. A **No detection** result does not establish that the scene is safe.

- An image shows **Low** for any detection below 65% model confidence and **Medium** at 65% or above.
- A video shows the highest priority reached anywhere in the clip. **Medium** requires at least three consecutive frames with the same class spanning 0.25 seconds or more. **High** requires the same class at 65% confidence or above for at least three consecutive frames spanning 0.75 seconds or more. An isolated or brief detection is **Low**.
- The live camera uses the same sequence rules and displays the highest level reached in the last two seconds of analysis. It resets when the camera stops or reconnects.

These thresholds are initial settings. Review them with representative fire and smoke examples using the trained checkpoint. The image and live APIs include a `review_priority` object with `level` and `reason`. The video response includes `X-Review-Priority` and `X-Review-Reason` headers.

## CCTV monitor

Choose **Open CCTV monitor** to open the full-window view in a new tab. **Laptop demo → Start demo** uses the browser webcam and the trained model. The **LIVE** indicator appears after the first annotated frame. The date and time use the browser's time zone, and **SESSION** shows time since the first frame. The app displays live video without recording it.

For a real camera, get the RTSP channel URL from the IP camera or DVR/NVR documentation. The computer running FireGuard must be able to reach the device on its network. In the same PowerShell terminal where you start FastAPI, set the URL before launching the backend:

    $env:FIRE_CCTV_URL = 'rtsp://192.168.1.20:554/your-channel-path'
    .\backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --ws-max-size 1048576

Replace the example with the device's actual URL. If authentication is required, configure the authorized camera credentials on the backend host. Keep the complete URL out of source control and browser inputs. In the browser, refresh the CCTV page and choose **RTSP camera → Connect CCTV**. The app uses one configured stream at a time and releases it when you stop or leave the monitor. The recorder can continue recording independently.

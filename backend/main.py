import asyncio
import base64
import json
import logging
import os
import re
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic
from typing import Annotated

from anyio import CancelScope
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from starlette.background import BackgroundTask

from .cctv import CameraUnavailable, RtspCamera, configured_stream
from .detector import Detector, InvalidImage, ModelUnavailable, detect_frame, detect_image, detect_image_with_crops
from .priority import LIVE_WINDOW, SequencePriority, image_priority
from .video import InvalidVideo, analyze_video, detect_video, video_format


logger = logging.getLogger(__name__)
IMAGE_LIMIT = 10 * 1024 * 1024
CAMERA_LIMIT = 1024 * 1024
VIDEO_LIMIT = 50 * 1024 * 1024
UPLOAD_CHUNK = 1024 * 1024
app = FastAPI(title="Fire and Smoke Detection")
default_weights = Path(__file__).parent / "weights" / "best.onnx"
if not default_weights.is_file():
    default_weights = Path(__file__).parent / "weights" / "best.pt"
detector = Detector(
    Path(os.getenv("FIRE_MODEL_PATH") or default_weights),
    os.getenv("FIRE_DEVICE") or None,
)
video_slot = Lock()
cctv_slot = Lock()
cctv_url = configured_stream(os.getenv("FIRE_CCTV_URL", ""))
origins = {
    item.strip().rstrip("/")
    for item in os.getenv("FIRE_FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if item.strip()
}
origin_regex = os.getenv("FIRE_FRONTEND_ORIGIN_REGEX", "").strip() or None
origin_pattern = re.compile(origin_regex) if origin_regex else None


def is_allowed_origin(origin: str | None) -> bool:
    if not origin:
        return True
    normalized = origin.strip().rstrip("/")
    if normalized in origins:
        return True
    return bool(origin_pattern and origin_pattern.fullmatch(normalized))


app.add_middleware(
    CORSMiddleware, allow_origins=sorted(origins), allow_origin_regex=origin_regex,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
    expose_headers=[
        "X-Frames-Processed", "X-Fire-Frames", "X-Smoke-Frames",
        "X-Review-Priority", "X-Review-Reason",
    ],
)


@app.get("/api/status")
def status():
    return {"weights_available": detector.available()}


@app.get("/api/cctv/status")
def cctv_status():
    return {"configured": cctv_url is not None}


@app.post("/api/detect/image")
async def image_detection(
    file: Annotated[UploadFile, File()],
    confidence: Annotated[float, Query(gt=0, lt=1)] = 0.25,
    detailed: bool = False,
):
    data = await file.read(IMAGE_LIMIT + 1)
    if len(data) > IMAGE_LIMIT:
        raise HTTPException(413, "Image files are limited to 10 MiB.")
    try:
        analyze = detect_image_with_crops if detailed else detect_image
        result = await run_in_threadpool(analyze, detector, data, confidence)
        return {**result, "review_priority": image_priority(result["detections"])}
    except InvalidImage as error:
        raise HTTPException(422, str(error)) from error
    except ModelUnavailable as error:
        raise HTTPException(503, str(error)) from error
    except Exception as error:
        logger.exception("Image inference failed")
        raise HTTPException(500, "Image detection failed. Check the backend log.") from error


async def save_video(file: UploadFile, directory: Path) -> Path:
    if file.size is not None and file.size > VIDEO_LIMIT:
        raise HTTPException(413, "Video files are limited to 50 MiB.")
    first = await file.read(UPLOAD_CHUNK)
    source = directory / ("input" + video_format(first))
    size = len(first)
    with source.open("wb") as destination:
        await run_in_threadpool(destination.write, first)
        while chunk := await file.read(UPLOAD_CHUNK):
            size += len(chunk)
            if size > VIDEO_LIMIT:
                raise HTTPException(413, "Video files are limited to 50 MiB.")
            await run_in_threadpool(destination.write, chunk)
    return source


def video_stream(source: Path, output: Path, confidence: float, preview_frames: bool):
    def line(event):
        return json.dumps(event, separators=(",", ":")) + "\n"

    try:
        with closing(analyze_video(
            detector, source, output, confidence, stream=True, preview_frames=preview_frames,
        )) as events:
            for event in events:
                if "type" in event:
                    yield line(event)
                    continue
                # Send the final MP4 in bounded pieces after the live JPEG previews.
                with output.open("rb") as video:
                    while chunk := video.read(96 * 1024):
                        yield line({"type": "video", "data": base64.b64encode(chunk).decode("ascii")})
                yield line({"type": "complete", **event})
    except (InvalidVideo, ModelUnavailable, TimeoutError) as error:
        yield line({"type": "error", "detail": str(error)})
    except Exception:
        logger.exception("Video stream failed")
        yield line({"type": "error", "detail": "Video detection failed. Check the backend log."})


class VideoPreviewResponse(StreamingResponse):
    def __init__(self, events, temporary):
        self.events = events
        self.temporary = temporary
        super().__init__(
            events, media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
        )

    def cleanup(self):
        try:
            self.events.close()
        finally:
            try:
                self.temporary.cleanup()
            finally:
                video_slot.release()

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Release the decoder, files and slot even when the browser aborts.
            with CancelScope(shield=True):
                await run_in_threadpool(self.cleanup)


@app.post("/api/detect/video", response_class=FileResponse)
async def video_detection(
    file: Annotated[UploadFile, File()],
    confidence: Annotated[float, Query(gt=0, lt=1)] = 0.25,
    stream: bool = False,
    preview_frames: bool = True,
):
    if not video_slot.acquire(blocking=False):
        raise HTTPException(429, "Another video is being processed. Try again shortly.")
    temporary = None
    response = None
    streaming = False
    try:
        temporary = TemporaryDirectory(prefix="fire-detection-")
        directory = Path(temporary.name)
        source = await save_video(file, directory)
        output = directory / "annotated.mp4"
        if stream:
            response = VideoPreviewResponse(video_stream(source, output, confidence, preview_frames), temporary)
            streaming = True
            return response
        result = await run_in_threadpool(detect_video, detector, source, output, confidence)
        response = FileResponse(
            output, media_type="video/mp4", filename="annotated.mp4",
            content_disposition_type="inline",
            headers={
                "X-Frames-Processed": str(result["frames"]),
                "X-Fire-Frames": str(result["fire_frames"]),
                "X-Smoke-Frames": str(result["smoke_frames"]),
                "X-Review-Priority": result["review_priority"]["level"],
                "X-Review-Reason": result["review_priority"]["reason"],
            },
            background=BackgroundTask(temporary.cleanup),
        )
        return response
    except HTTPException:
        raise
    except InvalidVideo as error:
        raise HTTPException(422, str(error)) from error
    except ModelUnavailable as error:
        raise HTTPException(503, str(error)) from error
    except TimeoutError as error:
        raise HTTPException(504, str(error)) from error
    except Exception as error:
        logger.exception("Video detection failed")
        raise HTTPException(500, "Video detection failed. Check the backend log.") from error
    finally:
        if not streaming:
            video_slot.release()
        if response is None and temporary is not None:
            temporary.cleanup()


@app.websocket("/api/detect/live")
async def camera_detection(
    socket: WebSocket,
    confidence: Annotated[float, Query(gt=0, lt=1)] = 0.25,
):
    if not is_allowed_origin(socket.headers.get("origin")):
        await socket.close(code=1008)
        return
    await socket.accept()
    priority = SequencePriority(window=LIVE_WINDOW)
    try:
        while True:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                return
            data = message.get("bytes")
            if data is None or len(data) > CAMERA_LIMIT:
                await socket.send_json({"type": "error", "detail": "Send a binary image frame up to 1 MiB."})
                continue
            try:
                result = await run_in_threadpool(detect_image, detector, data, confidence)
            except InvalidImage as error:
                await socket.send_json({"type": "error", "detail": str(error)})
            except ModelUnavailable as error:
                await socket.send_json({"type": "error", "detail": str(error)})
                await socket.close(code=1013)
                return
            except Exception:
                logger.exception("Camera inference failed")
                await socket.send_json({"type": "error", "detail": "Camera detection failed. Check the backend log."})
                await socket.close(code=1011)
                return
            else:
                now = monotonic()
                priority.add_frame(result["detections"], now)
                await socket.send_json({
                    "type": "detection",
                    **result,
                    "review_priority": priority.summary(now),
                })
    except WebSocketDisconnect:
        return


@app.websocket("/api/detect/cctv")
async def cctv_detection(
    socket: WebSocket,
    confidence: Annotated[float, Query(gt=0, lt=1)] = 0.25,
):
    if not is_allowed_origin(socket.headers.get("origin")):
        await socket.close(code=1008)
        return
    await socket.accept()
    if cctv_url is None or not detector.available():
        detail = (
            "The CCTV stream is not configured. Set FIRE_CCTV_URL on the backend."
            if cctv_url is None else "Model weights are missing. Place your trained best.pt in backend/weights."
        )
        await socket.send_json({"type": "error", "detail": detail})
        await socket.close(code=1008)
        return
    if not cctv_slot.acquire(blocking=False):
        await socket.send_json({"type": "error", "detail": "CCTV is in use in another monitor. Stop it there and retry."})
        await socket.close(code=1013)
        return

    camera = None
    priority = SequencePriority(window=LIVE_WINDOW)
    try:
        while True:
            message = await asyncio.wait_for(socket.receive(), timeout=20)
            if message["type"] == "websocket.disconnect":
                return
            if message.get("text") != "next":
                await socket.close(code=1003)
                return
            if camera is None:
                camera = await run_in_threadpool(RtspCamera, cctv_url)
            frame = await run_in_threadpool(camera.next_frame)
            result = await run_in_threadpool(detect_frame, detector, frame, confidence)
            now = monotonic()
            priority.add_frame(result["detections"], now)
            await socket.send_json({
                "type": "detection", **result, "review_priority": priority.summary(now),
            })
    except WebSocketDisconnect:
        return
    except TimeoutError:
        await socket.close(code=1001)
    except (CameraUnavailable, ModelUnavailable) as error:
        await socket.send_json({"type": "error", "detail": str(error)})
        await socket.close(code=1013)
    except Exception:
        logger.error("CCTV inference failed")
        await socket.send_json({"type": "error", "detail": "CCTV detection failed. Check the backend log."})
        await socket.close(code=1011)
    finally:
        try:
            if camera is not None:
                await run_in_threadpool(camera.close)
        finally:
            cctv_slot.release()

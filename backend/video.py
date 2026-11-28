import base64
import math
import subprocess
from pathlib import Path
from time import monotonic
from typing import Iterator

import cv2
import imageio_ffmpeg

from .detector import Detector, annotate
from .priority import SequencePriority


VIDEO_MAX_SECONDS = 60
VIDEO_MAX_FRAMES = 3_600
PROCESSING_TIMEOUT = 300
PREVIEW_INTERVAL = 0.2


class InvalidVideo(ValueError):
    pass


def video_format(header: bytes) -> str:
    if header[4:8] == b"ftyp":
        return ".mp4"
    if header[:4] == b"RIFF" and header[8:12] == b"AVI ":
        return ".avi"
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return ".webm"
    raise InvalidVideo("Use an MP4, MOV, AVI or WebM video.")


def detect_video(detector: Detector, source: Path, output: Path, confidence: float) -> dict:
    return next(analyze_video(detector, source, output, confidence))


def analyze_video(
    detector: Detector, source: Path, output: Path, confidence: float,
    stream: bool = False, preview_frames: bool = True,
) -> Iterator[dict]:
    deadline = monotonic() + PROCESSING_TIMEOUT
    intermediate = output.with_name("annotated-intermediate.mp4")
    capture = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
    writer = None
    frames = 0
    detected_frames = {"fire": 0, "smoke": 0}
    priority = SequencePriority()
    next_update = 0.0
    update_interval = PREVIEW_INTERVAL if preview_frames else 1.0
    try:
        if not capture.isOpened():
            raise InvalidVideo("The video could not be opened.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or not 0 < fps <= 240:
            raise InvalidVideo("The video has an unsupported frame rate.")
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        frame_limit = min(VIDEO_MAX_FRAMES, math.ceil(VIDEO_MAX_SECONDS * fps))
        if frame_count > frame_limit:
            raise InvalidVideo("Use a video up to 60 seconds and 3,600 frames.")
        total = int(frame_count) if math.isfinite(frame_count) and frame_count >= 1 else None

        while True:
            success, frame = capture.read()
            if not success:
                break
            if frames >= frame_limit:
                raise InvalidVideo("Use a video up to 60 seconds and 3,600 frames.")
            if monotonic() >= deadline:
                raise TimeoutError("Video processing exceeded five minutes. Try a shorter clip.")
            if writer is None:
                height, width = frame.shape[:2]
                scale = min(1.0, 960 / max(width, height))
                size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
                writer = cv2.VideoWriter(str(intermediate), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                if not writer.isOpened():
                    raise RuntimeError("Could not open the video writer.")
            if frame.shape[1::-1] != size:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            detections = detector.predict(frame, confidence)
            annotated = annotate(frame, detections)
            writer.write(annotated)
            priority.add_frame(detections, frames / fps)
            frames += 1
            for label in {detection["label"] for detection in detections}:
                detected_frames[label] += 1
            now = monotonic()
            if stream and now >= next_update:
                event = {"type": "progress", "frames": frames, "total": total}
                if preview_frames:
                    success, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if success:
                        event["type"] = "preview"
                        event["image"] = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
                yield event
                next_update = now + update_interval
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if frames == 0:
        raise InvalidVideo("The video has no decodable frames.")
    yield from encode_video(intermediate, output, deadline, stream)
    yield {
        "frames": frames,
        "fire_frames": detected_frames["fire"],
        "smoke_frames": detected_frames["smoke"],
        "review_priority": priority.summary(),
    }


def encode_video(source: Path, output: Path, deadline: float, stream: bool) -> Iterator[dict]:
    if stream:
        yield {"type": "encoding"}
    if monotonic() >= deadline:
        raise TimeoutError("Video processing exceeded five minutes. Try a shorter clip.")
    with subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y",
            "-i", str(source), "-an", "-c:v", "libx264", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as encoder:
        try:
            while True:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("Video processing exceeded five minutes. Try a shorter clip.")
                try:
                    if encoder.wait(timeout=min(remaining, 1) if stream else remaining) != 0:
                        raise RuntimeError("Could not encode the browser-playable video.")
                    return
                except subprocess.TimeoutExpired:
                    if stream:
                        yield {"type": "encoding"}
        finally:
            if encoder.poll() is None:
                encoder.kill()

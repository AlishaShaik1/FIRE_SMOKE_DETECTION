import math
import subprocess
from pathlib import Path
from time import monotonic

import cv2
import imageio_ffmpeg

from .detector import Detector, annotate
from .priority import SequencePriority


VIDEO_MAX_SECONDS = 60
VIDEO_MAX_FRAMES = 3_600
PROCESSING_TIMEOUT = 300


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
    deadline = monotonic() + PROCESSING_TIMEOUT
    intermediate = output.with_name("annotated-intermediate.mp4")
    capture = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
    writer = None
    frames = 0
    detected_frames = {"fire": 0, "smoke": 0}
    priority = SequencePriority()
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
            writer.write(annotate(frame, detections))
            priority.add_frame(detections, frames / fps)
            frames += 1
            for label in {detection["label"] for detection in detections}:
                detected_frames[label] += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if frames == 0:
        raise InvalidVideo("The video has no decodable frames.")
    time_left = deadline - monotonic()
    if time_left <= 0:
        raise TimeoutError("Video processing exceeded five minutes. Try a shorter clip.")
    try:
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y",
                "-i", str(intermediate), "-an", "-c:v", "libx264", "-preset", "veryfast",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
            ],
            check=True, timeout=time_left, capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as error:
        raise TimeoutError("Video processing exceeded five minutes. Try a shorter clip.") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError("Could not encode the browser-playable video.") from error
    return {
        "frames": frames,
        "fire_frames": detected_frames["fire"],
        "smoke_frames": detected_frames["smoke"],
        "review_priority": priority.summary(),
    }

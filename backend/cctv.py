import subprocess
from threading import Condition, Thread
from urllib.parse import urlsplit

import imageio_ffmpeg
import numpy as np


WIDTH = 640
HEIGHT = 360
FRAME_BYTES = WIDTH * HEIGHT * 3


class CameraUnavailable(RuntimeError):
    pass


def configured_stream(value: str) -> str | None:
    value = value.strip()
    if any(char.isspace() for char in value):
        return None
    try:
        url = urlsplit(value)
        port = url.port
    except ValueError:
        return None
    if url.scheme not in {"rtsp", "rtsps"} or not url.hostname or port == 0:
        return None
    return value


class RtspCamera:
    """Decode in the background so slow inference always receives the latest frame."""

    def __init__(self, url: str):
        self.condition = Condition()
        self.latest: bytes | None = None
        self.sequence = 0
        self.delivered = 0
        self.ended = False
        try:
            self.process = subprocess.Popen(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error",
                    "-rtsp_transport", "tcp", "-timeout", "8000000", "-i", url,
                    "-map", "0:v:0", "-an", "-sn", "-dn",
                    "-vf", f"fps=5,scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
                           f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2",
                    "-pix_fmt", "bgr24", "-c:v", "rawvideo", "-threads:v", "1",
                    "-f", "rawvideo", "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, RuntimeError):
            raise CameraUnavailable("The CCTV decoder could not start.") from None
        self.reader = Thread(target=self._read, daemon=True, name="fireguard-cctv")
        self.reader.start()

    def _read(self):
        try:
            while self.process.stdout is not None:
                frame = self.process.stdout.read(FRAME_BYTES)
                if len(frame) != FRAME_BYTES:
                    break
                with self.condition:
                    self.latest = frame
                    self.sequence += 1
                    self.condition.notify()
        finally:
            with self.condition:
                self.ended = True
                self.condition.notify_all()

    def next_frame(self) -> np.ndarray:
        with self.condition:
            self.condition.wait_for(
                lambda: self.ended or self.sequence > self.delivered, timeout=12,
            )
            if self.ended or self.sequence == self.delivered or self.latest is None:
                raise CameraUnavailable(
                    "No video from the CCTV stream. Check the camera, channel and RTSP settings, then retry."
                )
            self.delivered = self.sequence
            frame = self.latest
        return np.frombuffer(frame, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join()
        if self.process.stdout is not None:
            self.process.stdout.close()

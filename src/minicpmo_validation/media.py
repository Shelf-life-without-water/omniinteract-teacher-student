from __future__ import annotations

import math
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class StreamPacket:
    index: int
    start_s: float
    end_s: float
    audio: np.ndarray
    frames: list[Image.Image]
    frame_timestamps_s: list[float]


def _run_checked(command: list[str]) -> subprocess.CompletedProcess[bytes]:
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {' '.join(command)}\n"
            f"stderr={result.stderr.decode(errors='replace')[-4000:]}"
        )
    return result


def video_duration(path: str | Path) -> float:
    p = str(path)
    if shutil.which("ffprobe"):
        result = _run_checked(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                p,
            ]
        )
        try:
            value = float(result.stdout.decode().strip())
            if value > 0:
                return value
        except ValueError:
            pass
    cap = cv2.VideoCapture(p)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    cap.release()
    if fps <= 0 or frames <= 0:
        raise ValueError(f"Cannot determine duration for {path}")
    return frames / fps


def decode_audio(path: str | Path, sample_rate: int = 16000) -> np.ndarray:
    result = _run_checked(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vn",
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "pipe:1",
        ]
    )
    return np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def _resize_frame(frame: np.ndarray, max_edge: int) -> np.ndarray:
    h, w = frame.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_edge:
        return frame
    scale = max_edge / long_edge
    return cv2.resize(
        frame,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


def global_frame_schedule(duration_s: float, video_fps: float) -> list[float]:
    """Return packetization-invariant frame centers on one global timeline.

    A frame rate must not silently increase when audio packets get shorter. For
    example, 1 fps with 500 ms audio packets still yields one frame per second, not
    one frame per packet. Logical centers that coincide with a packet boundary are
    assigned to the preceding causal prefix (x <= t) and decoded infinitesimally
    before that boundary.
    """
    if duration_s <= 0 or video_fps <= 0:
        return []
    count = int(math.ceil(duration_s * video_fps))
    return [
        (index + 0.5) / video_fps
        for index in range(count)
        if (index + 0.5) / video_fps <= duration_s + 1e-9
    ]


def sample_frames(
    cap: cv2.VideoCapture,
    timestamps_s: list[float],
    packet_start_s: float,
    packet_end_s: float,
    max_edge: int,
) -> tuple[list[Image.Image], list[float]]:
    images: list[Image.Image] = []
    kept_times: list[float] = []
    for logical_ts in timestamps_s:
        if logical_ts < packet_start_s - 1e-9 or logical_ts > packet_end_s + 1e-9:
            raise AssertionError(
                f"Frame timestamp outside packet: ts={logical_ts}, "
                f"packet=[{packet_start_s}, {packet_end_s}]"
            )
        # OpenCV seeks by timestamp and may land at/after the requested point. Asking
        # infinitesimally before the causal boundary prevents a future-frame request.
        request_ts = min(logical_ts, float(np.nextafter(packet_end_s, packet_start_s)))
        request_ts = max(0.0, request_ts)
        cap.set(cv2.CAP_PROP_POS_MSEC, request_ts * 1000.0)
        ok, frame = cap.read()
        if not ok:
            continue
        frame = _resize_frame(frame, max_edge)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        images.append(Image.fromarray(frame))
        kept_times.append(float(logical_ts))
    return images, kept_times


_AUDIO_ONLY_SUFFIXES = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac"}


class CausalMediaStream:
    def __init__(
        self,
        video_path: str | Path,
        packet_ms: int,
        video_fps: float,
        audio_sample_rate: int = 16000,
        max_frame_edge: int = 640,
        pad_final_audio_chunk: bool = True,
    ) -> None:
        self.video_path = Path(video_path)
        self.audio_only = self.video_path.suffix.lower() in _AUDIO_ONLY_SUFFIXES
        self.packet_ms = packet_ms
        self.packet_s = packet_ms / 1000.0
        self.video_fps = video_fps
        self.audio_sample_rate = audio_sample_rate
        self.max_frame_edge = max_frame_edge
        self.pad_final_audio_chunk = pad_final_audio_chunk
        self.duration_s = video_duration(self.video_path)
        self.audio = decode_audio(self.video_path, audio_sample_rate)
        self.frame_schedule_s = global_frame_schedule(self.duration_s, self.video_fps)

    def __iter__(self) -> Iterator[StreamPacket]:
        cap: cv2.VideoCapture | None = None
        if not self.audio_only:
            cap = cv2.VideoCapture(str(self.video_path))
            if not cap.isOpened():
                raise FileNotFoundError(f"Cannot open video: {self.video_path}")
        try:
            n_steps = int(math.ceil(self.duration_s / self.packet_s))
            samples_per_packet = int(round(self.packet_s * self.audio_sample_rate))
            for index in range(n_steps):
                start = index * self.packet_s
                end = min((index + 1) * self.packet_s, self.duration_s)
                start_sample = index * samples_per_packet
                end_sample = start_sample + samples_per_packet
                chunk = self.audio[start_sample:end_sample]
                if len(chunk) < samples_per_packet and self.pad_final_audio_chunk:
                    padded = np.zeros(samples_per_packet, dtype=np.float32)
                    padded[: len(chunk)] = chunk
                    chunk = padded
                scheduled = [
                    ts
                    for ts in self.frame_schedule_s
                    if start + 1e-9 < ts <= end + 1e-9
                ]
                if self.audio_only:
                    # Speech-only corpora remain on the same causal timeline. Null
                    # visual frames preserve the configured frame budget without
                    # pretending that the source contains visual evidence. C2 must
                    # still exclude these samples through its source sampler.
                    frame_size = max(16, min(self.max_frame_edge, 224))
                    frames = [Image.new("RGB", (frame_size, frame_size), color=(0, 0, 0)) for _ in scheduled]
                    timestamps = [float(ts) for ts in scheduled]
                else:
                    assert cap is not None
                    frames, timestamps = sample_frames(
                        cap, scheduled, start, end, self.max_frame_edge
                    )
                yield StreamPacket(index, start, end, chunk, frames, timestamps)
        finally:
            if cap is not None:
                cap.release()

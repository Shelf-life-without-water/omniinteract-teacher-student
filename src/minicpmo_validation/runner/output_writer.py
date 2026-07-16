from __future__ import annotations

import json
import math
import shutil
import wave
from pathlib import Path
from typing import Any

import numpy as np

from ..jsonl import write_jsonl
from ..schemas import StepTrace


class SampleOutputWriter:
    def __init__(self, output_dir: Path, output_sample_rate: int, duration_s: float, config_hash: str) -> None:
        self.output_dir = output_dir
        self.output_sample_rate = output_sample_rate
        self.duration_s = duration_s
        self.config_hash = config_hash
        self.tmp = output_dir / ".tmp"
        shutil.rmtree(self.tmp, ignore_errors=True)
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.audio_packets: list[tuple[float, float, np.ndarray]] = []
        self.traces: list[StepTrace] = []
        self.capture_rows: list[dict[str, Any]] = []

    def add(self, trace: StepTrace, waveform: np.ndarray | None) -> None:
        self.traces.append(trace)
        if waveform is not None and len(waveform) > 0:
            self.audio_packets.append(
                (trace.physical_prefix_start_s, trace.physical_prefix_end_s, waveform.astype(np.float32))
            )

    def _write_wav(self) -> Path:
        total_samples = int(round(self.duration_s * self.output_sample_rate))
        output = np.zeros(total_samples, dtype=np.float32)
        for start_s, end_s, waveform in self.audio_packets:
            start = int(round(start_s * self.output_sample_rate))
            target = max(0, int(round((end_s - start_s) * self.output_sample_rate)))
            if target == 0 or start >= total_samples:
                continue
            chunk = waveform[:target]
            if len(chunk) < target:
                chunk = np.pad(chunk, (0, target - len(chunk)))
            end = min(total_samples, start + target)
            output[start:end] = chunk[: end - start]
        pcm = (np.clip(output, -1.0, 1.0) * 32767).astype(np.int16)
        path = self.tmp / "output.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(self.output_sample_rate)
            wav.writeframes(pcm.tobytes())
        return path

    def _responses(self) -> list[dict[str, Any]]:
        responses: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        for trace in self.traces:
            speaking = not trace.is_listen and bool(trace.text)
            if speaking:
                chunk = {
                    "text": trace.text,
                    "timestamp": [trace.physical_prefix_start_s, trace.physical_prefix_end_s],
                }
                contiguous = (
                    current is not None
                    and math.isclose(
                        current["chunks"][-1]["timestamp"][1],
                        trace.physical_prefix_start_s,
                        abs_tol=1e-6,
                    )
                )
                if not contiguous:
                    if current is not None:
                        responses.append(current)
                    current = {
                        "response_id": f"resp_{len(responses):04d}",
                        "triggered_at_second": trace.physical_prefix_start_s,
                        "done_at_second": trace.physical_prefix_end_s,
                        "text": trace.text,
                        "chunks": [chunk],
                    }
                else:
                    current["done_at_second"] = trace.physical_prefix_end_s
                    current["text"] += trace.text
                    current["chunks"].append(chunk)
            elif current is not None:
                responses.append(current)
                current = None
        if current is not None:
            responses.append(current)
        for response in responses:
            response["audio_duration_sec"] = round(
                sum(c["timestamp"][1] - c["timestamp"][0] for c in response["chunks"]), 3
            )
        return responses

    def finalize(self, metadata: dict[str, Any]) -> None:
        self._write_wav()
        trace_rows = [trace.model_dump(mode="json") for trace in self.traces]
        write_jsonl(self.tmp / "experiment_trace.jsonl", trace_rows)

        model_rows = []
        for trace in self.traces:
            model_rows.append(
                {
                    "second": int(math.floor(trace.physical_prefix_start_s)),
                    "time_start_s": trace.physical_prefix_start_s,
                    "time_end_s": trace.physical_prefix_end_s,
                    "text": trace.text,
                    "is_listen": trace.is_listen,
                    "end_of_turn": trace.end_of_turn,
                    "audio_sample_rate": self.output_sample_rate,
                    "audio_channels": 1,
                    "audio_sample_width": 2,
                    "audio_bytes": int(
                        round(
                            (trace.physical_prefix_end_s - trace.physical_prefix_start_s)
                            * self.output_sample_rate
                            * 2
                        )
                        if not trace.is_listen
                        else 0
                    ),
                    "kv_cache_length": trace.kv_cache_length,
                    "wall_clock_ms": trace.latency_ms.get("step_wall_ms"),
                    **trace.latency_ms,
                }
            )
        write_jsonl(self.tmp / "model_output.jsonl", model_rows)
        (self.tmp / "model_output.txt").write_text(
            "".join(
                f"[{row['time_start_s']:.3f}-{row['time_end_s']:.3f}] "
                f"{'listen' if row['is_listen'] else 'speak'}: {row['text']}\n"
                for row in model_rows
            ),
            encoding="utf-8",
        )
        responses = self._responses()
        write_jsonl(self.tmp / "responses.jsonl", responses)
        chunks = [chunk for response in responses for chunk in response["chunks"]]
        wav_transcript = {
            "text": " ".join(chunk["text"] for chunk in chunks if chunk["text"]),
            "chunks": chunks,
        }
        (self.tmp / "wav_transcript.json").write_text(
            json.dumps(wav_transcript, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (self.tmp / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        done = {
            "config_hash": self.config_hash,
            "num_steps": len(self.traces),
            "duration_s": self.duration_s,
        }
        (self.tmp / ".done.json").write_text(json.dumps(done, indent=2), encoding="utf-8")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        for item in self.tmp.iterdir():
            destination = self.output_dir / item.name
            if destination.exists():
                if destination.is_dir():
                    shutil.rmtree(destination)
                else:
                    destination.unlink()
            shutil.move(str(item), str(destination))
        self.tmp.rmdir()

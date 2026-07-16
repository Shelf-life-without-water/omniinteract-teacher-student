from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

from minicpmo_validation.media import CausalMediaStream


def _write_wav(path: Path, seconds: float = 1.0, sample_rate: int = 16000) -> None:
    values = (np.zeros(int(seconds * sample_rate), dtype=np.int16)).tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(values)


def test_audio_only_stream_preserves_frame_schedule(tmp_path: Path) -> None:
    wav = tmp_path / "sample.wav"
    _write_wav(wav, seconds=1.0)
    stream = CausalMediaStream(wav, packet_ms=500, video_fps=1.0, max_frame_edge=64)
    packets = list(stream)
    assert len(packets) == 2
    assert sum(len(packet.frames) for packet in packets) == 1
    assert packets[0].frame_timestamps_s == [0.5]
    assert packets[0].frames[0].size == (64, 64)


def test_relays2s_manifest_builder(tmp_path: Path) -> None:
    source = tmp_path / "relay"
    data = source / "data"
    data.mkdir(parents=True)
    wav = data / "user.wav"
    _write_wav(wav)
    row = {
        "conv_id": "c1",
        "user_audio": "data/user.wav",
        "assistant_audio": "data/assistant.wav",
        "user_label": [{"start": 0.4, "end": 0.7, "text": "stop"}],
        "assistant_label": [{"start": 0.0, "end": 0.8, "text": "answer"}],
    }
    (data / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    pool = tmp_path / "pool"
    output = tmp_path / "relay.jsonl"
    tool = Path(__file__).parents[1] / "tools" / "prepare_training_manifest.py"
    subprocess.run(
        [
            sys.executable,
            str(tool),
            "--source",
            "relays2s",
            "--source-root",
            str(source),
            "--pool-root",
            str(pool),
            "--output",
            str(output),
            "--max-samples",
            "1",
        ],
        check=True,
    )
    record = json.loads(output.read_text(encoding="utf-8"))
    assert record["sample_id"] == "relays2s:c1"
    assert record["subset"] == "1qna"
    annotation = json.loads((pool / record["annotation_path"]).read_text(encoding="utf-8"))
    assert annotation["interruptions"] == [{"interrupt_onset": 0.4}]

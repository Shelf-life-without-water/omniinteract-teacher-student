from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def stable_rank(seed: int, sample_id: str) -> str:
    return hashlib.sha256(f"{seed}\0{sample_id}".encode()).hexdigest()


def read_json_records(path: Path) -> list[Any]:
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        # InstructS2S commonly stores conversation-id -> turns.
        return [{"record_id": key, "conversation": value} for key, value in payload.items()]
    raise ValueError(f"Unsupported JSON root in {path}: {type(payload).__name__}")


def find_input(source_root: Path, names: list[str]) -> Path:
    for name in names:
        direct = source_root / name
        if direct.is_file():
            return direct
        matches = sorted(source_root.rglob(name))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"None of {names} found under {source_root}")


def resolve_media(source_root: Path, raw: str) -> Path:
    value = Path(raw)
    candidates = [
        value if value.is_absolute() else source_root / value,
        source_root / "data" / value,
        source_root / "raw_hf" / value,
        source_root / "data" / "videos" / value.name,
        source_root / "videos" / value.name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    matches = sorted(source_root.rglob(value.name))
    if len(matches) == 1:
        return matches[0].resolve()
    raise FileNotFoundError(f"Cannot uniquely resolve media {raw!r} under {source_root}; matches={len(matches)}")


def source_link(pool_root: Path, source: str, source_root: Path) -> Path:
    link = pool_root / "sources" / source
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        if link.resolve() != source_root.resolve():
            raise RuntimeError(f"Existing source link points elsewhere: {link} -> {link.resolve()}")
    else:
        link.symlink_to(source_root.resolve(), target_is_directory=True)
    return link


def write_annotation(pool_root: Path, source: str, sample_id: str, payload: dict[str, Any]) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", sample_id)[:180]
    path = pool_root / "annotations" / source / f"{safe}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def media_rel_to_pool(media: Path, source_root: Path, link: Path, pool_root: Path) -> str:
    rel = media.resolve().relative_to(source_root.resolve())
    return str((link / rel).relative_to(pool_root))


def interrupt_rows(user_labels: list[dict[str, Any]], assistant_labels: list[dict[str, Any]]) -> list[dict[str, float]]:
    rows = []
    for user in user_labels:
        try:
            start = float(user["start"])
        except (KeyError, TypeError, ValueError):
            continue
        overlap = False
        for assistant in assistant_labels:
            try:
                a_start = float(assistant["start"])
                a_end = float(assistant["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if a_start < start < a_end:
                overlap = True
                break
        if overlap or str(user.get("type", "")).lower() in {"interrupt", "interruption", "barge_in"}:
            rows.append({"interrupt_onset": start})
    return rows


def iter_omnivideo(source_root: Path) -> Iterable[tuple[str, Path, dict[str, Any], str]]:
    files = []
    for name in ["train_oe_70k.jsonl", "train_mcq_30k.jsonl"]:
        try:
            files.append(find_input(source_root, [name]))
        except FileNotFoundError:
            pass
    if not files:
        raise FileNotFoundError("OmniVideo training JSONL files were not found")
    for path in files:
        for row in read_json_records(path):
            media = resolve_media(source_root, str(row["video_path"]))
            sample_id = f"omnivideo:{row.get('question_id') or row.get('video_id')}"
            annotation = {"source": "OmniVideo-100K", **row}
            subset = "1q1a_math" if str(row.get("task", "")).lower() in {"comparison", "event_sequence_ordering"} else "1q1a"
            yield sample_id, media, annotation, subset


def iter_futureomni(source_root: Path) -> Iterable[tuple[str, Path, dict[str, Any], str]]:
    path = find_input(source_root, ["futureomni-7k.json"])
    for index, row in enumerate(read_json_records(path)):
        media_raw = next((row.get(key) for key in ["video", "video_path", "original_video", "video_file"] if row.get(key)), None)
        if not media_raw:
            raise KeyError(f"FutureOmni row {index} has no video field")
        media = resolve_media(source_root, str(media_raw))
        sample_id = f"futureomni:{row.get('id', index)}"
        yield sample_id, media, {"source": "FutureOmni-OFF", **row}, "1q1a"


def iter_relays2s(source_root: Path) -> Iterable[tuple[str, Path, dict[str, Any], str]]:
    path = find_input(source_root, ["train.jsonl"])
    for index, row in enumerate(read_json_records(path)):
        media = resolve_media(source_root, str(row["user_audio"]))
        users = list(row.get("user_label") or [])
        assistants = list(row.get("assistant_label") or [])
        interruptions = interrupt_rows(users, assistants)
        sample_id = f"relays2s:{row.get('conv_id', index)}"
        annotation = {
            "source": "RelayS2S",
            "expected_assistant_audio": row.get("assistant_audio"),
            "user_label": users,
            "assistant_label": assistants,
            "interruptions": interruptions,
        }
        yield sample_id, media, annotation, "1qna" if interruptions else "1q1a"


def looks_math(text: str) -> bool:
    text = text.lower()
    terms = ["calculate", "equation", "solve", "math", "integral", "derivative", "probability", "percent", "kilogram", "gravity"]
    return any(term in text for term in terms)


def iter_instructs2s(source_root: Path, input_path: Path | None) -> Iterable[tuple[str, Path, dict[str, Any], str]]:
    path = input_path or find_input(source_root, ["*.json", "*.jsonl"])
    if "*" in path.name:
        raise ValueError("Pass --input explicitly when the extracted InstructS2S metadata name is nonstandard")
    for row_index, row in enumerate(read_json_records(path)):
        turns = row.get("conversation") or row.get("conversations") or row.get("messages")
        if turns is None and isinstance(row, list):
            turns = row
        if not isinstance(turns, list):
            continue
        record_id = str(row.get("record_id") or row.get("id") or row_index)
        for turn_index, turn in enumerate(turns):
            if not isinstance(turn, dict) or str(turn.get("from", turn.get("role", ""))).lower() not in {"human", "user"}:
                continue
            speech = turn.get("speech") or turn.get("audio") or turn.get("audio_path")
            if not speech:
                continue
            media = resolve_media(source_root, str(speech))
            expected = None
            for later in turns[turn_index + 1 :]:
                role = str(later.get("from", later.get("role", ""))).lower() if isinstance(later, dict) else ""
                if role in {"gpt", "assistant"}:
                    expected = later
                    break
            user_text = str(turn.get("text") or turn.get("content") or "")
            sample_id = f"instructs2s:{record_id}:{turn_index}"
            annotation = {"source": "InstructS2S-200K", "user_turn": turn, "expected_assistant_turn": expected}
            yield sample_id, media, annotation, "1q1a_math" if looks_math(user_text) else "1q1a"


def iter_humdial(source_root: Path, input_path: Path | None) -> Iterable[tuple[str, Path, dict[str, Any], str]]:
    if input_path is None:
        candidates = sorted(source_root.rglob("*.jsonl")) + sorted(source_root.rglob("*.json"))
        candidates = [
            p for p in candidates
            if "train" in p.as_posix().lower()
            and "test" not in p.as_posix().lower()
            and "dev" not in p.as_posix().lower()
            and "valid" not in p.as_posix().lower()
        ]
        if not candidates:
            raise FileNotFoundError(
                "No explicit HumDial train annotation JSON/JSONL found. "
                "Pass --input/HUMDIAL_INPUT to the official train split; test and dev are forbidden."
            )
        input_path = candidates[0]
    lowered = input_path.as_posix().lower()
    if any(token in lowered for token in ["test", "dev", "valid"]):
        raise ValueError(f"HumDial training input must be the official train split: {input_path}")
    for index, row in enumerate(read_json_records(input_path)):
        media_raw = next((row.get(k) for k in ["user_audio", "audio", "audio_path", "wav", "media_path"] if isinstance(row, dict) and row.get(k)), None)
        if not media_raw:
            continue
        media = resolve_media(source_root, str(media_raw))
        interruptions = row.get("interruptions") or []
        sample_id = f"humdial:{row.get('id', row.get('sample_id', index))}"
        annotation = {"source": "HumDial-FDBench", **row}
        yield sample_id, media, annotation, "1qna" if interruptions else "1q1a"


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare external, OmniInteract-disjoint training manifests")
    parser.add_argument("--source", choices=["omnivideo", "futureomni", "relays2s", "instructs2s", "humdial"], required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hash-media", action="store_true")
    args = parser.parse_args()

    source_root = args.source_root.expanduser().resolve()
    pool_root = args.pool_root.expanduser().resolve()
    pool_root.mkdir(parents=True, exist_ok=True)
    link = source_link(pool_root, args.source, source_root)

    if args.source == "omnivideo":
        iterator = iter_omnivideo(source_root)
    elif args.source == "futureomni":
        iterator = iter_futureomni(source_root)
    elif args.source == "relays2s":
        iterator = iter_relays2s(source_root)
    elif args.source == "instructs2s":
        iterator = iter_instructs2s(source_root, args.input)
    else:
        iterator = iter_humdial(source_root, args.input)

    candidates = list(iterator)
    candidates.sort(key=lambda item: stable_rank(args.seed, item[0]))
    if args.max_samples is not None:
        candidates = candidates[: args.max_samples]

    rows = []
    for ordinal, (sample_id, media, annotation, subset) in enumerate(candidates, 1):
        ann_path = write_annotation(pool_root, args.source, sample_id, annotation)
        rows.append(
            {
                "ordinal": ordinal,
                "sample_id": sample_id,
                "subset": subset,
                "video_path": media_rel_to_pool(media, source_root, link, pool_root),
                "annotation_path": str(ann_path.relative_to(pool_root)),
                "video_sha256": sha256_file(media) if args.hash_media else None,
                "annotation_sha256": sha256_file(ann_path),
                "video_bytes": media.stat().st_size,
                "source_dataset": args.source,
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"source": args.source, "rows": len(rows), "output": str(args.output), "pool_root": str(pool_root)}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

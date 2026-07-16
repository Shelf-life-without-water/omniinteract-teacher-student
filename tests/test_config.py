from __future__ import annotations

from pathlib import Path

from minicpmo_validation.config import deep_merge, load_paths, resolve_experiment


def test_deep_merge_does_not_mutate_inputs() -> None:
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    overlay = {"a": {"y": 4}, "c": 5}
    merged = deep_merge(base, overlay)
    assert merged == {"a": {"x": 1, "y": 4}, "b": 3, "c": 5}
    assert base["a"]["y"] == 2


def test_path_expansion_and_config_hash(tmp_path: Path, monkeypatch) -> None:
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("FD_ROOT", str(tmp_path))
    paths = load_paths(repo / "configs/paths.example.yaml")
    assert paths.workspace == tmp_path / "fd_omni"
    first = resolve_experiment(
        repo / "configs/protocol.yaml",
        repo / "configs/experiments/baseline.yaml",
        repo / "configs/paths.example.yaml",
        backend_override="mock",
    )
    second = resolve_experiment(
        repo / "configs/protocol.yaml",
        repo / "configs/experiments/baseline.yaml",
        repo / "configs/paths.example.yaml",
        backend_override="mock",
    )
    assert first.config_hash == second.config_hash
    assert first.stream.strict_causal is True
    assert first.runtime["backend"] == "mock"

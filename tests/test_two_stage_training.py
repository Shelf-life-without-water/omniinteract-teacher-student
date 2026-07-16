from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row) + '\n')


def test_pilot_is_subset_and_family_variants_share_lock(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    source_dir = tmp_path / 'sources'
    pool = tmp_path / 'pool'
    output = tmp_path / 'out'
    pool.mkdir()
    rows = [
        {
            'sample_id': f'instructs2s:{i:04d}',
            'source_dataset': 'instructs2s',
            'subset': 'train',
            'video_path': f'null/{i:04d}.mp4',
            'annotation_path': f'ann/{i:04d}.json',
        }
        for i in range(40)
    ]
    _write_jsonl(source_dir / 'instructs2s.jsonl', rows)
    config = tmp_path / 'config.yaml'
    config.write_text(
        '''version: 2
selection_seed: 42
families:
  b1:
    description: test
    variants: [b1a_logit_kd, b1b_logit_hidden_kd]
    source_caps: {instructs2s: 40}
    dev_count: 8
    pilot_train_count: 12
    selection_metric: validation.total
    selection_mode: min
''',
        encoding='utf-8',
    )
    subprocess.run(
        [
            sys.executable,
            str(repo / 'tools/build_component_manifests.py'),
            '--config', str(config),
            '--source-dir', str(source_dir),
            '--pool-root', str(pool),
            '--output-dir', str(output),
            '--families', 'b1',
        ],
        check=True,
    )
    family = output / 'b1'
    pilot = {json.loads(x)['sample_id'] for x in (family / 'b1_pilot_train.jsonl').read_text().splitlines()}
    full = {json.loads(x)['sample_id'] for x in (family / 'b1_full_train.jsonl').read_text().splitlines()}
    dev = {json.loads(x)['sample_id'] for x in (family / 'b1_dev.jsonl').read_text().splitlines()}
    assert len(pilot) == 12
    assert len(dev) == 8
    assert pilot <= full
    assert not full & dev
    lock = json.loads((family / 'b1_lock.json').read_text())
    assert lock['variants'] == ['b1a_logit_kd', 'b1b_logit_hidden_kd']
    assert lock['pilot_train_rows'] == 12


def test_winner_selector_rejects_manifest_mismatch(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    lock = tmp_path / 'lock.json'
    lock.write_text(
        json.dumps(
            {
                'family': 'b1',
                'variants': ['a', 'b'],
                'selection_metric': 'validation.total',
                'selection_mode': 'min',
                'pilot_train_sha256': 'trainhash',
                'dev_sha256': 'devhash',
            }
        )
    )
    root = tmp_path / 'artifacts'
    for variant, score, train_hash in [('a', 1.0, 'trainhash'), ('b', 0.8, 'wrong')]:
        d = root / variant
        d.mkdir(parents=True)
        (d / f'{variant}.json').write_text(
            json.dumps(
                {
                    'best_validation_total': score,
                    'train_manifest_sha256': train_hash,
                    'eval_manifest_sha256': 'devhash',
                }
            )
        )
    result = subprocess.run(
        [
            sys.executable,
            str(repo / 'tools/select_family_winner.py'),
            '--family-lock', str(lock),
            '--artifacts-root', str(root),
            '--output', str(tmp_path / 'winner.json'),
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert 'locked train manifest' in result.stderr

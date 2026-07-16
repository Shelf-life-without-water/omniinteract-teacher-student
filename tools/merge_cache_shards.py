from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    batches = []
    for root in args.inputs:
        path = root / 'batch_summary.json'
        if not path.is_file():
            raise FileNotFoundError(path)
        batches.append(json.loads(path.read_text(encoding='utf-8')))
    config_hashes = {item.get('config_hash') for item in batches}
    experiment_ids = {item.get('experiment_id') for item in batches}
    if len(config_hashes) != 1 or len(experiment_ids) != 1:
        raise ValueError(f'Incompatible cache shards: config={config_hashes}, exp={experiment_ids}')
    results = []
    seen = set()
    for batch in batches:
        for row in batch.get('results', []):
            sid = str(row['sample_id'])
            if sid in seen:
                raise ValueError(f'Duplicate cached sample across shards: {sid}')
            seen.add(sid)
            results.append(row)
    expected = {
        str(json.loads(line)['sample_id'])
        for line in args.manifest.read_text(encoding='utf-8').splitlines()
        if line.strip()
    }
    if seen != expected:
        raise ValueError(
            f'Cache coverage mismatch: cached={len(seen)}, expected={len(expected)}, '
            f'missing={sorted(expected-seen)[:5]}, extra={sorted(seen-expected)[:5]}'
        )
    results.sort(key=lambda row: str(row['sample_id']))
    merged = {
        'experiment_id': next(iter(experiment_ids)),
        'config_hash': next(iter(config_hashes)),
        'manifest': str(args.manifest.resolve()),
        'manifest_sha256': __import__('hashlib').sha256(args.manifest.read_bytes()).hexdigest(),
        'shard_roots': [str(path.resolve()) for path in args.inputs],
        'results': results,
        'summary': {
            'total': len(results),
            'ok': sum(row.get('status') == 'ok' for row in results),
            'failed': sum(row.get('status') == 'failed' for row in results),
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'batch_summary.json').write_text(
        json.dumps(merged, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    with (args.output / 'summary.jsonl').open('w', encoding='utf-8') as handle:
        for row in results:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(merged['summary'], indent=2))


if __name__ == '__main__':
    main()

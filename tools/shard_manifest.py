from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--num-shards', type=int, required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.num_shards < 1:
        raise ValueError('num-shards must be >= 1')
    shards = [[] for _ in range(args.num_shards)]
    for line in args.input.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sid = str(row['sample_id'])
        digest = hashlib.sha256(f'{args.seed}\0{sid}'.encode()).digest()
        index = int.from_bytes(digest[:8], 'big') % args.num_shards
        shards[index].append(row)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {'input': str(args.input), 'num_shards': args.num_shards, 'shards': []}
    for index, rows in enumerate(shards):
        rows.sort(key=lambda row: str(row['sample_id']))
        path = args.output_dir / f'shard_{index:02d}.jsonl'
        with path.open('w', encoding='utf-8') as handle:
            for ordinal, row in enumerate(rows, 1):
                row = dict(row)
                row['ordinal'] = ordinal
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
        report['shards'].append({'index': index, 'rows': len(rows), 'path': str(path)})
    (args.output_dir / 'shards.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

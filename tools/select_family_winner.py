from __future__ import annotations

import argparse
import json
from pathlib import Path


def nested(payload: dict, path: str):
    value = payload
    for key in path.split('.'):
        value = value[key]
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--family-lock', type=Path, required=True)
    parser.add_argument('--artifacts-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    lock = json.loads(args.family_lock.read_text(encoding='utf-8'))
    metric = str(lock.get('selection_metric', 'best_validation_total'))
    mode = str(lock.get('selection_mode', 'min'))
    rows = []
    train_hashes, dev_hashes = set(), set()
    for variant in lock['variants']:
        meta = args.artifacts_root / variant / f'{variant}.json'
        if not meta.is_file():
            raise FileNotFoundError(meta)
        payload = json.loads(meta.read_text(encoding='utf-8'))
        train_hashes.add(payload.get('train_manifest_sha256'))
        dev_hashes.add(payload.get('eval_manifest_sha256'))
        if metric == 'validation.total':
            score = float(payload['best_validation_total'])
        else:
            score = float(nested(payload, metric))
        rows.append({'variant': variant, 'score': score, 'metadata': str(meta)})
    if train_hashes != {lock['pilot_train_sha256']}:
        raise ValueError(f'Pilot variants did not share locked train manifest: {train_hashes}')
    if dev_hashes != {lock['dev_sha256']}:
        raise ValueError(f'Pilot variants did not share locked dev manifest: {dev_hashes}')
    reverse = mode == 'max'
    rows.sort(key=lambda row: (row['score'], row['variant']), reverse=reverse)
    winner = rows[0]
    report = {
        'family': lock['family'],
        'selection_metric': metric,
        'selection_mode': mode,
        'pilot_train_sha256': lock['pilot_train_sha256'],
        'dev_sha256': lock['dev_sha256'],
        'ranking': rows,
        'winner': winner['variant'],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

"""Audit archived Visibility scores and Content timings on the paper website split."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median, quantiles
import sys


def read_scores(path):
    raw = path.read_bytes()
    text = raw.decode('utf-8-sig')
    rows = [json.loads(line) for line in text.splitlines() if line.strip()] if path.suffix == '.jsonl' else json.loads(text)
    by_sample = {row['sample'].split('_', 1)[0]: row for row in rows}
    if len(by_sample) != len(rows):
        raise ValueError(f'Duplicate sample IDs: {path}')
    return by_sample, sha256(raw).hexdigest()


def timing(repo, manifest, cohort, test):
    path = repo / 'artifacts/combined_changes/geometry_reuse_500.jsonl'
    rows, checksum = read_scores(path)
    if rows.keys() != cohort.keys() or any(row['sample'] != manifest[key]['sample'] for key, row in rows.items()):
        raise ValueError('Timing snapshot does not match the benchmark cohort')

    def summary(ids):
        selected = [rows[k] for k in ids]
        stats = {}
        for mode in ('baseline', 'reuse'):
            seconds = [r[f'{mode}_seconds'] for r in selected]
            stats[mode] = {'mean': mean(seconds), 'median': median(seconds),
                           'p95': quantiles(seconds, n=100, method='inclusive')[94],
                           'predictions': sum(r[f'{mode}_predictions'] for r in selected)}
        stats['pairs'] = len(selected)
        stats['geometry_equal'] = sum(r['geometry_equal'] for r in selected)
        stats['content_difference_samples'] = [r['sample'] for r in selected
                                               if r['lost'] or r['added'] or r['changed']]
        return stats

    return {'source_sha256': checksum, 'all': summary(cohort), 'shared_test': summary(test)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    from evaluate import evaluate, load, split_ids, summarize

    splits = args.repo / 'splits'
    manifest = load(splits / 'pairs.json')['pairs']
    cohort, test = (split_ids(splits, name, 'visibility', None) for name in ('all', 'test'))
    sources = {
        'Baseline': 'visibility_baseline/scores.jsonl',
        'Image V2': 'visibility_image_v2/scores_strict.json',
        'Regions': 'visibility_research_v3/scores.json',
    }
    snapshots, checksums, targets = {}, {}, None
    for name, relative in sources.items():
        rows, checksums[relative] = read_scores(args.repo / 'artifacts' / relative)
        if rows.keys() != cohort.keys():
            raise ValueError(f'Snapshot does not cover the shared cohort: {name}')
        if any(row['sample'] != manifest[key]['sample'] for key, row in rows.items()):
            raise ValueError(f'Snapshot identity differs from manifest: {name}')
        boxes = {key: [{'bbox': target['xyxy']} for target in row['targets']] for key, row in rows.items()}
        if targets is None:
            targets = boxes
        elif boxes != targets:
            raise ValueError(f'Ground truth differs between Visibility variants: {name}')
        snapshots[name] = rows

    old_dev = {name: {key for key, row in snapshots[name].items() if row['split'] == 'dev'}
               for name in ('Image V2', 'Regions')}
    if not all(ids and all(row['split'] in ('dev', 'check') for row in snapshots[name].values())
               for name, ids in old_dev.items()):
        raise ValueError('Missing split labels in one of the original selection snapshots')
    exposed_websites = {manifest[key]['website'] for ids in old_dev.values() for key in ids}
    common_test = {key: count for key, count in test.items() if manifest[key]['website'] not in exposed_websites}
    if not common_test:
        raise ValueError('No common test cases after excluding original selection websites')
    rejected = {key for key in test if key not in common_test}
    exposed = {'old_dev_pairs_by_variant': {name: len(ids) for name, ids in old_dev.items()},
               'old_dev_websites': sorted(exposed_websites),
               'shared_test_pairs_excluded': len(rejected),
               'shared_test_websites_excluded': len({manifest[k]['website'] for k in rejected}),
               'shared_test_regions_excluded': sum(len(targets[k]) for k in rejected),
               'common_test_ids': sorted(common_test)}
    runs = {}
    for name, rows in snapshots.items():
        predictions = {key: [{'boxes': [candidate['bbox']]} for candidate in row['candidates']]
                       for key, row in rows.items()}
        full = evaluate(cohort, predictions, targets, .30, .50)
        for sample, metric in full.items():
            archived = rows[sample]
            if (metric['covered'], metric['matched']) != (len(archived['covered']), len(archived['matches'])):
                raise ValueError(f'Unified evaluator differs from archived Visibility score: {name}/{sample}')
        runs[name] = {label: summarize({key: full[key] for key in ids}) for label, ids in
                      (('all', cohort), ('shared_test', test), ('common_test', common_test))}

    content, content_test = (split_ids(splits, name, 'content', None) for name in ('all', 'test'))
    result = {'source_sha256': checksums, 'manifest_sha256': sha256((splits / 'pairs.json').read_bytes()).hexdigest(),
              'thresholds': {'iou': .30, 'ccr': .50}, 'exposure': exposed, 'runs': runs,
              'content_timing': timing(args.repo, manifest, content, content_test)}
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

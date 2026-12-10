"""Compare cached-input Content predictions with and without Geometry pair reuse."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import platform
from statistics import mean, median, quantiles
import sys
from time import perf_counter_ns
from unittest.mock import patch


def initialize(root, comparator):
    sys.path[:0] = [str(comparator.parent), str(root), str(root / 'output_dataset1')]


def measure(compare, paths, reuse):
    stages = {}

    def clock(module, name, label):
        fn = getattr(module, name)

        def timed(*args, **kwargs):
            start = perf_counter_ns()
            value = fn(*args, **kwargs)
            if label in stages:
                raise ValueError(f'{label} was called more than once')
            stages[label] = (perf_counter_ns() - start) / 1e6
            return value

        return patch.object(module, name, timed)

    with ExitStack() as stack:
        for module, name, label in (
            (compare.geometry, 'infer_detections', 'geometry_inference_ms'),
            (compare.content, 'infer', 'content_inference_ms'),
            (compare, 'select_predictions', 'content_selection_ms'),
            (compare, 'build_prediction_groups', 'geometry_grouping_ms'),
        ):
            stack.enter_context(clock(module, name, label))
        start = perf_counter_ns()
        result = compare.compare(*paths, reuse_geometry=reuse)
        total = (perf_counter_ns() - start) / 1e6
    stages['other_cached_pipeline_ms'] = total - sum(stages.values())
    stages['cached_pipeline_ms'] = total
    return result, stages


def evaluate_sample(job):
    from evaluate import load, score, validate_box
    from tools.evaluate_geometry_ablation import verified

    root, sample, sample_spec = job
    compare = import_module('compare_changes')
    paths, images = [], []
    for detection, image in (('baseline', 'baseline.png'), ('inject', 'inject.png')):
        folder = root / 'output_dataset1' / f'{detection}_detection_first500' / detection
        stem = sample_spec['sample']
        receipt = load(folder / 'receipts' / f'{stem}.json')
        paths.append(folder / 'json' / f'{stem}_full_hierarchy.json')
        images.append(root / sample_spec['dataset'] / stem / image)
        verified(paths[-1], receipt['output_sha256'])
        verified(images[-1], receipt['image_sha256'])

    modes = {}
    # Reverse the order on alternating samples to limit cache-order effects.
    order = (False, True) if int(sample) % 2 == 0 else (True, False)
    for reuse in order:
        modes[reuse] = measure(compare, (*paths, *images), reuse)
    label = load(root / 'thesis-dataset-main' / 'groundtruth' / f'{sample}.json')
    if int(label['pair_id']) != int(sample):
        raise ValueError(f'Wrong ground truth for {sample}')
    ids, targets = [], []
    for index, box in enumerate(label['bboxes']):
        if 'content' in box['type']:
            x, y, w, h = (box[k] for k in ('x', 'y', 'w', 'h'))
            ids.append(index)
            target = [x, y, x + w, y + h]
            validate_box(target)
            targets.append({'bbox': target})
    if len(targets) != sample_spec['cohorts']['content']:
        raise ValueError(f'Ground truth does not match the frozen split for {sample}')

    output = {'sample': sample, 'geometry_equal': modes[False][0]['geometry'] == modes[True][0]['geometry']}
    for reuse, name in ((False, 'separate'), (True, 'reuse')):
        result, stages = modes[reuse]
        content = result['content']
        singles = content['predictions']
        groups = content['groups']
        envelopes = [[r['envelope']] for r in singles + groups]
        for (envelope,) in envelopes:
            validate_box(envelope)
        metric = score(envelopes, targets, .30, .50)
        covered = sorted({ids[link['region']] for link in metric.pop('links')})
        metric.pop('matches')
        output[name] = {'metrics': metric, 'covered_gt_indices': covered, 'timings_ms': stages,
                        'singleton_predictions': len(singles), 'groups': len(groups)}
    return output


def summarize_rows(rows):
    from evaluate import summarize

    final = {}
    for mode in ('separate', 'reuse'):
        times = [r[mode]['timings_ms'] for r in rows]
        summary = {}
        for stage in times[0]:
            values = [row[stage] for row in times]
            summary[stage] = {'mean': mean(values), 'median': median(values),
                              'p95': quantiles(values, n=100, method='inclusive')[94]}
        final[mode] = {'metrics': summarize({r['sample']: r[mode]['metrics'] for r in rows}),
                       'timing_ms_per_pair': summary,
                       'singleton_predictions': sum(r[mode]['singleton_predictions'] for r in rows),
                       'groups': sum(r[mode]['groups'] for r in rows)}
    final['coverage_changed_samples'] = [r['sample'] for r in rows if
                                         r['separate']['covered_gt_indices'] != r['reuse']['covered_gt_indices']]
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--comparator', type=Path, help='Optional read-only snapshot of the comparison module')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.repo.resolve()
    comparator = (args.comparator or root / 'output_dataset1' / 'compare_changes.py').resolve()
    if comparator.name != 'compare_changes.py':
        parser.error('--comparator must point to a compare_changes.py module')
    initialize(root, comparator)
    from evaluate import load, split_ids

    manifest = load(root / 'splits' / 'pairs.json')['pairs']
    splits = {split: split_ids(root / 'splits', split, 'content', None) for split in ('all', 'test')}
    jobs = ((root, sample, manifest[sample]) for sample in splits['all'])
    detail = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(root, comparator)) as pool:
        for i, row in enumerate(pool.map(evaluate_sample, jobs), 1):
            detail.append(row)
            if i % 25 == 0 or i == len(splits['all']):
                print(f'{i}/{len(splits["all"])} pairs scored', flush=True)
    if not all(row['geometry_equal'] for row in detail):
        raise ValueError('The Geometry output changed between the two Content configurations')
    inputs = {'compare_changes.py': comparator}
    for path in ('geometry/pipeline.py', 'shared/matching.py', 'content/pipeline.py',
                 'content/hierarchy_text.py', 'content/scripts/evaluate_text_pairs.py'):
        inputs[path] = root / 'output_dataset1' / path
    result = {'scope': 'Content scores and timings with original post-detection input files',
              'code_sha256_lf': {name: sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                                 for name, path in inputs.items()},
              'python': platform.python_version(), 'processor': platform.processor(),
              'logical_cpus': os.cpu_count(), 'workers': args.workers,
              'packages': {p: metadata.version(p) for p in ('numpy', 'scipy', 'Pillow')},
              'thresholds': {'iou': .30, 'ccr': .50},
              'summary': {name: summarize_rows([r for r in detail if r['sample'] in ids])
                          for name, ids in splits.items()},
              'per_sample': detail}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

"""Measure initial and repeated assignment solves in cached Geometry inference."""

import argparse
import importlib.metadata
from io import BytesIO
import json
import os
from pathlib import Path
import platform
from statistics import mean, median, quantiles
import sys
from time import perf_counter_ns
from unittest.mock import patch


def load_input(root, row, normalized, verified, image):
    paths, detections, images = {}, {}, {}
    for side in ('before', 'after'):
        det, img = row['inputs'][f'{side}_detection'], row['inputs'][f'{side}_image']
        path = root / det['path']
        detections[side] = normalized(json.loads(verified(path, det['sha256'])), path)
        paths[side] = root / img['path']
        with image.open(BytesIO(verified(paths[side], img['sha256']))) as decoded:
            images[side] = decoded.convert('RGB')
    return paths, (detections['before'], detections['after']), (images['before'], images['after'])


def measure(sample, paths, boxes, images, cfg, matching, pipeline):
    native = matching.linear_sum_assignment
    timings = []

    def timed_solver(matrix):
        start = perf_counter_ns()
        solution = native(matrix)
        timings.append((matrix.shape[0], perf_counter_ns() - start))
        return solution

    with patch.object(matching, 'linear_sum_assignment', timed_solver):
        start = perf_counter_ns()
        result = pipeline.infer_detections(sample, *boxes, paths, cfg, images=images)
        elapsed = perf_counter_ns() - start
    records = result['matched_pairs'] + result['uncertain_pairs']
    gaps = sum('cost_gap_ban' in record['evidence'] for record in records)
    if (timings and len(timings) != gaps + 1) or (not timings and gaps):
        raise ValueError(f'Solver calls do not match the number of stability gaps for {sample}')
    if sum(ns for _, ns in timings) > elapsed:
        raise ValueError(f'Solver timing exceeds wall time for {sample}')
    size, initial = timings[0] if timings else (0, 0)
    return {'sample': sample, 'size': size, 'gaps': gaps, 'initial_ms': initial / 1e6,
            'resolves_ms': sum(ns for _, ns in timings[1:]) / 1e6, 'inference_ms': elapsed / 1e6}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--replay-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path[:0] = [str(repo), str(repo / 'output_dataset1')]
    from PIL import Image
    from evaluate import load, split_ids
    from geometry import pipeline
    from shared import matching
    from tools.evaluate_geometry_ablation import verified

    meta = load(args.replay_dir / 'meta.json')
    for path, digest in meta['code_sha256'].items():
        verified(repo / 'output_dataset1' / path, digest, normalize_newlines=True)
    samples = split_ids(repo / 'splits', 'test', 'geometry', 'geometry_first')
    rows = []
    for sample in samples:
        row = load(args.replay_dir / 'per_sample' / f'{sample}.json')
        paths, boxes, images = load_input(repo, row, matching.normalize_hierarchy, verified, Image)
        if not rows:
            measure(sample, paths, boxes, images, meta['matching_config'], matching, pipeline)
        rows.append(measure(sample, paths, boxes, images, meta['matching_config'], matching, pipeline))
        if len(rows) % 20 == 0 or len(rows) == len(samples):
            print(f'{len(rows)}/{len(samples)} pairs measured', flush=True)

    stats = {}
    for field in ('size', 'gaps', 'initial_ms', 'resolves_ms', 'inference_ms'):
        values = [row[field] for row in rows]
        stats[field] = {'mean': mean(values), 'median': median(values),
                        'p95': quantiles(values, n=100, method='inclusive')[94], 'total': sum(values)}
    stats['resolve_fraction_of_inference'] = stats['resolves_ms']['total'] / stats['inference_ms']['total']
    result = {
        'scope': 'Geometry first-cohort test, cached inputs after decoding; resolves count only SciPy solver calls',
        'pairs': len(rows), 'python': platform.python_version(), 'os': platform.system(),
        'processor': platform.processor(), 'logical_cpus': os.cpu_count(), 'workers': 1,
        'thread_env': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
        'packages': {p: importlib.metadata.version(p) for p in ('scipy', 'numpy', 'Pillow')},
        'code_sha256': meta['code_sha256'], 'summary': stats, 'per_sample': rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

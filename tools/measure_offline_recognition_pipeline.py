"""Profile the original recognition pipeline with verified archived OCR responses."""

import argparse
from contextlib import ExitStack
import gzip
from importlib import import_module
import json
from pathlib import Path
from statistics import mean, median, quantiles
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from evaluate_content_geometry_reuse import initialize, measure


def time_image(upstream, model, image, name, destination, raw):
    times = {}

    def record(method, key):
        fn = getattr(upstream, method)

        def timed(*args, **kwargs):
            start = perf_counter_ns()
            value = fn(*args, **kwargs)
            times[key] = (perf_counter_ns() - start) / 1e6
            return value

        return patch.object(upstream, method, timed)

    start = perf_counter_ns()
    response = json.loads(gzip.decompress(raw))
    times['ocr_cache_decode_ms'] = (perf_counter_ns() - start) / 1e6
    if len(response.get('responses', [])) != 1 or response['responses'][0].get('error'):
        raise ValueError(f'Invalid OCR response for {name}')
    with ExitStack() as stack:
        stack.enter_context(patch.object(upstream.requests, 'post', return_value=SimpleNamespace(
            status_code=200, json=lambda: response)))
        stack.enter_context(patch.object(upstream, 'visualize_and_save', return_value=None))
        for method, key in (('extract_paragraphs_from_response', 'ocr_parse_ms'),
                            ('predict_and_filter_yolo', 'yolo_ms'), ('detect_ui_elements', 'opencv_ms'),
                            ('apply_wbf_deduplication', 'wbf_ms')):
            stack.enter_context(record(method, key))
        start = perf_counter_ns()
        upstream.process_image(str(image), name, model, 'cpu', '', str(destination), str(destination.with_suffix('.png')))
        pipeline_ms = (perf_counter_ns() - start) / 1e6
    if len(times) != 5 or not destination.is_file():
        raise ValueError(f'Failure to reproduce all recognition stages for {name}')
    times['recognition_other_ms'] = pipeline_ms - sum(v for k, v in times.items() if k != 'ocr_cache_decode_ms')
    times['recognition_ms'] = pipeline_ms + times['ocr_cache_decode_ms']
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--replay-dir', type=Path, required=True)
    parser.add_argument('--comparator', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.repo.resolve()
    comparator = (args.comparator or root / 'output_dataset1' / 'compare_changes.py').resolve()
    if comparator.name != 'compare_changes.py':
        parser.error('--comparator must point to compare_changes.py')
    initialize(root, comparator)
    from content.hierarchy_text import normalize_hierarchy_text
    from evaluate import load, split_ids
    from shared.matching import normalize_hierarchy
    from tools.evaluate_geometry_ablation import verified

    upstream_root = root / 'OCR + Yolo26'
    sys.path.insert(0, str(upstream_root))
    import cv2
    import torch
    import ultralytics
    import run_dataset1_combine_pipeline as upstream

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    compare = import_module('compare_changes')
    inputs = load(root / 'output_dataset1/baseline_detection_first500/config.json')
    model_path = upstream_root / 'yolo/models/yl26best.pt'
    verified(model_path, inputs['model_sha256'])
    for name in ('run_dataset1_combine_pipeline.py', 'yolo/test_yolo_inference.py', 'cv/contour_ui_detector.py',
                 'eval_groundtruth/01_deduplicate.py'):
        verified(upstream_root / name, inputs['code_hashes'][name.replace('/', '\\')], normalize_newlines=True)
    model = ultralytics.YOLO(str(model_path))
    ids = split_ids(root / 'splits', 'test', 'geometry', 'geometry_first')
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        for side in ('before', 'after'):
            (Path(work) / side).mkdir()
        for sample in ids:
            archive = load(args.replay_dir / 'per_sample' / f'{sample}.json')['inputs']
            timings, detections, images = [], [], []
            for side in ('before', 'after'):
                det, img = archive[f'{side}_detection'], archive[f'{side}_image']
                detection, image = root / det['path'], root / img['path']
                expected = json.loads(verified(detection, det['sha256']))
                verified(image, img['sha256'])
                name = detection.stem.removesuffix('_full_hierarchy')
                receipt = load(detection.parent.parent / 'receipts' / f'{name}.json')
                if (receipt['image_sha256'], receipt['output_sha256']) != (img['sha256'], det['sha256']):
                    raise ValueError(f'Archived OCR receipt disagrees for {sample} {side}')
                raw = verified(detection.parent.parent / 'ocr_raw' / f'{name}.json.gz', receipt['ocr_raw_sha256'])
                destination = Path(work) / side / detection.name
                if not rows:
                    time_image(upstream, model, image, name, Path(work) / 'warmup.json', raw)
                timings.append(time_image(upstream, model, image, name, destination, raw))
                reproduced = load(destination)
                if normalize_hierarchy(reproduced, detection) != normalize_hierarchy(expected, detection):
                    raise ValueError(f'Replayed recognition changed normalized boxes for {sample} {side}')
                if normalize_hierarchy_text(reproduced, detection) != normalize_hierarchy_text(expected, detection):
                    raise ValueError(f'Replayed recognition changed normalized OCR for {sample} {side}')
                detections.append(destination)
                images.append(image)

            _, downstream = measure(compare, (*detections, *images), True)
            row = {key: sum(t[key] for t in timings) for key in timings[0]}
            row.update(downstream)
            row['offline_pipeline_ms'] = row['recognition_ms'] + row['cached_pipeline_ms']
            rows.append({'sample': sample, **row})
            print(f'{len(rows)}/{len(ids)} pairs', flush=True)

    stats = {}
    for stage in rows[0]:
        if stage == 'sample':
            continue
        values = [row[stage] for row in rows]
        stats[stage] = {'mean': mean(values), 'median': median(values),
                        'p95': quantiles(values, n=100, method='inclusive')[94]}
    result = {'scope': 'Geometry first test; offline OCR responses; CPU recognition then Content reuse',
              'pairs': len(rows), 'model_sha256': inputs['model_sha256'], 'workers': 1,
              'torch_threads': args.threads, 'opencv_threads': 1,
              'packages': {'torch': torch.__version__, 'ultralytics': ultralytics.__version__, 'opencv': cv2.__version__},
              'summary_ms_per_pair': stats, 'per_sample': rows}
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

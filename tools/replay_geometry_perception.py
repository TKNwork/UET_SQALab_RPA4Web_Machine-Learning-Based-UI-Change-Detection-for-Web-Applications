"""Regenerate Geometry detections offline with saved OCR responses and the YOLO checkpoint."""

import argparse
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from evaluate_geometry_ablation import initialize, verified


STAGES = {'full': .85, 'no_wbf': None, 'yolo': .85, 'yolo_ocr': .85,
          'wbf_0.70': .70, 'wbf_0.80': .80, 'wbf_0.90': .90}


def replay_image(upstream, model, image, name, ocr_response, temporary, stages):
    fuse = upstream.apply_wbf_deduplication
    yolo = upstream.predict_and_filter_yolo(model, str(image), device='cpu', size_thresholds=upstream.SIZE_THRESHOLDS)
    cv = upstream.detect_ui_elements(str(image), min_rect_conf=.90, min_divider_conf=.85)
    raw = None

    def capture(elements, **kwargs):
        nonlocal raw
        raw = deepcopy(elements)
        return elements

    outputs = {}
    for source in ('full', 'yolo', 'yolo_ocr'):
        if source not in stages:
            continue
        response = {'responses': [{}]} if source == 'yolo' else ocr_response
        contour = cv if source == 'full' else {'detections': []}
        destination = temporary / f'{source}.json'
        with (patch.object(upstream.requests, 'post', return_value=SimpleNamespace(status_code=200, json=lambda: response)),
              patch.multiple(upstream, apply_wbf_deduplication=capture,
                             predict_and_filter_yolo=lambda *a, **kw: deepcopy(yolo),
                             detect_ui_elements=lambda *a, **kw: deepcopy(contour),
                             visualize_and_save=lambda *a, **kw: None)):
            upstream.process_image(str(image), name, model, 'cpu', '', str(destination), str(temporary / 'unused.png'))
        if source == 'full':
            for variant in stages:
                if variant not in ('yolo', 'yolo_ocr'):
                    threshold = STAGES[variant]
                    outputs[variant] = {'elements': raw if threshold is None else fuse(raw, iou_thresh=threshold)}
        else:
            outputs[source] = {'elements': fuse(raw, iou_thresh=STAGES[source])}
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--replay', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--sample', action='append', help='Limit the run to specific Geometry IDs')
    parser.add_argument('--split', choices=('dev', 'test'), help='Limit the run to one website split')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    repo = args.repo.resolve()
    initialize(repo)
    from evaluate import load, split_ids
    from shared.matching import normalize_hierarchy

    upstream_root = repo / 'OCR + Yolo26'
    sys.path[:0] = [str(upstream_root), str(repo / 'Ultralytics')]
    import run_dataset1_combine_pipeline as upstream
    import cv2
    import torch
    from ultralytics import YOLO

    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    spec = load(repo / 'output_dataset1/baseline_detection_first500/config.json')
    model_path = upstream_root / 'yolo/models/yl26best.pt'
    verified(model_path, spec['model_sha256'])
    names = ('run_dataset1_combine_pipeline.py', 'yolo/test_yolo_inference.py', 'cv/contour_ui_detector.py',
             'eval_groundtruth/01_deduplicate.py')
    for name in names:
        verified(upstream_root / name, spec['code_hashes'][name.replace('/', '\\')], normalize_newlines=True)
    model = YOLO(str(model_path))
    split_of = {i: split for split in ('dev', 'test')
                for i in split_ids(repo / 'splits', split, 'geometry', 'geometry_first')}
    cases = args.sample or [case for case, split in split_of.items() if args.split in (None, split)]
    if not cases or any(case not in split_of or args.split not in (None, split_of[case]) for case in cases):
        parser.error('Every sample must be part of the requested Geometry split')
    args.output.mkdir(parents=True, exist_ok=True)
    print(f'Torch {torch.__version__}; YOLO from {upstream.__file__}; {len(cases)} cases', flush=True)
    with TemporaryDirectory(dir=args.output) as work:
        for index, case in enumerate(cases, 1):
            destination = args.output / f'{case}.json'
            if destination.exists():
                raise FileExistsError(f'Use a new output directory or restrict --sample: {destination}')
            archive = load(args.replay / 'per_sample' / f'{case}.json')['inputs']
            stages = tuple(name for name in STAGES if split_of[case] == 'dev' or not name.startswith('wbf_'))
            output = {'id': case, 'split': split_of[case], 'stages': {name: {} for name in stages}, 'inputs': {}}
            for side in ('before', 'after'):
                det, img = archive[f'{side}_detection'], archive[f'{side}_image']
                det_path, image_path = repo / det['path'], repo / img['path']
                expected = json.loads(verified(det_path, det['sha256']))
                verified(image_path, img['sha256'])
                name = det_path.stem.removesuffix('_full_hierarchy')
                receipt = load(det_path.parent.parent / 'receipts' / f'{name}.json')
                if receipt['image_sha256'] != img['sha256'] or receipt['output_sha256'] != det['sha256']:
                    raise ValueError(f'OCR receipt does not match the replay for {case} {side}')
                ocr_path = det_path.parent.parent / 'ocr_raw' / f'{name}.json.gz'
                ocr_raw = verified(ocr_path, receipt['ocr_raw_sha256'])
                response = json.loads(gzip.decompress(ocr_raw))
                if len(response.get('responses', [])) != 1 or response['responses'][0].get('error'):
                    raise ValueError(f'Invalid OCR response for {case} {side}')
                results = replay_image(upstream, model, image_path, name, response, Path(work), stages)
                for key, value in results.items():
                    output['stages'][key][side] = value
                output['inputs'][side] = {'sha256': {k: v for k, v in receipt.items() if k.endswith('_sha256')},
                                          'full_matches_cache': normalize_hierarchy(expected, det_path) ==
                                          normalize_hierarchy(results['full'], det_path)}
            output['model_sha256'] = spec['model_sha256']
            output['torch_version'] = torch.__version__
            encoded = json.dumps(output, ensure_ascii=False, separators=(',', ':'))
            temporary = destination.with_suffix('.tmp')
            temporary.write_text(encoded, encoding='utf-8')
            temporary.replace(destination)
            print(f'{index}/{len(cases)} {case}: cached input equality '
                  + ', '.join(f'{k}={v["full_matches_cache"]}' for k, v in output['inputs'].items()), flush=True)


if __name__ == '__main__':
    main()

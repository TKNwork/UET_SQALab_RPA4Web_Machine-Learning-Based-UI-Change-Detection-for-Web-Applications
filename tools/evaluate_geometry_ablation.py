"""Ablate the Geometry matcher and sweep change thresholds on a verified detection cache."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
from hashlib import sha256
from importlib import import_module
from io import BytesIO
from itertools import product
import json
from math import hypot
from pathlib import Path
import sys
from unittest.mock import patch


ABLATIONS = ('full', 'no_ocr_lock_shift', 'no_container', 'no_anchor', 'no_duplicate', 'no_region_group')
BASE_CLASSIFIER = ('px', 8, .15)
CLASSIFIERS = tuple(product(('px',), (2, 4, 8, 16), (.05, .10, .15, .25))) + tuple(
    product(('diagonal',), (.00125, .0025, .005, .010), (.05, .10, .15, .25)))
TEXT_THRESHOLDS = (.30, .45, .60)
NEAR_ANCHOR_THRESHOLDS = (.85, .92, .97)
PERCEPTION_MODES = ('full', 'no_wbf', 'yolo', 'yolo_ocr')
WBF_THRESHOLDS = (.70, .80, .85, .90)


def verified(path, expected, *, normalize_newlines=False):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        if not normalize_newlines or sha256(raw.replace(b'\r\n', b'\n')).hexdigest() != expected:
            raise ValueError(f'Input no longer matches the archived run: {path}')
    return raw


def initialize(repo):
    sys.path[:0] = [str(repo), str(repo / 'output_dataset1')]


def infer(pipeline, case, detections, paths, images, config, mode):
    # The direct OCR lock and shift prior can be removed while leaving the OCR
    # seed pairs available to the container feature, which depends on them.
    changes = nullcontext()
    ablation = mode if mode in ('no_anchor', 'no_duplicate') else 'full'
    if mode == 'no_container':
        changes = patch.object(pipeline, 'match_containers', return_value=[])
    elif mode == 'no_ocr_lock_shift':
        build_anchors = pipeline.build_ocr_anchors
        match_containers = pipeline.match_containers
        seeds = {}

        def without_lock_and_shift(*args):
            seeds.update(build_anchors(*args))
            return dict(seeds, locked=[], local_samples=[], anchor_shift=None)

        def with_seeded_containers(before, after, _anchors, cfg):
            return match_containers(before, after, seeds, cfg)

        changes = patch.multiple(pipeline, build_ocr_anchors=without_lock_and_shift,
                                 match_containers=with_seeded_containers)
    with changes:
        return pipeline.infer_detections(case, *detections, paths, config, ablation, images=images)


def classifier_name(rule):
    return f'{rule[0]}:{rule[1]}:{rule[2]}'


def run_case(job):
    from evaluate import load, score
    from geometry import pipeline
    from geometry.prediction_groups import build_prediction_groups
    from PIL import Image
    from shared.matching import normalize_hierarchy
    from shared.regions import enclosure
    from tools.export_paper_evaluation import export

    repo, replay, case, split, meta, selected, perception = job
    cache = replay / 'per_sample'
    stored = load(cache / f'{case}.json')
    _, expected_boxes, gt = next(export('geometry', cache, [case]))
    data, paths = {}, {}
    for key, entry in stored['inputs'].items():
        paths[key] = repo / entry['path']
        data[key] = verified(paths[key], entry['sha256'])
    elements, images, image_paths = [], [], {}
    for side in ('before', 'after'):
        det, img = f'{side}_detection', f'{side}_image'
        elements.append(normalize_hierarchy(json.loads(data[det]), paths[det]))
        with Image.open(BytesIO(data[img])) as image:
            images.append(image.convert('RGB'))
        image_paths[side] = paths[img]
    config = meta['matching_config']
    size = images[0].size

    def evaluate(result, *, rule=BASE_CLASSIFIER, grouped=True, check_reference=False):
        matches = result['matched_pairs']
        unit, motion, resize = rule
        if unit == 'diagonal':
            motion *= hypot(*size)
        changed = [m for m in matches if max(m['delta']['center_shift'], m['delta']['max_edge_shift']) > motion
                   or max(abs(m['delta']['relative_dw']), abs(m['delta']['relative_dh'])) > resize]
        supports = [[enclosure([m['before_bbox'], m['after_bbox']])] for m in changed]
        if grouped:
            groups = build_prediction_groups(changed, matches, size, meta['group_config'])
            supports.extend(g['member_regions'] for g in groups['groups'])
        if check_reference and supports != expected_boxes:
            raise ValueError(f'Full prediction supports differ from archived run for {case}')
        metric = score(supports, gt, meta['thresholds']['iou'], meta['thresholds']['ccr'])
        if check_reference and metric['covered'] != stored['union_support']['covered']:
            raise ValueError(f'Full coverage differs from archived run for {case}')
        return {k: metric[k] for k in ('regions', 'predictions', 'covered', 'matched')} | {
            'accepted_pairs': len(matches), 'uncertain_pairs': len(result['uncertain_pairs']),
            'anchors_locked': result['summary']['ocr_anchors_locked'],
            'anchor_candidates': result['summary']['ocr_anchors_candidate'],
            'container_candidates': result['summary']['container_candidates'],
        }

    def predict(mode='full', detections=elements, **overrides):
        return infer(pipeline, case, detections, image_paths, images, config | overrides, mode)

    full = predict()
    full_metrics = evaluate(full, check_reference=True)
    rows = {'full': full_metrics, 'no_region_group': evaluate(full, grouped=False)}
    for mode in ABLATIONS[1:-1]:
        rows[mode] = evaluate(predict(mode))
    if split == 'dev':
        rows.update({f'change:{classifier_name(rule)}': evaluate(full, rule=rule) for rule in CLASSIFIERS})
        for value in TEXT_THRESHOLDS:
            rows[f'text_conflict:{value}'] = (full_metrics if value == config['ocr_conflict_sim'] else
                                               evaluate(predict(ocr_conflict_sim=value)))
        for value in NEAR_ANCHOR_THRESHOLDS:
            rows[f'near_anchor:{value}'] = (full_metrics if value == config['anchor_min_text_sim'] else
                                            evaluate(predict(anchor_min_text_sim=value)))
    else:
        for unit in ('px', 'diagonal'):
            rule = selected[unit]
            rows[f'change:{classifier_name(rule)}'] = evaluate(full, rule=rule)
        value = selected['conflict']
        rows[f'text_conflict:{value}'] = (full_metrics if value == config['ocr_conflict_sim'] else
                                         evaluate(predict(ocr_conflict_sim=value)))
    if perception:
        rerun = load(perception / f'{case}.json')
        if (rerun['id'], rerun['split']) != (case, split):
            raise ValueError(f'Wrong perception case or split in {case}.json')
        for side in ('before', 'after'):
            hashes = rerun['inputs'][side]['sha256']
            if (hashes['image_sha256'] != stored['inputs'][f'{side}_image']['sha256'] or
                    hashes['output_sha256'] != stored['inputs'][f'{side}_detection']['sha256']):
                raise ValueError(f'Perception run uses different inputs for {case} {side}')
        stages = rerun['stages']
        limits = WBF_THRESHOLDS if split == 'dev' else (selected['wbf'],)
        for limit in limits:
            if limit == .85:
                continue
            name = f'wbf_{limit:.2f}'
            if name not in stages:
                upstream = str(repo / 'OCR + Yolo26')
                if upstream not in sys.path:
                    sys.path.insert(0, upstream)
                fuse = import_module('eval_groundtruth.01_deduplicate').apply_wbf_deduplication
                stages[name] = {side: {'elements': fuse(stage['elements'], iou_thresh=limit)}
                                for side, stage in stages['no_wbf'].items()}
        modes = (*PERCEPTION_MODES, *(f'wbf_{limit:.2f}' for limit in limits if limit != .85))
        for name in modes:
            pair = [normalize_hierarchy(stages[name][side], paths[f'{side}_detection'])
                    for side in ('before', 'after')]
            metrics = full_metrics if name == 'full' and pair == elements else evaluate(predict(detections=pair))
            rows[f'perception:{name}'] = metrics
    return [dict(split=split, sample_id=case, variant=name, **metrics) for name, metrics in rows.items()]


def aggregate(rows):
    from evaluate import summarize

    variants = {}
    for row in rows:
        variants.setdefault(row['variant'], {})[row['sample_id']] = dict(row, events=None, events_covered=None)
    return {name: summarize(samples) | {
        key: sum(row[key] for row in samples.values()) for key in
        ('accepted_pairs', 'uncertain_pairs', 'anchors_locked', 'anchor_candidates', 'container_candidates')}
        for name, samples in variants.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--replay', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--perception', type=Path, help='Per-pair outputs of replay_geometry_perception.py')
    args = parser.parse_args()
    repo, replay = args.repo.resolve(), args.replay.resolve()
    initialize(repo)
    from evaluate import load, split_ids

    meta = load(replay / 'meta.json')
    if (meta['classifier'], meta['mode'], meta['thresholds']) != ('edges8', 'union_support', {'iou': .30, 'ccr': .50}):
        raise ValueError('The archived run must use edges8, union support, IoU 0.30 and CCR 0.50')
    for relative, digest in meta['code_sha256'].items():
        verified(repo / 'output_dataset1' / relative, digest, normalize_newlines=True)

    def collect(split, selected, executor):
        ids = split_ids(repo / 'splits', split, 'geometry', 'geometry_first')
        jobs = ((repo, replay, case, split, meta, selected, args.perception) for case in ids)
        rows = []
        for index, batch in enumerate(executor.map(run_case, jobs), 1):
            rows.extend(batch)
            if index % 10 == 0 or index == len(ids):
                print(f'{split}: {index}/{len(ids)} verified pairs', flush=True)
        return rows

    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(repo,)) as executor:
        dev = collect('dev', {}, executor)
        dev_summary = aggregate(dev)
        selected = {unit: max((rule for rule in CLASSIFIERS if rule[0] == unit), key=lambda rule: (
            dev_summary[f'change:{classifier_name(rule)}']['f1'], rule == BASE_CLASSIFIER,
            -dev_summary[f'change:{classifier_name(rule)}']['predictions'], rule[1], rule[2]))
            for unit in ('px', 'diagonal')}
        selected['conflict'] = max(TEXT_THRESHOLDS, key=lambda value: (
            dev_summary[f'text_conflict:{value}']['f1'], value == meta['matching_config']['ocr_conflict_sim'],
            -dev_summary[f'text_conflict:{value}']['predictions'], value))
        if args.perception:
            def wbf_rank(value):
                name = 'full' if value == .85 else f'wbf_{value:.2f}'
                metrics = dev_summary[f'perception:{name}']
                return metrics['f1'], value == .85, -metrics['predictions'], value

            selected['wbf'] = max(WBF_THRESHOLDS, key=wbf_rank)
        test = collect('test', selected, executor)
    args.output.mkdir(parents=True, exist_ok=True)
    scope = 'geometry_first only, with offline perception ablations' if args.perception else 'geometry_first only, after WBF'
    summary = {'scope': scope, 'selected_from_dev': selected,
               'dev': dev_summary, 'test': aggregate(test),
               'all_available': aggregate([r for r in dev + test if r['variant'] in ABLATIONS or
                                           r['variant'] in {f'perception:{name}' for name in PERCEPTION_MODES}])}
    if args.perception:
        cases = {r['sample_id'] for r in dev + test}
        metadata = [load(args.perception / f'{sample}.json') for sample in sorted(cases)]
        models = {r['model_sha256'] for r in metadata}
        versions = {r['torch_version'] for r in metadata}
        if len(models) != 1 or len(versions) != 1:
            raise ValueError('Perception outputs must use a single checkpoint and PyTorch version')
        summary['perception_inputs'] = {'model_sha256': models.pop(), 'torch_version': versions.pop(),
                                        'images': 2 * len(cases), 'full_normalized_equal_images': sum(
                                            side['full_matches_cache'] for r in metadata for side in r['inputs'].values())}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    with (args.output / 'per_sample.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dev[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(dev + test)


if __name__ == '__main__':
    main()

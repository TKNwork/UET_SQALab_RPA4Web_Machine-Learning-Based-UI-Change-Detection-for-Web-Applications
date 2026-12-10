"""Audit Geometry OCR anchors and stratify region coverage on verified inputs."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


VIETNAMESE_MARKS = re.compile('[ơưđƠƯĐắằẳẵặấầẩẫậếềểễệốồổỗộớờởỡợứừửữự]', re.IGNORECASE)
CJK_MARKS = re.compile('[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]')
AXES = {
    'image_pair_anchors': ('locked', 'none'),
    'ocr_in_region': ('observed', 'absent'),
    'ocr_repetition': ('repeated', 'unique', 'unavailable'),
}


def initialize(root):
    sys.path[:0] = [str(root / 'tools'), str(root / 'output_dataset1'), str(root)]


def schema(sample, repo, spec):
    from evaluate import load

    case = repo / spec['dataset'] / spec['sample']
    inputs = {}
    for side, phase, filename in (('before', 'baseline', 'baseline.png'), ('after', 'inject', 'inject.png')):
        folder = repo / 'output_dataset1' / f'{phase}_detection_first500' / phase
        receipt = load(folder / 'receipts' / f'{case.name}.json')
        inputs[f'{side}_image'] = {'path': (case / filename).relative_to(repo).as_posix(),
                                   'sha256': receipt['image_sha256']}
        inputs[f'{side}_detection'] = {
            'path': (folder / 'json' / f'{case.name}_full_hierarchy.json').relative_to(repo).as_posix(),
            'sha256': receipt['output_sha256'],
        }
    return {'pair_id': sample, 'inputs': inputs}


def ocr_representatives(boxes, matcher, config):
    clusters = matcher.build_duplicate_groups(boxes, config)
    return [record for record in matcher.group_representative_elems(boxes, clusters) if record['has_ocr']]


def ocr_categories(text_sets, region, contain, min_len):
    observed, repeated, eligible = False, False, False
    for records in text_sets:
        frequencies = Counter(r['ocr_text'] for r in records if len(r['ocr_text']) >= min_len)
        for r in records:
            if contain(r['bbox'], region) < .80:
                continue
            observed = True
            count = frequencies[r['ocr_text']]
            eligible |= count > 0
            repeated |= count > 1
    return ('observed' if observed else 'absent',
            'repeated' if repeated else 'unique' if eligible else 'unavailable')


def scores(result, image_size, targets, settings):
    from evaluate import score
    from geometry.pipeline import classify_change, prediction_envelope
    from geometry.prediction_groups import build_prediction_groups

    matches = result['matched_pairs']
    selected = [record for record in matches if classify_change(record['delta'], 'edges8')]
    predicted = [[prediction_envelope(r['before_bbox'], r['after_bbox'])] for r in selected]
    groups = build_prediction_groups(selected, matches, image_size, settings['group_config'])
    predicted.extend(g['member_regions'] for g in groups['groups'])
    metric = score(predicted, targets, settings['thresholds']['iou'], settings['thresholds']['ccr'])
    return predicted, {link['region'] for link in metric['links']}


def audit_case(job):
    from evaluate import load
    from export_paper_evaluation import export
    from geometry import pipeline
    from measure_geometry_assignment_cost import load_input
    from PIL import Image
    from shared import matching
    from tools.evaluate_geometry_ablation import verified

    repo, replay, case, spec, split, settings = job
    plan = schema(case, repo, spec)
    paths, boxes, images = load_input(repo, plan, matching.normalize_hierarchy, verified, Image)
    config = settings['matching_config']
    result = pipeline.infer_detections(case, *boxes, paths, config, images=images)
    locks = result['evidence_detail']['anchors']['locked']
    words = [ocr_representatives(image_boxes, matching, config) for image_boxes, _ in boxes]
    out = {'sample': case, 'locked': len(locks), 'matched': len(result['matched_pairs'])}
    for label, pattern in (('vietnamese_markers', VIETNAMESE_MARKS), ('cjk_characters', CJK_MARKS)):
        out[label] = {'seen': sum(bool(pattern.search(r['ocr_text'])) for side in words for r in side),
                      'locked': sum(bool(pattern.search(a['ocr_before'])) for a in locks)}
    if split is None:
        return out

    stored = load(replay / 'per_sample' / f'{case}.json')
    for key, receipt in plan['inputs'].items():
        if stored['inputs'][key] != receipt:
            raise ValueError(f'Cached input differs from Geometry replay for {case}, {key}')
    label_ref = stored['inputs']['ground_truth']
    labels = json.loads(verified(repo / label_ref['path'], label_ref['sha256']))['bboxes']
    if any(labels[r['original_gt_index']] != r['annotation'] for r in stored['ground_truth']):
        raise ValueError(f'Geometry replay labels differ from the source labels for {case}')
    _, expected, gt = next(export('geometry', replay / 'per_sample', [case]))
    full, covered = scores(result, images[0].size, gt, settings)
    if full != expected or len(covered) != stored['union_support']['covered']:
        raise ValueError(f'Geometry result differs from the archived supports or coverage for {case}')
    no_anchor = pipeline.infer_detections(case, *boxes, paths, config, ablation='no_anchor', images=images)
    _, covered_without = scores(no_anchor, images[0].size, gt, settings)

    out['geometry_split'] = split
    out['regions'] = []
    for index, (region, label) in enumerate(zip(gt, stored['ground_truth'], strict=True)):
        text, repeated = ocr_categories(words, region['bbox'], matching.containment, config['anchor_min_text_len'])
        out['regions'].append({'annotation_index': label['original_gt_index'], 'ocr_in_region': text,
                               'ocr_repetition': repeated, 'full': index in covered,
                               'without_anchors': index in covered_without})
    return out


def summarize(rows):
    table = {}
    for axis, groups in AXES.items():
        table[axis] = {group: {'regions': 0, 'full': 0, 'without_anchors': 0} for group in groups}
        for row in rows:
            for region in row['regions']:
                category = ('locked' if row['locked'] else 'none') if axis == 'image_pair_anchors' else region[axis]
                subset = table[axis][category]
                subset['regions'] += 1
                subset['full'] += region['full']
                subset['without_anchors'] += region['without_anchors']
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--replay', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    root = args.repo.resolve()
    initialize(root)
    from evaluate import load, split_ids
    from tools.evaluate_geometry_ablation import verified

    settings = load(args.replay / 'meta.json')
    for path, digest in settings['code_sha256'].items():
        verified(root / 'output_dataset1' / path, digest, normalize_newlines=True)
    manifest = load(root / 'splits/pairs.json')['pairs']
    splits = {sample: key for key in ('dev', 'test')
              for sample in split_ids(root / 'splits', key, 'geometry', 'geometry_first')}
    jobs = ((root, args.replay, sample, spec, splits.get(sample), settings)
            for sample, spec in manifest.items() if spec['dataset'] == 'dataset1' and int(sample) < 500)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(root,)) as pool:
        rows = []
        for row in pool.map(audit_case, jobs):
            rows.append(row)
            if len(rows) % 25 == 0:
                print(f'{len(rows)}/500 pairs audited', flush=True)
    if len(rows) != 500 or sum('geometry_split' in r for r in rows) != len(splits):
        raise ValueError('Unexpected audit cohort size')
    populations = {'all': rows, 'geometry_first': [r for r in rows if 'geometry_split' in r]}
    populations.update({split: [r for r in rows if r.get('geometry_split') == split] for split in ('dev', 'test')})
    anchor_stats = {
        name: {'pairs': len(items), 'pairs_with_lock': sum(r['locked'] > 0 for r in items),
               'locked_pairs': sum(r['locked'] for r in items), 'matched_pairs': sum(r['matched'] for r in items)}
        for name, items in populations.items()
    }
    language_stats = {label: {field: sum(r[label][field] for r in rows) for field in ('seen', 'locked')}
                      for label in ('vietnamese_markers', 'cjk_characters')}
    result = {'meta_sha256': sha256((args.replay / 'meta.json').read_bytes()).hexdigest(),
              'anchors': anchor_stats, 'characters': language_stats,
              'coverage': {key: summarize(populations[key]) for key in ('geometry_first', 'dev', 'test')},
              'per_sample': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

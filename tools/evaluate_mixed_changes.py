"""Measure mixed Geometry/Content changes using archived and controlled inputs."""

import argparse
from difflib import SequenceMatcher
from hashlib import sha256
from importlib import import_module
import itertools
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


DISPLACEMENTS = (16, 64, 144, 260)
LABELS = ('Subscribe Today', 'Support Center', 'Buy Now')
ORIGINAL = 'Subscribe Now'


def input_files(case, folder, side, text, displacement, context):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new('RGB', (860, 440), 'white')
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=22)
    elements = []

    def add(key, box, source, label):
        elements.append({'id': f'{side}_{key}', 'bbox': box, 'source': source, 'sources': [source],
                         'class_label': label, 'text': label if source == 'ocr' else None,
                         'confidence': 1.0, 'cluster_size': 1})

    def label(key, x, y, text):
        draw.text((x, y), text, font=font, fill='black')
        add(key, list(draw.textbbox((x, y), text, font=font)), 'ocr', text)

    label('header', 22, 20, 'Example Web Page')
    label('sidebar', 670, 76, 'Shipping details')
    label('footer', 660, 370, 'System status')
    x, y = 110 + displacement, 148
    button = [x, y, x + 230, y + 110]
    draw.rectangle(button, fill='#eeeeee', outline='#202020', width=3)
    add('button', button, 'cv', 'rectangle_box')
    label('title', x + 14, y + 20, text)
    if context:
        label('badge', x + 14, y + 67, 'Yearly plan')
    image_path = folder / f'{case}-{side}.png'
    json_path = folder / f'{case}-{side}_full_hierarchy.json'
    image.save(image_path)
    json_path.write_text(json.dumps({'elements': elements}), encoding='utf-8')
    return json_path, image_path


def synthetic(compare, folder):
    configuration = itertools.product(DISPLACEMENTS, LABELS, (False, True))
    conditions = [(dx, text, context, 'mixed') for dx, text, context in configuration]
    conditions.extend((dx, ORIGINAL, context, 'geometry_only')
                      for dx, context in itertools.product(DISPLACEMENTS, (False, True)))
    conditions.extend((0, text, context, 'content_only')
                      for text, context in itertools.product(LABELS, (False, True)))
    rows = []
    for index, (dx, text, context, condition) in enumerate(conditions):
        case = f'controlled-{index:02d}'
        jd, id_ = input_files(case, folder, 'before', ORIGINAL, 0, context)
        ja, ia = input_files(case, folder, 'after', text, dx, context)
        for reuse in (False, True):
            result = compare(jd, ja, id_, ia, reuse_geometry=reuse)
            events = {(r['before_id'], r['after_id']): r for r in result['events']}
            same_label = events.get(('before_title', 'after_title'), {})
            g_button = 'geometry' in events.get(('before_button', 'after_button'), {})
            g_label = 'geometry' in same_label
            content = 'content' in same_label
            anchors = result['geometry']['evidence_detail']['anchors']['locked']
            rows.append({'case': case, 'condition': condition, 'reuse_geometry': reuse,
                         'dx': dx, 'stable_badge': context, 'before': ORIGINAL, 'after': text,
                         'text_similarity': SequenceMatcher(None, ORIGINAL.lower(), text.lower()).ratio(),
                         'button_geometry': g_button, 'label_geometry': g_label, 'label_content': content,
                         'geometry_and_content': (g_button or g_label) and content,
                         'single_label_event': g_label and content,
                         'label_locked': any(a['before_id'] == 'before_title' for a in anchors),
                         'badge_locked': any(a['before_id'] == 'before_badge' for a in anchors)})
    return rows


def natural(repo, compare):
    from evaluate import load, score, split_ids, validate_box
    from geometry.pipeline import prediction_envelope
    from tools.evaluate_geometry_ablation import verified

    manifest = load(repo / 'splits/pairs.json')['pairs']
    test = set(split_ids(repo / 'splits', 'test', 'content', None))
    rows = []
    for sample, record in manifest.items():
        if record['dataset'] != 'dataset1' or int(sample) >= 500:
            continue
        case = repo / 'dataset1' / record['sample']
        meta = load(case / 'metadata.json')
        kinds = {'geometry', 'content'}
        if not kinds <= {kind for change in meta['changes'] for kind in change['type']}:
            continue
        images, hierarchy = [], []
        for kind, name in (('baseline', 'baseline.png'), ('inject', 'inject.png')):
            fold = repo / 'output_dataset1' / f'{kind}_detection_first500' / kind
            image = case / name
            det = fold / 'json' / f'{case.name}_full_hierarchy.json'
            receipt = load(fold / 'receipts' / f'{case.name}.json')
            verified(image, receipt['image_sha256'])
            verified(det, receipt['output_sha256'])
            hierarchy.append(det)
            images.append(image)
        refs = load(repo / 'thesis-dataset-main' / 'groundtruth' / f'{sample}.json')['bboxes']
        targets = {}
        for kind in kinds:
            targets[kind] = []
            for ref in refs:
                if kind in ref['type']:
                    x, y, w, h = (ref[k] for k in ('x', 'y', 'w', 'h'))
                    box = [x, y, x + w, y + h]
                    validate_box(box)
                    targets[kind].append({'bbox': box})
        if not all(targets.values()):
            raise ValueError(f'Mixed event metadata lacks mixed region labels in {sample}')
        for reuse in (False, True):
            result = compare(*hierarchy, *images, reuse_geometry=reuse)
            geo = [[prediction_envelope(e['geometry']['before_bbox'], e['geometry']['after_bbox'])]
                   for e in result['events'] if 'geometry' in e]
            geo.extend(g['member_regions'] for g in result['geometry_groups']['groups'])
            content = [[e['envelope']] for group in ('predictions', 'groups') for e in result['content'][group]]
            metrics = {}
            for kind, predictions in (('geometry', geo), ('content', content)):
                report = score(predictions, targets[kind], .30, .50)
                metrics[kind] = {k: report[k] for k in ('regions', 'covered', 'predictions', 'matched')}
            rows.append({'sample': sample, 'split': 'test' if sample in test else 'dev', 'reuse_geometry': reuse,
                         'same_injection_event': any(kinds <= set(c['type']) for c in meta['changes']),
                         'metrics': metrics})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--comparator', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    comparator = (args.comparator or repo / 'output_dataset1/compare_changes.py').resolve()
    if comparator.name != 'compare_changes.py':
        parser.error('--comparator must point to compare_changes.py')
    sys.path[:0] = [str(comparator.parent), str(repo), str(repo / 'output_dataset1')]
    compare = import_module('compare_changes').compare
    with TemporaryDirectory() as folder:
        synthetic_rows = synthetic(compare, Path(folder))
    result = {'comparator_sha256_lf': sha256(comparator.read_bytes().replace(b'\r\n', b'\n')).hexdigest(),
              'controlled': synthetic_rows, 'archived': natural(repo, compare)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

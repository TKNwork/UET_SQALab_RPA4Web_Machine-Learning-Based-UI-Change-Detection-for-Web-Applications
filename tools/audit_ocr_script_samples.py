"""Compare representative multilingual DOM text with archived OCR output."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import unicodedata

from audit_ocr_anchor_coverage import CJK_MARKS, VIETNAMESE_MARKS, initialize, schema


def normalize(text):
    return ' '.join(unicodedata.normalize('NFC', text or '').casefold().split())


def targets(nodes, pattern, width, height):
    from report_geometry_cohort_statistics import box_values
    from shared.matching import bbox_iou

    candidates = []
    for node in nodes:
        raw = node.get('innerText') or ''
        style = node.get('computedStyle') or {}
        if ('\n' in raw or not pattern.search(raw) or style.get('display') == 'none'
                or style.get('visibility') in ('hidden', 'collapse') or style.get('opacity') == '0'):
            continue
        text = normalize(raw)
        bbox = box_values(node)
        if not 3 <= len(text) <= 120 or bbox is None:
            continue
        x, y, w, h = bbox
        if 0 <= x < x+w <= width and 0 <= y < y+h <= height:
            candidates.append((w*h, text, [x, y, x+w, y+h]))
    result = []
    for _, text, box in sorted(candidates):
        if any(text == known and bbox_iou(box, region) >= .60 for known, region in result):
            continue
        result.append((text, box))
    return result


def audit_sample(repo, sample, spec):
    from content.hierarchy_text import hierarchy_ocr_text
    from evaluate import load
    from PIL import Image
    from shared.matching import bbox_iou
    from tools.evaluate_geometry_ablation import verified

    directory = repo / 'dataset1' / spec['sample']
    languages = {'cjk': CJK_MARKS}
    if spec['website'].endswith('.vn'):
        languages['vietnamese'] = VIETNAMESE_MARKS
    meta = load(directory / 'metadata.json')
    count = {}
    for phase in ('before', 'after'):
        if meta[phase]['scroll_y'] != 0:
            continue
        snapshot = (directory / f'elements_{phase}.json').read_bytes()
        nodes = json.loads(snapshot)
        if not any(rx.search(node.get('innerText') or '') for node in nodes for rx in languages.values()):
            continue
        plan = schema(sample, repo, spec)['inputs']
        img = plan[f'{phase}_image']
        det = plan[f'{phase}_detection']
        with Image.open(repo / img['path']) as source:
            width, height = source.size
        references = {language: targets(nodes, rx, width, height) for language, rx in languages.items()}
        if not any(references.values()):
            continue
        verified(repo / img['path'], img['sha256'])
        hierarchy = json.loads(verified(repo / det['path'], det['sha256']))
        ocr = [(normalize(hierarchy_ocr_text(r)), r['bbox']) for r in hierarchy['elements']]
        count[phase] = {'dom_sha256': sha256(snapshot).hexdigest(), 'counts': {}}
        for language, regions in references.items():
            counts = Counter()
            for text, box in regions:
                candidates = [recognized for recognized, bbox in ocr if recognized and bbox_iou(box, bbox) >= .30]
                status = 'exact_text' if text in candidates else 'overlap_different_text' if candidates else 'no_overlap'
                counts[status] += 1
            if counts:
                count[phase]['counts'][language] = dict(counts)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    initialize(repo)
    from evaluate import load

    manifest = load(repo / 'splits/pairs.json')['pairs']
    samples = {}
    totals = {'cjk': Counter(), 'vietnamese': Counter()}
    for sample, spec in manifest.items():
        if spec['dataset'] != 'dataset1' or int(sample) >= 500:
            continue
        audit = audit_sample(repo, sample, spec)
        if audit:
            samples[sample] = audit
            for phase in audit.values():
                for language, counts in phase['counts'].items():
                    totals[language].update(counts)
    result = {'totals': totals, 'per_sample': samples}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

"""Score archived Geometry and Content, with a strict metadata-linked event subset."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


def identify_events(annotations, metadata, kind):
    events = {str(i): row.get('target_selector') for i, row in enumerate(metadata['changes'])
              if kind in row['type']}
    selector_to_events = {}
    for event, selectors in events.items():
        if isinstance(selectors, str):
            selectors = [selectors]
        if not isinstance(selectors, list) or not selectors:
            return None
        for selector in selectors:
            if not isinstance(selector, str) or not selector:
                return None
            selector_to_events.setdefault(selector, set()).add(event)
    ids = []
    for annotation in annotations:
        selector = annotation.get('selector')
        if not isinstance(selector, str):
            return None
        candidates = selector_to_events.get(selector, set())
        if len(candidates) != 1:
            return None
        ids.append(next(iter(candidates)))
    return ids if set(ids) == set(events) else None


def check_labels(repo, source, sample, kind, target_boxes):
    from evaluate import load
    from tools.evaluate_geometry_ablation import verified

    path = repo / 'thesis-dataset-main/groundtruth' / f'{sample}.json'
    if kind == 'geometry':
        saved = load(source / f'{sample}.json')
        reference = saved['inputs']['ground_truth']
        original = json.loads(verified(repo / reference['path'], reference['sha256']))['bboxes']
        rows = [(r['original_gt_index'], r['annotation']) for r in saved['ground_truth']]
    else:
        original = load(path)['bboxes']
        rows = [(r['original_gt_index'], r['original']) for r in load(source / sample / 'gt_join.json')]
    index = {i for i, r in enumerate(original) if kind in r['type']}
    if index != {i for i, _ in rows} or len(rows) != len(index):
        raise ValueError(f'Archived {kind} labels do not match reference labels for {sample}')
    for part, (index, label) in zip(target_boxes, rows, strict=True):
        x, y, w, h = (label[k] for k in ('x', 'y', 'w', 'h'))
        if original[index] != label or part['bbox'] != [x, y, x+w, y+h]:
            raise ValueError(f'Archived coordinates or attributes differ for {sample} label {index}')
    return rows


def evaluate_kind(repo, kind, source, manifest, original_report):
    from evaluate import score, split_ids, summarize
    from output_dataset1.shared.regions import area, union_area
    from tools.export_paper_evaluation import export

    split = split_ids(repo / 'splits', 'test', kind, 'geometry_first' if kind == 'geometry' else None)
    details = {}
    records = []
    event_details = {}
    for sample, predictions, regions in export(kind, source, split):
        spec = manifest[sample]
        metadata_path = repo / spec['dataset'] / spec['sample'] / 'metadata.json'
        raw_metadata = metadata_path.read_bytes()
        metadata = json.loads(raw_metadata)
        if int(metadata['pair_id']) != int(sample) or len(regions) != split[sample]:
            raise ValueError(f'Incorrect metadata or label count for {sample}')
        labels = check_labels(repo, source, sample, kind, regions)
        ids = identify_events([label for _, label in labels], metadata, kind)
        if ids is not None:
            for target, event in zip(regions, ids, strict=True):
                target['event_id'] = event
        result = score(predictions, regions, .30, .50)
        details[sample] = result
        if ids is not None:
            event_details[sample] = result
        selected = result['matches']
        ratios = [union_area(predictions[p]) / area(regions[g]['bbox']) for p, g in selected]
        records.append({
            'sample': sample, 'metadata_sha256': sha256(raw_metadata).hexdigest(),
            'regions': result['regions'], 'matched': result['matched'], 'covered': result['covered'],
            'predictions': result['predictions'],
            'region_event_ids': None if ids is None else dict(zip((index for index, _ in labels), ids)),
            'events': result['events'] if ids is not None else None,
            'events_covered': result['events_covered'] if ids is not None else None,
            'matched_area_ratios': [{'prediction': p, 'annotation_index': labels[g][0], 'ratio': ratio}
                                    for (p, g), ratio in zip(selected, ratios, strict=True)],
        })

    if set(details) != set(split):
        raise ValueError(f'Incomplete archived {kind} test outputs')
    summary = summarize(details)
    if any(summary[k] != original_report[k] for k in ('pairs', 'predictions', 'regions', 'matched', 'covered')):
        raise ValueError(f'Scoring differs from the saved {kind} test report')
    event_summary = summarize(event_details)
    event_summary['positive_pairs'] = sum(row['regions'] > 0 for row in event_details.values())
    event_summary['test_positive_pairs'] = sum(n > 0 for n in split.values())
    ratios = [match['ratio'] for row in records for match in row['matched_area_ratios']]
    summary['mean_matched_area_ratio'] = sum(ratios) / len(ratios) if ratios else None
    return {'all_test': summary, 'event_subset': event_summary, 'per_sample': records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--content', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    from evaluate import load

    manifest = load(repo / 'splits/pairs.json')['pairs']
    archived = load(repo / 'docs/paper-evaluation-results.json')['runs']
    result = {kind: evaluate_kind(repo, kind, root, manifest, archived[kind]['test']['summary'])
              for kind, root in (('geometry', args.geometry), ('content', args.content))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

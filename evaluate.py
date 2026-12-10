"""Score stored web-change predictions by region and, if annotated, by event.

Coverage is the fraction of annotated regions with any qualifying prediction.
Precision and recall use a one-to-one assignment that maximizes the number of
qualifying links, then total IoU. F1 is their harmonic mean. Event recall is the
fraction of events for which every annotated member region is covered. It is
unavailable if any region has no independently annotated event ID.
"""

import argparse
from collections import defaultdict
import csv
import json
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from output_dataset1.shared.regions import area, intersect, union_area


def overlap(boxes, target):
    intersection = union_area([intersect(box, target) for box in boxes])
    predicted = union_area(boxes)
    return intersection / (predicted + area(target) - intersection), intersection / area(target)


def score(predictions, targets, iou_threshold, ccr_threshold):
    """Count coverage independently and score Precision/Recall/F1 by unique pairs."""
    weights = np.zeros((len(predictions), len(targets)))
    links = []
    bonus = min(weights.shape) + 1
    for p, boxes in enumerate(predictions):
        for g, target in enumerate(targets):
            iou, ccr = overlap(boxes, target["bbox"])
            if iou + 1e-12 >= iou_threshold or ccr + 1e-12 >= ccr_threshold:
                weights[p, g] = bonus + iou
                links.append({"prediction": p, "region": g, "iou": iou, "ccr": ccr})
    rows, cols = linear_sum_assignment(weights, maximize=True)
    matches = [[int(p), int(g)] for p, g in zip(rows, cols) if weights[p, g] > 0]
    covered = {link["region"] for link in links}
    events = defaultdict(set)
    for g, target in enumerate(targets):
        events[target.get("event_id")].add(g)
    return {
        "predictions": len(predictions), "regions": len(targets),
        "covered": len(covered), "matched": len(matches),
        "events": None if None in events else len(events),
        "events_covered": None if None in events else sum(gs <= covered for gs in events.values()),
        "links": links, "matches": matches,
    }


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate_box(box):
    if (not isinstance(box, list) or len(box) != 4
            or not all(type(x) in (int, float) and isfinite(x) for x in box)
            or box[2] <= box[0] or box[3] <= box[1]):
        raise ValueError(f"Invalid xyxy rectangle: {box}")


def split_ids(directory, split, kind, cohort):
    pairs = load(directory / "pairs.json")["pairs"]
    ids = {s: (directory / f"{s}.txt").read_text(encoding="utf-8").split() for s in ("dev", "test")}
    dev, test = set(ids["dev"]), set(ids["test"])
    if (dev & test or dev | test != set(pairs)
            or len(dev) != len(ids["dev"]) or len(test) != len(ids["test"])
            or {pairs[i]["website"] for i in dev} & {pairs[i]["website"] for i in test}):
        raise ValueError("Invalid or overlapping website split")
    cohort_keys = (cohort,) if cohort else ("geometry_first", "geometry_second") if kind == "geometry" else (kind,)
    chosen = ids["dev"] + ids["test"] if split == "all" else ids[split]
    return {
        i: sum(pairs[i]["cohorts"].get(key, 0) for key in cohort_keys)
        for i in sorted(chosen) if any(key in pairs[i]["cohorts"] for key in cohort_keys)
    }


def read_pairs(path, kind):
    data = load(path)
    if data.get("type") != kind or not isinstance(data.get("pairs"), dict):
        raise ValueError(f"{path} must declare type={kind} and an object of pairs")
    return data["pairs"]


def evaluate(ids, predicted, reference, iou, ccr):
    for name, data in (("predictions", predicted), ("labels", reference)):
        missing = sorted(set(ids) - data.keys())
        if missing:
            raise ValueError(f"Missing {name} for {len(missing)} selected pairs: {', '.join(missing[:10])}")
    detail = {}
    for sample, expected in ids.items():
        preds, gt = predicted[sample], reference[sample]
        if not isinstance(preds, list) or not isinstance(gt, list):
            raise ValueError(f"Predictions and labels must be lists for pair {sample}")
        if len(gt) != expected:
            raise ValueError(f"Expected {expected} labels for pair {sample}, got {len(gt)}")
        boxes = []
        for pred in preds:
            if not isinstance(pred.get("boxes"), list) or not pred["boxes"]:
                raise ValueError(f"Empty prediction support for pair {sample}")
            for box in pred["boxes"]:
                validate_box(box)
            boxes.append(pred["boxes"])
        for target in gt:
            validate_box(target["bbox"])
            event = target.get("event_id")
            if event is not None and (not isinstance(event, str) or not event.strip()):
                raise ValueError(f"Invalid event ID for pair {sample}")
        detail[sample] = score(boxes, gt, iou, ccr)
    return detail


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(detail):
    stats = {key: sum(row[key] for row in detail.values())
             for key in ("predictions", "regions", "covered", "matched")}
    for key in ("events", "events_covered"):
        values = [row[key] for row in detail.values()]
        stats[key] = None if None in values else sum(values)
    stats.update(
        pairs=len(detail), coverage=ratio(stats["covered"], stats["regions"]),
        precision=ratio(stats["matched"], stats["predictions"]),
        recall=ratio(stats["matched"], stats["regions"]),
        f1=ratio(2 * stats["matched"], stats["predictions"] + stats["regions"]),
        event_recall=ratio(stats["events_covered"], stats["events"]),
        predictions_per_pair=ratio(stats["predictions"], len(detail)),
    )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--type", required=True, choices=("geometry", "content", "visibility"))
    parser.add_argument("--split-dir", type=Path, default=Path(__file__).resolve().parent / "splits")
    parser.add_argument("--split", required=True, choices=("dev", "test", "all"))
    parser.add_argument("--geometry-cohort", choices=("geometry_first", "geometry_second"))
    parser.add_argument("--tune", action="store_true", help="Evaluate trial settings on dev only")
    parser.add_argument("--iou", type=float, default=0.30)
    parser.add_argument("--ccr", type=float, default=0.50)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.tune and args.split != "dev":
        parser.error("--tune only accepts --split dev")
    if args.geometry_cohort and args.type != "geometry":
        parser.error("--geometry-cohort requires --type geometry")
    if not (0 < args.iou <= 1 and 0 < args.ccr <= 1):
        parser.error("requires 0 < IoU, CCR <= 1")
    ids = split_ids(args.split_dir, args.split, args.type, args.geometry_cohort)
    detail = evaluate(ids, read_pairs(args.predictions, args.type), read_pairs(args.labels, args.type),
                      args.iou, args.ccr)
    result = {
        "type": args.type, "split": args.split, "geometry_cohort": args.geometry_cohort,
        "iou_threshold": args.iou, "ccr_threshold": args.ccr, "summary": summarize(detail),
        "per_sample": detail,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    fields = ["sample_id", *summarize({})]
    with (args.output / "per_sample.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for sample, row in detail.items():
            writer.writerow({"sample_id": sample, **summarize({sample: row})})


if __name__ == "__main__":
    main()

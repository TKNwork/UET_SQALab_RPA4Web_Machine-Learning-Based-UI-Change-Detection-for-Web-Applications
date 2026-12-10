"""Measure the effect of scoring thresholds while holding predictions fixed."""

import argparse
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import overlap, ratio, read_pairs, split_ids


def samples(predictions, labels, ids):
    """Cache area evidence once per pair for every threshold trial."""
    prepared = []
    for sample, expected in ids.items():
        supports = [p["boxes"] for p in predictions[sample]]
        targets = labels[sample]
        if len(targets) != expected:
            raise ValueError(f"Wrong number of regions for {sample}")
        shape = len(supports), len(targets)
        pairs = [overlap(boxes, target["bbox"]) for boxes in supports for target in targets]
        matrices = np.array(pairs).reshape(*shape, 2)
        prepared.append(matrices)
    return prepared


def score(prepared, iou, ccr):
    boxes = regions = covered = matched = 0
    for matrix in prepared:
        p, g, _ = matrix.shape
        boxes += p
        regions += g
        iou_values, ccr_values = matrix[:, :, 0], matrix[:, :, 1]
        valid = (iou_values + 1e-12 >= iou) | (ccr_values + 1e-12 >= ccr)
        covered += int(valid.any(axis=0).sum())
        weights = np.where(valid, min(p, g) + 1 + iou_values, 0)
        rows, cols = linear_sum_assignment(weights, maximize=True)
        matched += int(valid[rows, cols].sum())
    return {
        "pairs": len(prepared), "predictions": boxes, "regions": regions, "covered": covered, "matched": matched,
        "coverage": ratio(covered, regions), "precision": ratio(matched, boxes),
        "recall": ratio(matched, regions), "f1": ratio(2 * matched, boxes + regions),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--splits", type=Path, default=Path(__file__).resolve().parents[1] / "splits")
    args = parser.parse_args()
    rows = []
    dev_grid = list(product((.10, .20, .30, .40, .50), (.30, .40, .50, .60, .70)))
    # Keep the paper's existing thresholds fixed on test.
    fixed_test = [(.30, .50)]
    for kind in ("geometry", "content", "visibility"):
        cohort = "geometry_first" if kind == "geometry" else None
        predictions = read_pairs(args.frozen / kind / "predictions.json", kind)
        labels = read_pairs(args.frozen / kind / "labels.json", kind)
        for split, grid in (("dev", dev_grid), ("test", fixed_test)):
            data = samples(predictions, labels, split_ids(args.splits, split, kind, cohort))
            rows += [{"type": kind, "split": split, "iou": iou, "ccr": ccr, **score(data, iou, ccr)}
                     for iou, ccr in grid]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

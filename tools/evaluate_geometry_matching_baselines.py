"""Compare Geometry matchers over the same audited WBF boxes and evaluator."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


DISTANCE_LIMITS = (.04, .08, .15, .25)
METHODS = ("nearest", "iou_distance", "sift_ransac")
SEED = 20261210


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verified(path, checksum):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Saved input no longer matches the Geometry replay: {path}")
    return raw


def boxes(elements):
    return np.asarray([e["bbox"] for e in elements], dtype=float).reshape(-1, 4)


def centers(rectangles):
    return (rectangles[:, :2] + rectangles[:, 2:]) / 2


def iou_matrix(a, b):
    common = (np.minimum(a[:, None, 2:], b[None, :, 2:])
              - np.maximum(a[:, None, :2], b[None, :, :2])).clip(min=0).prod(axis=2)
    total = (a[:, 2:] - a[:, :2]).prod(axis=1)[:, None] + (b[:, 2:] - b[:, :2]).prod(axis=1)[None, :] - common
    return np.divide(common, total, out=np.zeros_like(common), where=total > 0)


def nearest(cost, allowed):
    ranked = sorted(zip(*np.nonzero(allowed)), key=lambda pair: (cost[pair], pair))
    left, right, pairs = set(), set(), []
    for i, j in ranked:
        if i not in left and j not in right:
            pairs.append((i, j))
            left.add(i)
            right.add(j)
    return sorted(pairs)


def assign(cost, allowed):
    # The bonus makes the number of allowed assignments the first objective.
    # All component costs are at most 1 + the largest allowed normalized distance.
    bonus = (min(cost.shape) + 1) * (1 + np.max(cost[allowed], initial=0))
    rows, cols = linear_sum_assignment(np.where(allowed, bonus - cost, 0), maximize=True)
    return [(i, j) for i, j in zip(rows, cols) if allowed[i, j]]


def pairs_from_keypoints(before, after):
    sift = cv2.SIFT_create(nfeatures=1800)
    p, a = sift.detectAndCompute(before, None)
    q, b = sift.detectAndCompute(after, None)
    if a is None or b is None or len(a) < 2 or len(b) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def strong_matches(left, right):
        return {group[0].queryIdx: group[0].trainIdx for group in matcher.knnMatch(left, right, k=2)
                if len(group) == 2 and group[0].distance < .75 * group[1].distance}

    reverse = strong_matches(b, a)
    links = [(i, j) for i, j in strong_matches(a, b).items() if reverse.get(j) == i]
    return (np.asarray([p[i].pt for i, _ in links], dtype=np.float32).reshape(-1, 2),
            np.asarray([q[j].pt for _, j in links], dtype=np.float32).reshape(-1, 2))


def project(rectangles, before, after):
    """Estimate a local similarity transform per box from nearby matches."""
    projected = rectangles.copy()
    exists = np.zeros(len(rectangles), dtype=bool)
    for index, (left, top, right, bottom) in enumerate(rectangles):
        margin = 8.0
        local = ((before[:, 0] >= left - margin) & (before[:, 0] <= right + margin)
                 & (before[:, 1] >= top - margin) & (before[:, 1] <= bottom + margin))
        if np.count_nonzero(local) < 4:
            continue
        cv2.setRNGSeed(SEED)
        transform, inliers = cv2.estimateAffinePartial2D(
            before[local], after[local], method=cv2.RANSAC,
            ransacReprojThreshold=3, maxIters=1000, confidence=.99, refineIters=10,
        )
        if transform is None or inliers is None or inliers.sum() < 4 or inliers.mean() < .50:
            continue
        corners = np.asarray([[left, top], [right, top], [left, bottom], [right, bottom]])
        corners = corners @ transform[:, :2].T + transform[:, 2]
        projected[index] = np.r_[corners.min(axis=0), corners.max(axis=0)]
        exists[index] = True
    return projected, exists


def costs(before, after, images):
    base, candidate = boxes(before), boxes(after)
    diagonal = hypot(*images[0].shape)
    raw = cdist(centers(base), centers(candidate)) / diagonal
    start, end = pairs_from_keypoints(*images)
    mapped, valid = project(base, start, end)
    transformed = cdist(centers(mapped), centers(candidate)) / diagonal
    has_transform = np.broadcast_to(valid[:, None], transformed.shape)
    return {
        "nearest": (raw, raw, np.ones(raw.shape, dtype=bool)),
        "iou_distance": (raw, raw + 1 - iou_matrix(base, candidate), np.ones(raw.shape, dtype=bool)),
        "sift_ransac": (transformed, transformed + 1 - iou_matrix(mapped, candidate), has_transform),
    }, int(valid.sum())


def repeat_count(elements):
    tokens = Counter(e["ocr_text"] for e in elements if e["has_ocr"])
    return sum(n >= 2 for n in tokens.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.repo.resolve()
    sys.path[:0] = [str(root), str(root / "output_dataset1")]
    from evaluate import evaluate, load, split_ids, summarize
    from geometry.pipeline import classify_change
    from geometry.prediction_groups import build_prediction_groups
    from shared.matching import build_duplicate_groups, calc_delta, group_representative_elems, normalize_hierarchy
    from shared.regions import enclosure
    from tools.export_paper_evaluation import export

    cv2.setNumThreads(2)
    meta = load(args.replay / "meta.json")
    for relative, checksum in meta["code_sha256"].items():
        code_path = root / "output_dataset1" / relative
        if digest(code_path) != checksum and sha256(code_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != checksum:
            raise ValueError(f"Implementation differs from the stored replay: {relative}")
    if meta["classifier"] != "edges8" or meta["mode"] != "union_support":
        raise ValueError("The reference must use edges8 with union_support")
    config = meta["matching_config"]
    splits = root / "splits"
    dev_ids, test_ids = (split_ids(splits, split, "geometry", "geometry_first")
                         for split in ("dev", "test"))
    selected = {**dev_ids, **test_ids}
    reference = {i: (supports, gt) for i, supports, gt in export("geometry", args.replay / "per_sample", selected)}
    inventory = load(args.inventory)["cohorts"]["000-500"]["cases"]
    motion = {str(row["id"]): [event["center_displacement_px"] for event in row["geometry_injections"]
                              if event["status"] == "measured"] for row in inventory}

    before_after, evidence, flags, label = {}, {}, {}, {}
    for count, i in enumerate(selected, start=1):
        row = load(args.replay / "per_sample" / f"{i}.json")
        paths = row["inputs"]
        verified(root / paths["ground_truth"]["path"], paths["ground_truth"]["sha256"])
        elements, images = [], []
        for side in ("before", "after"):
            entry = paths[f"{side}_detection"]
            path = root / entry["path"]
            items, _ = normalize_hierarchy(json.loads(verified(path, entry["sha256"])), path)
            elements.append(group_representative_elems(items, build_duplicate_groups(items, config)))
            entry = paths[f"{side}_image"]
            raw = verified(root / entry["path"], entry["sha256"])
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Unreadable image for pair {i}")
            images.append(image)
        if images[0].shape != images[1].shape:
            raise ValueError(f"Image dimensions differ for pair {i}")
        label[i] = reference[i][1]
        matrices, n_transforms = costs(*elements, images)
        evidence[i] = matrices
        flags[i] = {
            "dom_displacement_measured": bool(motion.get(i)),
            "large_dom_displacement": any(d > 100 for d in motion.get(i, [])),
            "repeated_ocr_text": any(repeat_count(ele) for ele in elements),
            "local_transforms": n_transforms,
        }
        before_after[i] = elements, (images[0].shape[1], images[0].shape[0])
        if count % 20 == 0:
            print(f"Prepared {count}/{len(selected)} image pairs", flush=True)

    def predict(ids, method, limit):
        proposals = {}
        for i in ids:
            (b, a), size = before_after[i]
            distance, cost, feasible = evidence[i][method]
            allowed = feasible & (distance <= limit)
            pairs = (nearest if method == "nearest" else assign)(cost, allowed)
            matches = [{"before_id": b[x]["id"], "after_id": a[y]["id"],
                        "before_bbox": b[x]["bbox"], "after_bbox": a[y]["bbox"],
                        "before_source": b[x]["source"], "after_source": a[y]["source"],
                        "delta": calc_delta(b[x], a[y], hypot(*size))}
                       for x, y in pairs]
            changed = [m for m in matches if classify_change(m["delta"], meta["classifier"])]
            groups = build_prediction_groups(changed, matches, size, meta["group_config"])
            proposals[i] = [{"boxes": [enclosure([m["before_bbox"], m["after_bbox"]])]} for m in changed]
            proposals[i] += [{"boxes": g["member_regions"]} for g in groups["groups"]]
        return proposals

    trials, chosen, test = {}, {}, {}
    for method in METHODS:
        trials[method] = []
        for limit in DISTANCE_LIMITS:
            result = evaluate(dev_ids, predict(dev_ids, method, limit), label, .30, .50)
            trials[method].append({"distance_limit": limit, **summarize(result)})
        best = max(trials[method], key=lambda row: (row["f1"], -row["predictions"], -row["distance_limit"]))
        chosen[method] = best["distance_limit"]
        test[method] = evaluate(test_ids, predict(test_ids, method, chosen[method]), label, .30, .50)
    full = {i: [{"boxes": b} for b in reference[i][0]] for i in test_ids}
    test["stored_pipeline"] = evaluate(test_ids, full, label, .30, .50)
    for i, result in test["stored_pipeline"].items():
        if result["covered"] != load(args.replay / "per_sample" / f"{i}.json")["union_support"]["covered"]:
            raise ValueError(f"Reference coverage changed on pair {i}")
    combined = {method: summarize(rows) for method, rows in test.items()}
    groups = {
        name: {method: summarize({i: row for i, row in rows.items() if flags[i][name]})
               for method, rows in test.items()}
        for name in ("large_dom_displacement", "repeated_ocr_text")
    }
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {"comparison": "Retrospective, first Geometry cohort with audited saved predictions",
               "opencv": cv2.__version__, "dev_trials": trials, "chosen_distance_limits": chosen,
               "test": combined, "test_subgroups": groups,
               "test_pairs_with_dom_measurement": sum(flags[i]["dom_displacement_measured"] for i in test_ids),
               "test_pairs_with_sift_ransac_support": sum(flags[i]["local_transforms"] > 0 for i in test_ids)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    with (args.output / "per_sample.csv").open("w", encoding="utf8", newline="") as stream:
        fields = ["method", "sample_id", *next(iter(flags.values())), "regions", "predictions", "covered", "matched"]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for method, rows in test.items():
            for i, row in rows.items():
                writer.writerow({"method": method, "sample_id": i, **flags[i],
                                 **{k: row[k] for k in ("regions", "predictions", "covered", "matched")}})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

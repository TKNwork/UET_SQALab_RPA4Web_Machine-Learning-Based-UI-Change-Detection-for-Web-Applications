"""Calibrate a Pixelmatch box baseline on dev and compare its fixed settings on test."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import evaluate, load, read_pairs, split_ids, summarize


def components(mask, kernel, minimum):
    shape = cv2.getStructuringElement(cv2.MORPH_RECT, kernel)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, shape)
    _, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    return [{"boxes": [[int(x), int(y), int(x + w), int(y + h)]]}
            for x, y, w, h, pixels in stats[1:] if pixels >= minimum]


def masks(repo, pairs, workspace, packages):
    tasks = []
    for sample, row in pairs.items():
        folder = repo / row["dataset"] / row["sample"]
        tasks.append((sample, str(folder / "baseline.png"), str(folder / "inject.png")))
    tasks_path = workspace / "tasks.json"
    tasks_path.write_text(json.dumps(tasks), encoding="utf-8")
    worker = Path(__file__).with_name("pixelmatch_masks.mjs")
    subprocess.run(["node", str(worker), str(tasks_path), str(workspace), str(packages)], check=True)


def predictions(workspace, ids, kernel, minimum):
    rows = {}
    for i in ids:
        mask = cv2.imread(str(workspace / f"{i}.png"), cv2.IMREAD_UNCHANGED)
        if mask is None or mask.ndim != 3 or mask.shape[2] != 4:
            raise ValueError(f"Invalid Pixelmatch mask for pair {i}")
        rows[i] = components(mask[:, :, 3], kernel, minimum)
    return rows


def score(proposals, labels, ids):
    return summarize(evaluate(ids, proposals, labels, .30, .50))


def sha(path):
    from hashlib import file_digest
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True, help="Folder of exported evaluation inputs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--reuse-masks", action="store_true")
    args = parser.parse_args()
    splits = Path(__file__).resolve().parents[1] / "splits"
    all_pairs = load(splits / "pairs.json")["pairs"]
    args.work.mkdir(parents=True, exist_ok=True)
    if not args.reuse_masks:
        masks(args.repo.resolve(), all_pairs, args.work, args.packages.resolve())

    kinds = ("geometry", "content", "visibility")
    frozen = {kind: {name: read_pairs(args.frozen / kind / f"{name}.json", kind)
                     for name in ("predictions", "labels")} for kind in kinds}
    # Geometry comparisons use the first cohort, for which predictions exist.
    sets = {split: {kind: split_ids(splits, split, kind, "geometry_first" if kind == "geometry" else None)
                    for kind in kinds} for split in ("dev", "test")}
    dev_ids = set().union(*[set(ids) for ids in sets["dev"].values()])
    trials = []
    for kernel in ((3, 3), (9, 5), (15, 9)):
        for minimum in (8, 32, 128):
            proposals = predictions(args.work, sorted(dev_ids), kernel, minimum)
            scores = {kind: score(proposals, frozen[kind]["labels"], sets["dev"][kind]) for kind in kinds}
            trials.append({"kernel": kernel, "min_component_pixels": minimum, "dev": scores,
                           "macro_dev_f1": sum(row["f1"] for row in scores.values()) / len(kinds)})
    chosen = max(trials, key=lambda row: row["macro_dev_f1"])
    test_proposals = predictions(args.work, sorted(set().union(*(set(v) for v in sets["test"].values()))),
                                 chosen["kernel"], chosen["min_component_pixels"])
    test = {kind: {"pixelmatch": score(test_proposals, frozen[kind]["labels"], sets["test"][kind]),
                   "stored_pipeline": score(frozen[kind]["predictions"], frozen[kind]["labels"],
                                            sets["test"][kind])} for kind in kinds}

    # Preserve the baseline-only result for the second cohort using canonical labels.
    latter = split_ids(splits, "test", "geometry", "geometry_second")
    latter_boxes = predictions(args.work, latter, chosen["kernel"], chosen["min_component_pixels"])
    gt = {}
    for sample in latter:
        entry = load(args.repo / "thesis-dataset-main/groundtruth" / f"{sample}.json")
        gt[sample] = [{"bbox": [b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]]}
                      for b in entry["bboxes"] if "geometry" in b["type"]]
    test["geometry_second"] = {"pixelmatch": score(latter_boxes, gt, latter)}

    report = {"pixelmatch": {"version": "7.2.0", "threshold": .20, "includeAA": False},
              "comparison": "Retrospective on previously observed data",
              "opencv": cv2.__version__, "splits_sha256": sha(splits / "pairs.json"),
              "trials": trials, "selected": chosen, "test": test}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected": chosen, "test": test}, indent=2))


if __name__ == "__main__":
    main()

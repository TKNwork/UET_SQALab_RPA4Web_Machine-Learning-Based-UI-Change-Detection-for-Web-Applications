"""Convert saved paper results to the unified evaluator's input format."""

import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def export(kind, source, cohort):
    if kind == "visibility":
        for row in load(source):
            yield row["sample"].split("_", 1)[0], [[c["bbox"]] for c in row["candidates"]], [
                {"bbox": t["xyxy"]} for t in row["targets"]
            ]
    elif kind == "content":
        for sample in cohort:
            run = load(source / sample / "inference.json")
            predictions = [[p["envelope"]] for p in run["predictions"] + run["groups"]]
            yield sample, predictions, [{"bbox": t["xyxy"]} for t in load(source / sample / "gt_join.json")]
    else:
        for sample in cohort:
            path = source / f"{sample}.json"
            if not path.is_file():
                continue  # The evaluator will reject missing pairs in the requested split.
            row = load(path)
            predictions = [[r["prediction_region"]] for r in row["prediction_regions"]]
            predictions += [g["member_regions"] for g in row["groups"]["groups"]]
            targets = []
            for target in row["ground_truth"]:
                x, y, w, h = (target["annotation"][key] for key in ("x", "y", "w", "h"))
                targets.append({"bbox": [x, y, x + w, y + h]})
            yield sample, predictions, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--type", required=True, choices=("geometry", "content", "visibility"))
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--manifest", type=Path, default=root / "splits/pairs.json")
    args = parser.parse_args()
    cohorts = ("geometry_first", "geometry_second") if args.type == "geometry" else (args.type,)
    pairs = load(args.manifest)["pairs"]
    selected = [i for i, row in pairs.items() if any(c in row["cohorts"] for c in cohorts)]
    predictions, labels = {}, {}
    for sample, supports, gt in export(args.type, args.source, selected):
        if sample in predictions:
            raise ValueError(f"Duplicate input pair: {sample}")
        predictions[sample] = [{"boxes": boxes} for boxes in supports]
        labels[sample] = gt
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("predictions", predictions), ("labels", labels)):
        (args.output / f"{name}.json").write_text(
            json.dumps({"type": args.type, "pairs": rows}, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()

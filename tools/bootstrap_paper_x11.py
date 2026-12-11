"""Recompute paper metrics and website-cluster bootstrap intervals from saved predictions."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import random
from pathlib import Path
import sys
from urllib.parse import urlsplit


SEED = 20261210
REPLICATES = 10_000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def website_index(root):
    by_id = {}
    for case in (root / "dataset1").iterdir():
        if not case.is_dir() or not (case / "metadata.json").is_file():
            continue
        metadata = read(case / "metadata.json")
        number = int(metadata["pair_id"])
        if number >= 500:
            continue
        hostname = (urlsplit(metadata["environment"]["url"]).hostname or "").removeprefix("www.")
        if not hostname or number in by_id:
            raise ValueError(f"Invalid or repeated pair metadata: {case}")
        by_id[number] = (case.name, hostname)
    if by_id.keys() != set(range(500)):
        raise ValueError("The evaluation must contain exactly IDs 000–499.")
    return by_id


def website_clusters(rows, sites, count):
    grouped = defaultdict(lambda: [0] * count)
    for number, values in rows.items():
        hostname = sites[number][1]
        for i, value in enumerate(values):
            grouped[hostname][i] += value
    return [grouped[key] for key in sorted(grouped)]


def percentile(sorted_values, q):
    position = (len(sorted_values) - 1) * q
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (position - low) * (sorted_values[high] - sorted_values[low])


def bootstrap(clusters, metrics):
    rng = random.Random(SEED)
    total = [sum(column) for column in zip(*clusters)]
    distribution = defaultdict(list)
    for _ in range(REPLICATES):
        draw = rng.choices(clusters, k=len(clusters))
        counts = [sum(column) for column in zip(*draw)]
        for name, numerator, denominator in metrics(counts):
            if denominator:
                distribution[name].append(numerator / denominator)
    intervals = {}
    for name, numerator, denominator in metrics(total):
        values = sorted(distribution[name])
        if len(values) != REPLICATES:
            raise ValueError(f"Undefined {name} in some bootstrap samples")
        intervals[name] = {
            "numerator": numerator, "denominator": denominator, "value": numerator / denominator,
            "ci95": [percentile(values, 0.025), percentile(values, 0.975)],
        }
    return intervals


def content_metrics(t):
    return (("coverage", t[1], t[0]), ("coverage_with_containment", t[2], t[0]))


def visibility_metrics(t):
    targets, predictions, covered, matched = t
    return (("coverage", covered, targets), ("precision", matched, predictions),
            ("recall", matched, targets), ("f1", 2 * matched, targets + predictions))


def report(rows, sites, metric_builder):
    grouped = website_clusters(rows, sites, len(next(iter(rows.values()))))
    return {"pairs": len(rows), "website_clusters": len(grouped),
            "metrics": bootstrap(grouped, metric_builder)}


def visibility_rows(records, sites):
    results, groups = {}, defaultdict(set)
    for item in records:
        number = int(item["sample"].split("_", 1)[0])
        if item["sample"] != sites[number][0] or number in results:
            raise ValueError(f"Unexpected Visibility sample: {item['sample']}")
        results[number] = tuple(len(item[key]) for key in ("targets", "candidates", "covered", "matches"))
        if "split" in item:
            groups[item["split"]].add(number)
    if results.keys() != sites.keys():
        raise ValueError("Inconsistent Content and Visibility sample IDs")
    return results, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pixelmatch-masks", type=Path, help="Optional cached masks from the fixed Pixelmatch run")
    args = parser.parse_args()
    root = args.repo.resolve()
    sys.path.insert(0, str(root))
    from evaluate import score, split_ids
    from tools.export_paper_evaluation import export

    sites = website_index(root)
    manifest = read(root / "splits/pairs.json")["pairs"]
    website_sites = {i: (sample, manifest[f"{i:03d}"]["website"]) for i, (sample, _) in sites.items()}
    split_audit = read(root / "docs/paper-split-audit.json")
    shared_test = {int(i) for i in split_ids(root / "splits", "test", "content", None)}
    common_test = {int(i) for i in split_audit["exposure"]["common_test_ids"]}
    if len(shared_test) != 382 or len(common_test) != 312 or not common_test <= shared_test:
        raise ValueError("Invalid common website test scope")
    content_path = root / "output_dataset1/content/results/restored_inputs/full_hierarchy_ocr_first500_v1"
    content = {}
    for number in sites:
        rows = read(content_path / f"{number:03d}/gt_join.json")
        if any(int(row["pair_id"]) != number for row in rows):
            raise ValueError(f"Content ID mismatch: {number}")
        content[number] = (len(rows), sum(row["grouped_envelope_overlap_covered"] for row in rows),
                           sum(row["grouped_envelope_covered"] for row in rows))
    assert tuple(map(sum, zip(*content.values()))) == (122, 93, 94)
    results = {"Content": report(content, sites, content_metrics)}
    content_test = {}
    for pair, predictions, labels in export("content", content_path, [f"{i:03d}" for i in sorted(shared_test)]):
        result = score(predictions, labels, .30, .50)
        content_test[int(pair)] = tuple(result[k] for k in ("regions", "predictions", "covered", "matched"))
    if tuple(map(sum, zip(*content_test.values()))) != (95, 519, 73, 70):
        raise ValueError("Content test scoring differs from the unified evaluator report")
    tests = {"Content": {"shared_test": report(content_test, website_sites, visibility_metrics)}}
    region_labels = {}
    sources = {
        "Baseline": ("artifacts/visibility_baseline/scores.jsonl", (333, 1540, 100, 92)),
        "Image V2": ("artifacts/visibility_image_v2/scores_strict.json", (333, 1084, 119, 108)),
        "Regions": ("artifacts/visibility_research_v3/scores.json", (333, 2027, 255, 243)),
    }
    for name, (relative, expected) in sources.items():
        source = root / relative
        digest = sha256(source.read_bytes()).hexdigest()
        if digest != split_audit["source_sha256"][relative.removeprefix("artifacts/")]:
            raise ValueError(f"{name} replay differs from the audited source")
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()] \
            if source.suffix == ".jsonl" else read(source)
        scores, splits = visibility_rows(rows, sites)
        assert tuple(map(sum, zip(*scores.values()))) == expected, name
        results[name] = report(scores, sites, visibility_metrics)
        tests[name] = {}
        for split, ids in (("shared_test", shared_test), ("common_test", common_test)):
            subset = {i: scores[i] for i in ids}
            computed = report(subset, website_sites, visibility_metrics)
            expected_split = split_audit["runs"][name][split]
            for metric, data in computed["metrics"].items():
                if abs(data["value"] - expected_split[metric]) > 1e-12:
                    raise ValueError(f"{name}, {split}, {metric} differs from the audit")
            tests[name][split] = computed
        if name == "Regions":
            check = {number: scores[number] for number in splits["check"]}
            assert len(check) == 425 and tuple(map(sum, zip(*check.values()))) == (273, 1615, 203, 196)
            results["Regions check"] = report(check, sites, visibility_metrics)
            region_labels = {record["sample"].split("_", 1)[0]: [{"bbox": t["xyxy"]} for t in record["targets"]]
                             for record in rows}
    if args.pixelmatch_masks:
        from tools.evaluate_pixelmatch_baseline import predictions
        from evaluate import evaluate, summarize

        baseline = read(root / "docs/pixelmatch-baseline-results.json")
        config = baseline["selected"]
        pairs = [f"{i:03d}" for i in sorted(shared_test)]
        proposals = predictions(args.pixelmatch_masks, pairs, config["kernel"], config["min_component_pixels"])
        content_labels = {i: labels for i, _, labels in export("content", content_path, pairs)}
        for kind, labels in (("content", content_labels), ("visibility", region_labels)):
            ids = split_ids(root / "splits", "test", kind, None)
            scored = evaluate(ids, proposals, labels, .30, .50)
            previous = baseline["test"][kind]["pixelmatch"]
            direct = summarize(scored)
            if any(direct[k] != previous[k] for k in ("predictions", "covered", "matched", "regions")):
                raise ValueError(f"Pixelmatch {kind} test scores differ from the archived baseline")
            test_rows = {int(i): tuple(counts[k] for k in ("regions", "predictions", "covered", "matched"))
                         for i, counts in scored.items()}
            name = f"Pixelmatch {kind}"
            tests[name] = {"shared_test": report(test_rows, website_sites, visibility_metrics)}
            if kind == "visibility":
                subset = {i: test_rows[i] for i in common_test}
                tests[name]["common_test"] = report(subset, website_sites, visibility_metrics)
    output = {"seed": SEED, "replicates": REPLICATES, "resampling_unit": "hostname",
              "results": results, "test_intervals_by_normalized_website": tests}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    for name, result in results.items():
        print(name, result["pairs"], result["website_clusters"], {
            metric: [round(100 * x, 2) for x in [values["value"], *values["ci95"]]]
            for metric, values in result["metrics"].items()
        })


if __name__ == "__main__":
    main()

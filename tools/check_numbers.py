"""Check headline numbers against the saved Dataset 1 research records."""

import argparse
import json
from pathlib import Path
import re


def load(repo, name):
    return json.loads((repo / "docs" / name).read_text(encoding="utf-8"))


def percent(value):
    return f"{value * 100:.2f}".replace(".", ",")


def ratio(metric):
    return f"{metric['numerator']}/{metric['denominator']}"


def check_tokens(path, expected):
    text = path.read_text(encoding="utf-8").replace("~", " ")
    actual = set(re.findall(r"\d+/\d+|\d+,\d+|\b\d+ (?=cặp)", text))
    expected = set(expected)
    if unexpected := actual - expected:
        raise ValueError(f"{path.name} has unmapped numbers: {sorted(unexpected)}")
    if missing := expected - actual:
        raise ValueError(f"{path.name} is missing expected numbers: {sorted(missing)}")
    print(f"{path.name}: {len(actual)} distinct values checked")


def main(repo, chapters):
    inventory = load(repo, "paper-evidence-summary.json")["geometry_inventory"]["000-500"]
    geometry_pairs, geometry_regions = inventory["pairs"], inventory["geometry_regions"]
    evidence = (repo / "docs/paper-evaluation.md").read_text(encoding="utf-8")
    historical = re.search(r"\*\*(\d+)/(\d+)\*\* ở tập đầu", evidence)
    if historical is None or int(historical[2]) != geometry_regions:
        raise ValueError("Geometry history and inventory disagree")
    geometry_covered = int(historical[1])
    geometry_ratio = f"{geometry_covered}/{geometry_regions}"
    geometry_rate = percent(geometry_covered / geometry_regions)

    cohorts = load(repo, "x11-test-intervals.json")["test_intervals_by_normalized_website"]
    content = cohorts["Content"]["shared_test"]
    regions = cohorts["Regions"]["common_test"]
    pixelmatch = cohorts["Pixelmatch visibility"]["common_test"]
    content_coverage = content["metrics"]["coverage"]
    regions_coverage = regions["metrics"]["coverage"]
    regions_metrics = regions["metrics"]
    if ratio(regions_coverage) != ratio(pixelmatch["metrics"]["coverage"]) or regions["pairs"] != pixelmatch["pairs"]:
        raise ValueError("Visibility comparison no longer shares scope and coverage")

    timing = load(repo, "paper-split-audit.json")["content_timing"]
    reuse = load(repo, "content-reuse-evaluation.json")["summary"]["test"]
    for mode in ("separate", "reuse"):
        metrics = reuse[mode]["metrics"]
        if (metrics["covered"], metrics["regions"], metrics["pairs"]) != (
            content_coverage["numerator"], content_coverage["denominator"], content["pairs"]
        ):
            raise ValueError(f"Content coverage differs for {mode}")
    if timing["shared_test"]["pairs"] != content["pairs"] or reuse["coverage_changed_samples"]:
        raise ValueError("Content timing or reuse comparison differs from paper scope")
    means = [f"{timing['shared_test'][mode]['mean']:.3f}".replace(".", ",") for mode in ("baseline", "reuse")]

    common = [
        geometry_ratio, geometry_rate, f"{geometry_pairs} ",
        ratio(content_coverage), f"{regions['pairs']} ",
        *(percent(regions_metrics[m]["value"]) for m in ("precision", "recall")),
    ]
    check_tokens(chapters / "tom-tat.tex", [*common, f"{timing['all']['pairs']} "])
    check_tokens(chapters / "07-ket-luan.tex", [
        *common, f"{content['pairs']} ", percent(content_coverage["value"]),
        percent(regions_metrics["f1"]["value"]), percent(pixelmatch["metrics"]["f1"]["value"]),
        ratio(regions_coverage), *means,
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--chapters", type=Path)
    args = parser.parse_args()
    main(args.repo, args.chapters or args.repo / "KLTN_Thay_doi_giao_dien_Web/chapters")

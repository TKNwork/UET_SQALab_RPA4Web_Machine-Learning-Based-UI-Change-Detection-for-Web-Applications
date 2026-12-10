"""Inventory the two Geometry cohorts from screenshot, label and injection metadata."""

import argparse
import json
from collections import Counter
from math import dist, isfinite
from pathlib import Path
from statistics import median, quantiles
from urllib.parse import urlsplit

from PIL import Image

from build_paper_website_split import build


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def index_nodes(nodes):
    index = {}
    for node in nodes:
        selector = node.get("selector")
        if selector:
            index.setdefault(selector, []).append(node)
    return index


def box_values(node):
    bbox = node.get("bbox") or {}
    fields = [bbox.get(key) for key in ("x", "y", "width", "height")]
    if not all(isinstance(value, (int, float)) and isfinite(value) for value in fields):
        return None
    return fields if min(fields[2:]) > 0 else None


def measure_events(case, metadata):
    before = index_nodes(read_json(case / "elements_before.json"))
    after = index_nodes(read_json(case / "elements_after.json"))
    measurements = []
    for change in metadata["changes"]:
        if "geometry" not in change["type"]:
            continue
        selector = change.get("target_selector")
        row = {"selector": selector, "change_types": change["type"]}
        if not isinstance(selector, str) or not selector:
            row["status"] = "missing_or_multiple_target_selectors"
            measurements.append(row)
            continue
        left, right = before.get(selector, []), after.get(selector, [])
        if len(left) != 1 or len(right) != 1:
            row["status"] = "selector_missing_or_nonunique"
        elif metadata["before"]["scroll_y"] != metadata["after"]["scroll_y"]:
            row["status"] = "scroll_changed"
        else:
            a, b = box_values(left[0]), box_values(right[0])
            if a is None or b is None:
                row["status"] = "invalid_dom_box"
            else:
                row["status"] = "measured"
                row["tag"] = left[0].get("tag")
                row["center_displacement_px"] = dist(
                    (a[0] + a[2] / 2, a[1] + a[3] / 2),
                    (b[0] + b[2] / 2, b[1] + b[3] / 2),
                )
                row["absolute_width_delta_px"] = abs(b[2] - a[2])
                row["absolute_height_delta_px"] = abs(b[3] - a[3])
        measurements.append(row)
    return measurements


def inspect_sample(case, annotations, index, geometry):
    metadata = read_json(case / "metadata.json")
    if int(metadata["pair_id"]) != index:
        raise ValueError(f"Metadata ID mismatch: {case}")
    event_types = sorted({kind for change in metadata["changes"] for kind in change["type"]})
    label_types = sorted({kind for box in annotations for kind in box["type"]})
    sizes = []
    for name in ("baseline.png", "inject.png"):
        with Image.open(case / name) as image:
            sizes.append(f"{image.width}×{image.height}")
    hostname = (urlsplit(metadata["environment"]["url"]).hostname or "").removeprefix("www.")
    if not hostname:
        raise ValueError(f"Missing website hostname: {case}")
    events = measure_events(case, metadata)
    target = events[0].get("selector") if len(events) == 1 else None
    exact_regions = sum(box.get("selector") == target for box in geometry) if target else 0
    return {
        "id": f"{index:03d}", "sample": case.name, "website": hostname,
        "before_image_size": sizes[0], "after_image_size": sizes[1],
        "regions": len(geometry),
        "fallback_regions": sum(bool(box.get("fallback")) for box in geometry),
        "multilabel_regions": sum(len(box["type"]) > 1 for box in geometry),
        "label_types": label_types, "injection_types": event_types,
        "injection_records": len(metadata["changes"]),
        "geometry_injections": events,
        "exact_target_selector_regions": exact_regions,
    }


def summarize(rows):
    sites = sorted({row["website"] for row in rows})
    events = [event for row in rows for event in row["geometry_injections"]]
    measured = [event for event in events if event["status"] == "measured"]
    distances = [event["center_displacement_px"] for event in measured]
    quartiles = quantiles(distances, n=4, method="inclusive") if len(distances) > 1 else None
    displacement = {
        "0_to_8_px": sum(value <= 8 for value in distances),
        "over_8_to_32_px": sum(8 < value <= 32 for value in distances),
        "over_32_to_100_px": sum(32 < value <= 100 for value in distances),
        "over_100_px": sum(value > 100 for value in distances),
    }
    return {
        "pairs": len(rows), "websites": len(sites), "website_names": sites,
        "before_image_sizes": Counter(row["before_image_size"] for row in rows),
        "after_image_sizes": Counter(row["after_image_size"] for row in rows),
        "geometry_regions": sum(row["regions"] for row in rows),
        "fallback_geometry_regions": sum(row["fallback_regions"] for row in rows),
        "multilabel_geometry_regions": sum(row["multilabel_regions"] for row in rows),
        "pairs_with_multiple_geometry_regions": sum(row["regions"] > 1 for row in rows),
        "fraction_with_multiple_geometry_regions": (sum(row["regions"] > 1 for row in rows) / len(rows)
                                                     if rows else None),
        "pairs_with_multiple_annotation_types": sum(len(row["label_types"]) > 1 for row in rows),
        "pairs_with_multiple_injection_records": sum(row["injection_records"] > 1 for row in rows),
        "pairs_without_geometry_injection_record": sum(not row["geometry_injections"] for row in rows),
        "all_injection_records": sum(row["injection_records"] for row in rows),
        "geometry_injection_records": len(events),
        "geometry_dom_measurement_status": Counter(event["status"] for event in events),
        "measured_dom_tag_counts": Counter(event["tag"] for event in measured),
        "median_center_displacement_px": median(distances) if distances else None,
        "iqr_center_displacement_px": [quartiles[0], quartiles[2]] if quartiles else None,
        "measured_displacement_bins": displacement,
        "measured_width_or_height_changes_at_least_1_px": sum(
            max(event["absolute_width_delta_px"], event["absolute_height_delta_px"]) >= 1 for event in measured),
        "geometry_regions_with_exact_target_selector": sum(row["exact_target_selector_regions"] for row in rows),
        "pairs_all_regions_have_exact_target_selector": sum(
            row["exact_target_selector_regions"] == row["regions"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--summary-only", action="store_true", help="Omit hostname lists and individual cases")
    args = parser.parse_args()
    repo = args.repo.resolve()
    gt_root = repo / "thesis-dataset-main" / "groundtruth"
    cohorts, _ = build(repo, gt_root)
    datasets = {}
    for name, cohort in (("000-500", "geometry_first"), ("502-1005", "geometry_second")):
        rows = []
        for sample, info in sorted(cohorts.items()):
            if cohort not in info["cohorts"]:
                continue
            annotations = read_json(gt_root / f"{sample}.json")["bboxes"]
            geometry = [box for box in annotations if "geometry" in box["type"]]
            if len(geometry) != info["cohorts"][cohort] or any(
                not all(isfinite(box[key]) for key in ("x", "y", "w", "h")) or min(box["w"], box["h"]) <= 0
                for box in geometry
            ):
                raise ValueError(f"Invalid Geometry annotations for pair {sample}")
            rows.append(inspect_sample(repo / info["dataset"] / info["sample"], annotations, int(sample), geometry))
        datasets[name] = {"summary": summarize(rows), "cases": rows}
    sites = [set(data["summary"]["website_names"]) for data in datasets.values()]
    result = {
        "cohorts": datasets,
        "shared_hostnames": sorted(sites[0] & sites[1]),
        "event_unit": "One metadata changes entry tagged geometry; not a human-reviewed region-to-event mapping",
        "website_unit": "URL hostname with a single leading www. removed",
    }
    if args.summary_only:
        result["cohorts"] = {name: {"summary": {k: v for k, v in group["summary"].items() if k != "website_names"}}
                             for name, group in datasets.items()}
        result["shared_hostname_count"] = len(result.pop("shared_hostnames"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    for name, data in datasets.items():
        print(name, json.dumps({key: value for key, value in data["summary"].items()
                               if key != "website_names"}, ensure_ascii=False))
    print("Shared hostnames:", len(sites[0] & sites[1]))


if __name__ == "__main__":
    main()

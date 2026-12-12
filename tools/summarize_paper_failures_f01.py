"""Summarize stored diagnostics and render six examples without running inference."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rect(annotation):
    x, y, w, h = (annotation[key] for key in ("x", "y", "w", "h"))
    return [x, y, x + w, y + h]


def intersects(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def render(root, figure, cases, rejected_bbox):
    width, height, gap = 380, 174, 10
    canvas = Image.new("RGB", (1590, 918), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 31)
    small = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 27)
    ink, target_color, prediction_color = "#17263a", "#00796e", "#a64a00"
    draw.text((18, 7), "Nhãn chuẩn (liền)", font=small, fill=target_color)
    draw.text((313, 7), "Dự đoán (liền)", font=small, fill=prediction_color)
    draw.text((558, 7), "Bị lọc (nét đứt)", font=small, fill=ink)

    for i, (sample, title, focus, targets, predictions) in enumerate(cases):
        directory, = (root / "dataset1").glob(f"{sample}_*")
        x, y = 18 + (i % 2) * 784, 57 + (i // 2) * 285
        before_path, after_path = (directory / name for name in ("baseline.png", "inject.png"))
        with Image.open(before_path) as before, Image.open(after_path) as after:
            common_width = min(before.width, after.width)
            common_height = min(before.height, after.height)
            scale = min(width / (focus[2] - focus[0] + 72), height / (focus[3] - focus[1] + 48), 3.3)
            crop_width = min(common_width, round(width / scale))
            crop_height = min(common_height, round(height / scale))
            if crop_width == 0 or crop_height == 0:
                raise ValueError(f"Empty shared crop for {sample}")
            left = max(0, min(round((focus[0] + focus[2] - crop_width) / 2), common_width - crop_width))
            top = max(0, min(round((focus[1] + focus[3] - crop_height) / 2), common_height - crop_height))
            clip = (left, top, left + crop_width, top + crop_height)
            for side, image in enumerate((before, after)):
                offset = x + side * (width + gap)
                draw.text((offset, y), ("Ảnh chuẩn", "Ảnh kiểm thử")[side], font=small, fill=ink)
                panel = image.convert("RGB").crop(clip).resize((width, height), Image.Resampling.LANCZOS)
                overlay = ImageDraw.Draw(panel)

                def scaled(box):
                    return (
                        round((box[0] - left) * width / crop_width),
                        round((box[1] - top) * height / crop_height),
                        round((box[2] - left) * width / crop_width),
                        round((box[3] - top) * height / crop_height),
                    )

                for boxes, color in ((predictions, prediction_color), (targets, target_color)):
                    for box in boxes:
                        if intersects(box, clip):
                            coords = scaled(box)
                            overlay.rectangle(coords, outline="white", width=7)
                            overlay.rectangle(coords, outline=color, width=4)
                if sample == "043" and side == 0:
                    x0, y0, x1, y1 = scaled(rejected_bbox)
                    for x_start in range(x0, x1, 14):
                        for edge in (y0, y1):
                            segment = (x_start, edge, min(x_start + 7, x1), edge)
                            overlay.line(segment, fill="white", width=7)
                            overlay.line(segment, fill=ink, width=4)
                    for y_start in range(y0, y1, 14):
                        for edge in (x0, x1):
                            segment = (edge, y_start, edge, min(y_start + 7, y1))
                            overlay.line(segment, fill="white", width=7)
                            overlay.line(segment, fill=ink, width=4)
                canvas.paste(panel, (offset, y + 37))
                draw.rectangle((offset, y + 37, offset + width, y + 37 + height), outline="#87919b")
        draw.text((x, y + 219), title, font=font, fill=ink)
    canvas.save(figure, optimize=True)


def summarize(root, output, figure):
    geometry = root / "results/geometry/e01-replay-d9ad4ef/per_sample"
    content = root / "output_dataset1/content/results/restored_inputs/full_hierarchy_ocr_first500_v1"
    visibility = root / "artifacts/visibility_research_v3/scores.json"
    rows = []
    cases = []
    rejected_bbox = None

    def record(branch, sample, unit, index, outcome, diagnostic, box, evidence):
        rows.append((branch, sample, unit, index, outcome, diagnostic, *box, evidence))

    for path in sorted(geometry.glob("*.json")):
        item = read(path)
        sample = item["pair_id"]
        result = item["union_support"]
        boxes = [p["prediction_region"] for p in item["prediction_regions"]]
        evidence = path.relative_to(root).as_posix()
        for row in result["gt_coverage"]:
            index = row["original_gt_index"]
            annotation = item["ground_truth"][row["gt_index"]]
            assert annotation["original_gt_index"] == index
            box = rect(annotation["annotation"])
            touching = [p for p in boxes if intersects(p, box)]
            if row["covered"]:
                diagnostic = "singleton_support" if row["single_prediction_indices"] else "group_support_only"
            else:
                diagnostic = "intersecting_singleton_below_threshold" if touching else "no_intersecting_singleton"
            record("geometry_cached", sample, "gt", index, "covered" if row["covered"] else "missed", diagnostic, box, evidence)
            if (sample, index) in {("062", 2), ("081", 0)}:
                assert not row["covered"]
                title = f"Geometry {sample} · " + ("Không có hộp giao" if not touching else "Hộp giao dưới ngưỡng")
                focus = [box[0] - 120, *box[1:]] if sample == "062" else box
                cases.append((sample, title, focus, [box], touching))

    for row in read(content / "gt_join.json"):
        sample, index, box = row["pair_id"], row["original_gt_index"], row["xyxy"]
        covered = row["grouped_envelope_overlap_covered"]
        comparisons = [link["comparison"] for link in row["pair_links"]]
        if covered:
            diagnostic = "overlap_rule_pass"
        elif not comparisons:
            diagnostic = "no_qualifying_linked_pair"
        elif all(pair["state"] == "same_text" for pair in comparisons):
            diagnostic = "linked_ocr_text_equal"
        else:
            diagnostic = "other_uncovered_pair_evidence"
        record("content", sample, "gt", index, "covered" if covered else "missed", diagnostic, box, (content / "gt_join.json").relative_to(root).as_posix())
        if (sample, index) in {("026", 0), ("075", 0)}:
            assert not covered
            title = f"Content {sample} · " + ("Thiếu cặp liên kết" if not comparisons else "OCR cho cùng văn bản")
            cases.append((sample, title, box, [box], []))

    for item in read(visibility):
        sample = item["sample"][:3]
        matches = item["matches"]
        matched_candidates = {c for c, _ in matches}
        matched_targets = {t for _, t in matches}
        covered = set(item["covered"])
        valid_candidates = {link["candidate"] for link in item["links"] if link["passes"]}
        evidence = visibility.relative_to(root).as_posix()
        for i, target in enumerate(item["targets"]):
            box = target["xyxy"]
            outcome = "matched" if i in matched_targets else "missed"
            diagnostic = "assigned" if i in matched_targets else ("valid_link_unassigned" if i in covered else "no_valid_link")
            record("visibility", sample, "gt", target["original_gt_index"], outcome, diagnostic, box, evidence)
            if (sample, i) == ("043", 0):
                assert diagnostic == "no_valid_link" and not item["candidates"]
                proposal = read(visibility.parent / "proposals" / f"{item['sample']}.json")
                rejected, = proposal["pools"]["difference_9x5"]
                similarity = rejected["image_evidence"]["similarity"]
                assert rejected["side"] == "before" and intersects(rejected["bbox"], box)
                assert similarity >= 0.65 and math.isclose(similarity, 0.6547, abs_tol=0.00005)
                rejected_bbox = rejected["bbox"]
                cases.append((sample, f"Visibility {sample} · Bị lọc do ảnh tương đồng", box, [box], []))
        for i, candidate in enumerate(item["candidates"]):
            box = candidate["bbox"]
            outcome = "matched" if i in matched_candidates else "unmatched"
            diagnostic = "assigned" if i in matched_candidates else ("valid_link_unassigned" if i in valid_candidates else "no_valid_link")
            record("visibility", sample, "prediction", i, outcome, diagnostic, box, evidence)
            if (sample, i) == ("038", 0):
                assert diagnostic == "no_valid_link"
                cases.append((sample, f"Visibility {sample} · Hộp không khớp nhãn", box, [], [box]))

    counts = Counter((row[0], row[2], row[4], row[5]) for row in rows)
    expected = {("geometry_cached", "gt"): 270, ("content", "gt"): 122, ("visibility", "gt"): 333, ("visibility", "prediction"): 2027}
    assert Counter((row[0], row[2]) for row in rows) == expected
    assert len(cases) == 6 and rejected_bbox is not None
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("branch", "sample", "unit", "index", "outcome", "diagnostic", "x0", "y0", "x1", "y1", "source"))
        writer.writerows(rows)
    render(root, figure, cases[:4] + sorted(cases[4:], key=lambda case: case[0], reverse=True), rejected_bbox)
    for key, value in sorted(counts.items()):
        print(*key, value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--repo", type=Path, default=root)
    parser.add_argument("--csv", type=Path, default=root / "docs/paper-f01-cases.csv")
    parser.add_argument("--figure", type=Path, default=root / "KLTN_Thay_doi_giao_dien_Web/figures/phan-tich-loi.png")
    args = parser.parse_args()
    summarize(args.repo, args.csv, args.figure)

"""Summarize stored diagnostics and render six examples without running inference."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rect(annotation):
    x, y, w, h = (annotation[key] for key in ("x", "y", "w", "h"))
    return [x, y, x + w, y + h]


def intersects(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def render(root, figure, cases):
    panel_width, panel_height = 775, 176
    canvas = Image.new("RGB", (1590, 812), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 34)
    small = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 29)
    ink, target_color, prediction_color = "#17263a", "#00978c", "#e98517"
    draw.text((18, 8), "Nhãn chuẩn", font=font, fill="#006c65")
    draw.text((245, 8), "Dự đoán", font=font, fill="#9a4b00")
    draw.text((790, 8), "Ảnh chuẩn (trái) và ảnh kiểm thử (phải)", font=small, fill=ink)

    for i, (sample, title, focus, targets, predictions) in enumerate(cases):
        directory, = (root / "dataset1").glob(f"{sample}_*")
        x = 18 + (i % 2) * (panel_width + 7)
        y = 65 + (i // 2) * 248
        draw.text((x, y), title, font=font, fill=ink)
        width, height = 380, panel_height
        extent_x = focus[2] - focus[0]
        extent_y = focus[3] - focus[1]
        scale = min(width / (extent_x + 72), height / (extent_y + 48), 3.3)
        crop_width, crop_height = round(width / scale), round(height / scale)
        for side, filename in enumerate(("baseline.png", "inject.png")):
            with Image.open(directory / filename) as image:
                left = max(0, min(round((focus[0] + focus[2] - crop_width) / 2), image.width - crop_width))
                top = max(0, min(round((focus[1] + focus[3] - crop_height) / 2), image.height - crop_height))
                clip = (left, top, left + crop_width, top + crop_height)
                panel = image.convert("RGB").crop(clip).resize((width, height), Image.Resampling.LANCZOS)
            overlay = ImageDraw.Draw(panel)
            for boxes, color in ((predictions, prediction_color), (targets, target_color)):
                for box in boxes:
                    if not intersects(box, clip):
                        continue
                    coords = (
                        round((box[0] - left) * width / crop_width), round((box[1] - top) * height / crop_height),
                        round((box[2] - left) * width / crop_width), round((box[3] - top) * height / crop_height),
                    )
                    overlay.rectangle(coords, outline=ink, width=7)
                    overlay.rectangle(coords, outline=color, width=4)
            offset = x + side * (width + 12)
            canvas.paste(panel, (offset, y + 46))
            draw.rectangle((offset - 1, y + 45, offset + width, y + 46 + height), outline="#87919b")
    canvas.save(figure, optimize=True)


def summarize(root, output, figure):
    geometry = root / "results/geometry/e01-replay-d9ad4ef/per_sample"
    content = root / "output_dataset1/content/results/restored_inputs/full_hierarchy_ocr_first500_v1"
    visibility = root / "artifacts/visibility_research_v3/scores.json"
    rows = []
    cases = []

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
                cases.append((sample, f"Visibility {sample} · Không có ứng viên", box, [box], []))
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
    assert len(cases) == 6
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("branch", "sample", "unit", "index", "outcome", "diagnostic", "x0", "y0", "x1", "y1", "source"))
        writer.writerows(rows)
    render(root, figure, cases[:4] + sorted(cases[4:], key=lambda case: case[0], reverse=True))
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

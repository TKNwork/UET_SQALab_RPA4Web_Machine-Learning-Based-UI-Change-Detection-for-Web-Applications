"""Render thesis figure panels from original screenshots and stored box coordinates."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont


WIDTH = 1600
INK = "#172b3c"
PANEL = "#edf3f6"
COLORS = {"C": "#633884", "B": "#05759a", "T": "#c48004", "G": "#ad391c", "U": "#1b7453"}
BRITANNICA_CROP = (205, 93, 1325, 398)
SAMPLES = (
    ("dataset1", "355", "geometry", "Hình học"),
    ("dataset1", "047", "content", "Nội dung văn bản"),
    ("dataset1", "267", "visibility", "Trạng thái hiển thị"),
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def box_xyxy(row):
    return row["x"], row["y"], row["x"] + row["w"], row["y"] + row["h"]


def font(size, bold=False):
    path = Path("C:/Windows/Fonts") / ("segoeuib.ttf" if bold else "segoeui.ttf")
    return ImageFont.truetype(str(path), size)


def text(draw, x, y, value, size=33, bold=False):
    draw.text((x, y), value, font=font(size, bold), fill=INK)


def tag(draw, x, y, value, color):
    face = font(32, True)
    width = draw.textlength(value, font=face)
    draw.rounded_rectangle((x, y, x + width + 20, y + 43), radius=4, fill=color)
    draw.text((x + 10, y), value, font=face, fill="white")


def dashed(draw, box, color, dash=16, gap=7, width=4):
    x0, y0, x1, y1 = box
    for x in range(x0, x1, dash + gap):
        for y in (y0, y1):
            draw.line((x, y, min(x1, x + dash), y), fill=color, width=width)
    for y in range(y0, y1, dash + gap):
        for x in (x0, x1):
            draw.line((x, y, x, min(y1, y + dash)), fill=color, width=width)


def paste_crop(canvas, source, crop, x, y, width):
    with Image.open(source) as image:
        region = image.convert("RGB").crop(crop)
    factor = width / region.width
    canvas.paste(region.resize((width, round(region.height * factor)), Image.Resampling.LANCZOS), (x, y))
    def transform(box):
        left, top, right, bottom = box
        return (round(x + (left - crop[0]) * factor), round(y + (top - crop[1]) * factor),
                round(x + (right - crop[0]) * factor), round(y + (bottom - crop[1]) * factor))
    return transform


def britannica(root):
    evidence = read(root / "artifacts/motivation-example/evidence.json")
    case = root / "dataset1" / evidence["pair"]
    run = evidence["runs"]["full"]
    matches = {entry["before_id"]: entry for entry in run["inference"]["matched_pairs"]}
    envelope = next(row["prediction_region"] for row in run["evaluation"]["prediction_regions"]
                    if row["before_id"] == "fused_33")
    annotations = read(root / "thesis-dataset-main/groundtruth/031.json")["bboxes"]
    return case, matches, envelope, annotations


def draw_motivation(root, output):
    case, matches, envelope, annotations = britannica(root)
    canvas = Image.new("RGB", (WIDTH, 1106), "white")
    draw = ImageDraw.Draw(canvas)
    text(draw, 32, 16, "Nút đăng ký dịch chuyển 400 px", 45, True)
    for x, key, label in (
        (32, "C", "Khung"), (280, "B", "Nút"), (470, "T", "Nhãn OCR"),
        (760, "G", "Chú thích"), (1060, "U", "Hộp bao dự đoán"),
    ):
        tag(draw, x, 88, key, COLORS[key])
        text(draw, x + 59, 88, label)
    for idx, (side, filename, y, label) in enumerate((
        ("before", "baseline.png", 200, "(a) Ảnh chuẩn"),
        ("after", "inject.png", 670, "(b) Ảnh kiểm thử"),
    )):
        text(draw, 32, y - 53, label, 36, True)
        transform = paste_crop(canvas, case / filename, BRITANNICA_CROP, 32, y, WIDTH - 64)
        banner, button, ocr = [transform(matches[key][f"{side}_bbox"])
                               for key in ("fused_6", "fused_33", "fused_15")]
        prediction = transform(envelope)
        annotation = transform(box_xyxy(annotations[idx]))
        dashed(draw, banner, COLORS["C"])
        dashed(draw, prediction, COLORS["U"], dash=21, gap=8, width=5)
        draw.rectangle(button, outline=COLORS["B"], width=5)
        dashed(draw, annotation, COLORS["G"], dash=7, gap=6, width=5)
        draw.rectangle(ocr, outline=COLORS["T"], width=4)
        tag(draw, banner[0] + 5, banner[1] + 7, "C", COLORS["C"])
        tag(draw, button[0], button[3] + 9, f"B / G{idx}", COLORS["B"])
        tag(draw, ocr[0] + 75, ocr[1] - 50, "T", COLORS["T"])
        tag(draw, (prediction[0] + prediction[2]) // 2, prediction[3] + 9, "U", COLORS["U"])
    canvas.save(output / "britannica-doi-sanh.png", dpi=(300, 300))


def draw_pixelmatch(root, output):
    case, matches, envelope, _ = britannica(root)
    # Retain the original Pixelmatch result exactly in the first panel.
    original = subprocess.check_output([
        "git", "-C", str(root), "show",
        "d9ad4ef:KLTN_Thay_doi_giao_dien_Web/figures/britannica-pixelmatch.png",
    ])
    canvas = Image.new("RGB", (WIDTH, 1040), "white")
    draw = ImageDraw.Draw(canvas)
    text(draw, 32, 14, "(a) Pixelmatch — Bản đồ sai khác", 38, True)
    with Image.open(BytesIO(original)) as image:
        region = image.convert("RGB").crop((55, 168, 1150, 456))
    canvas.paste(region.resize((WIDTH - 64, 404), Image.Resampling.LANCZOS), (32, 72))
    text(draw, 32, 510, "(b) Đối sánh — Hai vị trí của cùng một nút", 38, True)
    transform = paste_crop(canvas, case / "inject.png", BRITANNICA_CROP, 32, 565, WIDTH - 64)
    button = matches["fused_33"]
    before, after = [transform(button[f"{side}_bbox"]) for side in ("before", "after")]
    union = transform(envelope)
    dashed(draw, union, COLORS["U"], width=5)
    for box, label in ((before, "B trước"), (after, "B sau")):
        draw.rectangle(box, outline=COLORS["B"], width=5)
        tag(draw, box[0], box[3] + 12, label, COLORS["B"])
    tag(draw, (union[0] + union[2]) // 2, union[3] + 12, "U", COLORS["U"])
    text(draw, 32, 993, "G0, G1 là vùng chú thích. U là hộp bao dự đoán.")
    canvas.save(output / "britannica-pixelmatch.png", dpi=(300, 300))


def crop_around(box, image_size):
    x0, y0, x1, y1 = box
    width, height = image_size
    width_crop = min(width, max(410, x1 - x0 + 72))
    height_crop = min(height, max(140, y1 - y0 + 40))
    left = max(0, min(width - width_crop, (x0 + x1 - width_crop) // 2))
    top = max(0, min(height - height_crop, (y0 + y1 - height_crop) // 2))
    return left, top, left + width_crop, top + height_crop


def draw_dataset(root, output):
    canvas = Image.new("RGB", (WIDTH, 77 + len(SAMPLES) * 310), "white")
    draw = ImageDraw.Draw(canvas)
    columns = (32, 824)
    text(draw, columns[0], 10, "Ảnh chuẩn", 42, True)
    text(draw, columns[1], 10, "Ảnh kiểm thử", 42, True)
    for index, (dataset, pair, kind, label) in enumerate(SAMPLES):
        case, = (root / dataset).glob(f"{pair}_*")
        annotations = read(root / "thesis-dataset-main/groundtruth" / f"{pair}.json")["bboxes"]
        boxes = [box_xyxy(row) for row in annotations if kind in row["type"] and not row.get("fallback")]
        if kind == "geometry":
            before_box, after_box = boxes
        else:
            before_box = after_box = boxes[0]
        extent = (min(before_box[0], after_box[0]), min(before_box[1], after_box[1]),
                  max(before_box[2], after_box[2]), max(before_box[3], after_box[3]))
        y = 77 + index * 310
        draw.rectangle((20, y, WIDTH - 20, y + 293), fill=PANEL)
        text(draw, 32, y + 8, f"{pair}  {label}", 35, True)
        with Image.open(case / "baseline.png") as image:
            crop = crop_around(extent, image.size)
        crop_width, crop_height = crop[2] - crop[0], crop[3] - crop[1]
        panel_width = min(744, round(232 * crop_width / crop_height))
        for x, name, box in zip(columns, ("baseline.png", "inject.png"), (before_box, after_box)):
            transform = paste_crop(canvas, case / name, crop, x, y + 53, panel_width)
            dashed(draw, transform(box), COLORS["G"], width=5)
    canvas.save(output / "vi-du-du-lieu-kiem-thu.png", dpi=(300, 300))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw_motivation(args.repo, args.output)
    draw_pixelmatch(args.repo, args.output)
    draw_dataset(args.repo, args.output)


if __name__ == "__main__":
    main()

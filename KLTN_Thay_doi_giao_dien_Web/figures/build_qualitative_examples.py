"""Render paper examples from saved predictions and their original screenshot pairs."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def envelope(boxes):
    return [func(b[i] for b in boxes) for i, func in enumerate((min, min, max, max))]


def render(folder, target, support, endpoints, output):
    # G uses a solid outline. D is dashed and T is inset for the text boxes.
    ink, green, orange, blue = "#182a3d", "#008477", "#d25e00", "#245dcc"
    left, top, right, bottom = envelope([target, support])
    width, height = right-left+90, bottom-top+76
    width = max(width, 3.15*height)
    height = max(height, width/3.15)
    width, height = round(width), round(height)
    canvas = Image.new("RGB", (1600, 337), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 32)
    for column, (filename, title) in enumerate((("baseline.png", "Ảnh chuẩn"), ("inject.png", "Ảnh kiểm thử"))):
        with Image.open(folder / filename) as source:
            x = max(0, min(round((left+right-width)/2), source.width-width))
            y = max(0, min(round((top+bottom-height)/2), source.height-height))
            clip = (x, y, min(x+width, source.width), min(y+height, source.height))
            panel = source.convert("RGB").crop(clip).resize((770, 245), Image.Resampling.LANCZOS)
        position = 17 + 796 * column
        draw.text((position, 1), title, font=font, fill=ink)
        canvas.paste(panel, (position, 42))
        image_draw = ImageDraw.Draw(canvas)
        def scaled(rect):
            return tuple(round((v - clip[i % 2]) * (770 if i % 2 == 0 else 245)
                               / (clip[i % 2 + 2] - clip[i % 2]))
                         + (position if i % 2 == 0 else 42) for i, v in enumerate(rect))
        target_box = scaled(target)
        image_draw.rectangle(target_box, outline=green, width=4)
        if target_box[2] - target_box[0] < 26:
            image_draw.text((target_box[2] + 4, target_box[1] - 10), "G", font=font, fill=green)
        x0, y0, x1, y1 = scaled(support)
        # Offset only the stroke so coincident prediction and GT boundaries remain legible.
        x0, y0, x1, y1 = x0 - 3, y0 - 3, x1 + 3, y1 + 3
        for edge in (y0, y1):
            for x in range(x0, x1, 26):
                image_draw.line((x, edge, min(x + 15, x1), edge), fill=orange, width=5)
        for edge in (x0, x1):
            for y in range(y0, y1, 26):
                image_draw.line((edge, y, edge, min(y + 15, y1)), fill=orange, width=5)
        if endpoints:
            x0, y0, x1, y1 = scaled(endpoints[column])
            image_draw.rectangle((x0+3, y0+3, x1-3, y1-3), outline=blue, width=3)
    draw.text((17, 299), "G  Nhãn chuẩn", font=font, fill=green)
    draw.text((360, 299), "D  Dự đoán", font=font, fill=orange)
    if endpoints:
        draw.text((695, 299), "T  Hộp văn bản trên từng ảnh", font=font, fill=blue)
    canvas.save(output, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.repo
    content = root / "output_dataset1/content/results/restored_inputs/full_hierarchy_ocr_first500_v1"
    for sample in ("047", "099"):
        directory, = (root / "dataset1").glob(f"{sample}_*")
        target = next(t for t in read(content / sample / "gt_join.json") if t["original_gt_index"] == 0)
        assert any(link["kind"] == "singleton" and link["prediction_indices"] == [0]
                   and link["envelope"]["overlap_pass"] for link in target["prediction_links"])
        pred = read(content / sample / "inference.json")["predictions"][0]
        render(directory, target["xyxy"], pred["envelope"], [pred["before_bbox"], pred["after_bbox"]],
               args.output / f"vi-du-content-{sample}.png")

    results = {r["sample"][:3]: r for r in read(root / "artifacts/visibility_research_v3/scores.json")}
    for sample, index in (("001", 0), ("038", 0)):
        row = results[sample]
        matched = {p: t for p, t in row["matches"]}
        if sample == "001":
            target = row["targets"][matched[index]]["xyxy"]
        else:
            if index in matched or len(row["targets"]) != 1:
                raise ValueError("Visibility 038 no longer matches the documented case")
            target = row["targets"][0]["xyxy"]
        render(root / "dataset1" / row["sample"], target, row["candidates"][index]["bbox"], None,
               args.output / f"vi-du-visibility-{sample}.png")


if __name__ == "__main__":
    main()

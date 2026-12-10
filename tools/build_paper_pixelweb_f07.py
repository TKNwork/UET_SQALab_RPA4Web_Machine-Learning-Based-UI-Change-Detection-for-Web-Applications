"""Render selected PixelWeb-1K bounding boxes for the thesis."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def render(source, output, font_path):
    manifest = json.loads((source / "source.json").read_text(encoding="utf-8"))
    caption_font = ImageFont.truetype(str(font_path), 37)
    label_font = ImageFont.truetype(str(font_path), 32)
    panel_width, panel_height = 450, 974
    gap, margin, top = 22, 12, 66
    samples = manifest["samples"]
    canvas = Image.new(
        "RGB", (2 * margin + len(samples) * (panel_width + gap) - gap, top + panel_height + 12),
        "white",
    )
    draw = ImageDraw.Draw(canvas)

    for column, sample in enumerate(samples):
        sample_id = sample["id"]
        for name, file in sample["files"].items():
            path = source / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != file["sha256"]:
                raise ValueError(f"Source checksum mismatch for {path}")
        boxes = json.loads((source / f"{sample_id}-bbox.json").read_text(encoding="utf-8"))
        classes = json.loads((source / f"{sample_id}-class.json").read_text(encoding="utf-8"))
        with Image.open(source / f"{sample_id}-screenshot.png") as screenshot:
            width, height = screenshot.size
            if round(height * panel_width / width) != panel_height:
                raise ValueError(f"Unexpected aspect ratio in sample {sample_id}")
            panel = screenshot.convert("RGB").resize(
                (panel_width, panel_height), Image.Resampling.LANCZOS
            )
        left = margin + column * (panel_width + gap)
        draw.text(
            (left + panel_width / 2, 29), f"Mẫu {sample_id}",
            fill="#172b3c", font=caption_font, anchor="mm",
        )
        canvas.paste(panel, (left, top))
        draw.rectangle(
            (left - 1, top - 1, left + panel_width, top + panel_height),
            outline="#718090", width=2,
        )

        for index in sample["box_indices"]:
            x, y, w, h = boxes[index]
            if not (w > 0 and h > 0 and 0 <= x < x + w <= width and 0 <= y < y + h <= height):
                raise ValueError(f"Invalid box {index} in sample {sample_id}")
            x0 = left + round(x * panel_width / width)
            x1 = left + round((x + w) * panel_width / width)
            y0 = top + round(y * panel_height / height)
            y1 = top + round((y + h) * panel_height / height)
            draw.rectangle((x0, y0, x1, y1), outline="#172b3c", width=8)
            draw.rectangle((x0 + 2, y0 + 2, x1 - 2, y1 - 2), outline="#ffdf5c", width=4)

            label = classes[index]
            label_height = 42
            label_width = round(draw.textlength(label, font=label_font)) + 16
            label_top = y0 - label_height
            if index in sample.get("labels_below", []) or label_top < top:
                label_top = y1
            label_left = max(left, x1 - label_width)
            draw.rectangle(
                (label_left, label_top, label_left + label_width, label_top + label_height),
                fill="#172b3c",
            )
            draw.text(
                (label_left + 8, label_top + label_height / 2), label,
                font=label_font, fill="white", anchor="lm",
            )

    canvas.save(output, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    figures = Path(__file__).resolve().parents[1] / "KLTN_Thay_doi_giao_dien_Web/figures"
    parser.add_argument("--source", type=Path, default=figures / "pixelweb-1k")
    parser.add_argument("--output", type=Path, default=figures / "pixelweb-1k-examples.png")
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/segoeuib.ttf"))
    args = parser.parse_args()
    render(args.source, args.output, args.font)

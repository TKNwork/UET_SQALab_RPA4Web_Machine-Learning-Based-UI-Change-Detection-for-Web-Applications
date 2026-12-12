"""Draw a single Dataset 1 diagnostic from archived boxes on a common crop."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def draw_dashed(draw, box, color):
    x0, y0, x1, y1 = box
    for x in range(x0, x1, 20):
        for y in (y0, y1):
            draw.line((x, y, min(x + 12, x1), y), fill=color, width=4)
    for y in range(y0, y1, 20):
        for x in (x0, x1):
            draw.line((x, y, x, min(y + 12, y1)), fill=color, width=4)


def render(repo, data, output, font_path):
    sample = data["sample"]
    left, top, right, bottom = 574, 63, 795, 121
    width, height = 580, 152
    offsets = (274, 874)
    sample_dir = repo / "dataset1" / sample
    backgrounds = []
    for name in ("baseline.png", "inject.png"):
        path = sample_dir / name
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != data["sources"][name]:
                raise ValueError(f"Screenshot differs from saved sample: {path}")
        with Image.open(path) as img:
            backgrounds.append(img.convert("RGB").crop((left, top, right, bottom))
                               .resize((width, height), Image.Resampling.LANCZOS))

    ink, label, prediction = "#17263a", "#00776b", "#ae4d00"
    canvas = Image.new("RGB", (1474, 798), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(str(font_path), 32)
    draw.text((offsets[0], 4), "Ảnh chuẩn", font=font, fill=ink)
    draw.text((offsets[1], 4), "Ảnh kiểm thử", font=font, fill=ink)

    def scaled(box):
        x0, y0, x1, y1 = box
        if x1 <= left or x0 >= right or y1 <= top or y0 >= bottom:
            return None
        return (max(0, round((x0-left)*width/(right-left))),
                max(0, round((y0-top)*height/(bottom-top))),
                min(width-1, round((x1-left)*width/(right-left))),
                min(height-1, round((y1-top)*height/(bottom-top))))

    for row, name in enumerate(("Pixelmatch", "Baseline", "Image V2", "Regions")):
        y = 50 + 174 * row
        draw.text((10, y + 50), name, font=font, fill=ink)
        if not data["methods"][name]:
            draw.text((10, y + 92), "Không xuất hộp", font=font, fill=ink)
        for side, base, x in zip(("before", "after"), backgrounds, offsets, strict=True):
            panel = base.copy()
            overlay = ImageDraw.Draw(panel)
            if data["ground_truth"]["side"] == side:
                overlay.rectangle(scaled(data["ground_truth"]["box"]), outline=label, width=5)
            for candidate in data["methods"][name]:
                coords = scaled(candidate["box"])
                if candidate["side"] in (side, "both") and coords is not None:
                    x0,y0,x1,y1=coords
                    draw_dashed(overlay, (max(0,x0-4),max(0,y0-4),min(width-1,x1+4),min(height-1,y1+4)), prediction)
            canvas.paste(panel, (x, y))
            draw.rectangle((x,y,x+width,y+height), outline="#a1abb2")
    draw.text((274,748), "Nét liền xanh: nhãn chuẩn", font=font, fill=label)
    draw.text((874,748), "Nét đứt cam: hộp dự đoán", font=font, fill=prediction)
    canvas.save(output,optimize=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--evidence",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--font",type=Path,default=Path("C:/Windows/Fonts/segoeui.ttf"))
    args=parser.parse_args()
    render(args.repo,json.loads(args.evidence.read_text(encoding="utf-8")),args.output,args.font)

"""Render precision–recall operating points from the saved Dataset 1 comparison."""

import argparse
import csv
import json
from pathlib import Path


def render(result):
    lines = [
        r"\begin{tikzpicture}[x=.111cm,y=.235cm,font=\footnotesize]",
        r"\foreach \v in {0,5,10,15,20} {",
        r"  \draw[black!18] (0,\v) -- (100,\v);",
        r"  \node[anchor=east] at (-1,\v) {\v};}",
        r"\foreach \v in {0,20,40,60,80,100} {",
        r"  \draw[black!18] (\v,0) -- (\v,20);",
        r"  \node[anchor=north] at (\v,-.4) {\v};}",
        r"\draw[->] (0,0) -- (102,0);",
        r"\draw[->] (0,0) -- (0,21);",
        r"\node at (50,-3.5) {Recall (\%)};",
        r"\node[rotate=90] at (-10,10) {Precision (\%)};",
    ]
    rows = (
        ("content", "stored_pipeline", r"\bullet", 14, 26, "Content, đối sánh OCR"),
        ("content", "pixelmatch", r"\circ", 14, 23, "Content, Pixelmatch"),
        ("visibility", "stored_pipeline", r"\nabla", 59, 26, "Visibility, Regions"),
        ("visibility", "pixelmatch", r"\triangle", 59, 23, "Visibility, Pixelmatch"),
    )
    for branch, method, mark, x, y, label in rows:
        row = result["test"][branch][method]
        if row["pairs"] != 382:
            raise ValueError(f"Expected 382 test pairs for {branch}/{method}")
        recall, precision = (row[metric] * 100 for metric in ("recall", "precision"))
        if not (0 <= recall <= 100 and 0 <= precision <= 20):
            raise ValueError(f"Point outside chart for {branch}/{method}")
        lines.append(rf"\node[inner sep=0pt] at ({recall:.3f},{precision:.3f}) {{$ {mark} $}};")
        lines.append(rf"\node[anchor=west] at ({x},{y}) {{$ {mark} $\enspace {label}}};")
    return "\n".join([*lines, r"\end{tikzpicture}"]) + "\n"



def render_regions_curve(rows):
    selected = sorted(
        (row for row in rows if row["branch"] == "difference_9x5"),
        key=lambda row: float(row["threshold"]),
    )
    if [float(row["threshold"]) for row in selected] != [0.45, 0.65, 0.85, 0.95]:
        raise ValueError("Expected four saved thresholds for Regions 9 × 5")
    if {int(row["gt"]) for row in selected} != {60}:
        raise ValueError("Expected the same 60 Regions development labels at each threshold")
    points = [(float(row["recall"]) * 100, float(row["precision"]) * 100 - 8) for row in selected]
    if not all(0 <= x <= 100 and 0 <= y <= 5 for x, y in points):
        raise ValueError("A development result is outside the chart")
    lines = [
        r"\begin{tikzpicture}[x=.112cm,y=.8cm,font=\footnotesize]",
        r"\foreach \y/\p in {0/8,1/9,2/10,3/11,4/12,5/13} {",
        r"  \draw[black!18] (0,\y) -- (100,\y);",
        r"  \node[anchor=east] at (-1,\y) {\p};}",
        r"\foreach \x in {0,20,40,60,80,100} {",
        r"  \draw[black!18] (\x,0) -- (\x,5);",
        r"  \node[anchor=north] at (\x,-.14) {\x};}",
        r"\draw[->] (0,0) -- (102,0);",
        r"\draw[->] (0,0) -- (0,5.25);",
        r"\node at (50,-1.05) {Recall (\%)};",
        r"\node[rotate=90] at (-10,2.5) {Precision (\%)};",
    ]
    lines.append(r"\draw[thick] " + " -- ".join(f"({x:.3f},{y:.3f})" for x, y in points) + ";")
    for row, (x, y) in zip(selected, points, strict=True):
        threshold = row["threshold"].replace(".", ",")
        chosen = float(row["threshold"]) == 0.65
        style = "fill=black" if chosen else "draw=black,fill=white"
        anchor = "east" if float(row["threshold"]) == 0.45 else "west"
        offset = -2 if anchor == "east" else 2
        lines.append(rf"\filldraw[{style}] ({x:.3f},{y:.3f}) circle (1.7pt);")
        lines.append(rf"\node[anchor={anchor}] at ({x+offset:.3f},{y:.3f}) {{{threshold}}};")
    return "\n".join([*lines, r"\end{tikzpicture}"]) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figure", type=Path)
    parser.add_argument("--regions-dev", nargs=2, type=Path, metavar=("CSV", "FIGURE"))
    args = parser.parse_args()
    result = json.loads(args.results.read_text(encoding="utf-8"))
    args.figure.write_text(render(result), encoding="utf-8")

    if args.regions_dev:
        csv_path, figure_path = args.regions_dev
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            figure_path.write_text(render_regions_curve(csv.DictReader(stream)), encoding="utf-8")

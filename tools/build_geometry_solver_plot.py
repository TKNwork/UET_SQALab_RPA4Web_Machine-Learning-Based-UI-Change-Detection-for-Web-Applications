"""Plot the assignment re-solve time from an archived timing run."""

import argparse
import json
from math import log10
from pathlib import Path


def render(data):
    rows = data["per_sample"]
    if len(rows) != data["pairs"]:
        raise ValueError("Archived timing counts disagree")
    positive = [row for row in rows if row["resolves_ms"] > 0]
    excluded = len(rows) - len(positive)
    if not all(0 < row["size"] <= 200 and .001 <= row["resolves_ms"] <= 1000 for row in positive):
        raise ValueError("Archived result falls outside the plot")
    lines = [
        r"\begin{tikzpicture}[x=.058cm,y=.68cm,font=\footnotesize]",
        r"\foreach \v in {0,50,100,150,200} {",
        r"  \draw[black!15] (\v,0) -- (\v,6);",
        r"  \node[anchor=north] at (\v,-.2) {\v};}",
        r"\foreach \y/\value in {0/-3,1/-2,2/-1,3/0,4/1,5/2,6/3} {",
        r"  \draw[black!15] (0,\y) -- (200,\y);",
        r"  \node[anchor=east] at (-2,\y) {$10^{\value}$};}",
        r"\draw[->] (0,0) -- (205,0);",
        r"\draw[->] (0,0) -- (0,6.3);",
        r"\node at (100,-.95) {Số hàng của ma trận gán mở rộng};",
        r"\node[rotate=90] at (-28,3) {Thời gian giải lại (ms, thang log)};",
        rf"\node[anchor=west] at (8,6.45) {{Có thời gian dương: {len(positive)}/{len(rows)} cặp}};",
    ]
    for row in positive:
        x,y=row["size"],log10(row["resolves_ms"])+3
        lines.append(rf"\draw[black!72] ({x},{y:.4f}) circle (.9pt);")
        if row["sample"]=="276":
            lines.append(rf"\node[anchor=east] at ({x-2},{y:.4f}) {{Mẫu 276}};")
    lines.append(rf"\node[anchor=west] at (8,5.5) {{Thời gian bằng 0: {excluded} cặp}};")
    return "\n".join([*lines,r"\end{tikzpicture}"])+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timing",type=Path)
    parser.add_argument("figure",type=Path)
    args=parser.parse_args()
    args.figure.write_text(render(json.loads(args.timing.read_text(encoding="utf-8"))),encoding="utf-8")

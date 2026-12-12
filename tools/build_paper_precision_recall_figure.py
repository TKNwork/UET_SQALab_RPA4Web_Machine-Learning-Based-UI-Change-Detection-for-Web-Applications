"""Render precision–recall operating points from the saved Dataset 1 comparison."""

import argparse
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    result = json.loads(args.results.read_text(encoding="utf-8"))
    args.figure.write_text(render(result), encoding="utf-8")

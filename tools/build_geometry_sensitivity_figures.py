"""Generate monochrome TikZ sensitivity figures directly from Geometry evaluation results."""

import argparse
import csv
import json
from pathlib import Path


def number(value, places=2):
    return f'{value:.{places}f}'.replace('.', ',')


def heatmap(rows):
    ious = sorted({float(row['iou']) for row in rows})
    ccrs = sorted({float(row['ccr']) for row in rows})
    grid = {(float(row['iou']), float(row['ccr'])): row for row in rows}
    if len(rows) != 25 or len(grid) != 25 or len(ious) != 5 or len(ccrs) != 5:
        raise ValueError('Expected the complete 5 × 5 Geometry overlap sweep on dev')
    lines = [r'\begin{tikzpicture}[x=.67cm,y=.54cm,font=\footnotesize]']
    metrics = (('coverage', 'Độ phủ'), ('precision', 'Precision'), ('recall', 'Recall'))
    for panel, (field, title) in enumerate(metrics):
        left = panel * 7.1
        lines.extend([rf'\node[font=\footnotesize\bfseries] at ({left + 2.5:.2f},5.96) {{{title} (\%)}};',
                      rf'\node at ({left + 2.5:.2f},-1.03) {{Ngưỡng IoU}};'])
        values = [float(row[field]) for row in rows]
        low, high = min(values), max(values)
        for x, iou in enumerate(ious):
            lines.append(rf'\node at ({left + x + .5:.2f},-.33) {{{number(iou, 1)}}};')
            for y, ccr in enumerate(ccrs):
                value = float(grid[iou, ccr][field])
                shade = round(10 + 75 * (value - low) / (high - low)) if high > low else 35
                color = 'white' if shade >= 56 else 'black'
                lines.extend([rf'\filldraw[fill=black!{shade},draw=white] ({left + x:.2f},{y}) rectangle ++(1,1);',
                              rf'\node[text={color},font=\scriptsize] at ({left + x + .5:.2f},{y + .5:.1f}) '
                              rf'{{{number(value * 100, 1)}}};'])
                if iou == .30 and ccr == .50:
                    lines.append(rf'\draw[white,line width=1.7pt] ({left + x:.2f},{y}) rectangle ++(1,1);')
                    lines.append(rf'\draw[black,densely dashed,line width=.8pt] ({left + x:.2f},{y}) rectangle ++(1,1);')
        for y, ccr in enumerate(ccrs):
            lines.append(rf'\node[anchor=east] at ({left - .10:.2f},{y + .5:.1f}) {{{number(ccr, 1)}}};')
    lines.append(r'\node[rotate=90] at (-1.18,2.5) {Ngưỡng CCR};')
    lines.append(r'\end{tikzpicture}')
    return '\n'.join(lines) + '\n'


def shift_lines(dev):
    cutoffs = (2, 4, 8, 16)
    cells = [dev[f'change:px:{v}:0.15'] for v in cutoffs]
    lines = [r'\begin{tikzpicture}[x=2.55cm,y=.05cm,font=\footnotesize]']
    for y in range(0, 101, 20):
        lines.extend([rf'\draw[black!15] (0,{y}) -- (3.2,{y});',
                      rf'\node[anchor=east] at (-.08,{y}) {{{y}}};'])
    lines.extend([r'\draw[->] (0,0) -- (3.30,0);', r'\draw[->] (0,0) -- (0,105);',
                  r'\draw[densely dashed,black!45] (2,0) -- (2,100);',
                  r'\node[rotate=90] at (-.43,50) {Tỷ lệ (\%)};',
                  r'\node at (1.6,-17) {Ngưỡng dịch chuyển (px, thang log$_2$)};'])
    for x, threshold in enumerate(cutoffs):
        lines.append(rf'\node at ({x},-6) {{{threshold}}};')
    metrics = (('coverage', 'Độ phủ', 'solid', r'\bullet'),
               ('recall', 'Recall', 'dashed', r'\triangle'),
               ('precision', 'Precision', 'dotted', r'\circ'))
    for index, (key, label, style, mark) in enumerate(metrics):
        points = [(x, row[key] * 100) for x, row in enumerate(cells)]
        plot = ' -- '.join(f'({x},{y:.3f})' for x, y in points)
        lines.append(rf'\draw[{style},thick] {plot};')
        for x, y in points:
            lines.append(rf'\node[fill=white,inner sep=.8pt] at ({x},{y:.3f}) {{$ {mark} $}};')
        x = .15 + index * 1.1
        lines.extend([rf'\draw[{style},thick] ({x:.2f},111) -- ++(.36,0);',
                      rf'\node[fill=white,inner sep=.8pt] at ({x + .18:.2f},111) {{$ {mark} $}};',
                      rf'\node[anchor=west] at ({x + .41:.2f},111) {{{label}}};'])
    lines.append(r'\end{tikzpicture}')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overlap', required=True, type=Path)
    parser.add_argument('--ablation', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    with args.overlap.open(encoding='utf-8-sig', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if (row['type'], row['split']) == ('geometry', 'dev')]
    source = json.loads(args.ablation.read_text(encoding='utf8'))
    args.output.mkdir(parents=True, exist_ok=True)
    figures = {'geometry-overlap-sensitivity.tex': heatmap(rows),
               'geometry-shift-sensitivity.tex': shift_lines(source['dev'])}
    for name, figure in figures.items():
        (args.output / name).write_text(figure, encoding='utf8')


if __name__ == '__main__':
    main()

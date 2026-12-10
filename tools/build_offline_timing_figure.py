"""Generate the offline recognition timing table and stacked bar from measured stages."""

import argparse
import json
import math
from pathlib import Path


STAGES = (
    ('YOLO26', ('yolo_ms',)),
    ('OCR lưu sẵn', ('ocr_cache_decode_ms', 'ocr_parse_ms')),
    ('OpenCV', ('opencv_ms',)),
    ('WBF', ('wbf_ms',)),
    ('Geometry', ('geometry_inference_ms',)),
    ('Content', ('content_inference_ms',)),
    ('Định vị', ('content_selection_ms', 'geometry_grouping_ms')),
    ('Thao tác khác', ('recognition_other_ms', 'other_cached_pipeline_ms')),
)


def format_seconds(value):
    return f'{value:.3f}'.replace('.', ',')


def build_outputs(result, output):
    from statistics import mean, median, quantiles

    rows = result['per_sample']
    if len(rows) != result['pairs']:
        raise ValueError('The measured cohort size does not match the number of records')
    values = [[sum(row[key] for key in keys) / 1000 for row in rows] for _, keys in STAGES]
    totals = [row['offline_pipeline_ms'] / 1000 for row in rows]
    if not all(math.isclose(sum(parts), total) for parts, total in zip(zip(*values), totals)):
        raise ValueError('The stage times do not add up to the total')

    table = [r'\begin{tabularx}{.83\linewidth}{@{}Xrrr@{}}', r'\toprule',
             r'\textbf{Giai đoạn} & \textbf{Trung bình} & \textbf{Trung vị} & \textbf{p95} \\',
             r'\midrule']
    for title, times in zip([title for title, _ in STAGES] + ['Tổng ngoại tuyến'], values + [totals]):
        p95 = quantiles(times, n=100, method='inclusive')[94]
        columns = ' & '.join(format_seconds(value) for value in (mean(times), median(times), p95))
        table.append(f'{title} & {columns}' + r' \\')
    table.extend([r'\bottomrule', r'\end{tabularx}'])
    (output / 'offline-recognition-timing-table.tex').write_text('\n'.join(table) + '\n', encoding='utf-8')

    total = mean(totals)
    scale = 11.0 / math.ceil(total)
    plot = [r'\begin{tikzpicture}[x=1cm,y=1cm,font=\footnotesize]']
    for seconds in range(math.ceil(total) + 1):
        x = seconds * scale
        plot.append(rf'\draw[black!35] ({x:.3f},-.04) -- ({x:.3f},.76);')
        plot.append(rf'\node[anchor=north] at ({x:.3f},-.06) {{{seconds}}};')
    plot.append(r'\node at (5.5,-.66) {Thời gian trung bình (giây/cặp)};')
    shades = (85, 20, 55, 35, 70, 45, 10, 60)
    cursor = 0.0
    for index, ((title, _), times, shade) in enumerate(zip(STAGES, values, shades)):
        stage_end = cursor + mean(times) * scale
        plot.append(rf'\filldraw[fill=black!{shade},draw=black,line width=.25pt] '
                    rf'({cursor:.4f},0) rectangle ({stage_end:.4f},.52);')
        x, y = index % 4 * 2.95, 1.04 + (1 - index // 4) * .43
        plot.append(rf'\filldraw[fill=black!{shade}] ({x:.2f},{y:.2f}) rectangle ++(.29,.20);')
        plot.append(rf'\node[anchor=west,inner sep=0] at ({x + .39:.2f},{y+.10:.2f}) {{{title}}};')
        cursor = stage_end
    plot.extend([rf'\node[anchor=west] at ({cursor:.4f},.26) {{{format_seconds(total)}}};',
                 r'\end{tikzpicture}'])
    (output / 'offline-recognition-timing.tex').write_text('\n'.join(plot) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timing', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    build_outputs(json.loads(args.timing.read_text(encoding='utf-8')), args.output)


if __name__ == '__main__':
    main()

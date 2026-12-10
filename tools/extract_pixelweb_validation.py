"""Extract the matching PixelWeb training settings and best-checkpoint validation log."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
FIELDS = (
    'seed', 'deterministic', 'epochs', 'batch', 'imgsz', 'patience', 'amp', 'optimizer',
    'lr0', 'lrf', 'cos_lr', 'warmup_epochs', 'warmup_bias_lr', 'warmup_momentum',
    'box', 'cls', 'dfl', 'mosaic', 'close_mosaic', 'mixup', 'cutmix', 'copy_paste',
    'fliplr', 'flipud', 'scale', 'translate', 'hsv_h', 'hsv_s', 'hsv_v',
)


def extract(raw):
    notebook = json.loads(raw)
    marker = 'Validating /kaggle/working/runs/detect/pixelweb_ui_v26/weights/best.pt'
    output_by_cell = ['\n'.join(''.join(output.get('text', [])) for output in cell.get('outputs', []))
                      for cell in notebook['cells']]
    matches = [(i, ANSI.sub('', output).replace('\r', '\n')) for i, output in enumerate(output_by_cell, 1)
               if marker in output]
    if len(matches) != 1:
        raise ValueError('Expected exactly one cell with the original best-checkpoint validation')
    index, output = matches[0]
    before, after = output.split(marker)
    patterns = {
        'runtime': r'(?m)^Ultralytics [^\n]+\btorch-[^\n]+Tesla T4[^\n]*',
        'second_gpu': r'(?m)^\s*CUDA:1 \(Tesla T4[^\n]*',
        'optimizer': r'(?m)^optimizer: AdamW\(lr=[0-9.]+, momentum=[0-9.]+\)[^\n]*',
        'train_images': r'(?m)^.*Scanning /kaggle/working/yolo_pixelweb_dataset/labels/train[^\n]*\b9000 images[^\n]*',
        'val_images': r'(?m)^.*Scanning /kaggle/working/yolo_pixelweb_dataset/labels/val[^\n]*\b997 images[^\n]*',
        'duration': r'(?m)^50 epochs completed in [0-9.]+ hours\.',
        'augmentation': r'(?m)^albumentations: Blur\([^\n]*',
    }
    lines = {}
    for field, pattern in patterns.items():
        values = {line.strip() for line in re.findall(pattern, before)}
        if len(values) != 1:
            raise ValueError(f'Missing or ambiguous evidence for {field}')
        lines[field] = values.pop()
    engine = next(line for line in before.splitlines() if 'engine/trainer:' in line)
    settings = {}
    for field in FIELDS:
        match = re.search(rf'(?<![\w/]){field}=([-\w.]+)', engine)
        if match is None:
            raise ValueError(f'Missing trainer setting {field}')
        settings[field] = match.group(1)
    pattern = r'(?m)^\s*all\s+(997)\s+(22032)\s+(0\.\d+)\s+(0\.\d+)\s+(0\.\d+)\s+(0\.\d+)\s*$'
    values = list(re.finditer(pattern, after))
    if len(values) != 1:
        raise ValueError('Expected one validation result for 997 images and 22,032 annotations')
    row = values[0]
    images, boxes, precision, recall, ap50, ap = row.groups()
    source = '\n'.join(''.join(cell.get('source', [])) for cell in notebook['cells'])
    randomized = 'split = "val" if random.random() > CONFIG["train_ratio"] else "train"' in source
    if not randomized or re.search(r'\brandom\.seed\s*\(', source):
        raise ValueError('The dataset split code differs from the audited notebook')
    optimizer = re.search(r'optimizer: (AdamW)\(lr=([0-9.]+), momentum=([0-9.]+)\)', lines['optimizer'])
    name, learning_rate, momentum = optimizer.groups()
    result = {
        'notebook_sha256': sha256(raw).hexdigest(), 'cell_one_based': index,
        'validation': dict(images=int(images), instances=int(boxes), precision=precision, recall=recall,
                           map50=ap50, map50_95=ap),
        'trainer_args': settings,
        'effective_optimizer': dict(name=name, learning_rate=learning_rate, momentum=momentum),
        'split': {'method': 'per-image random.random()', 'train_ratio': .9, 'explicit_python_random_seed': False},
    }
    excerpt = [f'Notebook SHA-256: {result["notebook_sha256"]}', f'Cell: {index} (one-based)', '',
               *lines.values(), '', marker + '...',
               'Class      Images   Instances      Box(P)       R      mAP50  mAP50-95', row.group(0).strip(), '']
    return result, '\n'.join(excerpt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('notebook', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    result, log = extract(args.notebook.read_bytes())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'pixelweb-validation.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    (args.output_dir / 'pixelweb-validation-log.txt').write_text(log, encoding='utf-8')


if __name__ == '__main__':
    main()

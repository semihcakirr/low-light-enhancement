"""Batch benchmark. Exports measurements, not report text or interpretation."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import cv2
import skimage
from enhance import enhance, metrics, paired_images, read_image, write_image, params_checked, METHODS


def run(root, split, out, params=None, save_images=False):
    params = params_checked(params)
    pairs = paired_images(root, split)
    expected = {'eval15': 15, 'our485': 485}.get(split)
    if expected and len(pairs) != expected:
        raise ValueError(f'{split}: expected {expected} pairs, found {len(pairs)}. Refusing incomplete official split.')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, low, high in pairs:
        f, ref = read_image(low), read_image(high)
        if f.shape != ref.shape:
            raise ValueError(f'Shape mismatch: {name}')
        outputs = enhance(f, params)
        for method, image in outputs.items():
            rows.append({'image': name, 'method': method, **metrics(ref, image)})
            if save_images:
                write_image(out/'images'/method/(name + '.png'), image)
        print(f'{split}: {name} ({len(rows)//len(METHODS)}/{len(pairs)})', flush=True)
    summary = []
    for method in METHODS:
        group = [r for r in rows if r['method'] == method]
        summary.append({'method': method, 'pairs': len(group),
                        'mean_psnr': float(np.mean([r['psnr'] for r in group])),
                        'mean_ssim': float(np.mean([r['ssim'] for r in group])),
                        'std_ssim': float(np.std([r['ssim'] for r in group]))})
    for filename, values in [('per_image.csv', rows), ('summary.csv', summary)]:
        with (out/filename).open('w', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    (out/'configuration.json').write_text(json.dumps({'root': str(Path(root).resolve()), 'split': split, 'pairs': len(pairs), 'parameters': params, 'metric_space': 'RGB uint8, data_range=255; arithmetic mean of per-image scores', 'versions': {'opencv':cv2.__version__,'numpy':np.__version__,'scikit_image':skimage.__version__}}, indent=2))
    # Charts are raw measurements, no generated analysis.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for key, label in [('mean_psnr','Mean PSNR (dB)'),('mean_ssim','Mean SSIM')]:
        fig, ax = plt.subplots(figsize=(9,4), layout='constrained')
        vals = [r[key] for r in summary]
        ax.bar([r['method'] for r in summary], [v if np.isfinite(v) else 0 for v in vals])
        for i,v in enumerate(vals):
            ax.text(i, v if np.isfinite(v) else 0, f'{v:.3f}', ha='center', va='bottom')
        ax.set_ylabel(label); ax.set_title(f'{split} — {len(pairs)} pairs'); ax.tick_params(axis='x', rotation=15)
        ax.margins(y=.15); fig.savefig(out/(key+'.png'), dpi=160); plt.close(fig)
    return summary

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data'); parser.add_argument('--split', choices=['our485','eval15','demo'], default='eval15'); parser.add_argument('--out', default='results/eval15')
    parser.add_argument('--save-images', action='store_true')
    for key, val in params_checked().items(): parser.add_argument('--'+key, type=float, default=val)
    args=parser.parse_args(); run(args.data,args.split,args.out,vars(args),args.save_images)

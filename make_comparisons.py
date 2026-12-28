"""Render all measured test pairs as neutral comparison panels (no interpretation)."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from enhance import METHODS, read_image, paired_images

base = Path(__file__).resolve().parent
result = base/'results/eval15'
scores = {(r['image'],r['method']): r for r in csv.DictReader((result/'per_image.csv').open())}
out = result/'comparisons'
out.mkdir(exist_ok=True)
for name, low, high in paired_images(base/'data/LOL', 'eval15'):
    fig, axes = plt.subplots(2, 4, figsize=(15.6, 6.3), layout='constrained')
    items = [('Original low-light', low, 'Original'), ('Normal-light reference', high, None)]
    items += [(m, result/'images'/m/(name+'.png'), m) for m in METHODS[1:]]
    for ax in axes.flat: ax.axis("off")
    for ax, (label, path, method) in zip(axes.flat, items):
        ax.imshow(read_image(path))
        ax.axis('off')
        if method is not None:
            row = scores[(name, method)]
            label += f"\nPSNR {float(row['psnr']):.2f} dB · SSIM {float(row['ssim']):.3f}"
        ax.set_title(label, fontsize=11)
    fig.suptitle(f'LOL-v1 eval15 / {name}.png', fontsize=14)
    fig.savefig(out/(name+'.jpg'), dpi=130, pil_kwargs={'quality':90})
    plt.close(fig)
print(f'Wrote {len(list(out.glob("*.jpg")))} comparison panels.')

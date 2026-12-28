"""Deterministic classical image enhancement. All images are RGB uint8."""
from pathlib import Path
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

METHODS = ('Original', 'Gamma Correction', 'Histogram Equalization', 'CLAHE', 'Retinex', 'Gamma + HE (Hybrid)')
DEFAULTS = {'gamma': 0.4, 'clip': 2.0, 'tiles': 8, 'sigma': 30.0, 'alpha': 0.5}
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def read_image(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot decode {path}')
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(f'Cannot write {path}')


def params_checked(params=None):
    p = dict(DEFAULTS)
    if params:
        p.update({k: float(v) for k, v in params.items() if k in p})
    for k, lo, hi in [('gamma', .1, 2), ('clip', .1, 10), ('tiles', 2, 32), ('sigma', 1, 100), ('alpha', 0, 1)]:
        if not lo <= p[k] <= hi:
            raise ValueError(f'{k} must be between {lo} and {hi}')
    if p['tiles'] != int(p['tiles']):
        raise ValueError('tiles must be an integer')
    p['tiles'] = int(p['tiles'])
    return p


def enhance(image, params=None):
    """Apply four independent V-channel methods, then blend Gamma and HE RGB outputs."""
    p = params_checked(params)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected H×W×3 uint8 RGB image')
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    v = hsv[:, :, 2]
    lut = np.rint(255 * (np.arange(256) / 255.) ** p['gamma']).astype(np.uint8)
    gamma = cv2.LUT(v, lut)
    he = cv2.equalizeHist(v)
    clahe = cv2.createCLAHE(clipLimit=p['clip'], tileGridSize=(p['tiles'], p['tiles'])).apply(v)
    # Single-scale Retinex: log(V + 1) - log(G_sigma * V + 1).
    # Percentile stretching maps reflectance back into displayable uint8.
    vf = v.astype(np.float32)
    illumination = cv2.GaussianBlur(vf, (0, 0), p['sigma'], borderType=cv2.BORDER_REFLECT_101)
    reflectance = np.log1p(vf) - np.log1p(illumination)
    low, high = np.percentile(reflectance, [1, 99])
    retinex = (np.rint(np.clip((reflectance-low)/(high-low), 0, 1)*255).astype(np.uint8)
               if high-low > 1e-6 else v.copy())
    out = {'Original': image.copy()}
    for name, channel in zip(METHODS[1:], [gamma, he, clahe, retinex]):
        converted = hsv.copy()
        converted[:, :, 2] = channel
        out[name] = cv2.cvtColor(converted, cv2.COLOR_HSV2RGB)
    out[METHODS[-1]] = blend_gamma_he(out['Gamma Correction'], out['Histogram Equalization'], p['alpha'])
    return out


def blend_gamma_he(gamma, he, alpha=0.5):
    """Round a weighted RGB fusion; alpha is Gamma's weight, 1-alpha is HE's."""
    if gamma.shape != he.shape or gamma.dtype != np.uint8 or he.dtype != np.uint8:
        raise ValueError('Expected matching uint8 RGB outputs')
    if not 0 <= alpha <= 1:
        raise ValueError('alpha must be between 0 and 1')
    return np.rint(alpha*gamma.astype(np.float32)+(1-alpha)*he.astype(np.float32)).clip(0,255).astype(np.uint8)


def metrics(reference, output):
    if reference.shape != output.shape:
        raise ValueError('Reference and output must have identical dimensions (no automatic resizing).')
    win = min(7, *reference.shape[:2])
    win -= (win % 2 == 0)
    if win < 3:
        raise ValueError('SSIM needs at least 3×3 images.')
    psnr = float('inf') if np.array_equal(reference, output) else float(peak_signal_noise_ratio(reference, output, data_range=255))
    ssim = float(structural_similarity(reference, output, data_range=255, channel_axis=-1, win_size=win))
    return {'psnr': psnr, 'ssim': ssim}


def paired_images(root, split='eval15'):
    """Find exactly one split, validate filename-stem pairing; no positional matching."""
    root = Path(root).expanduser().resolve()
    candidates = [root] if root.name == split else []
    if root.exists():
        candidates += [d for d in root.rglob(split) if d.is_dir()]
    candidates = sorted({d for d in candidates if (d/'low').is_dir() and (d/'high').is_dir()})
    if len(candidates) != 1:
        raise ValueError(f'Expected one {split}/low and {split}/high under {root}; found {len(candidates)}.')
    def index(folder):
        result = {}
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in EXTENSIONS:
                if p.stem in result:
                    raise ValueError(f'Duplicate image stem: {p.stem}')
                result[p.stem] = p
        return result
    lo, hi = index(candidates[0]/'low'), index(candidates[0]/'high')
    if not lo or lo.keys() != hi.keys():
        raise ValueError(f'Unmatched pairs: low-only {sorted(lo.keys()-hi.keys())}; high-only {sorted(hi.keys()-lo.keys())}')
    return [(k, lo[k], hi[k]) for k in sorted(lo)]

"""Fetch LOL-v1 or validate a locally supplied archive/test split."""
import argparse
from pathlib import Path
import shutil
import urllib.request
import zipfile
from enhance import paired_images, read_image

URL = 'https://huggingface.co/datasets/geekyrakshit/LoL-Dataset/resolve/main/lol_dataset.zip'

def validate(root, test_only=False):
    splits = [('eval15', 15)] if test_only else [('our485', 485), ('eval15', 15)]
    for split, n in splits:
        pairs = paired_images(root, split)
        if len(pairs) != n:
            raise ValueError(f'{split}: expected {n} pairs, found {len(pairs)}')
        for name, low, high in pairs:
            a, b = read_image(low), read_image(high)
            if a.shape != b.shape or sorted(a.shape[:2]) != [400, 600]:
                raise ValueError(f'{split}/{name}: expected matching 400×600 images, got {a.shape} and {b.shape}')
        print(f'{split}: {n} validated pairs', flush=True)

def extract(archive, dest):
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if not (dest / info.filename).resolve().is_relative_to(dest):
                raise ValueError('Unsafe archive path')
        z.extractall(dest)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--test-only', action='store_true', help='Accept the complete 15-pair test split without our485')
    args = p.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    dest = (args.data / 'LOL').resolve()
    if args.archive is None and dest.exists():
        try:
            validate(dest, args.test_only)
            print('Existing dataset ready:', dest)
            return
        except ValueError as exc:
            print('Existing dataset incomplete:', exc, flush=True)
    archive = args.archive or args.data / 'lol_dataset.zip'
    if args.archive is not None and not archive.is_file():
        p.error(f'Archive not found: {archive}')
    if not archive.exists():
        print('Downloading:', URL, flush=True)
        temp = archive.with_suffix('.part')
        try:
            with urllib.request.urlopen(URL, timeout=60) as r, temp.open('wb') as out:
                shutil.copyfileobj(r, out)
            temp.replace(archive)
        except OSError as exc:
            raise SystemExit(f'Download failed: {exc}. Download LOL-v1 manually and run with --archive PATH.') from exc
        finally:
            if temp.exists():
                temp.unlink()
    extract(archive, dest)
    validate(dest, args.test_only)
    print('LOL-v1 ready at', dest)

if __name__ == '__main__':
    main()

"""Check all 1,000 original paired LOL-v1 file hashes against the recorded manifest."""
import argparse
import csv
import hashlib
from pathlib import Path
from enhance import paired_images

def verify(root, manifest):
    expected = {}
    with Path(manifest).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = row["split"], row["type"], row["file"]
            if key in expected:
                raise ValueError(f"Duplicate manifest key: {key}")
            expected[key] = row["sha256"]
    seen = set()
    for split, count in [("our485", 485), ("eval15", 15)]:
        pairs = paired_images(root, split)
        if len(pairs) != count:
            raise ValueError(f"{split}: expected {count} pairs, found {len(pairs)}")
        for _, low, high in pairs:
            for kind, path in [("low", low), ("high", high)]:
                key = split, kind, path.name
                if hashlib.sha256(path.read_bytes()).hexdigest() != expected.get(key):
                    raise ValueError(f"Hash mismatch: {path}")
                seen.add(key)
    if seen != expected.keys() or len(seen) != 1000:
        raise ValueError("Manifest and actual input set differ")
    print(f"Verified {len(seen)} original images (500 matched pairs).")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/LOL")
    p.add_argument("--manifest", default="results/full500/input_manifest.csv")
    a = p.parse_args()
    verify(a.data, a.manifest)

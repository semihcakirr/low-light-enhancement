"""Check that the 500-pair result tables are complete and consistent."""
import csv
from pathlib import Path
import sys
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from enhance import METHODS

def test_full500_table():
    folder = ROOT / "results/full500"
    with (folder / "per_image.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    with (folder / "summary.csv").open(newline="") as f:
        summary = list(csv.DictReader(f))
    assert len(rows) == 3000
    assert len({(r["split"], r["image"], r["method"]) for r in rows}) == 3000
    for name, entry in zip(METHODS, summary):
        group = [r for r in rows if r["method"] == name]
        assert entry["method"] == name
        assert int(entry["pairs"]) == len(group) == 500
        assert sum(r["split"] == "our485" for r in group) == 485
        assert sum(r["split"] == "eval15" for r in group) == 15
        assert float(entry["mean_psnr"]) == pytest.approx(np.mean([float(r["psnr"]) for r in group]))
        assert float(entry["mean_ssim"]) == pytest.approx(np.mean([float(r["ssim"]) for r in group]))

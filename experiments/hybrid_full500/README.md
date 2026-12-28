# Choosing the hybrid weight

We tried five weights for the hybrid method on all 500 image pairs. PSNR and SSIM were scaled to the 0–1 range and averaged with equal weight to get the score.

| Gamma weight | Equalization weight | PSNR (dB) | SSIM | Score |
|---:|---:|---:|---:|---:|
| 0.00 | 1.00 | 15.46 | 0.384 | 0.372 |
| 0.25 | 0.75 | 16.23 | 0.427 | 0.696 |
| **0.50** | **0.50** | **16.10** | **0.466** | **0.855** |
| 0.75 | 0.25 | 15.01 | 0.493 | 0.799 |
| 1.00 | 0.00 | 13.21 | 0.483 | 0.453 |

To repeat it from the project root:

```sh
python experiments/hybrid_full500/hybrid_experiment.py --data data/LOL --project . --out experiments/reproduced_hybrid
```

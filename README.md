# Low-Light Image Enhancement

This project makes dark photos easier to see while keeping their colors and structure. It compares four classical image processing methods, plus a hybrid of two of them, on the 500 image pairs of the LOL dataset.

Term project for CSE 464 Digital Image Processing at Gebze Technical University, by Semih Çakır and Oğuzhan Güler.

![The five methods on a sample photo](docs/example.jpg)

## Methods

| Method | How it works |
|---|---|
| Gamma correction | Brightens dark tones with a power curve (gamma 0.4) |
| Histogram equalization | Spreads the brightness values over the full range |
| CLAHE | Equalizes small tiles separately and limits the contrast (clip limit 2.0, 8×8 tiles) |
| Retinex | Estimates the lighting with a Gaussian blur and removes it (sigma 30) |
| Hybrid | Averages the gamma and histogram equalization results |

The first four methods change only the V channel in HSV, which helps keep the colors stable. The hybrid combines the two RGB results.

## Results

Average over 500 image pairs. Each output is compared with the normal-light photo of the same scene. Higher is better for both metrics.

| Method | PSNR (dB) | SSIM |
|---|---:|---:|
| Dark input | 7.74 | 0.178 |
| Gamma correction | 13.21 | **0.483** |
| Histogram equalization | 15.46 | 0.384 |
| CLAHE | 9.31 | 0.343 |
| Retinex | 14.13 | 0.384 |
| Hybrid | **16.10** | 0.466 |

The hybrid has the best PSNR, and gamma correction has the best SSIM. We tried five weights for the hybrid and chose equal weights, because they gave the best balance between the two metrics. The weight was chosen on the same 500 pairs, so the hybrid result may be slightly optimistic for new photos.

All measurements are in [results/full500](results/full500), and the weight experiment is in [experiments/hybrid_full500](experiments/hybrid_full500).

## Run the demo

```sh
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:8765>. You can use the sample image or upload your own photo, change the settings and compare the outputs side by side.

`web_demo/` has a second version that runs entirely in the browser with OpenCV.js.

## Repeat the experiment

The dataset is not included in this repository. The script below downloads it from a [public mirror](https://huggingface.co/datasets/geekyrakshit/LoL-Dataset).

```sh
python download_dataset.py
python verify_dataset.py --data data/LOL
python evaluate_full500.py --data data/LOL --out results/reproduced_full500
```

Tests:

```sh
pip install pytest
python -m pytest -q
```

## Files

| File | Contents |
|---|---|
| `enhance.py` | The enhancement methods and metrics |
| `app.py`, `static/` | Local demo |
| `web_demo/` | Browser version of the demo |
| `evaluate_full500.py` | Experiment on all 500 pairs |
| `evaluate.py`, `make_comparisons.py` | Experiment on one part of the dataset, with side-by-side images |
| `download_dataset.py`, `verify_dataset.py` | Download and check the dataset |
| `tests/` | Tests |

## Sources

- C. Wei, W. Wang, W. Yang, J. Liu, "Deep Retinex Decomposition for Low-Light Enhancement", BMVC 2018. [LOL dataset](https://daooshee.github.io/BMVC2018website/)
- D. J. Jobson, Z. Rahman, G. A. Woodell, "Properties and Performance of a Center/Surround Retinex", IEEE Transactions on Image Processing, 1997.
- Z. Wang et al., "Image Quality Assessment: From Error Visibility to Structural Similarity", IEEE Transactions on Image Processing, 2004.
- The sample photo is the astronaut image from scikit-image (NASA), darkened for the demo.
- OpenCV.js is distributed under the license in `web_demo/opencv-LICENSE.txt`.

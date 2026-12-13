| Model | SSIM ↑ | LPIPS ↓ | FID ↓ | KID×1000 ↓ | n (paired / unpaired) |
| --- | --- | --- | --- | --- | --- |
| Real photos | - | - | 37.0 | -0.03 ± 1.00 | - / 200 |
| VAE round-trip (best possible) | 0.936 ± 0.006 | 0.016 ± 0.002 | 36.8 | 0.08 ± 0.89 | 200 / 200 |
| Plain SD (before training) | 0.676 ± 0.021 | 0.358 ± 0.020 | 112.7 | 67.24 ± 3.29 | 100 / 100 |
| Your model (main run) | 0.814 ± 0.010 | 0.126 ± 0.007 | 38.2 | 0.78 ± 1.14 | 200 / 200 |
| Safety run (CatVTON + fine-tune) | 0.824 ± 0.010 | 0.111 ± 0.005 | 37.9 | 0.64 ± 1.00 | 200 / 200 |
| Official CatVTON | 0.831 ± 0.009 | 0.106 ± 0.005 | 37.6 | 0.71 ± 1.07 | 200 / 200 |

200 unseen VITON-HD test pairs, 512x384, DDIM 30 steps, guidance 2.5, same seed per pair for every model.

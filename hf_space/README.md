---
title: Virtual Try-On
emoji: 👕
colorFrom: pink
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Diffusion virtual try-on + text-to-garment design
---

# Virtual try-on: design a top with words, then put it on a person

Pick a person and a garment (or describe a new top in words), press **Try it on**.

**How it works**
- **Try-on model:** Stable Diffusion 1.5 inpainting turned into a CatVTON-style try-on model: the person (with the clothing area masked) and the garment picture are stacked into one tall image, and the model repaints the masked area. Text cross-attention is removed; only the **self-attention layers (~49.6M parameters)** were trained, on VITON-HD (512x384).
- **Three models to compare:** *Your model* = trained from plain SD inpainting (6,825 steps on one Kaggle T4). *Safety run* = short fine-tune of the official CatVTON weights. *Official CatVTON* = the published weights.
- **Text-to-garment:** SDXL-Turbo (4 steps, guidance 0) draws a flat product photo of the top you describe, cropped and padded to look like a VITON-HD garment picture.

**Results on 200 VITON-HD test pairs** (DDIM 30 steps, guidance 2.5)

| Model | SSIM ↑ | LPIPS ↓ | FID ↓ |
| --- | --- | --- | --- |
| Plain SD inpainting (before training) | 0.676 | 0.358 | 112.7 |
| **Mine (trained from SD)** | **0.814** | **0.126** | **38.2** |
| Safety run (from CatVTON) | 0.824 | 0.111 | 37.9 |
| Official CatVTON | 0.831 | 0.106 | 37.6 |
| Real photos vs real photos (FID floor) | | | 37.0 |

**Known limits:** tops only (VITON-HD is upper-body); uploaded photos need a hand-painted mask; my model sometimes invents prints or sleeves on plain dark tops.

Runs on Hugging Face **ZeroGPU** (a GPU is borrowed only while a button is running).

The trained weights are downloaded from the model repo named in the Space variable `WEIGHTS_REPO`. This Space is updated automatically from GitHub by a CI/CD pipeline.

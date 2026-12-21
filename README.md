# Virtual Try-On with Diffusion: design a top with words, then dress a person in it

**Generative AI · Computer Vision · Diffusion models · PyTorch · Hugging Face diffusers · Gradio · Docker · GitHub Actions CI/CD**

[![CI/CD](https://github.com/aadyabubber/GENAI_virtual-tryon-diffusion/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/aadyabubber/GENAI_virtual-tryon-diffusion/actions/workflows/ci-cd.yml)

I taught **Stable Diffusion inpainting** to do **virtual try-on**: give it a photo of a person and a product photo of a garment, and it paints the person wearing that garment. I wrote the training loop myself, trained the model on a **free Kaggle T4 GPU**, and scored it fairly against the published **CatVTON** model with four standard metrics (SSIM, LPIPS, FID, KID).

Then I added a **text-to-garment designer**: type *"pink cable knit sweater"*, **SDXL-Turbo** designs 4 brand-new tops in about 3 seconds, and the try-on model puts the one you pick on a person. Everything runs in one **Gradio** web app.

## Demo video

https://github.com/user-attachments/assets/f4ef0359-f949-415f-a2ad-2cf48554e142




> **Live demo:** a Hugging Face Space is **coming soon**. Until then, the demo notebook below starts the same app on a free Kaggle GPU in about 20 minutes.

---

## Contents
1. [What it does](#what-it-does)
2. [Results](#results)
3. [How it works](#how-it-works)
4. [Text-to-garment: designing a top from words](#text-to-garment-designing-a-top-from-words)
5. [The demo app](#the-demo-app)
6. [The 4-day build log](#the-4-day-build-log)
7. [Where it fails, and why](#where-it-fails-and-why)
8. [Limitations and future work](#limitations-and-future-work)
9. [Skills used in this project](#skills-used-in-this-project)
10. [Repository layout](#repository-layout)
11. [Run it yourself](#run-it-yourself)
12. [Credits](#credits)

---

## What it does

| Input | Output |
| --- | --- |
| A photo of a person + a product photo of a top | The same person wearing that top |
| A sentence like *"red floral summer blouse with puff sleeves"* | 4 brand-new top designs, ready to try on |

![Text-to-garment then try-on: 4 designs from "pink cable knit sweater", then the same design tried on by my model, the safety run and official CatVTON](assets/text_to_garment.jpg)

*Left: SDXL-Turbo's 4 designs for "pink cable knit sweater". Right: one design tried on a test-set person (never seen in training) by my model, my fine-tuned CatVTON ("safety run") and the official CatVTON.*

---

## Results

**Test set:** 200 VITON-HD test pairs that no model trained on. Every model ran through the **same code**: 512x384 pixels, DDIM sampler, 30 steps, guidance 2.5, and the same random seed for each pair.

| Model | SSIM ↑ | LPIPS ↓ | FID ↓ | KID×1000 ↓ |
| --- | --- | --- | --- | --- |
| *Real photos (best FID possible with 200 images)* | - | - | *37.0* | *-0.03 ± 1.00* |
| *VAE round-trip (best any latent model can do)* | *0.936* | *0.016* | *36.8* | *0.08 ± 0.89* |
| Plain SD inpainting, before training | 0.676 | 0.358 | 112.7 | 67.24 ± 3.29 |
| **My model (trained from SD inpainting)** | **0.814** | **0.126** | **38.2** | **0.78 ± 1.14** |
| Safety run (CatVTON weights + my fine-tune) | 0.824 | 0.111 | 37.9 | 0.64 ± 1.00 |
| Official CatVTON | 0.831 | 0.106 | 37.6 | 0.71 ± 1.07 |

↑ = higher is better, ↓ = lower is better. The ± values are 95% ranges. The plain SD row uses 100 pairs. Full table with ranges: [`results/results.md`](results/results.md); every single picture's score: [`results/per_image_scores.csv`](results/per_image_scores.csv).

**What the four scores mean, simply**
- **SSIM** (structure similarity, 0 to 1): do the shapes, edges and brightness match the real photo?
- **LPIPS** (perceptual distance): how different do the two pictures *look* to a neural network that was trained to judge pictures like a human? Lower means closer.
- **FID** (Fréchet Inception Distance): turn every picture into 2048 numbers with the InceptionV3 network, fit a bell curve to the real pictures and another to the generated ones, and measure how far apart the two bell curves are. Lower means the fakes look more like real photos.
- **KID** (Kernel Inception Distance): the same idea as FID, but it gives a fair answer with small test sets, so it also comes with a ± range.

SSIM and LPIPS use **paired** tests (the person wears their *own* garment, so the real photo is the answer key). FID and KID use **unpaired** tests (the person wears *someone else's* garment), compared against the 1,832 other test photos.

**What the numbers say**
- **Training worked.** Compared with plain SD before training, LPIPS dropped by 65% (0.358 to 0.126) and FID dropped from 112.7 to 38.2.
- **Realism is on par with the official model.** My model's KID (0.78 ± 1.14) can't be told apart from CatVTON's (0.71 ± 1.07), or even from real photos. Its FID is only 1.2 above the real-photo floor of 37.0.
- **Faithfulness to the garment is where the gap is.** LPIPS is 0.126 against CatVTON's 0.106, and the 95% ranges don't overlap, so the gap is real. My model saw about **1.3% of CatVTON's training images**: 27,300 against about 2 million.
- **Fine-tuning CatVTON on my own pipeline kept it as good** as the original (the ranges overlap).

![Unpaired try-on: person, garment, plain SD before training, my model, my fine-tuned CatVTON, official CatVTON](assets/compare_unpaired.png)

*Unpaired test: each person wears a garment from a different photo.*

![Paired try-on: real photo, mask, models](assets/compare_paired.png)

*Paired test: the real photo is the answer key.*

---

## How it works

### The big idea (CatVTON-style "stacking")
1. Take the **person photo** and paint the clothing area grey (this is the **mask**: "repaint here, don't touch anything else").
2. Take the **garment photo**.
3. **Stack them on top of each other** into one tall picture (person on top, garment below).
4. Ask Stable Diffusion inpainting to **fill in the grey area**. Its **self-attention** layers can "look down" at the garment in the lower half and copy it into the hole.
5. Cut off the bottom half. That's the result.

There is **no text prompt** and **no separate garment network**. The text cross-attention layers are switched off, and the model only "reads" pictures.

### What gets trained
- **Only the self-attention layers:** about **49.6M** of the UNet's roughly **860M** parameters (5.8%). The VAE and everything else stay frozen.
- **Why:** self-attention is exactly the part that decides *"where should I look?"*, which is what try-on needs. Training 5.8% of the model fits in a free T4's memory (peak 6.6 GB at batch 4) and leaves the rest of Stable Diffusion's knowledge intact.

### The math, in four lines
- **Compress:** a 512x384 photo becomes a 64x48x4 "latent" through the VAE: `z = 0.18215 · Encoder(x)`.
- **Add noise:** `z_t = √ᾱ_t · z_0 + √(1 − ᾱ_t) · ε`, where ε is random noise and t says how much.
- **Learn:** the UNet guesses the noise; the loss is `mean((ε − ε_guess)²)`.
- **Guidance when drawing:** `ε = ε_no_garment + 2.5 × (ε_with_garment − ε_no_garment)`. The 2.5 turns up the volume on what the garment adds. To make this possible, the garment is hidden in 10% of training examples.

### Training setup
| Setting | Value |
| --- | --- |
| Base model | Stable Diffusion 1.5 inpainting (UNet, 9 input channels) + `sd-vae-ft-mse` VAE |
| Data | VITON-HD: 11,647 training pairs, 2,032 test pairs, 512x384 |
| Trainable | Self-attention only (80 weight tensors, ~49.6M parameters) |
| Optimizer | AdamW, weight decay 0.01, gradient clipping at 1.0 |
| Learning rate | 3e-5 with a 200-step warm-up (main run); 1e-5 (safety run) |
| Precision | fp16 with gradient scaling (the T4 has no fast bf16) |
| Batch | 4 per GPU |
| Main run | **6,825 steps**, 27,300 images, 7.0 hours on one T4 |
| Safety run | 674 steps from the official CatVTON weights, 0.67 hours |
| Garment dropout | 10% (for classifier-free guidance) |
| Checkpoints | Every 250 steps, resumable, written atomically (temp folder + rename) |

![Training curves](assets/training_curves.png)

The main run's held-out eval loss fell from **0.128 to 0.090**, close to the official CatVTON weights' **0.089** on the same check. Full logs: [`results/`](results/).

| Step 0 (plain SD inpainting) | Step 6,825 (my trained model) |
| --- | --- |
| ![step 0](assets/main_samples_step_0000.png) | ![step 6825](assets/main_samples_step_6825.png) |

---

## Text-to-garment: designing a top from words

**Model:** SDXL-Turbo (`stabilityai/sdxl-turbo`) with the fp16-safe VAE (`madebyollin/sdxl-vae-fp16-fix`). Code: [`src/garment_gen.py`](src/garment_gen.py).

**Pipeline:** words → 4 designs → cleaned to look like a VITON-HD garment photo → try-on.

1. **Is it a top?** The try-on model only learned upper-body tops, so the app warns on words like *dress, skirt, trousers, jeans, shorts*, unless a top word is also there (*"dress shirt"* and *"denim jacket"* are tops).
2. **Prompt template:** your words are wrapped in *"product photo of a {your words}, upper-body top, flat lay, garment only, front view, … isolated on pure white background, … clothing catalog"*, so the designer draws the kind of picture the try-on model was trained on.
3. **Words → numbers:** SDXL reads the prompt with two CLIP text encoders (768 + 1280 numbers per token = 2048), up to 77 tokens.
4. **Noise → garment in 4 steps:** SDXL-Turbo was distilled from a bigger teacher (Adversarial Diffusion Distillation), so 4 denoising steps are enough instead of ~30. **Guidance is 0**: Turbo follows the words without the guidance "push", so the UNet runs once per step.
5. **Why the special VAE:** in fp16 the largest number is 65,504. Inside the normal SDXL VAE some values overflow, which gives black (NaN) pictures. The fp16-fix VAE keeps them small.
6. **Make it look like VITON-HD:** SDXL makes a 512x512 square with the garment somewhere in it. The app finds the garment (any pixel whose darkest colour channel is below 235), crops a box around it (ignoring rows/columns with under 1% garment pixels), adds a 6% white border, pads to 3:4 and resizes to **384x512**. This closes the **domain gap** between "a nice SDXL picture" and "the tight product photos the try-on model knows".
7. **Seeds:** design k uses seed `design_seed + k`, so the same words + seed always give the same 4 designs.
8. **Two GPUs, two models:** the try-on model lives on GPU 0 and the designer on GPU 1, so they never fight for memory.

**Speed measured in the recorded demo on a Kaggle T4:** 4 designs in **2.9 s**; one try-on (30 steps) in about **9 s**.

**Limits:** tops only; very long prompts are cut at 77 tokens; writing *"no mannequin"* can *add* a mannequin (there is no negative side at guidance 0), so describe what you want, not what you don't.

---

## The demo app

A **Gradio** app ([`src/demo_app.py`](src/demo_app.py)) with:
- **Pick a person** from 12 test-set people (never seen in training) or **upload your own photo** and paint the mask with a red brush.
- **Pick a garment** from 12 test-set garments, upload one, or **design one with words**.
- **Choose the model:** *Your model*, *Safety run*, *Official CatVTON*, or **Compare all three** side by side.
- **Settings:** denoising steps (10 to 50), guidance (1 to 5), seed, and **"keep the rest of the photo"**, which pastes the original photo back outside a softly blurred mask so faces and backgrounds stay sharp: `final = mask × generated + (1 − mask) × original`.
- **Fast model switching:** the three models differ only in their 80 attention tensors, so switching swaps those (about 1 second) instead of reloading 860M parameters.

The [`hf_space/`](hf_space/) folder holds a ready-to-deploy **Hugging Face ZeroGPU Space** version of the same app (bf16, GPU borrowed only while a button runs). The model weights are not in this repo because of GitHub's file-size limit; they live in a separate Hugging Face model repo that the app downloads from (set by `WEIGHTS_REPO`). **Live link: coming soon.**

---

## The 4-day build log

| Day | Goal | What I did | Proof |
| --- | --- | --- | --- |
| **1** | Correct code + a learning training loop | Downloaded and checked VITON-HD and its masks. Ran the **official CatVTON weights through my own code** to prove the pipeline is correct (and fixed a weight-loading bug: newer diffusers has more sub-modules per block, so weights are mapped by rank and checked for equality, 80/80). **Overfit test** on 8 images to prove the loop learns. Save/reload test. **Speed test:** 2.94 s/step at batch 4, peak 6.6 GB on a T4. | [`notebooks/day1_kaggle.ipynb`](notebooks/day1_kaggle.ipynb), [official weights through my code](assets/day1_official_catvton_through_my_code.png), [`results/day1_speed.json`](results/day1_speed.json) |
| **2** | Train | Background "Save & Run All" job on Kaggle. **Safety run** first (fine-tune official CatVTON, 674 steps) so a trained model existed within the first hour. Then the **main run from plain SD inpainting**: 6,825 steps, 7 hours. Planned for 2-GPU DDP; it ran out of memory on GPU 0 at the first evaluation, so the script **fell back to one GPU automatically** and finished. | [`notebooks/day2_kaggle_training.ipynb`](notebooks/day2_kaggle_training.ipynb) (with outputs), [`src/train.py`](src/train.py) |
| **3** | Fair evaluation + demo | 200 test pairs, two GPUs generating in parallel (one paired, one unpaired), each picture saved immediately so a stopped run resumes. **FID and KID written by hand** and checked against torchmetrics. Built the Gradio demo. | [`notebooks/day3_kaggle_eval.ipynb`](notebooks/day3_kaggle_eval.ipynb), [`src/eval_tools.py`](src/eval_tools.py), [`src/gen.py`](src/gen.py) |
| **4** | Text-to-garment | Added SDXL-Turbo as a garment designer on the second GPU, the VITON-style crop/pad step, the "is it a top?" check, and the design box in the app. Recorded the demo video. | [`notebooks/day4_text_to_garment_demo.ipynb`](notebooks/day4_text_to_garment_demo.ipynb), [`src/garment_gen.py`](src/garment_gen.py) |

---

## Where it fails, and why

![Worst 4 paired results for my model: real photo, mask, mine, CatVTON](assets/failures_main.png)

1. **It invents patterns on plain dark tops.** On a plain navy or black top, my model sometimes paints a check pattern, a floral print or a graphic, and even extra sleeves. CatVTON copies the plain top correctly. My reading: a plain dark garment gives the model very little to "look at". With limited training, Stable Diffusion's own habit of filling space with texture wins over copying the garment.
2. **The mask decides what can change.** In the unpaired grid, the old red sleeve cuffs survive in **all three** models, because the mask doesn't cover the forearms. On a belted outfit, CatVTON fails too. When every model fails the same way, the problem is the input, not the training.

---

## Limitations and future work

| Limitation | Why it happens | What I'd do next |
| --- | --- | --- |
| **Masks** limit what can change (old sleeve cuffs stay, tops don't tuck in) | VITON-HD's ready-made masks don't cover forearms or the waistband area | **Garment-aware masks** from a human-parsing / pose model, sized for the *new* garment (long sleeves, cropped tops) |
| **Uploaded photos need a hand-painted mask** | There's no parsing model in the app yet | Add an automatic human-parsing model to build the mask |
| **Invents prints on plain dark tops** | Little texture to copy + limited training (1.3% of CatVTON's images) | Train longer, oversample plain garments, try lower guidance for low-texture garments |
| **Tops only** | VITON-HD is upper-body only | Train on **DressCode** (upper body, lower body and dresses) |
| **Text designs aren't always clean product shots** | SDXL-Turbo wasn't trained on catalog photos | A background remover, an automatic "is this a clean garment?" check, or a LoRA fine-tune of the designer on VITON-HD garment photos |
| **2-GPU training ran out of memory at evaluation** | The VAE encode during eval needed an extra 1.5 GB on GPU 0 | Free memory / smaller eval chunks before eval so DDP runs end to end |
| **Speed (~9 s per try-on on a T4)** | 30 DDIM steps × 2 UNet passes for guidance | Fewer steps with a better sampler, or distillation |

---

## Skills used in this project

**Generative AI and diffusion models**
- Latent diffusion: VAE latents, the forward noising process, noise-prediction (ε) training objective, DDPM training scheduler and DDIM sampling
- Inpainting models (9-channel UNet input: noisy latent + mask + masked-image latent)
- Classifier-free guidance, including conditioning dropout during training to enable it
- CatVTON-style concatenation try-on: self-attention as the garment-to-person "copy" mechanism, removing text cross-attention
- Text-to-image with SDXL-Turbo: dual CLIP text encoders, few-step distilled sampling (Adversarial Diffusion Distillation), guidance 0
- Prompt engineering for catalog-style product images
- Chaining two generative models into one pipeline (text → garment → try-on)

**Deep learning engineering (PyTorch)**
- Writing a custom training loop from scratch (no Trainer)
- Parameter-efficient fine-tuning: freezing a 860M-parameter UNet and training only ~49.6M self-attention parameters (5.8%)
- Mixed precision: fp16 with gradient scaling on T4; bf16 detection by GPU compute capability; fp16 overflow (NaN) debugging and the fp16-fix VAE
- AdamW, learning-rate warm-up, weight decay, gradient clipping
- Multi-GPU: Distributed Data Parallel (DDP) with `torch.distributed`, all-reduce, plus an automatic single-GPU fallback
- Fault-tolerant training: resumable checkpoints every 250 steps, atomic saves, time-budget stopping
- Debugging model loading: mapping checkpoint keys across library versions and verifying every tensor
- Sanity checks before long runs: overfit test, save/reload test, speed and memory profiling

**Computer vision**
- Virtual try-on (VITON-HD dataset, paired vs unpaired evaluation)
- Image masks, mask blurring and compositing (`mask × generated + (1 − mask) × original`)
- Image pre-processing: foreground detection, cropping, padding to an aspect ratio, resizing to close a domain gap

**Evaluation and experiment design**
- Image-quality metrics: SSIM, LPIPS, FID, KID
- Implementing FID and KID by hand (matrix square root via eigenvalues) and verifying against torchmetrics
- Fair benchmarking: same code, resolution, sampler, steps, guidance and seed for every model
- Baselines and bounds: before-training baseline, published-model baseline, VAE round-trip ceiling, real-photo FID floor
- Confidence intervals and judging which gaps are real
- Failure analysis: finding worst cases and separating model errors from input (mask) errors

**MLOps, tools and deployment**
- Hugging Face `diffusers`, `transformers`, `accelerate`, `safetensors`, Hugging Face Hub / `HfFileSystem`
- `torchmetrics`, `torch-fidelity`, NumPy, Pillow, Matplotlib
- Kaggle GPU notebooks: background "Save & Run All" jobs, 12-hour limits, attaching outputs between notebooks
- Google Colab (Day 1 prototype)
- Reproducibility: pinned library versions, fixed seeds, resumable generation
- **Gradio** web app: image editor for mask painting, galleries, model comparison, public share links
- Hugging Face **Spaces (ZeroGPU)** deployment prep
- Parallel generation across two GPUs with independent worker processes
- Git and GitHub; screen-recording a product demo

**Research and communication**
- Reading and re-implementing a published method (CatVTON) and reproducing its numbers through my own code
- Planning compute under a free-tier budget (measured speed → steps that fit)
- Writing up results honestly, including what didn't work

---

## Repository layout

```
GENAI_virtual-tryon-diffusion/
├── README.md                  ← this page
├── requirements.txt           ← library versions used
├── assets/                    ← pictures and the demo video used in this README
├── notebooks/                 ← the Kaggle notebooks, one per day (run these)
│   ├── day1_kaggle.ipynb                       setup, baseline, overfit + speed tests
│   ├── day2_kaggle_training.ipynb              training (saved with its outputs)
│   ├── day3_kaggle_eval.ipynb                  scoring: SSIM, LPIPS, FID, KID
│   ├── day3_kaggle_demo.ipynb                  Gradio try-on app
│   └── day3_text_to_garment_demo.ipynb         Gradio app + SDXL-Turbo designer
├── src/                       ← the Python files the notebooks write and use
│   ├── vton_core.py           dataset, masks, model setup, try-on sampler, loss
│   ├── train.py               training script (1 or 2 GPUs, resumable)
│   ├── gen.py                 evaluation picture generator (resumable)
│   ├── eval_tools.py          SSIM, LPIPS, FID, KID
│   ├── demo_app.py            Gradio app
│   └── garment_gen.py         SDXL-Turbo text-to-garment designer
├── hf_space/                  ← Hugging Face Space version (weights hosted separately)
├── tests/                     ← fast CPU tests with tiny models (run by CI on every push)
├── scripts/deploy_space.py    ← CD step: uploads hf_space/ to the Hugging Face Space
├── Dockerfile                 ← the same app as a container that runs anywhere
└── .github/workflows/ci-cd.yml ← the CI/CD pipeline (GitHub Actions)
└── results/                   ← score tables, per-image scores, training logs
```

The model weights (about 200 MB each) are not stored here because GitHub limits files to 100 MB.

---

## Run it yourself

Everything runs on **free Kaggle GPUs** (Accelerator: **GPU T4 x2**, Internet: **On**). Each notebook explains every cell and prints `PASS` when a step worked.

1. [`notebooks/day1_kaggle.ipynb`](notebooks/day1_kaggle.ipynb): set-up, baseline, overfit test and speed test.
2. [`notebooks/day2_kaggle_training.ipynb`](notebooks/day2_kaggle_training.ipynb): **Save & Run All** in the background (about 8.5 hours).
3. [`notebooks/day3_kaggle_eval.ipynb`](notebooks/day3_kaggle_eval.ipynb): attach the Day 2 notebook's output, **Save & Run All** (a few hours; it resumes if stopped).
4. [`notebooks/day4_text_to_garment_demo.ipynb`](notebooks/day4_text_to_garment_demo.ipynb): attach the Day 2 output, **Run All** in the editor, open the `gradio.live` link it prints. Stop the session when you're done.

---

## CI/CD and Docker

Every push runs a **GitHub Actions** pipeline ([`ci-cd.yml`](.github/workflows/ci-cd.yml)):

| Stage | When | What it does |
| --- | --- | --- |
| **Lint** | every push / pull request | `ruff` checks for syntax errors and undefined names |
| **Test** | after lint passes | `pytest` on CPU with tiny random models and a fake VITON-HD zip: helper functions, weight save/load, the whole Gradio app answering over HTTP. Runs offline in under a minute. |
| **Docker** | after tests pass | builds the image and runs the same tests **inside the container** |
| **Deploy (CD)** | push to `main` | uploads `hf_space/` to the Hugging Face ZeroGPU Space with `huggingface_hub` |
| **Release (CD)** | version tag `v*` | builds the GPU image and publishes it to GitHub Container Registry (`ghcr.io`) |

**Run it with Docker** on any machine with an NVIDIA GPU (needs the NVIDIA Container Toolkit):

```bash
docker run --gpus all -p 7860:7860 \
  -e WEIGHTS_REPO=<hf-user>/virtual-tryon-weights \
  -v hf-cache:/home/app/.cache/huggingface \
  ghcr.io/aadyabubber/genai_virtual-tryon-diffusion:latest
# then open http://localhost:7860
```

The Space itself is a Gradio-SDK Space, not a Docker Space, because Hugging Face's free ZeroGPU works only with the Gradio SDK.

---

## Credits

- **Method and baseline weights:** CatVTON, *"CatVTON: Concatenation Is All You Need for Virtual Try-On with Diffusion Models"* (Chong et al., 2024).
- **Dataset:** VITON-HD (Choi et al., 2021).
- **Base models:** Stable Diffusion 1.5 inpainting; `stabilityai/sd-vae-ft-mse`; SDXL-Turbo (Sauer et al., *Adversarial Diffusion Distillation*, 2023); `madebyollin/sdxl-vae-fp16-fix`.
- **Libraries:** PyTorch, Hugging Face diffusers / transformers / accelerate, torchmetrics, Gradio.

This is a personal learning project.

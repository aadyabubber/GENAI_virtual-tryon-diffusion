# ===== gen.py : make try-on pictures for a list of jobs, on ONE GPU =====
# Launched by the Day 3 notebook, one copy per GPU:  CUDA_VISIBLE_DEVICES=<n> python gen.py <config.json>
# A "job" = one model x one test setting, e.g. "main / unpaired". Every picture is saved as a PNG
# the moment it is made, so a stopped run carries on where it left off.
import os, sys, json, time
import torch

cfg = json.load(open(sys.argv[1]))
sys.path.insert(0, cfg["code_dir"])
import vton_core as V

CUDA = torch.cuda.is_available() and not cfg.get("force_cpu", False)
DEVICE = "cuda" if CUDA else "cpu"
BF16 = CUDA and torch.cuda.get_device_capability(0)[0] >= 8
DTYPE = torch.bfloat16 if BF16 else (torch.float16 if CUDA else torch.float32)
TAG = f"[worker {cfg['worker']}]"
def log(*a): print(TAG, *a, flush=True)

H, W = cfg["res"]
vae, unet, attn, _, infer_sched = V.load_models(DEVICE)
unet.eval()
# "plain SD" = the attention weights exactly as downloaded, before any try-on training. Keep a copy.
plain_path = os.path.join(cfg["scratch"], f"plain_sd_attention_w{cfg['worker']}.safetensors")
V.save_attention(attn, plain_path)

t0 = time.time()
datasets = {s: V.VitonHD(cfg["data_root"], "test", size=(H, W), paired=(s == "paired")) for s in ("paired", "unpaired")}
for job in cfg["jobs"]:
    name, setting, idx = job["model"], job["setting"], job["indices"]
    out_dir = os.path.join(cfg["out_root"], name, setting)
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "_done")):
        log(f"{name}/{setting}: already finished, skipping"); continue
    if name != "vae_ceiling":
        V.load_attention(attn, plain_path if job["weights"] == "plain" else job["weights"])
    ds = datasets[setting]
    bs, made, job_t, job_n, stopped = cfg["batch"], 0, time.time(), 0, False
    for start in range(0, len(idx), bs):
        chunk = idx[start:start + bs]
        outs = [os.path.join(out_dir, ds.pairs[i][0].replace(".jpg", ".png")) for i in chunk]
        if all(os.path.exists(o) for o in outs):
            made += len(chunk); continue
        if time.time() - t0 > cfg["budget_s"]:
            log(f"{name}/{setting}: time budget used up at {made}/{len(idx)}; stopping (a re-run continues from here)")
            stopped = True; break
        batch = torch.utils.data.default_collate([ds[i] for i in chunk])
        with torch.no_grad(), V.autocast(DEVICE, DTYPE):
            if name == "vae_ceiling":       # no diffusion at all: just squeeze the real photo into latents and back
                lat = V.encode(vae, batch["person"].to(DEVICE))
                img = vae.decode(lat.to(vae.dtype) / vae.config.scaling_factor).sample.clamp(-1, 1)
            else:                           # same seed for the same chunk, for every model -> a fair race
                img = V.tryon(batch["person"], batch["cloth"], batch["mask"], vae, unet, infer_sched,
                              steps=cfg["steps"], guidance=cfg["guidance"], seed=cfg["seed"] + start, device=DEVICE)
        for k, o in enumerate(outs):
            V.to_pil(img[k]).save(o)
        made += len(chunk); job_n += len(chunk)
        log(f"{name}/{setting}: {made}/{len(idx)} | {(time.time() - job_t) / job_n:.1f} s per picture")
    if not stopped:
        open(os.path.join(out_dir, "_done"), "w").write("ok")
        log(f"{name}/{setting}: DONE")
log(f"worker finished in {(time.time() - t0) / 3600:.2f} h")

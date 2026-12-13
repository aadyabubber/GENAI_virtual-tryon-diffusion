# ===== train.py : one training run, on 1 or 2 GPUs, that can stop and resume safely =====
# Launched by the Day 2 notebook with:  torchrun --nproc_per_node=<gpus> train.py <config.json>
import os, sys, json, time, math, shutil, random
import numpy as np
import torch
import torch.distributed as dist

cfg = json.load(open(sys.argv[1]))
sys.path.insert(0, cfg["code_dir"])
import vton_core as V

# ---------------------------------------------------------------- 1. who am I? (one process per GPU)
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
RANK = int(os.environ.get("RANK", "0"))
LOCAL = int(os.environ.get("LOCAL_RANK", "0"))
CUDA = torch.cuda.is_available() and not cfg.get("force_cpu", False)
DEVICE = f"cuda:{LOCAL}" if CUDA else "cpu"
if CUDA:
    torch.cuda.set_device(LOCAL)
if WORLD > 1:
    dist.init_process_group("nccl" if CUDA else "gloo")
MAIN = RANK == 0
BF16 = CUDA and torch.cuda.get_device_capability(LOCAL)[0] >= 8
DTYPE = torch.bfloat16 if BF16 else (torch.float16 if CUDA else torch.float32)

def log(*a):
    if MAIN:
        print(*a, flush=True)

torch.manual_seed(cfg["seed"] + RANK); random.seed(cfg["seed"] + RANK); np.random.seed(cfg["seed"] + RANK)
OUT = cfg["out_dir"]; STATE = f"{OUT}/state"
if MAIN:
    for d in [OUT, f"{OUT}/samples", f"{OUT}/checkpoints", STATE]:
        os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------- 2. data
H, W = cfg["res"]
train_ds = V.VitonHD(cfg["data_root"], "train", size=(H, W))
sampler = torch.utils.data.distributed.DistributedSampler(train_ds, num_replicas=WORLD, rank=RANK, shuffle=True, seed=cfg["seed"]) if WORLD > 1 else None
loader = torch.utils.data.DataLoader(train_ds, batch_size=cfg["bs_per_gpu"], sampler=sampler, shuffle=(sampler is None),
                                     num_workers=cfg["workers"], drop_last=True, pin_memory=CUDA, persistent_workers=cfg["workers"] > 0)
# fixed test examples: the same ones every time, so curves and pictures are comparable
test_paired = V.VitonHD(cfg["data_root"], "test", size=(H, W), paired=True)
test_unpaired = V.VitonHD(cfg["data_root"], "test", size=(H, W), paired=False)
eval_batch = torch.utils.data.default_collate([test_paired[i] for i in range(cfg["eval_images"])])
sample_batch = torch.utils.data.default_collate([test_unpaired[i] for i in cfg["sample_ids"]])

# ---------------------------------------------------------------- 3. model
vae, unet, attn, train_sched, infer_sched = V.load_models(DEVICE)
if cfg["init"] == "catvton":
    from huggingface_hub import hf_hub_download
    path = cfg.get("catvton_path") or hf_hub_download(V.CATVTON_REPO, f"{V.CATVTON_SUBFOLDER}/attention/model.safetensors")
    V.load_attention(attn, path)
    log("start: official CatVTON weights")
else:
    log("start: plain Stable Diffusion inpainting (attention not trained for try-on yet)")
unet.enable_gradient_checkpointing()
unet.train()

opt = torch.optim.AdamW(attn.parameters(), lr=cfg["lr"], weight_decay=1e-2)
warm = cfg["warmup"]
sched_lr = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))   # ramp up, then constant
scaler = torch.amp.GradScaler("cuda") if (CUDA and not BF16) else None

# ---------------------------------------------------------------- 4. resume if a save point exists
step, imgs_seen, train_seconds = 0, 0, 0.0
resume_from = None
for cand in [f"{STATE}/latest"] + cfg.get("resume_search", []):
    if os.path.exists(f"{cand}/meta.json"):
        resume_from = cand; break
if resume_from:
    V.load_attention(attn, f"{resume_from}/attention.safetensors")
    st = torch.load(f"{resume_from}/train_state.pt", map_location="cpu", weights_only=False)
    opt.load_state_dict(st["opt"]); sched_lr.load_state_dict(st["sched"])
    if scaler is not None and st.get("scaler"): scaler.load_state_dict(st["scaler"])
    meta = json.load(open(f"{resume_from}/meta.json"))
    step, imgs_seen, train_seconds = meta["step"], meta["imgs_seen"], meta["train_seconds"]
    log(f"RESUMED from {resume_from} at step {step}")
    if MAIN and os.path.abspath(resume_from) != os.path.abspath(f"{STATE}/latest"):
        # bring the old logs and pictures along so the run's history stays in one place
        old_out = os.path.dirname(os.path.dirname(resume_from))
        for name in ["loss_log.csv", "eval_log.csv"]:
            if os.path.exists(f"{old_out}/{name}") and not os.path.exists(f"{OUT}/{name}"):
                shutil.copy(f"{old_out}/{name}", f"{OUT}/{name}")
        if os.path.isdir(f"{old_out}/samples"):
            shutil.copytree(f"{old_out}/samples", f"{OUT}/samples", dirs_exist_ok=True)

model = unet
if WORLD > 1:
    model = torch.nn.parallel.DistributedDataParallel(unet, device_ids=[LOCAL] if CUDA else None)

# ---------------------------------------------------------------- 5. helpers run by GPU 0 only
def save_state():
    tmp = f"{STATE}/tmp"
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    V.save_attention(attn, f"{tmp}/attention.safetensors")
    torch.save({"opt": opt.state_dict(), "sched": sched_lr.state_dict(), "scaler": scaler.state_dict() if scaler else None}, f"{tmp}/train_state.pt")
    json.dump({"step": step, "imgs_seen": imgs_seen, "train_seconds": train_seconds, "run": cfg["run_name"]}, open(f"{tmp}/meta.json", "w"))
    shutil.rmtree(f"{STATE}/latest", ignore_errors=True)
    os.rename(tmp, f"{STATE}/latest")            # swap in one move: a crash mid-save can't leave a broken save point

def save_samples():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    with V.autocast("cuda" if CUDA else "cpu", DTYPE):
        out = V.tryon(sample_batch["person"], sample_batch["cloth"], sample_batch["mask"], vae, unet, infer_sched,
                      steps=cfg["sample_steps"], guidance=2.5, seed=42, device=DEVICE)
    n = out.shape[0]
    fig, ax = plt.subplots(3, n, figsize=(2.2 * n, 8.5))
    for c in range(n):
        for r, (x, t) in enumerate([(sample_batch["person"][c], "person"), (sample_batch["cloth"][c], "garment"), (out[c], f"step {step}")]):
            ax[r, c].imshow(V.to_pil(x)); ax[r, c].axis("off")
            if c == 0: ax[r, c].set_title(t, loc="left")
    plt.tight_layout(); plt.savefig(f"{OUT}/samples/step_{step:06d}.png", dpi=80); plt.close(fig)
    unet.train()

# ---------------------------------------------------------------- 6. the training loop
log(f"run '{cfg['run_name']}': {WORLD} GPU(s) x batch {cfg['bs_per_gpu']} = {WORLD * cfg['bs_per_gpu']} images per step, "
    f"lr {cfg['lr']}, up to {cfg['max_steps']} steps or {cfg['time_budget_s']/3600:.1f} h")
if MAIN and not os.path.exists(f"{OUT}/loss_log.csv"):
    open(f"{OUT}/loss_log.csv", "w").write("step,loss,lr,images_seen,hours\n")
    open(f"{OUT}/eval_log.csv", "w").write("step,eval_loss\n")
if MAIN and step == 0:
    e = V.eval_loss(eval_batch, vae, unet, train_sched, DEVICE, DTYPE)
    open(f"{OUT}/eval_log.csv", "a").write(f"0,{e:.5f}\n"); log(f"eval loss at start: {e:.4f}")
    save_samples()

epoch = step * WORLD * cfg["bs_per_gpu"] // len(train_ds)
t_start = time.time() - train_seconds
recent = []
bad_steps = 0
broken = False
done = False
while not done:
    if sampler is not None: sampler.set_epoch(epoch)
    for batch in loader:
        loss = V.train_step(batch, vae, model, train_sched, attn, opt, "cuda" if CUDA else "cpu", DTYPE, scaler)
        sched_lr.step()
        step += 1; imgs_seen += WORLD * cfg["bs_per_gpu"]; recent.append(loss)
        train_seconds = time.time() - t_start

        bad_steps = bad_steps + 1 if not math.isfinite(loss) else 0     # one odd fp16 step is fine; 20 in a row is not
        # everyone must agree when to stop, so GPU 0 decides and tells the others: [stop?, broken?]
        flags = torch.tensor([float(step >= cfg["max_steps"] or train_seconds >= cfg["time_budget_s"] or bad_steps >= 20),
                              float(bad_steps >= 20)], device=DEVICE)
        if WORLD > 1: dist.broadcast(flags, 0)
        stop, broken = bool(flags[0].item()), bool(flags[1].item())

        if MAIN and step % cfg["log_every"] == 0:
            fin = [x for x in recent if math.isfinite(x)]; recent = []
            avg = float(np.mean(fin)) if fin else float("nan")
            open(f"{OUT}/loss_log.csv", "a").write(f"{step},{avg:.5f},{sched_lr.get_last_lr()[0]:.2e},{imgs_seen},{train_seconds/3600:.3f}\n")
            log(f"step {step:6d} | loss {avg:.4f} | {train_seconds/step:.2f} s/step | {train_seconds/3600:.2f} h")
        if broken:
            log("FAIL: the loss was NaN/inf for 20 steps in a row. Stopping WITHOUT saving, so the last good save point is kept.")
        if MAIN and not broken and (step % cfg["eval_every"] == 0 or stop):
            e = V.eval_loss(eval_batch, vae, unet, train_sched, DEVICE, DTYPE)
            open(f"{OUT}/eval_log.csv", "a").write(f"{step},{e:.5f}\n"); log(f"   eval loss {e:.4f}")
        if MAIN and not broken and (step % cfg["sample_every"] == 0 or stop):
            save_samples()
        if MAIN and not broken and (step % cfg["ckpt_every"] == 0 or stop):
            save_state()
            if step % cfg["keep_every"] == 0 or stop:
                V.save_attention(attn, f"{OUT}/checkpoints/attention_step{step:06d}.safetensors")
        if WORLD > 1: dist.barrier()          # wait for GPU 0 to finish saving before going on
        if stop:
            done = True; break
    epoch += 1

if MAIN and not broken:
    V.save_attention(attn, f"{OUT}/final_attention.safetensors")
    json.dump({"step": step, "imgs_seen": imgs_seen, "hours": train_seconds / 3600, "gpus": WORLD}, open(f"{OUT}/DONE.json", "w"))
    log(f"FINISHED '{cfg['run_name']}': {step} steps, {imgs_seen:,} images, {train_seconds/3600:.2f} h")
if WORLD > 1:
    dist.barrier(); dist.destroy_process_group()

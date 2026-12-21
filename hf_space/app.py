# ===== app.py : the Hugging Face Space version of the try-on demo =====
# Same web page as the Kaggle Day 4 notebook (demo_app.py, garment_gen.py, vton_core.py are copied unchanged).
# What is different here, and why:
#   1. ZeroGPU: the Space borrows a GPU only while a button is running (@spaces.GPU), then hands it back.
#      That's how free accounts get a GPU at all; visitors get a few free GPU minutes per day.
#   2. No Kaggle input: the 12 test people + 12 garments are pulled out of the VITON-HD zip at start-up
#      (only those ~40 small files, not the whole 4 GB), and your weights come from the weights/ folder.
#   3. The attention weights are re-loaded at the start of EVERY try-on. On ZeroGPU each button press can run
#      in a fresh worker, so we can't trust "the model I loaded last time is still loaded".
import os, sys, glob, json, time, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

try:                                   # `spaces` is pre-installed on Hugging Face; elsewhere the decorator is a no-op
    import spaces
    GPU = spaces.GPU
except ImportError:
    def GPU(fn=None, **kw):
        return fn if fn is not None else (lambda f: f)

import numpy as np
import torch
import gradio as gr
from PIL import Image
from huggingface_hub import hf_hub_download

import vton_core as V
import demo_app as D

ON_ZERO = os.environ.get("SPACES_ZERO_GPU", "").lower() in ("1", "t", "true")   # set by Hugging Face on ZeroGPU
DEVICE = "cuda" if (ON_ZERO or torch.cuda.is_available()) else "cpu"
if ON_ZERO:
    DTYPE = torch.bfloat16             # ZeroGPU cards are recent (bf16 is fast and safe there)
elif DEVICE == "cuda":
    DTYPE = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
else:
    DTYPE = torch.float32
DEVICE_NAME = "ZeroGPU" if ON_ZERO else (torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU (slow)")
# The text-to-garment designer (SDXL-Turbo, ~7 GB) only makes sense on a GPU. DESIGNER=0 turns it off.
USE_DESIGNER = os.environ.get("DESIGNER", "1" if DEVICE == "cuda" else "0") == "1"

DATA_REPO, DATA_FILE = "windycity/tryon_test", "zalando-hd-resized.zip"   # same VITON-HD copy the notebooks used
EXAMPLES = os.path.join(HERE, "examples")
N_PEOPLE, N_GARMENTS = 12, 12


# ---------------------------------------------------------------- 1. example people + garments
def open_dataset_zip():
    """Open the VITON-HD zip WITHOUT downloading all 4 GB if we can.
    A zip file keeps a table of contents at its END, so a reader can jump straight to the few files it needs.
    HfFileSystem lets Python 'seek' inside a file on Hugging Face (it asks only for those byte ranges)."""
    local = os.environ.get("DATASET_ZIP")                  # used by the offline test
    if local:
        return zipfile.ZipFile(local)
    try:
        from huggingface_hub import HfFileSystem
        f = HfFileSystem().open(f"datasets/{DATA_REPO}/{DATA_FILE}", "rb", block_size=2**20)
        print("reading the VITON-HD zip in place (no full download)")
        return zipfile.ZipFile(f)
    except Exception as e:
        print("in-place read failed:", repr(e), "-> downloading the whole zip once (a few minutes)")
        return zipfile.ZipFile(hf_hub_download(DATA_REPO, DATA_FILE, repo_type="dataset"))


def prepare_examples():
    """Pick the SAME 12 people and 12 garments as the Kaggle demo and save them as small PNG/JPG files."""
    manifest = os.path.join(EXAMPLES, "manifest.json")
    if os.path.exists(manifest):
        return json.load(open(manifest))
    t = time.time()
    z = open_dataset_zip()
    names = z.namelist()
    root = [n for n in names if n.endswith("test_pairs.txt")][0][: -len("test_pairs.txt")]   # folder prefix inside the zip
    pairs = [tuple(l.split()) for l in z.read(root + "test_pairs.txt").decode().splitlines() if l.strip()]
    has_agn = any(n.startswith(root + "test/agnostic-v3.2/") for n in names)
    rd = lambda p: Image.open(__import__("io").BytesIO(z.read(root + p)))
    os.makedirs(f"{EXAMPLES}/people", exist_ok=True); os.makedirs(f"{EXAMPLES}/garments", exist_ok=True)
    people, garments = [], []
    for k, i in enumerate(np.linspace(16, len(pairs) - 1, N_PEOPLE).astype(int)):   # same picks as the notebook
        pname = pairs[int(i)][0]
        person = rd(f"test/image/{pname}").convert("RGB")
        if has_agn:     # identical mask recipe to vton_core.VitonHD (full size -> mask -> resize)
            mask = V.make_mask(person, rd(f"test/agnostic-v3.2/{pname}").convert("RGB"))
        else:
            mask = V.make_mask_from_parse(rd(f"test/image-parse-v3/{pname.replace('.jpg', '.png')}"))
        person = person.resize((D.W, D.H), Image.BICUBIC)
        mask = mask.resize((D.W, D.H), Image.NEAREST).point(lambda v: 255 if v > 127 else 0)
        pp, mp = f"{EXAMPLES}/people/{k + 1:02d}_person.png", f"{EXAMPLES}/people/{k + 1:02d}_mask.png"
        person.save(pp); mask.save(mp)
        people.append([f"Person {k + 1}", pp, mp])
    for i in np.linspace(40, len(pairs) - 1, N_GARMENTS).astype(int):
        c = pairs[int(i)][1]
        gp = f"{EXAMPLES}/garments/{c}"
        open(gp, "wb").write(z.read(root + f"test/cloth/{c}"))
        garments.append(gp)
    info = {"people": people, "garments": garments}
    json.dump(info, open(manifest, "w"))
    print(f"examples ready in {time.time() - t:.0f} s")
    return info


# ---------------------------------------------------------------- 2. weights
WEIGHTS_REPO = os.environ.get("WEIGHTS_REPO", "")     # e.g. "your-hf-name/virtual-tryon-weights" (a Hugging Face model repo)


def find_weights():
    """Your two files, main.safetensors and safety.safetensors, are looked for in two places:
    1. inside this folder (any .safetensors whose path says 'main' or 'safety', e.g. weights/main.safetensors);
    2. otherwise, downloaded from the model repo named in the WEIGHTS_REPO setting.
    Keeping the weights in their own model repo means the code (GitHub -> Space) and the weights (Hugging Face)
    travel separately: GitHub refuses files over 100 MB, and the Docker image doesn't need them baked in."""
    files = sorted(glob.glob(os.path.join(HERE, "**", "*.safetensors"), recursive=True))
    w = {}
    for run in ("main", "safety"):
        hits = [f for f in files if run in os.path.relpath(f, HERE).lower()]
        if hits:
            w[run] = hits[0]
        elif WEIGHTS_REPO:
            w[run] = hf_hub_download(WEIGHTS_REPO, f"{run}.safetensors")
        else:
            raise FileNotFoundError(f"Missing your '{run}' weights: set WEIGHTS_REPO to the model repo that holds "
                                    f"{run}.safetensors, or put the file at weights/{run}.safetensors "
                                    f"(found: {[os.path.relpath(f, HERE) for f in files]})")
    w["catvton"] = hf_hub_download(V.CATVTON_REPO, f"{V.CATVTON_SUBFOLDER}/attention/model.safetensors")
    for k, p in w.items():
        print(f"found {k:8s} {p}")
    return w


# ---------------------------------------------------------------- 3. models (loaded ONCE, at start-up)
EX = prepare_examples()
WEIGHTS = find_weights()
vae, unet, attn, _, sched = V.load_models(DEVICE)   # on ZeroGPU, .to("cuda") here is the recommended pattern
unet.eval()
ENGINE = D.TryOn(V, vae, unet, attn, sched, WEIGHTS, DEVICE, DTYPE)
PEOPLE = [(n, Image.open(p).convert("RGB"), Image.open(m).convert("L")) for n, p, m in EX["people"]]

DESIGNER = None
if USE_DESIGNER:
    import garment_gen as G
    DESIGNER = G.GarmentMaker(device=DEVICE)


# ---------------------------------------------------------------- 4. the two GPU jobs
def tryon_seconds(person, mask, cloth, key, steps=30, *a, **k):
    """How long to borrow the GPU for one try-on. Asking for less = visitors wait less in the queue."""
    return int(15 + 0.5 * float(steps))


@GPU(duration=tryon_seconds)
def gpu_tryon(person, mask, cloth, key, steps=30, guidance=2.5, seed=42, keep_rest=True):
    ENGINE.current = None                            # always (re)load the chosen model's attention weights
    return D.TryOn.run(ENGINE, person, mask, cloth, key, steps, guidance, seed, keep_rest)


@GPU(duration=30)
def gpu_design(desc, n=4, seed=0):
    return DESIGNER.make(desc, n=n, seed=seed)


class SpaceEngine:            # looks like demo_app.TryOn to the web page, but each run borrows the GPU
    def run(self, *a, **k):
        return gpu_tryon(*a, **k)


class SpaceDesigner:          # looks like garment_gen.GarmentMaker to the web page
    def make(self, desc, n=4, seed=0):
        return gpu_design(desc, n=n, seed=seed)


# ---------------------------------------------------------------- 5. the page
INTRO = f"""**How to use:** pick a person (or upload a front-facing photo and paint over the top), pick or design a garment, press **Try it on**.
Runs on **{DEVICE_NAME}**{": Hugging Face lends this page a GPU for a few seconds per click. Visitors get a few free GPU minutes per day (more if you log in to Hugging Face), so one try-on (about 10 seconds) is cheap, but *Compare all three* uses 3 of them" if ON_ZERO else ""}.
The first click after the page wakes up is slower.
Code and write-up: see the **Files** tab (README.md)."""

app = D.build_demo(SpaceEngine(), PEOPLE, EX["garments"], DEVICE_NAME,
                   designer=SpaceDesigner() if DESIGNER is not None else None)
with gr.Blocks(title="Virtual try-on (CatVTON-style, trained on VITON-HD)") as demo:
    gr.Markdown(INTRO)
    app.render()
demo.go, demo.design = app.go, getattr(app, "design", None)    # handles for the offline test

if __name__ == "__main__":
    # On a Space this is all it needs. In Docker, GRADIO_SERVER_NAME=0.0.0.0 (set in the Dockerfile) makes the page
    # reachable from outside the container; Gradio reads that setting by itself.
    demo.queue(max_size=20).launch(allowed_paths=[EXAMPLES])

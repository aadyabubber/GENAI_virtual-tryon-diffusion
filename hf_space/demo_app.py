# ===== demo_app.py : the Gradio try-on web app =====
import time
import numpy as np
import torch
import gradio as gr
from PIL import Image, ImageFilter, ImageOps

H, W = 512, 384   # the size every model was trained and tested at

def crop_3x4(img, resample=Image.BICUBIC):
    """Person photos: cut the edges off so it's 3 wide x 4 tall (like the training photos), then resize."""
    return ImageOps.fit(img, (W, H), resample, centering=(0.5, 0.4))

def pad_3x4(img):
    """Garment photos: add white space instead of cutting, so no part of the garment is lost."""
    return ImageOps.pad(img.convert("RGB"), (W, H), Image.BICUBIC, color=(255, 255, 255))

def red_overlay(person, mask):
    a = np.asarray(person.convert("RGB")).copy(); m = np.asarray(mask) > 127
    a[m] = (0.55 * a[m] + 0.45 * np.array([255, 0, 0])).astype(np.uint8)
    return Image.fromarray(a)

class TryOn:
    """Holds the one loaded model and swaps the 80 attention tensors when you pick another model."""
    def __init__(self, V, vae, unet, attn, sched, weights, device, dtype):
        self.V, self.vae, self.unet, self.attn, self.sched = V, vae, unet, attn, sched
        self.weights, self.device, self.dtype, self.current = weights, device, dtype, None

    def use(self, key):
        if key != self.current:
            self.V.load_attention(self.attn, self.weights[key]); self.current = key

    @torch.no_grad()
    def run(self, person, mask, cloth, key, steps=30, guidance=2.5, seed=42, keep_rest=True):
        V = self.V
        self.use(key)
        p = V.to_tensor(person.convert("RGB"))[None]
        c = V.to_tensor(cloth.convert("RGB"))[None]
        m = torch.from_numpy((np.asarray(mask.convert("L")) > 127).astype(np.float32))[None, None]
        with V.autocast(self.device, self.dtype):
            out = V.tryon(p, c, m, self.vae, self.unet, self.sched, steps=int(steps), guidance=float(guidance),
                          seed=int(seed), device=self.device)
        result = V.to_pil(out[0])
        if keep_rest:   # outside the mask, put the original photo back (soft edge so there is no seam)
            soft = mask.convert("L").filter(ImageFilter.GaussianBlur(3))
            result = Image.composite(result, person.convert("RGB"), soft)
        return result

LABELS = {"Your model": "main", "Safety run": "safety", "Official CatVTON": "catvton"}

DESIGN_EXAMPLES = ["red floral summer blouse with puff sleeves", "navy blue striped long-sleeve t-shirt",
                   "white cotton shirt with a small embroidered pocket", "yellow knitted sweater with cable pattern",
                   "black sleeveless top with a silver sequin neckline", "pastel green oversized hoodie"]

def build_demo(engine, people, garment_paths, device_name="GPU", designer=None):
    """people: list of (name, person PIL 384x512, mask PIL 384x512) from the VITON-HD test set.
    designer: optional GarmentMaker (garment_gen.py). If given, the page gets a "Design a garment with words" box."""
    names = [n for n, _, _ in people]

    def preview(name):
        _, person, mask = people[names.index(name)]
        return red_overlay(person, mask)

    def mask_from_editor(ed):
        if ed is None or ed.get("background") is None:
            raise gr.Error("Upload a photo first.")
        bg = ed["background"].convert("RGB")
        paint = np.zeros((bg.height, bg.width), dtype=bool)
        for layer in ed.get("layers") or []:
            a = np.asarray(layer.convert("RGBA"))[..., 3] > 0
            if a.shape == paint.shape: paint |= a
        if paint.sum() < 50:
            raise gr.Error("Paint over the clothes you want replaced (the red brush), then press the button.")
        mask = Image.fromarray((paint * 255).astype(np.uint8))
        return crop_3x4(bg), crop_3x4(mask, Image.NEAREST)

    def go(source, name, ed, garment, choice, steps, guidance, seed, keep_rest):
        if garment is None:
            raise gr.Error("Pick or upload a garment first.")
        if source == "upload":
            person, mask = mask_from_editor(ed)
        else:
            _, person, mask = people[names.index(name)]
        cloth = pad_3x4(garment)
        keys = list(LABELS.items()) if choice == "Compare all three" else [(choice, LABELS[choice])]
        out, t0 = [(red_overlay(person, mask), "input (red = repainted)")], time.time()
        for label, key in keys:
            t = time.time()
            out.append((engine.run(person, mask, cloth, key, steps, guidance, seed, keep_rest), f"{label} ({time.time() - t:.1f} s)"))
        return out, f"Done in {time.time() - t0:.1f} s on {device_name}, {int(steps)} steps, guidance {guidance}, seed {int(seed)}."

    def design(desc, seed):
        if not desc or not desc.strip():
            raise gr.Error("Type what the garment should look like, e.g. 'red floral summer blouse'.")
        from garment_gen import not_a_top
        bad = not_a_top(desc)
        warn = ""
        if bad:
            warn = (f"**Heads up:** '{bad}' isn't a top. The try-on model only learned upper-body tops (VITON-HD), "
                    "so it will design and try on a top-style garment; a dress, skirt or trousers won't come out right.\n\n")
            gr.Warning(f"'{bad}' isn't a top: this model only does upper-body tops (shirts, blouses, sweaters...).")
        t = time.time()
        pics = designer.make(desc, n=4, seed=int(seed))
        msg = warn + (f"Made 4 designs in {time.time() - t:.1f} s. Design 1 is now in the garment box; "
               "click another design to use it instead, then press **Try it on**.")
        return pics, pics, pics[0], msg

    def pick_design(designs, evt: gr.SelectData):
        return designs[evt.index]

    with gr.Blocks(title="Virtual try-on demo") as demo:
        gr.Markdown("# Virtual try-on\nPick a person and a garment, then press **Try it on**. "
                    "Model: Stable Diffusion inpainting with CatVTON-style garment concatenation; only the self-attention layers were trained (on VITON-HD)."
                    + ("\n\n**New:** describe a top in words and SDXL-Turbo designs it for you, then try it on." if designer is not None else ""))
        source = gr.State("gallery")
        with gr.Row():
            with gr.Column():
                with gr.Tabs():
                    with gr.Tab("Pick a person") as tab_g:
                        person_dd = gr.Dropdown(names, value=names[0], label="Person (from the test set, never seen in training)")
                        person_prev = gr.Image(value=preview(names[0]), label="Red = the area that gets repainted", interactive=False, height=420)
                    with gr.Tab("Upload your own photo") as tab_u:
                        editor = gr.ImageEditor(type="pil", label="Upload a front-facing photo, then paint over the top you want replaced",
                                                brush=gr.Brush(colors=["#ff0000"], color_mode="fixed", default_size=25),
                                                layers=False, height=420)
                if designer is not None:
                    with gr.Accordion("Design a new garment with words (text-to-garment)", open=True):
                        desc = gr.Textbox(label="Describe a TOP: shirt, blouse, t-shirt, sweater, hoodie... (short is best; no dresses, skirts or trousers)", placeholder="e.g. red floral summer blouse with puff sleeves")
                        gr.Examples([[e] for e in DESIGN_EXAMPLES], inputs=[desc], label="Ideas")
                        with gr.Row():
                            design_seed = gr.Number(0, precision=0, label="Design seed (change it for 4 new ideas)")
                            design_btn = gr.Button("Design it", variant="secondary")
                        designs = gr.State([])
                        design_gallery = gr.Gallery(label="Your 4 designs (click one to use it)", columns=4, height=220,
                                                    object_fit="contain", allow_preview=False)
                        design_info = gr.Markdown()
                garment = gr.Image(type="pil", label="Garment (a product photo on a plain background works best)", height=300)
                gr.Examples([[p] for p in garment_paths], inputs=[garment], label="Or click a garment from the test set")
            with gr.Column():
                choice = gr.Radio(list(LABELS) + ["Compare all three"], value="Your model", label="Model")
                with gr.Accordion("Settings", open=False):
                    steps = gr.Slider(10, 50, value=30, step=5, label="Denoising steps (more = slower, a bit sharper)")
                    guidance = gr.Slider(1.0, 5.0, value=2.5, step=0.5, label="Guidance (how strongly to follow the garment)")
                    seed = gr.Number(42, precision=0, label="Seed (change it for a different variation)")
                    keep_rest = gr.Checkbox(True, label="Keep everything outside the red area exactly as in the photo")
                btn = gr.Button("Try it on", variant="primary")
                result = gr.Gallery(label="Result", columns=2, height=600, object_fit="contain")
                info = gr.Markdown()
        tab_g.select(lambda: "gallery", None, source)
        tab_u.select(lambda: "upload", None, source)
        person_dd.change(preview, person_dd, person_prev)
        btn.click(go, [source, person_dd, editor, garment, choice, steps, guidance, seed, keep_rest], [result, info])
        if designer is not None:
            design_btn.click(design, [desc, design_seed], [designs, design_gallery, garment, design_info])
            desc.submit(design, [desc, design_seed], [designs, design_gallery, garment, design_info])
            design_gallery.select(pick_design, designs, garment)
        demo.design = design if designer is not None else None   # handle for the self-test cell
    demo.go = go     # handle for the self-test cell
    return demo

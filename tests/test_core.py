"""Fast unit tests for the small helper functions. No GPU, no internet, no big models.
Each test feeds a tiny made-up picture into one function and checks the answer makes sense."""
import numpy as np
import torch
from PIL import Image, ImageDraw

import demo_app as D
import garment_gen as G
import vton_core as V


def test_make_mask_marks_only_the_changed_area():
    person = Image.new("RGB", (96, 128), (200, 180, 160))
    agnostic = person.copy()
    ImageDraw.Draw(agnostic).rectangle([30, 40, 70, 100], fill=(128, 128, 128))   # the "clothing" painted grey
    m = np.asarray(V.make_mask(person, agnostic)) > 127
    assert m[70, 50], "the middle of the grey box must be repainted"
    assert not m[5, 5], "a far-away corner must be kept"


def test_tensor_round_trip_keeps_the_picture():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (16, 12, 3), dtype=np.uint8))
    x = V.to_tensor(img)
    assert x.shape == (3, 16, 12) and x.min() >= -1 and x.max() <= 1
    assert np.array_equal(np.asarray(V.to_pil(x)), np.asarray(img))


def test_not_a_top():
    assert G.not_a_top("red summer dress") == "dress"
    assert G.not_a_top("white dress shirt") is None        # a top word wins
    assert G.not_a_top("navy striped t-shirt") is None


def test_to_viton_style_gives_3x4_garment_picture():
    img = Image.new("RGB", (512, 512), "white")
    ImageDraw.Draw(img).rectangle([150, 100, 350, 400], fill=(200, 0, 0))
    out = G.to_viton_style(img)
    assert out.size == (G.W, G.H) == (384, 512)
    assert np.asarray(out)[256, 192, 0] > 150 and np.asarray(out)[256, 192, 1] < 60   # red garment in the middle


def test_crop_and_pad_sizes():
    wide = Image.new("RGB", (1000, 300), "blue")
    assert D.crop_3x4(wide).size == (D.W, D.H)
    assert D.pad_3x4(wide).size == (D.W, D.H)


def test_attention_save_and_load_round_trip(tiny_models, tmp_path):
    _, unet, attn, _, _ = tiny_models
    with torch.no_grad():
        for p in attn.parameters():
            p.normal_(0, 0.05)
    before = [p.detach().clone() for p in attn.parameters()]
    V.save_attention(attn, tmp_path / "w.safetensors")
    with torch.no_grad():
        for p in attn.parameters():
            p.zero_()
    V.load_attention(attn, str(tmp_path / "w.safetensors"))
    assert all(torch.equal(a, b) for a, b in zip(before, attn.parameters()))

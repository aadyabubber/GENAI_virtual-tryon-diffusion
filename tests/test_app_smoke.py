"""Smoke test: start the WHOLE Space app (app.py) with tiny models and a fake dataset, then press its buttons.
"Smoke test" = turn it on and check nothing catches fire. It proves the wiring works: examples are built,
weights are found (one from the folder, one "downloaded" from WEIGHTS_REPO), the three models really differ,
and the web page answers over HTTP like a visitor's browser."""
import importlib
import os
import shutil
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import SPACE_DIR, make_fake_viton_zip, make_tiny_models


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    work = tmp_path_factory.mktemp("space")
    shutil.copytree(SPACE_DIR, work / "space", ignore=shutil.ignore_patterns("examples", "__pycache__"))
    work = work / "space"

    import huggingface_hub
    import vton_core as V

    # one weights file inside the folder (like an upload), one served by the "model repo"
    _, _, attn, _, _ = make_tiny_models()
    files = {}
    for name in ("main", "repo_safety", "catvton"):
        with torch.no_grad():
            for p in attn.parameters():
                p.normal_(0, 0.05)
        files[name] = str(work / "weights" / f"{name}.safetensors") if name == "main" else str(work.parent / f"{name}.st")
        os.makedirs(os.path.dirname(files[name]), exist_ok=True)
        V.save_attention(attn, files[name])

    def fake_download(repo, filename, **kw):          # stands in for the internet
        if repo == "tester/virtual-tryon-weights":
            assert filename == "safety.safetensors"
            return files["repo_safety"]
        assert repo == V.CATVTON_REPO, repo
        return files["catvton"]

    mp = pytest.MonkeyPatch()
    mp.setattr(huggingface_hub, "hf_hub_download", fake_download)
    mp.setattr(V, "load_models", make_tiny_models)
    mp.setenv("DATASET_ZIP", make_fake_viton_zip(str(work.parent / "fake.zip")))
    mp.setenv("WEIGHTS_REPO", "tester/virtual-tryon-weights")
    mp.setenv("DESIGNER", "0")
    mp.syspath_prepend(str(work))
    sys.modules.pop("app", None)
    module = importlib.import_module("app")
    yield module
    module.demo.close()
    mp.undo()


def test_examples_and_weights(app):
    assert len(app.PEOPLE) == 12 and len(app.EX["garments"]) == 12
    m = np.asarray(app.PEOPLE[0][2])
    assert set(np.unique(m)) <= {0, 255} and 0.05 < (m > 127).mean() < 0.6
    assert app.WEIGHTS["main"].endswith("weights/main.safetensors")       # found in the folder
    assert app.WEIGHTS["safety"].endswith("repo_safety.st")              # downloaded from WEIGHTS_REPO


def test_compare_all_three_gives_different_pictures(app):
    torch.manual_seed(5)
    garment = Image.open(app.EX["garments"][0])
    gallery, info = app.demo.go("gallery", "Person 3", None, garment, "Compare all three", 10, 2.5, 42, True)
    assert len(gallery) == 4                                             # person + 3 models
    a, c = (np.asarray(gallery[i][0]).astype(float) for i in (1, 3))
    assert np.abs(a - c).mean() > 0.01, "identical pictures: the weights were not swapped"


def test_web_page_answers_over_http(app):
    from gradio_client import Client, handle_file
    app.demo.queue(max_size=20).launch(prevent_thread_lock=True, server_port=7861, allowed_paths=[app.EXAMPLES])
    client = Client("http://127.0.0.1:7861/", verbose=False)
    out = client.predict("Person 2", None, handle_file(app.EX["garments"][2]), "Safety run", 10, 2.5, 7, True,
                         api_name="/go")
    assert len(out[0]) == 2                                              # person + result

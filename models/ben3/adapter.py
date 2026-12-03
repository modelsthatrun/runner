"""Adapter for BEN3 (Prama LLC), background removal: one foreground mask per image.

The open BEN3 model is the multi-hypothesis generator: a DINOv3 ViT-B/16 encoder, built from its config with no
pretrained download, a DPT-style decoder, three candidate masks and a score head that picks one. The authors' fusion
network is not public.

The model card's "Directly from this repository" path: download the Hugging Face repository, then
`BEN3("ben3.pth", device="cuda")` from its `ben3.py`, and `foreground, mask = model.inference(image)`. inference()
resizes the image to 1024x1024 (cv2, Lanczos), runs the network and resizes the chosen mask back. On CUDA it runs the
network in float16 (fp16 weights and an fp16 autocast), so fp16 is the official precision; on the CPU it runs in
float32. The adapter loads ben3.py and ben3.pth from the repository at one revision. The card licenses the repository
under MIT; the GitHub repository with the same code has no LICENSE file.
"""

import importlib.util
from pathlib import Path

import numpy as np
import torch

from mtr_measure import device
from mtr_measure.predictions import Alpha

REPO, REVISION = "PramaLLC/BEN3", "7b3e49e2b12e5ea3fc18ca52a410dc9fe3e9f538"

TASK = "image-matting"
SIZES = ["base"]
PRECISIONS = ["fp16", "fp32"]
INPUT = {"base": "1024x1024"}


def package_version():
    return f"huggingface.co/{REPO}@{REVISION} ben3.py"


def _module():
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, "ben3.py", revision=REVISION)
    spec = importlib.util.spec_from_file_location("ben3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(size, precision):
    model = _module().BEN3(str(weight_files(size)[0]), device=device(), use_fp16=precision == "fp16")
    return model.eval()


def predict(model, x):
    return model.inference(x)


def weight_files(size):
    from huggingface_hub import hf_hub_download

    return [Path(hf_hub_download(REPO, "ben3.pth", revision=REVISION))]


def to_prediction(model, x, out):
    foreground, mask = out
    return Alpha(np.asarray(mask.convert("L"), dtype=np.float32) / 255)

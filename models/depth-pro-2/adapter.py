"""Adapter for Depth Pro 2 (Apple), metric monocular depth: depth in meters from one photo, at its full resolution.

The README's Python example: `create_model_and_transforms("depthpro2-<size>")` builds the model on the GPU and loads its
checkpoint and the shared field-of-view estimator from Apple's CDN; `transform(image)` turns an RGB uint8 array into a
normalized tensor on the model's device; `model.infer(transform(image), f_px=f_px)["depth"]` returns depth in meters at
the input's own resolution. f_px is the focal length `load_rgb` reads from a photo's EXIF data. The shared test photos
carry no metadata, so f_px is None and the field-of-view estimator predicts it, as the README says it does for any
photo without one.

On a GPU the model runs under bfloat16 autocast by default ("as trained and evaluated"), and the heads in float32, so
bf16 is the official precision, and the protocol measures that. On the CPU it defaults to float32 without autocast.

H+ is the `depthpro2-h` preset; its size here is `h`.
"""

import numpy as np
import torch
from depth_pro_2.model import PRESETS, create_model_and_transforms, resolve_checkpoint

from mtr_measure import device
from mtr_measure.predictions import Depth

COMMIT = "aa389cbb0b74341664ed663a0966c859905cd6c0"

TASK = "depth-estimation"
SIZES = ["s", "b", "l", "h"]
PRECISIONS = ["bf16", "fp32"]


def package_version():
    return f"apple-aiml-research/ml-depth-pro-2@{COMMIT}"


def input_size(size, image):
    # infer() runs at the input's native resolution.
    return f"{image.width}x{image.height}"


def load(size, precision):
    model, transform = create_model_and_transforms(
        f"depthpro2-{size}", device=device(), precision=torch.bfloat16 if precision == "bf16" else torch.float32)
    return {"model": model, "transform": transform}


@torch.no_grad()
def predict(m, x):
    return m["model"].infer(m["transform"](np.asarray(x)), f_px=None)


def weight_files(size):
    config = PRESETS[f"depthpro2-{size}"]
    return [resolve_checkpoint(config.checkpoint_uri), resolve_checkpoint(config.fov_checkpoint_uri)]


def to_prediction(m, x, out):
    # Depth in meters along the optical axis; infinite where infinitely far, such as sky.
    return Depth(out["depth"].float().cpu().numpy(), inverse=False)

"""Adapter for Sparrow, compact real-time instance segmentation on COCO's 80 classes.

The README's quickstart: `pip install sparrow-vision`, then `Sparrow("sparrow")(image)[0]`. The image
is letterboxed to 640x640, the model runs in FP16 on a GPU by default, and the call returns up to 100
objects above confidence 0.38, the package's default for its COCO presets, with their masks at the
image's size. The adapter loads the v1.2.0 release's checkpoints by path, checked against the
repository's weights/SHA256SUMS.txt. Sizes: `base` is the preset "sparrow" (distilled), `l` is
"sparrow-l" and `scratch` is "sparrow-scratch".

The package picks its engine at run time (DEPLOYMENT.md, "Automatic Backend Waterfall"). The adapter names
one, "cuda-triton-graph": the model as a replayed CUDA graph, which needs nothing but the package and
torch. With backend="auto", a machine that has NVIDIA's nvcc compiles the package's own CUDA kernels
("cuda-turbo") and uses those instead, so the timed path would depend on a compiler this environment
doesn't pin. Without nvcc, "auto" picks the engine used here. load() refuses any other engine, because the
package falls back to a slower one with only a warning.

On a CPU the adapter names the "pytorch" backend, the package's plain PyTorch path. Its default there is
a C++ engine compiled at run time.

The README's COCO scores come from an evaluation-only scorer ("v5") on a separate, uncompiled copy of the
model. eval_predict() makes the call `sparrow val` makes for a named engine instead, on the engine that is
timed: confidence 0.001, the validator's NMS IoU, up to 100 detections, and the package's mask scores.
"""

import hashlib

import numpy as np
import torch

from mtr_measure import device, weights_dir
from mtr_measure.predictions import Masks

RELEASE = "https://github.com/Solenvo/sparrow/releases/download/v1.2.0"
WEIGHTS = weights_dir("sparrow")
# weights/SHA256SUMS.txt at the v1.2.0 tag.
CKPT = {
    "base": ("sparrow.pt", "81e9e1a48e9da1e424fcd0b65857b7b5094c8460493db6066847e5922081c777"),
    "l": ("sparrow-l.pt", "03d7417cc76fcde31e17d30aa633a65e0cd07bd03bd0075e713a83fb0a0cc293"),
    "scratch": ("sparrow-scratch.pt", "91774e71bcdae3d212664a822efb38901d9596efb21af752272ae6689771d349"),
}

TASK = "instance-segmentation"
SIZES = list(CKPT)
PRECISIONS = ["fp16", "fp32"]
PACKAGE = "sparrow-vision"
IMGSZ = 640
INPUT = {s: f"{IMGSZ}x{IMGSZ}" for s in SIZES}
# Per device: the backend asked for, and the engine the package must report after its first call.
BACKEND = {"cuda": ("cuda-triton-graph", "cuda-triton-graph"), "cpu": ("pytorch", "cpu-pytorch")}


def weight_files(size):
    return [WEIGHTS / CKPT[size][0]]


def checkpoint_file(size):
    ckpt = weight_files(size)[0]
    if not ckpt.is_file():
        torch.hub.download_url_to_file(f"{RELEASE}/{ckpt.name}", str(ckpt), hash_prefix=CKPT[size][1])
    if hashlib.sha256(ckpt.read_bytes()).hexdigest() != CKPT[size][1]:
        raise RuntimeError(f"{ckpt.name} doesn't match the repository's weights/SHA256SUMS.txt")
    return ckpt


def load(size, precision):
    from sparrow import Sparrow

    backend, tier = BACKEND[device()]
    model = Sparrow(str(checkpoint_file(size)), device=device(), backend=backend, fp16=precision == "fp16", quiet=True)
    # The engine is built on its first call. A failed step falls back to another engine, so look at what ran.
    engine = model.engine
    engine.forward_tensor(torch.zeros(1, 3, IMGSZ, IMGSZ, device=device()))
    if engine.active_tier != tier or engine.fallback_reason:
        raise RuntimeError(f"Sparrow ran on {engine.active_tier!r}, not {tier!r}: {engine.fallback_reason}")
    return model


@torch.inference_mode()
def predict(model, x):
    return model(x)[0]


@torch.inference_mode()
def eval_predict(model, x):
    from sparrow.evaluator import infer_pil_advanced

    # sparrow/evaluator.py, evaluate_split(): the call it makes per image for a named engine, with val()'s defaults.
    boxes, scores, labels, masks, mask_scores = infer_pil_advanced(
        model.engine, x, imgsz=IMGSZ, conf=0.001, iou=float(model.engine.default_val_iou), max_det=100, mode="standard",
        want_masks=True, return_mask_scores=True)[:5]
    return masks, labels, mask_scores


def to_prediction(model, x, out):
    if isinstance(out, tuple):
        masks, labels, scores = out
    else:
        masks = out.masks.data if out.masks is not None else np.zeros((0, x.height, x.width), bool)
        labels, scores = out.boxes.cls, out.boxes.conf
    return Masks(np.asarray(masks, bool), [model.names[int(i)] for i in labels], np.asarray(scores, np.float32))

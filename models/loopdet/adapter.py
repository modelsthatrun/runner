"""Adapter for LoopDet, the detector of LoopDVR (a looped vision transformer): real-time object detection on COCO's
80 classes.

LoopDVR has no package. The adapter runs a pinned checkout of the official repository, the way its tools/infer.py does:
build_model() on the released checkpoint, its own image_transform() (a plain resize to 640x640 and ImageNet statistics)
and its own postprocess(), which returns the top 300 boxes in the input image's pixels. That script, like
tools/eval_coco.py, runs in fp32 with TF32 turned off, and the repository has no fp16 path. The README's latencies are
fp16, but the script that took them isn't published, so PRECISIONS is fp32. The repository has no ONNX or TensorRT
export either.
"""

import subprocess
import sys

import torch

from mtr_measure import device, weights_dir
from mtr_measure.predictions import Boxes

REPO_URL = "https://github.com/Intellindust-AI-Lab/LoopDVR.git"
COMMIT = "7f7bdfa5bab2fe46c70ba7aac22a9dda22df71b6"
# The README's model zoo links its checkpoints here, in one of the authors' own repository.
RELEASE = "https://github.com/Siruuui/LoopDVR/releases/download/v1.0"
WEIGHTS = weights_dir("loopdvr")  # shared by the LoopDet, LoopSeg and LoopPose adapters
REPO = WEIGHTS / "LoopDVR"

TASK = "object-detection"
SIZES = ["s", "m", "l", "x"]
PRECISIONS = ["fp32"]
INPUT = {s: "640x640" for s in SIZES}
# tools/infer.py's default display threshold.
THRESHOLD = 0.4


def package_version():
    return f"Intellindust-AI-Lab/LoopDVR@{COMMIT}"


def checkout():
    if not (REPO / ".git").is_dir():
        subprocess.run(["git", "clone", "-q", REPO_URL, str(REPO)], check=True)
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if head != COMMIT:
        subprocess.run(["git", "-C", str(REPO), "fetch", "-q", "origin"], check=True)
        subprocess.run(["git", "-C", str(REPO), "checkout", "-q", COMMIT], check=True)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))


def weight_files(size):
    return [WEIGHTS / f"loopdet-{size}.pth"]


def load(size, precision):
    checkout()
    from loopdvr.build import build_model, load_config
    from loopdvr.categories import COCO_CATEGORIES
    from loopdvr.inference import image_transform
    from loopdvr.models.postprocess import postprocess as decode

    ckpt = weight_files(size)[0]
    if not ckpt.is_file():
        torch.hub.download_url_to_file(f"{RELEASE}/{ckpt.name}", str(ckpt))
    # As tools/infer.py and tools/eval_coco.py set them.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = load_config(REPO / "configs" / "loopdet" / f"loopdet-{size}.yaml")
    return {"net": build_model(config, ckpt, device()), "transform": image_transform(config), "decode": decode, "names": [name for _, name in COCO_CATEGORIES]}


def found(m, raw, x, threshold=None):
    return m["decode"](raw, torch.tensor([x.size], device=device()), "det", score_threshold=threshold)[0]


def to_cpu(p):
    return {k: v.cpu() for k, v in p.items()}


@torch.inference_mode()
def eval_predict(m, x):
    # The top 300 boxes with every score, as tools/eval_coco.py scores them.
    return to_cpu(found(m, forward(m, preprocess(m, x)), x))


# predict() in the three phases `mtr profile` times apart: the tensor on the GPU, the network, and the decoded result.
@torch.inference_mode()
def preprocess(m, x):
    return m["transform"](x).unsqueeze(0).to(device())


@torch.inference_mode()
def forward(m, images):
    return m["net"](images)


@torch.inference_mode()
def postprocess(m, raw, x):
    return to_cpu(found(m, raw, x, THRESHOLD))


@torch.inference_mode()
def predict(m, x):
    return postprocess(m, forward(m, preprocess(m, x)), x)


def to_prediction(m, x, out):
    # A box can come back with a negative width or height at a very low score. Collapse it to zero area: it still counts
    # as a false positive in COCO's evaluation, and never as a match.
    boxes = out["boxes"].clone()
    boxes[:, 2:] = boxes[:, 2:].maximum(boxes[:, :2])
    return Boxes(boxes.numpy(), out["scores"].numpy(), [m["names"][int(i)] for i in out["labels"]])

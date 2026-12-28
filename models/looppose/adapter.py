"""Adapter for LoopPose, the pose model of LoopDVR (a looped vision transformer): real-time multi-person pose with COCO's
17 keypoints.

LoopDVR has no package. The adapter runs a pinned checkout of the official repository, the way its tools/infer.py does:
build_model() on the released checkpoint, its own image_transform() (a plain resize to 640x640 and ImageNet statistics)
and its own postprocess(), which returns up to 60 people with keypoints in the input image's pixels. That script, like
tools/eval_coco.py, runs in fp32 with TF32 turned off, and the repository has no fp16 path. The README's latencies are
fp16, but the script that took them isn't published, so PRECISIONS is fp32. The repository has no ONNX or TensorRT
export either.
There is no keypoint benchmark in the tool yet, so there is no eval_predict().
"""

import subprocess
import sys

import torch

from mtr_measure import device, weights_dir
from mtr_measure.predictions import Keypoints

REPO_URL = "https://github.com/Intellindust-AI-Lab/LoopDVR.git"
COMMIT = "7f7bdfa5bab2fe46c70ba7aac22a9dda22df71b6"
# The README's model zoo links its checkpoints here, in one of the authors' own repository.
RELEASE = "https://github.com/Siruuui/LoopDVR/releases/download/v1.0"
WEIGHTS = weights_dir("loopdvr")  # shared by the LoopDet, LoopSeg and LoopPose adapters
REPO = WEIGHTS / "LoopDVR"

TASK = "pose-estimation"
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
    return [WEIGHTS / f"looppose-{size}.pth"]


def load(size, precision):
    checkout()
    from loopdvr.build import build_model, load_config
    from loopdvr.inference import image_transform
    from loopdvr.models.postprocess import postprocess as decode

    ckpt = weight_files(size)[0]
    if not ckpt.is_file():
        torch.hub.download_url_to_file(f"{RELEASE}/{ckpt.name}", str(ckpt))
    # As tools/infer.py and tools/eval_coco.py set them.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = load_config(REPO / "configs" / "looppose" / f"looppose-{size}.yaml")
    return {"net": build_model(config, ckpt, device()), "transform": image_transform(config), "decode": decode}


def found(m, raw, x, threshold=None):
    return m["decode"](raw, torch.tensor([x.size], device=device()), "pose", score_threshold=threshold)[0]


# COCO's keypoint names and skeleton (person_keypoints_val2017.json), 0-based.
NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
         "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), (8, 10),
            (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]


def to_cpu(p):
    return {k: v.cpu() for k, v in p.items()}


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
    # x, y and a constant 1 for each keypoint: the model gives no confidence per keypoint.
    points = out["keypoints"].reshape(-1, len(NAMES), 3)[..., :2]
    return Keypoints(points.numpy(), out["scores"].numpy(), NAMES, SKELETON)

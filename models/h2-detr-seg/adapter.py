"""Adapter for H2-DETR-Seg (Hierarchical Hybrid Vision Transformer), real-time instance segmentation on COCO's 80 classes.

H2-DETR has no package. The adapter runs a pinned checkout of the official repository, the way its
tools/inference/torch_inf.py does: the config's model and postprocessor in deploy mode, the image
resized to the config's 640x640 and normalized with ImageNet statistics, and the top 300
instances back. Like the script's infer(), predict() scales all 300 masks to the input image's size on
the GPU before it keeps the ones above the threshold. That script and the repository's COCO evaluation run in fp32; the only
fp16 numbers are the README's TensorRT latencies, so PRECISIONS is fp32. The repository has no code
that runs a TensorRT engine on an image, only a latency benchmark, so there is no TensorRT row.

As torch_inf.py does, the adapter sets skip_load_backbone, so the config doesn't download the
backbone's pretraining, which the checkpoint replaces.

Its ONNX Runtime row on the CPU follows the README's "Tools" section: tools/deployment/export_onnx.py on
the released checkpoint, then tools/inference/onnx_inf.py's own H2DETRONNXInferencer, with the same
640x640 resize as torch_inf.py. The export runs with the script's own --simplify (onnxsim), which the README's
command leaves out: without it torch writes the weights to a second file, which the ONNX file's sha256 wouldn't cover.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T

from mtr_measure import device, weights_dir
from mtr_measure.predictions import Masks

REPO_URL = "https://github.com/Intellindust-AI-Lab/H2-DETR.git"
COMMIT = "decdc730f7b0a711d5f36fcd1bb0b4713b73b694"
# The README's model zoo links its checkpoints here, in one of the authors' own repository.
RELEASE = "https://github.com/capsule2077/H2-DETR/releases/download/v1"
WEIGHTS = weights_dir("h2-detr")
REPO = WEIGHTS / "H2-DETR"

TASK = "instance-segmentation"
SIZES = ["s", "m", "l", "x"]
PRECISIONS = ["fp32"]
INPUT = {s: "640x640" for s in SIZES}
ONNXRUNTIME = {"status": "runs-as-is"}
# torch_inf.py's default display threshold.
THRESHOLD = 0.4


def package_version():
    return f"Intellindust-AI-Lab/H2-DETR@{COMMIT}"


def checkout():
    if not (REPO / ".git").is_dir():
        subprocess.run(["git", "clone", "-q", REPO_URL, str(REPO)], check=True)
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if head != COMMIT:
        subprocess.run(["git", "-C", str(REPO), "fetch", "-q", "origin"], check=True)
        subprocess.run(["git", "-C", str(REPO), "checkout", "-q", COMMIT], check=True)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))


def config(size):
    return f"configs/h2detr_seg/h2detr_seg_{size}.yml"


def weight_files(size):
    return [WEIGHTS / f"h2detr_seg_{size}.pth"]


def checkpoint_file(size):
    ckpt = weight_files(size)[0]
    if not ckpt.is_file():
        torch.hub.download_url_to_file(f"{RELEASE}/{ckpt.name}", str(ckpt))
    return ckpt


def class_names():
    from engine.data.dataset.coco_dataset import mscoco_label2name_remap80

    return [mscoco_label2name_remap80[i] for i in range(80)]


def load(size, precision):
    checkout()
    from engine.core import YAMLConfig

    ckpt = checkpoint_file(size)
    cfg = YAMLConfig(str(REPO / config(size)), resume=str(ckpt))
    cfg.yaml_cfg["HierarchicalHybridViTAdapter"]["skip_load_backbone"] = True
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=True)
    state = checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"]
    cfg.model.load_state_dict(state)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            return self.postprocessor(self.model(images), orig_target_sizes)

    transforms = T.Compose([T.Resize(cfg.yaml_cfg["eval_spatial_size"]), T.ToTensor(),
                            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    return {"net": Model().to(device()).eval(), "transforms": transforms, "names": class_names()}


def export_onnx(size, out):
    """The README's export, run as it is on the released checkpoint. It writes the ONNX file next to the
    checkpoint it is given, so it gets a link to the checkpoint in `out`."""
    checkout()
    ckpt = checkpoint_file(size)
    link = Path(out) / ckpt.name
    link.symlink_to(ckpt)
    args = ["--simplify", "-c", config(size), "-r", ckpt.name]
    subprocess.run([sys.executable, "tools/deployment/export_onnx.py", *args[:-1], str(link)], cwd=REPO, check=True)
    return {"onnx": link.with_suffix(".onnx"), "exporter": f"Intellindust-AI-Lab/H2-DETR@{COMMIT} tools/deployment/export_onnx.py", "args": args}


def load_onnx(size, onnx):
    """The ONNX file in a session and an inferencer as tools/inference/onnx_inf.py's main() makes them on a CPU."""
    checkout()
    spec = importlib.util.spec_from_file_location("h2detr_onnx_inf", REPO / "tools" / "inference" / "onnx_inf.py")
    inf = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = inf  # its dataclass looks its module up
    spec.loader.exec_module(inf)
    options = inf.ort.SessionOptions()
    options.graph_optimization_level = inf.ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = inf.ort.InferenceSession(str(onnx), options, providers=["CPUExecutionProvider"])
    shape = session.get_inputs()[0].shape
    img_size = (shape[2], shape[3]) if isinstance(shape[2], int) else (640, 640)
    return {"ort": inf.H2DETRONNXInferencer(session=session, task="segmentation", size=img_size, thresh=THRESHOLD), "names": class_names()}


def onnx_session(m):
    return m["ort"].session


def decode(m, raw, x):
    # torch_inf.py's infer(): the mask logits scaled to the image, then thresholded at 0.
    labels, boxes, scores, masks = m["net"].postprocessor(raw, torch.tensor([[x.width, x.height]], device=device()))
    masks = F.interpolate(masks[0].unsqueeze(0), size=(x.height, x.width), mode="bilinear", align_corners=False)[0] > 0.0
    return labels[0], scores[0], masks


@torch.inference_mode()
def eval_predict(m, x):
    # The top 300 instances with every score, as the repository's COCO evaluation scores them.
    return tuple(t.cpu() for t in decode(m, forward(m, preprocess(m, x)), x))


# predict() in the three phases `mtr profile` times apart: the tensor on the GPU, the network, and the decoded result.
@torch.inference_mode()
def preprocess(m, x):
    return m["transforms"](x).unsqueeze(0).to(device())


@torch.inference_mode()
def forward(m, images):
    return m["net"].model(images)


@torch.inference_mode()
def postprocess(m, raw, x):
    labels, scores, masks = decode(m, raw, x)
    keep = scores > THRESHOLD
    return labels[keep].cpu(), scores[keep].cpu(), masks[keep].cpu()


@torch.inference_mode()
def predict(m, x):
    if "ort" in m:
        found = m["ort"].infer(x)
        masks = np.array([r.mask for r in found], bool).reshape(-1, x.height, x.width)
        return [r.label for r in found], torch.tensor([r.score for r in found], dtype=torch.float32), torch.from_numpy(masks)
    return postprocess(m, forward(m, preprocess(m, x)), x)


def to_prediction(m, x, out):
    labels, scores, masks = out
    return Masks(masks.numpy(), [m["names"][int(i)] for i in labels], scores.numpy())

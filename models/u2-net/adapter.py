"""Adapter for U²-Net (Qin et al., 2020), background removal: one foreground mask per image.

U²-Net has no package. The adapter runs a pinned checkout of the official repository, the way its u2net_test.py and
u2net_human_seg_test.py do: the data loader's own RescaleT(320) and ToTensorLab(flag=0), the network's first output,
normPRED(), which stretches the mask to 0–1 over the image, and save_output()'s bilinear resize back to the image with
PIL. The scripts run in fp32. predict() is that whole path, without reading the photo or writing the PNG.

The README pins scikit-image 0.14.0, whose resize doesn't blur an image before it shrinks it. Newer versions do by
default. The adapter turns that off, so the network gets the input the authors' version gives it (fixes/README.md).
"""

import functools
import subprocess
import sys

import numpy as np
import torch
from PIL import Image

from mtr_measure import device, weights_dir
from mtr_measure.predictions import Alpha

REPO_URL = "https://github.com/xuebinqin/U-2-Net.git"
COMMIT = "ac7e1c817ecab7c7dff5ce6b1abba61cd213ff29"
WEIGHTS = weights_dir("u2-net")
REPO = WEIGHTS / "U-2-Net"
# File name, network and Google Drive id of each checkpoint, from the README.
CHECKPOINTS = {
    "u2net": ("u2net.pth", "U2NET", "1ao1ovG1Qtx4b7EoskHXmi2E9rp5CHLcZ"),
    "u2netp": ("u2netp.pth", "U2NETP", "1rbSTGKAE-MTxBYHd-51l2hMOQPT_7EPy"),
    "human-seg": ("u2net_human_seg.pth", "U2NET", "1m_Kgs91b21gayc2XLW0ou8yugAIadWVP"),
}

TASK = "image-matting"
SIZES = list(CHECKPOINTS)
PRECISIONS = ["fp32"]
SIDE = 320
INPUT = {s: f"{SIDE}x{SIDE}" for s in SIZES}


def package_version():
    return f"xuebinqin/U-2-Net@{COMMIT}"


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
    return [WEIGHTS / CHECKPOINTS[size][0]]


def load(size, precision):
    checkout()
    import data_loader
    import model
    import u2net_test
    from torchvision import transforms

    ckpt = weight_files(size)[0]
    if not ckpt.is_file():
        import gdown

        gdown.download(id=CHECKPOINTS[size][2], output=str(ckpt), quiet=True)
    if not isinstance(data_loader.transform.resize, functools.partial):
        data_loader.transform.resize = functools.partial(data_loader.transform.resize, anti_aliasing=False)
    net = getattr(model, CHECKPOINTS[size][1])(3, 1)
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    transform = transforms.Compose([data_loader.RescaleT(SIDE), data_loader.ToTensorLab(flag=0)])
    return {"net": net.to(device()).eval(), "transform": transform, "normalize": u2net_test.normPRED}


# predict() in the three phases `mtr profile` times apart: the tensor on the GPU, the network, and the finished mask.
@torch.inference_mode()
def preprocess(m, x):
    # The sample SalObjDataset makes for an image without a label.
    image = np.asarray(x)
    sample = {"imidx": np.array([0]), "image": image, "label": np.zeros(image.shape)[:, :, 0][:, :, np.newaxis]}
    return m["transform"](sample)["image"].unsqueeze(0).type(torch.FloatTensor).to(device())


@torch.inference_mode()
def forward(m, images):
    return m["net"](images)


@torch.inference_mode()
def postprocess(m, raw, x):
    mask = m["normalize"](raw[0][:, 0, :, :]).squeeze().cpu().numpy()
    return Image.fromarray(mask * 255).convert("RGB").resize(x.size, resample=Image.BILINEAR)


@torch.inference_mode()
def predict(m, x):
    return postprocess(m, forward(m, preprocess(m, x)), x)


def to_prediction(m, x, out):
    return Alpha(np.asarray(out, dtype=np.float32)[..., 0] / 255)

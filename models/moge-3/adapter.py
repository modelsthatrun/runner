"""Adapter for MoGe-3 (Microsoft), metric monocular geometry: depth, points and normals, refined in a sparse 3D volume.

The README's minimal example loads MoGeModel from moge.model.v3 with a checkpoint, turns the image into a float tensor
in [0, 1], and calls model.infer(image). infer() defaults to resolution_level 9 and three sparse refinement steps.
use_fp16 defaults to False there, and both the README's example and its CLI turn it on only on request ("--fp16: Use
fp16 precision for much faster inference"). The official code supports fp16, so the protocol's precision rule picks
it, as for MoGe-2.

The refinement runs FlexGEMM's Triton kernels, built without its optional CUDA extension, as the package's install
does. FlexGEMM asks the GPU for its name when it is imported, and Triton needs a CUDA GPU, so the code can't run on a
CPU. The model is imported in load(), so a CPU check reports that instead of failing before it starts.
"""

from pathlib import Path

import numpy as np
import torch
from mtr_measure import device
from mtr_measure.predictions import Depth

REPOS = {
    "vitl": ("Ruicheng/moge-3-vitl", "184008f877d7ad1ad4c2cd2182a9bd1f63d0e5be"),
    "vitg": ("Ruicheng/moge-3-vitg", "6ef26c5a4b4148dab5ccaacdb08b72dc66380475"),
}
COMMIT = "74fbce054ebed49800de42d0ad0e83495065719a"
RESOLUTION_LEVEL = 9  # infer()'s default
PATCH = 14
_tokens_range = {}

TASK = "depth-estimation"
SIZES = list(REPOS)
PRECISIONS = ["fp16", "fp32"]
CPU_UNSUPPORTED = "MoGe-3's sparse refinement runs FlexGEMM's Triton kernels, which need a CUDA GPU"


def package_version():
    return f"microsoft/MoGe@{COMMIT}"


def input_size(size, image):
    # infer(): resolution_level 9 picks the top of the model's token range; forward() splits it by aspect ratio.
    lo, hi = _tokens_range[size]
    tokens = int(lo + (RESOLUTION_LEVEL / 9) * (hi - lo))
    aspect = image.width / image.height
    return f"{round((tokens * aspect) ** 0.5) * PATCH}x{round((tokens / aspect) ** 0.5) * PATCH}"


def load(size, precision):
    from moge.model.v3 import MoGeModel

    model = MoGeModel.from_pretrained(weight_files(size)[0]).to(device()).eval()
    _tokens_range[size] = model.num_tokens_range
    return {"model": model, "fp16": precision == "fp16"}


@torch.no_grad()
def predict(m, x):
    image = torch.tensor(np.asarray(x) / 255, dtype=torch.float32, device=device()).permute(2, 0, 1)
    return m["model"].infer(image, use_fp16=m["fp16"])


def weight_files(size):
    from huggingface_hub import hf_hub_download

    repo, revision = REPOS[size]
    return [Path(hf_hub_download(repo, "model.pt", revision=revision))]


def to_prediction(m, x, out):
    # Metric depth in meters; pixels outside the predicted mask are infinite.
    return Depth(out["depth"].float().cpu().numpy(), inverse=False)

"""Adapter for YOLOv7 (Wang, Bochkovskiy and Liao), real-time object detection on COCO's 80 classes.

YOLOv7 has no package. The adapter runs a pinned checkout of the official repository the way its detect.py does with the
README's arguments (--conf 0.25, and --img-size as the README's table gives it for each model): attempt_load(), then
TracedModel (detect.py traces the network unless --no-trace is given), then half() on a GPU, which is why fp16 is the
official precision. One call is detect.py's loop body for one image: letterbox() to the smallest multiple of the stride,
the network, non_max_suppression() at 0.25 and 0.45, and scale_coords() back to the photo, rounded to whole pixels.

- Sizes. "base" is the file the authors call yolov7.pt. tiny, base and x run at 640; w6, e6, d6 and e6e at 1280, where the
  letterbox rounds to multiples of 64, their largest stride.
- For COCO, eval_predict() uses test.py's settings from the README: conf 0.001, IoU 0.65, multi-label NMS. scale_coords()
  isn't rounded there, as in test.py. The image goes through the same letterbox as in predict().
- ONNX Runtime on the CPU. The README's "Pytorch to ONNX with NMS (and inference)": export.py with its arguments (NMS inside
  the graph, up to 100 boxes, IoU 0.65, conf 0.35), then tools/YOLOv7onnx.ipynb's session on the CPU provider, its
  letterbox to the full 640x640 and its mapping of the boxes back to the photo. The README gives this command for 640, so
  the 1280 models have no such row.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from mtr_measure import device, weights_dir
from mtr_measure.predictions import Boxes

REPO_URL = "https://github.com/WongKinYiu/yolov7.git"
COMMIT = "a207844b1ce82d204ab36d87d496728d3d2348e7"
RELEASE = "https://github.com/WongKinYiu/yolov7/releases/download/v0.1"
WEIGHTS = weights_dir("yolov7")
REPO = WEIGHTS / "yolov7"

TASK = "object-detection"
SIZES = ["tiny", "base", "x", "w6", "e6", "d6", "e6e"]
PRECISIONS = ["fp16", "fp32"]
FILES = {"tiny": "yolov7-tiny.pt", "base": "yolov7.pt", "x": "yolov7x.pt", "w6": "yolov7-w6.pt", "e6": "yolov7-e6.pt",
         "d6": "yolov7-d6.pt", "e6e": "yolov7-e6e.pt"}
P6 = {"w6", "e6", "d6", "e6e"}
ONNX_IMGSZ = 640
CONF, IOU = 0.25, 0.45
EVAL_CONF, EVAL_IOU = 0.001, 0.65
# export.py's arguments in the README's ONNX command, after --weights.
EXPORT_CONF, EXPORT_IOU, EXPORT_TOPK = 0.35, 0.65, 100
EXPORT_ARGS = ["--grid", "--end2end", "--simplify", "--topk-all", str(EXPORT_TOPK), "--iou-thres", str(EXPORT_IOU),
               "--conf-thres", str(EXPORT_CONF), "--img-size", "640", "640", "--max-wh", "640"]
ONNXRUNTIME = {"status": "runs-as-is", "input": f"{ONNX_IMGSZ}x{ONNX_IMGSZ}"}


def package_version():
    return f"WongKinYiu/yolov7@{COMMIT}"


def image_size(size):
    """The README's test size for a model, and the model's largest stride."""
    return (1280, 64) if size in P6 else (640, 32)


def input_size(size, image):
    # letterbox(auto=True): the longer side to 640 or 1280, the shorter padded up to a multiple of the stride.
    imgsz, stride = image_size(size)
    w, h = image.size
    r = min(imgsz / w, imgsz / h)
    nw, nh = round(w * r), round(h * r)
    return f"{nw + (imgsz - nw) % stride}x{nh + (imgsz - nh) % stride}"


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
    return [WEIGHTS / FILES[size]]


def checkpoint_file(size):
    ckpt = weight_files(size)[0]
    if not ckpt.is_file():
        torch.hub.download_url_to_file(f"{RELEASE}/{ckpt.name}", str(ckpt))
    return ckpt


def repo_modules():
    checkout()
    from models.experimental import attempt_load
    from utils.datasets import letterbox
    from utils.general import non_max_suppression, scale_coords
    from utils.torch_utils import TracedModel

    return {"attempt_load": attempt_load, "TracedModel": TracedModel, "letterbox": letterbox, "nms": non_max_suppression,
            "scale_coords": scale_coords}


def load(size, precision):
    m = repo_modules()
    ckpt = checkpoint_file(size)
    where = torch.device(device())
    model = m["attempt_load"](str(ckpt), map_location=where)
    names = list(model.names)
    imgsz, stride = image_size(size)
    assert int(model.stride.max()) == stride, f"{size}'s largest stride is {int(model.stride.max())}, not {stride}"
    # TracedModel writes traced_model.pt into the working directory, so it runs in the model's weights directory.
    here = os.getcwd()
    os.chdir(WEIGHTS)
    try:
        model = m["TracedModel"](model, where, imgsz)
    finally:
        os.chdir(here)
    if precision == "fp16":
        model.half()
    return {**m, "net": model, "names": names, "half": precision == "fp16", "imgsz": imgsz, "stride": stride}


# predict() in the three phases `mtr profile` times apart: the tensor on the GPU, the network, and the decoded result.
@torch.no_grad()
def preprocess(m, x):
    bgr = np.asarray(x)[:, :, ::-1]  # what cv2.imread() gives detect.py
    img = m["letterbox"](bgr, m["imgsz"], stride=m["stride"])[0]
    img = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))
    img = torch.from_numpy(img).to(device())
    img = img.half() if m["half"] else img.float()
    img /= 255.0
    return img.unsqueeze(0)


@torch.no_grad()
def forward(m, img):
    return m["net"](img)[0], img.shape[2:]


@torch.no_grad()
def postprocess(m, raw, x):
    pred, shape = raw
    det = m["nms"](pred, CONF, IOU)[0]
    det[:, :4] = m["scale_coords"](shape, det[:, :4], (x.height, x.width)).round()
    return det.cpu()


def predict(m, x):
    if "sess" in m:
        return ort_predict(m, x)
    return postprocess(m, forward(m, preprocess(m, x)), x)


@torch.no_grad()
def eval_predict(m, x):
    pred, shape = forward(m, preprocess(m, x))
    det = m["nms"](pred, conf_thres=EVAL_CONF, iou_thres=EVAL_IOU, multi_label=True)[0]
    m["scale_coords"](shape, det[:, :4], (x.height, x.width))
    return det.cpu()


def onnx_file(size, out):
    """The README's export, run as it is on the released checkpoint. It writes its files next to the checkpoint it is
    given, so it gets a link to the checkpoint in `out`."""
    if size in P6:
        raise ValueError(f"the README's ONNX command is for the 640 models, and {size} runs at 1280")
    checkout()
    ckpt = checkpoint_file(size)
    link = Path(out) / ckpt.name
    link.symlink_to(ckpt)
    subprocess.run([sys.executable, "export.py", "--weights", str(link), *EXPORT_ARGS], cwd=REPO, check=True)
    return {"onnx": link.with_suffix(".onnx"), "exporter": f"WongKinYiu/yolov7@{COMMIT} export.py",
            "args": ["--weights", ckpt.name, *EXPORT_ARGS]}


def load_onnx(size, onnx):
    import onnxruntime as ort

    checkout()
    from utils.datasets import letterbox

    # The notebook's 80 names are the checkpoint's own, in the same order (data/coco.yaml).
    import yaml

    names = yaml.safe_load((REPO / "data" / "coco.yaml").read_text())["names"]
    return {"sess": ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"]), "letterbox": letterbox, "names": names}


def onnx_session(m):
    return m["sess"]


def onnx_blob(m, x):
    """The notebook's pre-processing: RGB, letterboxed to the full 640x640, CHW in [0, 1]."""
    image, ratio, dwdh = m["letterbox"](np.asarray(x), ONNX_IMGSZ, auto=False)
    image = np.ascontiguousarray(np.expand_dims(image.transpose((2, 0, 1)), 0)).astype(np.float32)
    image /= 255
    return image, ratio[0], dwdh


def from_onnx_rows(boxes, scores, classes, ratio, dwdh):
    # The notebook's mapping back: take the padding off, divide by the ratio, round.
    boxes = ((boxes - np.array(dwdh * 2)) / ratio).round()
    return torch.from_numpy(np.concatenate([boxes, scores[:, None], classes[:, None]], 1).astype(np.float32))


def ort_predict(m, x):
    image, ratio, dwdh = onnx_blob(m, x)
    outputs = m["sess"].run([o.name for o in m["sess"].get_outputs()], {m["sess"].get_inputs()[0].name: image})[0]
    return from_onnx_rows(outputs[:, 1:5], outputs[:, 6], outputs[:, 5], ratio, dwdh)


@torch.no_grad()
def predict_onnx_input(m, x):
    """The PyTorch model on the notebook's input, with the exported graph's NMS settings, so the ONNX Runtime row's check
    compares the computation on equal input (mtr_measure/match.py)."""
    image, ratio, dwdh = onnx_blob(m, x)
    img = torch.from_numpy(image).to(device())
    pred = m["net"](img.half() if m["half"] else img)[0]
    det = m["nms"](pred, EXPORT_CONF, EXPORT_IOU)[0][:EXPORT_TOPK].float().cpu().numpy()
    return from_onnx_rows(det[:, :4], det[:, 4], det[:, 5], ratio, dwdh)


def to_prediction(m, x, out):
    # (x1, y1, x2, y2, confidence, class) per box. A clipped box can end up with zero area, never a negative one.
    det = out.float().numpy()
    boxes = det[:, :4].copy()
    boxes[:, 2:] = np.maximum(boxes[:, 2:], boxes[:, :2])
    return Boxes(boxes, det[:, 4], [m["names"][int(c)] for c in det[:, 5]])

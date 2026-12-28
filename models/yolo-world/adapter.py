"""Adapter for YOLO-World v2 as Ultralytics ships it (yolov8{s,m,l,x}-worldv2.pt), open-vocabulary object detection.

The docs load `YOLOWorld("yolov8s-worldv2.pt")` and call the model on an image: imgsz 640, conf 0.25, letterboxed to
the smallest multiple of 32. quantize=16 is the official FP16 switch. YOLO-World is "prompt-then-detect": the class
names are encoded once by CLIP and kept in the model, and a call then takes only the image. The released files hold the
embeddings of COCO's 80 class names, so nothing here loads CLIP. Other names need `set_classes()`, which encodes them
with CLIP ViT-B/32 before the first call; that isn't part of a call's time. Every open-vocabulary model here is given
the same 80 names, and load() refuses a file that holds others.

For COCO, eval_predict() uses model.val()'s settings: conf 0.001, up to 300 detections, multi-label NMS.

Ultralytics sends usage events when its `sync` setting is on. The adapter keeps its settings in the model's weights
directory and turns sync off, so nothing leaves this machine. It also turns Ultralytics' auto-install off
(YOLO_AUTOINSTALL), so a missing package fails the run instead of changing the environment.
"""

import os

import torch

from mtr_measure import device, weights_dir
from mtr_measure.predictions import Boxes

WEIGHTS = weights_dir("yolo-world")
os.environ.setdefault("YOLO_CONFIG_DIR", str(WEIGHTS / "config"))
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

from ultralytics.utils import ROOT, SETTINGS, YAML  # noqa: E402

SETTINGS.update({"sync": False})

from ultralytics import YOLOWorld  # noqa: E402
from ultralytics.models.yolo.detect import DetectionPredictor  # noqa: E402
from ultralytics.utils import nms, ops  # noqa: E402

TASK = "object-detection"
SIZES = ["s", "m", "l", "x"]
PRECISIONS = ["fp16", "fp32"]
PACKAGE = "ultralytics"
IMGSZ = 640
STRIDE = 32
# Ultralytics names the first GPU 0 and the CPU "cpu".
DEVICE = 0 if device() == "cuda" else "cpu"


def input_size(size, image):
    # LetterBox(auto=True): the longer side to 640, the shorter padded up to a multiple of 32.
    w, h = image.size
    r = min(IMGSZ / w, IMGSZ / h)
    nw, nh = round(w * r), round(h * r)
    return f"{nw + (IMGSZ - nw) % STRIDE}x{nh + (IMGSZ - nh) % STRIDE}"


def weight_files(size):
    return [WEIGHTS / f"yolov8{size}-worldv2.pt"]


def load(size, precision):
    model = YOLOWorld(str(weight_files(size)[0]))
    coco = list(YAML.load(ROOT / "cfg/datasets/coco.yaml")["names"].values())
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    if names != coco:
        raise RuntimeError(f"{weight_files(size)[0].name} doesn't hold COCO's 80 class names: {names[:3]}…")
    model.to(device())
    return {"model": model, "quantize": 16 if precision == "fp16" else 32}


@torch.inference_mode()
def predict(m, x):
    return m["model"].predict(x, imgsz=IMGSZ, device=DEVICE, quantize=m["quantize"], verbose=False)[0]


def phase_times(m, out):
    # Ultralytics times its own phases per image, each closed by a synchronize (ultralytics/utils/ops.py, Profile).
    return {"preprocess": out.speed["preprocess"], "forward": out.speed["inference"], "postprocess": out.speed["postprocess"]}


class ValNMSPredictor(DetectionPredictor):
    """DetectionPredictor with DetectionValidator's NMS, which keeps every class above conf for a box
    (multi_label=True). Prediction keeps only the best class."""

    def postprocess(self, preds, img, orig_imgs, **kwargs):
        preds = nms.non_max_suppression(
            preds, self.args.conf, self.args.iou, self.args.classes, self.args.agnostic_nms,
            max_det=self.args.max_det, nc=0, multi_label=True, end2end=getattr(self.model, "end2end", False))
        if not isinstance(orig_imgs, list):
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]
        return self.construct_results(preds, img, orig_imgs, **kwargs)


@torch.inference_mode()
def eval_predict(m, x):
    # model.val() on COCO: conf 0.001, up to 300 detections, multi-label NMS (DetectionValidator.postprocess).
    return m["model"].predict(x, imgsz=IMGSZ, device=DEVICE, quantize=m["quantize"], conf=0.001, max_det=300, verbose=False,
                              predictor=ValNMSPredictor)[0]


def to_prediction(m, x, out):
    # At conf 0.001 a box can come back with a negative width or height. Collapse it to zero area: it still counts as a
    # false positive in COCO's evaluation, and never as a match.
    xyxy = out.boxes.xyxy.cpu().clone()
    xyxy[:, 2:] = xyxy[:, 2:].maximum(xyxy[:, :2])
    return Boxes(xyxy.numpy(), out.boxes.conf.cpu().numpy(), [out.names[int(c)] for c in out.boxes.cls.tolist()])

"""Adapter for YOLO-World v2 as Ultralytics ships it (yolov8{s,m,l,x}-worldv2.pt), open-vocabulary object detection.

The docs load `YOLOWorld("yolov8s-worldv2.pt")` and call the model on an image: imgsz 640, conf 0.25, letterboxed to
the smallest multiple of 32. quantize=16 is the official FP16 switch. YOLO-World is "prompt-then-detect": the class
names are encoded once by CLIP and kept in the model, and a call then takes only the image. The released files hold the
embeddings of COCO's 80 class names, so nothing here loads CLIP. Other names need `set_classes()`, which encodes them
with CLIP ViT-B/32 before the first call; that isn't part of a call's time. Every open-vocabulary model here is given
the same 80 names, and load() refuses a file that holds others.

For COCO, eval_predict() uses model.val()'s settings: conf 0.001, up to 300 detections, multi-label NMS.

The TensorRT row is the docs' TensorRT integration, which their YOLO-World page lists for the v2 files:
`model.export(format="engine")` with quantize=16, then `YOLO("<name>.engine")` called like the .pt model. The export
writes the ONNX file and builds the engine itself with TensorRT's Python API (ultralytics/utils/export/engine.py,
onnx2engine): the FP16 flag, a static 640x640 input, TensorRT's own workspace. A static engine is letterboxed to the full
640x640, and holds the 80 names' embeddings as the ONNX file does.

Its ONNX Runtime row on the CPU is the docs' ONNX integration, which their YOLO-World page lists for the v2 files:
`model.export(format="onnx")` with the export's defaults (a static 640x640 input, onnxslim), then `YOLO("<name>.onnx")`
called like the .pt model, which runs ONNX Runtime with the CPU provider on a CPU (ultralytics/nn/backends/onnx.py). The
export writes the 80 names' embeddings into the file. A static model is letterboxed to the full 640x640.

Ultralytics sends usage events when its `sync` setting is on. The adapter keeps its settings in the model's weights
directory and turns sync off, so nothing leaves this machine. It also turns Ultralytics' auto-install off
(YOLO_AUTOINSTALL), so a missing package fails the run instead of changing the environment.
"""

import os
from pathlib import Path

import torch

from mtr_measure import device, weights_dir
from mtr_measure.predictions import Boxes

WEIGHTS = weights_dir("yolo-world")
os.environ.setdefault("YOLO_CONFIG_DIR", str(WEIGHTS / "config"))
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

from ultralytics.utils import ROOT, SETTINGS, YAML  # noqa: E402

SETTINGS.update({"sync": False})

from ultralytics import YOLO, YOLOWorld  # noqa: E402
from ultralytics.models.yolo.detect import DetectionPredictor  # noqa: E402
from ultralytics.utils import nms, ops  # noqa: E402

TASK = "object-detection"
SIZES = ["s", "m", "l", "x"]
PRECISIONS = ["fp16", "fp32"]
PACKAGE = "ultralytics"
IMGSZ = 640
STRIDE = 32
TENSORRT = {"precision": "fp16", "builder": {"fp16": True}, "status": "runs-as-is", "input": f"{IMGSZ}x{IMGSZ}"}
ENGINE_EXPORT = {"format": "engine", "quantize": 16, "imgsz": IMGSZ, "device": 0}
ONNXRUNTIME = {"status": "runs-as-is", "input": f"{IMGSZ}x{IMGSZ}"}
ONNX_EXPORT = {"format": "onnx", "imgsz": IMGSZ}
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


def export_engine(size, out):
    link = out / f"yolov8{size}-worldv2.pt"
    link.symlink_to(weight_files(size)[0])
    engine = Path(YOLOWorld(str(link)).export(**ENGINE_EXPORT))
    return {"engine": engine, "onnx": engine.with_suffix(".onnx"), "exporter": f"{PACKAGE} YOLOWorld.export",
            "args": [f"{k}={v}" for k, v in ENGINE_EXPORT.items()],
            "builder": {"input": f"1x3x{IMGSZ}x{IMGSZ}, static", "workspace": "TensorRT's default"}}


def load_engine(size, engine):
    # The engine file carries Ultralytics' metadata (names, stride, image size) ahead of TensorRT's plan.
    return {"model": YOLO(str(engine), task="detect"), "engine": True}


def engine_device(m):
    # A TensorRT engine runs on the GPU; the .pt model and the ONNX file on the tool's device.
    return 0 if m.get("engine") else DEVICE


def onnx_file(size, out):
    link = out / f"yolov8{size}-worldv2.pt"
    link.symlink_to(weight_files(size)[0])
    onnx = Path(YOLOWorld(str(link)).export(**ONNX_EXPORT))
    return {"onnx": onnx, "exporter": f"{PACKAGE} YOLOWorld.export", "args": [f"{k}={v}" for k, v in ONNX_EXPORT.items()]}


def load_onnx(size, onnx):
    return {"model": YOLO(str(onnx), task="detect")}


def onnx_session(m):
    # AutoBackend makes the session on the first call (ultralytics/nn/backends/onnx.py).
    return m["model"].predictor.model.session


def precision_args(m):
    # An engine's or an ONNX file's precision was set when it was made, and the docs call it with no precision argument.
    return {"quantize": m["quantize"]} if "quantize" in m else {}


@torch.inference_mode()
def predict(m, x):
    return m["model"].predict(x, imgsz=IMGSZ, device=engine_device(m), verbose=False, **precision_args(m))[0]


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
    return m["model"].predict(x, imgsz=IMGSZ, device=engine_device(m), conf=0.001, max_det=300, verbose=False,
                              predictor=ValNMSPredictor, **precision_args(m))[0]


def to_prediction(m, x, out):
    # At conf 0.001 a box can come back with a negative width or height. Collapse it to zero area: it still counts as a
    # false positive in COCO's evaluation, and never as a match.
    xyxy = out.boxes.xyxy.cpu().clone()
    xyxy[:, 2:] = xyxy[:, 2:].maximum(xyxy[:, :2])
    return Boxes(xyxy.numpy(), out.boxes.conf.cpu().numpy(), [out.names[int(c)] for c in out.boxes.cls.tolist()])

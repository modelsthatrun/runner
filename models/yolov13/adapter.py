"""Adapter for YOLOv13 (iMoonLab and co-authors), real-time object detection on COCO's 80 classes.

YOLOv13 is a fork of Ultralytics 8.3.63 that installs under the same package name, so the environment pins the authors'
repository by commit. The adapter calls it as the README does: YOLO("yolov13n.pt"), then the model on an image, with the
package's defaults (imgsz 640, conf 0.25, letterboxed to the smallest multiple of 32, then NMS). half=True is its FP16
switch. verbose=False only stops the per-image log line. The weights are the yolov13*.pt files of the repository's release.

- Attention. The fork's area attention calls FlashAttention when the flash_attn package is installed, and otherwise
  computes the same attention itself (ultralytics/nn/modules/block.py, AAttn). The authors' flash_attn wheel is built for
  torch 2.2, so this environment has none, and every row here runs the fork's own fallback. It is also what the fork
  exports, because an exported graph can't hold FlashAttention.
- Settings. Ultralytics sends usage events when its `sync` setting is on. The adapter keeps its settings in the model's
  weights directory and turns sync off, so nothing leaves this machine. It also turns the package's auto-install off
  (YOLO_AUTOINSTALL), so a missing package fails the run instead of changing the environment.
- TensorRT. The README's "Export": model.export(format="engine", half=True), then YOLO("<name>.engine") called like the
  .pt model. The export writes the ONNX file and builds the engine itself with TensorRT's Python API
  (ultralytics/engine/exporter.py, export_engine): the FP16 flag, a static 640x640 input, TensorRT's own workspace. A
  static engine is letterboxed to the full 640x640.
- ONNX Runtime on the CPU. The README's "Export" with format="onnx" and the export's defaults (a static 640x640 input,
  onnxslim), then YOLO("<name>.onnx") called like the .pt model, which runs ONNX Runtime with the CPU provider on a CPU
  (ultralytics/nn/autobackend.py). A static model is letterboxed to the full 640x640.
"""

import os
from pathlib import Path

import torch

from mtr_measure import device, weights_dir
from mtr_measure.predictions import Boxes

WEIGHTS = weights_dir("yolov13")
os.environ.setdefault("YOLO_CONFIG_DIR", str(WEIGHTS / "config"))
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

from ultralytics.utils import SETTINGS  # noqa: E402

SETTINGS.update({"sync": False})

from ultralytics import YOLO  # noqa: E402
from ultralytics.engine.results import Results  # noqa: E402
from ultralytics.models.yolo.detect import DetectionPredictor  # noqa: E402
from ultralytics.utils import ops  # noqa: E402

TASK = "object-detection"
SIZES = ["n", "s", "l", "x"]
PRECISIONS = ["fp16", "fp32"]
COMMIT = "11d468690e52054bcd122d596becb9c8f5e5bd9a"  # the one pyproject.toml pins
RELEASE = "https://github.com/iMoonLab/yolov13/releases/download/yolov13"
IMGSZ = 640
STRIDE = 32
TENSORRT = {"precision": "fp16", "builder": {"fp16": True}, "status": "runs-as-is", "input": f"{IMGSZ}x{IMGSZ}"}
ENGINE_EXPORT = {"format": "engine", "half": True, "imgsz": IMGSZ, "device": 0}
# Ultralytics names the first GPU 0 and the CPU "cpu".
DEVICE = 0 if device() == "cuda" else "cpu"
ONNXRUNTIME = {"status": "runs-as-is", "input": f"{IMGSZ}x{IMGSZ}"}
ONNX_EXPORT = {"format": "onnx", "imgsz": IMGSZ}


def package_version():
    return f"iMoonLab/yolov13@{COMMIT}"


def input_size(size, image):
    # LetterBox(auto=True): the longer side to 640, the shorter padded up to a multiple of 32.
    w, h = image.size
    r = min(IMGSZ / w, IMGSZ / h)
    nw, nh = round(w * r), round(h * r)
    return f"{nw + (IMGSZ - nw) % STRIDE}x{nh + (IMGSZ - nh) % STRIDE}"


def checkpoint_file(size):
    ckpt = weight_files(size)[0]
    if not ckpt.is_file():
        torch.hub.download_url_to_file(f"{RELEASE}/{ckpt.name}", str(ckpt))
    return ckpt


def load(size, precision):
    model = YOLO(str(checkpoint_file(size)))
    model.to(device())
    return {"model": model, "half": precision == "fp16"}


def export_engine(size, out):
    link = out / f"yolov13{size}.pt"
    link.symlink_to(checkpoint_file(size))
    engine = Path(YOLO(str(link)).export(**ENGINE_EXPORT))
    return {"engine": engine, "onnx": engine.with_suffix(".onnx"), "exporter": "ultralytics YOLO.export",
            "args": [f"{k}={v}" for k, v in ENGINE_EXPORT.items()],
            "builder": {"input": f"1x3x{IMGSZ}x{IMGSZ}, static", "workspace": "TensorRT's default"}}


def load_engine(size, engine):
    # The engine file carries Ultralytics' metadata (names, stride, image size) ahead of TensorRT's plan.
    return {"model": YOLO(str(engine), task="detect"), "engine": True}


def engine_device(m):
    # A TensorRT engine runs on the GPU; the .pt model and the ONNX file on the tool's device.
    return 0 if m.get("engine") else DEVICE


def precision_args(m):
    # An engine's or an ONNX file's precision was set when it was made, and the docs call it with no precision argument.
    return {"half": m["half"]} if "half" in m else {}


@torch.inference_mode()
def predict(m, x):
    return m["model"].predict(x, imgsz=IMGSZ, device=engine_device(m), verbose=False, **precision_args(m))[0]


def phase_times(m, out):
    # Ultralytics times its own phases per image, each closed by a synchronize (ultralytics/utils/ops.py, Profile).
    return {"preprocess": out.speed["preprocess"], "forward": out.speed["inference"], "postprocess": out.speed["postprocess"]}


class ValNMSPredictor(DetectionPredictor):
    """DetectionPredictor with DetectionValidator's NMS, which keeps every class above conf for a box
    (multi_label=True). Prediction keeps only the best class."""

    def postprocess(self, preds, img, orig_imgs):
        preds = ops.non_max_suppression(preds, self.args.conf, self.args.iou, agnostic=self.args.agnostic_nms,
                                        multi_label=True, max_det=self.args.max_det)
        results = []
        for pred, orig, path in zip(preds, orig_imgs, self.batch[0], strict=True):
            pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig.shape)
            results.append(Results(orig, path=path, names=self.model.names, boxes=pred))
        return results


@torch.inference_mode()
def eval_predict(m, x):
    # model.val() on COCO: conf 0.001, up to 300 detections, multi-label NMS (DetectionValidator.postprocess).
    return m["model"].predict(x, imgsz=IMGSZ, device=engine_device(m), conf=0.001, max_det=300, verbose=False,
                              predictor=ValNMSPredictor, **precision_args(m))[0]


def weight_files(size):
    return [WEIGHTS / f"yolov13{size}.pt"]


def onnx_file(size, out):
    link = out / f"yolov13{size}.pt"
    link.symlink_to(checkpoint_file(size))
    onnx = Path(YOLO(str(link)).export(**ONNX_EXPORT))
    return {"onnx": onnx, "exporter": "ultralytics YOLO.export", "args": [f"{k}={v}" for k, v in ONNX_EXPORT.items()]}


def load_onnx(size, onnx):
    return {"model": YOLO(str(onnx), task="detect")}


def onnx_session(m):
    # AutoBackend makes the session on the first call (ultralytics/nn/autobackend.py).
    return m["model"].predictor.model.session


def to_prediction(m, x, out):
    b = out.boxes
    names = out.names
    # At conf 0.001 a box can come back with a negative width or height. Collapse it to zero area: it still counts as a
    # false positive in COCO's evaluation, and never as a match.
    xyxy = b.xyxy.cpu().clone()
    xyxy[:, 2:] = xyxy[:, 2:].maximum(xyxy[:, :2])
    return Boxes(xyxy.numpy(), b.conf.cpu().numpy(), [names[int(c)] for c in b.cls.tolist()])

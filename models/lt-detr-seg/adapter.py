"""Adapter for LT-DETR-Seg (LTDETRv2 by Lightly AG), real-time instance segmentation on COCO's 80 classes.

It ships inside the lightly-train package, like LT-DETR's detector, built on EdgeCrafter's ECViT backbones and its ECSeg
mask head. Its docs (docs/source/instance_segmentation/ltdetrv2.md) load a COCO checkpoint with
lightly_train.load_model("ltdetrv2-seg-s-coco") and call model.predict(image). predict() resizes the image to 640x640 (a
plain resize, no letterbox), runs the model in deploy mode, keeps the top 300 queries, scales the kept masks to the
image's size and returns boolean masks, with labels as class ids into model.classes.

- Threshold. predict() defaults to 0.6, above the task's display threshold of 0.5, so predict() passes 0.5.
  eval_predict() passes 0.0, so every one of the 300 instances is scored.
- Precision. predict() runs in the parameters' dtype, fp32 as loaded. The package's PyTorch benchmark, which offers fp16
  autocast, covers object detection only, so fp32 is the only official precision of the PyTorch model here.
- Usage events. predict() queues an "inference_started" event with system information and sends it from a background
  thread. The README's opt-out, LIGHTLY_TRAIN_EVENTS_DISABLED=1, is set below, so no network call happens during timed calls.
- ONNX Runtime on the CPU, and TensorRT. Both follow the docs' export notebook
  (examples/notebooks/ltdetr_instance_segmentation_export.ipynb at v0.18.2): model.export_onnx(out="model.onnx") with its
  defaults and a default ort.InferenceSession, and model.export_tensorrt(out="model.trt", precision="fp16"), the
  precision its docs time, run by the notebook's small TRT class. Both use the notebook's pre-processing (a resize of the
  PIL image, ToTensor, the model's normalization) and its post-processing: the score threshold, then the kept masks
  scaled to the image's size and cut at 0. predict() passes the display threshold, as for the PyTorch row.
"""

import os
from pathlib import Path

import torch
import torch.nn.functional as F

from mtr_measure import device, weights_dir
from mtr_measure.predictions import Masks

# lightly_train downloads named checkpoints into LIGHTLY_TRAIN_MODEL_CACHE_DIR (default ~/.cache/lightly-train/models),
# keeping the file name from its URL.
CACHE = weights_dir("lt-detr")
os.environ.setdefault("LIGHTLY_TRAIN_MODEL_CACHE_DIR", str(CACHE))
os.environ.setdefault("LIGHTLY_TRAIN_EVENTS_DISABLED", "1")

import lightly_train  # noqa: E402

TASK = "instance-segmentation"
SIZES = ["s", "m", "l", "x"]
PRECISIONS = ["fp32"]
PACKAGE = "lightly-train"
INPUT = {s: "640x640" for s in SIZES}
NAMES = {s: f"ltdetrv2-seg-{s}-coco" for s in SIZES}
# The checkpoint files behind each name (lightly_train/_task_models/ltdetr_instance_segmentation/config.py).
FILES = {
    "s": "edgecrafter_ecvitt_ltdetr_seg_coco_260721_5c7e0089.pt",
    "m": "edgecrafter_ecvittplus_ltdetr_seg_coco_260722_4527278b.pt",
    "l": "edgecrafter_ecvits_ltdetr_seg_coco_260721_601b9d8b.pt",
    "x": "edgecrafter_ecvitsplus_ltdetr_seg_coco_260721_d55b16f4.pt",
}
DISPLAY_THRESHOLD = 0.5
ONNXRUNTIME = {"status": "runs-as-is"}
TENSORRT = {"precision": "fp16", "builder": {"fp16": True}, "status": "runs-as-is"}


def weight_files(size):
    return [CACHE / FILES[size]]


def load(size, precision):
    model = lightly_train.load_model(NAMES[size], device=device())
    model.deploy()  # predict() would do this on its first call
    return {"model": model, "names": model.classes}


# predict() in the three phases `mtr profile` times apart, with the steps of the package's own predict(): the tensor on
# the GPU, the network, and the decoded result.
@torch.inference_mode()
def preprocess(m, x):
    image, _ = m["model"].preprocess_image(x)
    return m["model"].preprocess_batch(image.unsqueeze(0))


@torch.inference_mode()
def forward(m, batch):
    return m["model"].forward_backend(batch)


@torch.inference_mode()
def postprocess(m, raw, x):
    return m["model"].postprocess(raw, [{"orig_h": x.height, "orig_w": x.width}], threshold=DISPLAY_THRESHOLD)[0]


def predict(m, x):
    if "run" in m:
        return exported_predict(m, x, DISPLAY_THRESHOLD)
    return m["model"].predict(x, threshold=DISPLAY_THRESHOLD)


def eval_predict(m, x):
    if "run" in m:
        return exported_predict(m, x, 0.0)
    return m["model"].predict(x, threshold=0.0)


def exported(size, run):
    """What the notebook's code needs besides the session or the engine: the pre-processing and the class names, which
    it reads from the loaded PyTorch model. Here that model is loaded on the CPU and dropped."""
    import torchvision.transforms.v2 as T

    model = lightly_train.load_model(NAMES[size], device="cpu")
    transforms = T.Compose([T.Resize(model.image_size), T.ToTensor(),
                            T.Normalize(**model.image_normalize) if model.image_normalize else T.Identity()])
    return {"run": run, "transforms": transforms, "names": dict(model.classes)}


@torch.no_grad()
def exported_predict(m, x, threshold):
    """The notebook's inference with the ONNX model or the TensorRT engine, for one image."""
    w, h = x.size
    labels, boxes, masks, scores = m["run"](m["transforms"](x)[None], torch.tensor([[h, w]], dtype=torch.int64))
    labels, boxes, masks, scores = labels[0], boxes[0], masks[0], scores[0]
    keep = scores > threshold
    masks = F.interpolate(masks[keep].unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1) > 0.0
    return {"labels": labels[keep], "bboxes": boxes[keep], "masks": masks, "scores": scores[keep]}


def onnx_file(size, out):
    """The notebook's export of the released checkpoint, with export_onnx()'s defaults."""
    model = lightly_train.load_model(NAMES[size], device=device())
    path = Path(out) / "model.onnx"
    model.export_onnx(out=str(path))
    return {"onnx": path, "exporter": f"lightly-train=={lightly_train.__version__} model.export_onnx", "args": ["out=model.onnx"]}


def load_onnx(size, onnx_path):
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path))
    dtype = {"tensor(float)": "float32", "tensor(float16)": "float16"}[sess.get_inputs()[0].type]

    def run(images, orig_target_size):
        out = sess.run(output_names=None, input_feed={"images": images.numpy().astype(dtype), "orig_target_size": orig_target_size.numpy()})
        return [torch.from_numpy(o) for o in out]

    return {**exported(size, run), "sess": sess}


def onnx_session(m):
    return m["sess"]


def export_engine(size, out):
    """The notebook's TensorRT export of the released checkpoint at fp16. It writes the ONNX file next to the engine and
    builds the engine itself (lightly_train/_export/tensorrt_helpers.py)."""
    model = lightly_train.load_model(NAMES[size], device=device())
    engine = Path(out) / "model.trt"
    model.export_tensorrt(out=str(engine), precision="fp16")
    return {"engine": engine, "onnx": engine.with_suffix(".onnx"),
            "exporter": f"lightly-train=={lightly_train.__version__} model.export_tensorrt", "args": ["out=model.trt", "precision=fp16"],
            "builder": {"input": "1x3x640x640, batch profile 1 to 1", "workspace": "1 GiB", "tf32": "off",
                        "precision_constraints": "obeyed"}}


class TRT:
    """The notebook's class that runs the engine, step for step."""

    def __init__(self, engine_path, device):
        import numpy as np
        import tensorrt as trt

        self.device = torch.device(device)
        logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(logger, "")
        self.runtime = trt.Runtime(logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.buffers, self.bindings = {}, []
        for name in names:
            dtype = torch.from_numpy(np.empty((), dtype=trt.nptype(self.engine.get_tensor_dtype(name)))).dtype
            self.buffers[name] = torch.empty(tuple(self.context.get_tensor_shape(name)), device=self.device, dtype=dtype).contiguous()
            self.bindings.append(self.buffers[name].data_ptr())

    def __call__(self, images, orig_target_size):
        for name, value in (("images", images), ("orig_target_size", orig_target_size)):
            self.buffers[name].copy_(value.to(self.device))
        if not self.context.execute_v2(self.bindings):
            raise RuntimeError("TensorRT execution failed")
        return [self.buffers[n] for n in ("labels", "boxes", "masks", "scores")]


def load_engine(size, engine):
    return exported(size, TRT(engine, "cuda:0"))


def to_prediction(m, x, out):
    return Masks(out["masks"].cpu().numpy(), [m["names"][int(i)] for i in out["labels"]], out["scores"].float().cpu().numpy())

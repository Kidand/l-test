from __future__ import annotations

import os

import logging
from dataclasses import dataclass
from enum import Enum
from functools import cache
from pathlib import Path

import numpy as np

from kukkiri.constants import DETECT_BATCH_SIZE, DETECT_CONF_THRESHOLD
from kukkiri.device import Device, half_broken


class RFDETRSize(str, Enum):
    NANO = "nano"
    SMALL = "small"
    MEDIUM = "medium"
    BASE = "base"
    LARGE = "large"
    SEG_SMALL = "seg_small"
    SEG_MEDIUM = "seg_medium"


logger = logging.getLogger(__name__)
logging.getLogger("rf-detr").addFilter(lambda r: "not optimized for inference" not in r.getMessage())

MPS_BATCH = 8


def _native_grid_sample() -> None:
    import sys

    import torch.nn.functional as F
    from rfdetr.utilities import tensors

    gathers = getattr(tensors, "_bilinear_grid_sample", None)
    if gathers is None:
        return

    def native(input, grid, padding_mode="zeros", align_corners=False):
        return F.grid_sample(input, grid, mode="bilinear", padding_mode=padding_mode, align_corners=align_corners)

    for name, module in list(sys.modules.items()):
        if name.startswith("rfdetr") and getattr(module, "_bilinear_grid_sample", None) is gathers:
            module._bilinear_grid_sample = native


@dataclass
class Detection:
    box: tuple[int, int, int, int]
    score: float
    label: int = 1
    mask: np.ndarray | None = None
    fused: bool = False


def _model_class(size: RFDETRSize):
    import rfdetr

    return {
        RFDETRSize.NANO: rfdetr.RFDETRNano,
        RFDETRSize.SMALL: rfdetr.RFDETRSmall,
        RFDETRSize.MEDIUM: rfdetr.RFDETRMedium,
        RFDETRSize.BASE: rfdetr.RFDETRBase,
        RFDETRSize.LARGE: rfdetr.RFDETRLarge,
        RFDETRSize.SEG_SMALL: rfdetr.RFDETRSegSmall,
        RFDETRSize.SEG_MEDIUM: rfdetr.RFDETRSegMedium,
    }[size]


def _fp16_onnx(onnx_path: Path) -> Path:
    out = onnx_path.with_name(onnx_path.stem + ".h16.onnx")
    if not out.exists():
        import onnx
        from onnxconverter_common import float16

        m = float16.convert_float_to_float16(onnx.load(str(onnx_path)), keep_io_types=False, disable_shape_infer=True)
        for n in m.graph.node:
            if n.op_type == "Cast" and n.attribute[0].i == onnx.TensorProto.FLOAT:
                n.attribute[0].i = onnx.TensorProto.FLOAT16
        onnx.save(m, str(out))
    return out


def _checkpoint_options(weights: str | Path) -> dict[str, int]:
    import torch

    checkpoint = torch.load(str(weights), map_location="cpu", weights_only=False)
    args = checkpoint.get("args") or {}
    res = (args if isinstance(args, dict) else vars(args)).get("resolution")
    options = {"resolution": int(res)} if res else {}
    head = checkpoint.get("model", {}).get("class_embed.bias")
    if head is not None and len(head) > 1:
        options["num_classes"] = len(head) - 1  # Exclude the background logit.
    return options


def _frame_tensor(f):
    import torch

    if isinstance(f, torch.Tensor):
        return f
    return torch.from_numpy(f if f.flags.writeable else f.copy())


@cache
def _resize_shader():
    """Fuse BGR conversion, normalization and bilinear resize without full-size float frames."""
    import torch

    try:
        return torch.mps.compile_shader("""
using namespace metal;
kernel void resize_bgr(device float* out, device const uchar* src, constant int& h, constant int& w,
                       constant int& size, uint i [[thread_position_in_grid]]) {
    float2 scale = float2(w, h) / float(size);
    float2 pos = max((float2(i % size, i / size) + 0.5f) * scale - 0.5f, 0.0f);
    uint2 lo = min(uint2(pos), uint2(w - 1, h - 1));
    uint2 hi = min(lo + 1, uint2(w - 1, h - 1));
    float2 delta = pos - float2(lo);
    for (int c = 0; c < 3; c++) {
        float a = float(src[(lo.y * w + lo.x) * 3 + c]) / 255.0f;
        float b = float(src[(lo.y * w + hi.x) * 3 + c]) / 255.0f;
        float d = float(src[(hi.y * w + lo.x) * 3 + c]) / 255.0f;
        float e = float(src[(hi.y * w + hi.x) * 3 + c]) / 255.0f;
        out[(2 - c) * size * size + i] = mix(mix(a, b, delta.x), mix(d, e, delta.x), delta.y);
    }
}
""")
    except (AttributeError, RuntimeError, SyntaxError) as exc:
        logger.warning("Metal resize unavailable, using PyTorch interpolation: %s", exc)
        return None


def _model_input(frames: list, dev, res: int):
    import torch

    if torch.device(dev).type == "mps" and all(
        f.ndim == 3 and f.shape[-1] == 3 and min(f.shape[:2]) > 0 and f.dtype in (torch.uint8, np.uint8)
        for f in frames
    ):
        shader = _resize_shader()
        if shader is not None:
            out = torch.empty((len(frames), 3, res, res), device=dev, dtype=torch.float32)
            for f, dst in zip(frames, out):
                h, w, _ = f.shape
                src = _frame_tensor(f).to(dev, non_blocking=True).contiguous()
                shader.resize_bgr(dst, src, h, w, res, threads=res * res)
            return out
    return _resize_torch(frames, dev, res)


def _resize_torch(frames: list, dev, res: int):
    import torch
    import torch.nn.functional as F

    out = []
    for f in frames:
        t = _frame_tensor(f).to(dev, non_blocking=True)
        t = t.flip(-1).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        out.append(F.interpolate(t, size=(res, res), mode="bilinear", align_corners=False, antialias=False))
    return torch.cat(out)


class CensorDetector:
    def __init__(
        self,
        weights: str | Path,
        size: RFDETRSize = RFDETRSize.SMALL,
        threshold: float = DETECT_CONF_THRESHOLD,
        device: str = "cuda",
        grid_masks: bool = True,
    ):
        self.threshold = threshold
        self.weights = str(weights)
        self.size = RFDETRSize(size)
        kw = _checkpoint_options(weights)
        self.model = _model_class(size)(pretrain_weights=str(weights), device=device, **kw)
        if grid_masks:
            pp = getattr(getattr(self.model, "model", None), "postprocess", None)
            if pp is not None and hasattr(pp, "upsample_masks_to_image_size"):
                pp.upsample_masks_to_image_size = False

    def detect_frame(self, frame_bgr: np.ndarray) -> list[Detection]:
        dets = self.model.predict(frame_bgr[..., ::-1].copy(), threshold=self.threshold)
        out = []
        ids = dets.class_id if dets.class_id is not None else [1] * len(dets.xyxy)
        masks = getattr(dets, "mask", None)
        for i, ((x0, y0, x1, y1), score, cid) in enumerate(zip(dets.xyxy, dets.confidence, ids)):
            m = np.asarray(masks[i]).astype(bool) if masks is not None else None
            out.append(Detection((int(x0), int(y0), int(x1), int(y1)), float(score), int(cid), m))
        return out

    def onnx_for_engine(self, batch: int = 32, half: bool = True) -> Path:
        exp = Path(self.weights).parent / (f"export_b{batch}_fp16" if half else f"export_b{batch}")
        onnx_path = exp / f"rfdetr-{self.size.value.replace('_', '-')}.onnx"
        shipped = onnx_path.with_name(onnx_path.stem + ".h16.onnx")
        if half and shipped.exists():
            return shipped
        if not onnx_path.exists():
            m = self.model
            m.predict(np.zeros((1080, 1920, 3), np.uint8), threshold=self.threshold, include_source_image=False)
            m.export(
                output_dir=str(onnx_path.parent), output_name=onnx_path.name, batch_size=batch, format="onnx", fp16=half,
                verbose=False, opset_version=17,
            )
        return _fp16_onnx(onnx_path) if half else onnx_path

    def _trt_init(self, batch: int = 32) -> None:
        import tensorrt as trt
        import torch
        from kukkiri import trt_compat

        wdir = Path(self.weights).parent
        half = trt_compat.strongly_typed(trt)
        exp = wdir / (f"export_b{batch}_fp16" if half else f"export_b{batch}")
        eng_path = exp / f"det_b{batch}_h16_trt{trt_compat.trt_major(trt)}_{trt_compat.gpu_tag()}.engine"
        logger = trt.Logger(trt.Logger.WARNING)
        trt_compat.adopt_untagged(eng_path, trt_compat.gpu_tag())
        engine = trt.Runtime(logger).deserialize_cuda_engine(eng_path.read_bytes()) if eng_path.exists() else None
        if engine is None:
            build_from = self.onnx_for_engine(batch, half)
            builder = trt.Builder(logger)
            network = builder.create_network(trt_compat.network_flags(trt))
            parser = trt.OnnxParser(network, logger)
            if not parser.parse(build_from.read_bytes()):
                raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
            config = builder.create_builder_config()
            trt_compat.configure_fp16(trt, config)
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
            tmp = eng_path.with_name(f"{eng_path.name}.{os.getpid()}.tmp")
            tmp.write_bytes(bytes(builder.build_serialized_network(network, config)))
            tmp.replace(eng_path)
            engine = trt.Runtime(logger).deserialize_cuda_engine(eng_path.read_bytes())
        self._trt_engine = engine
        self._trt_ctx = self._trt_engine.create_execution_context()
        self._trt_bufs = trt_compat.io_buffers(trt, self._trt_engine, "cuda")
        for n, buf in self._trt_bufs.items():
            self._trt_ctx.set_tensor_address(n, buf.data_ptr())
        self._trt_batch = batch
        self._trt_res = int(self.model.model.resolution)
        self._trt_mean = torch.tensor(self.model.means, device="cuda").view(1, 3, 1, 1)
        self._trt_std = torch.tensor(self.model.stds, device="cuda").view(1, 3, 1, 1)

    def detect_frames_trt(self, frames_bgr: list, batch_size: int = 0) -> list[list[Detection]]:
        import torch
        import torch.nn.functional as F

        if not hasattr(self, "_trt_ctx"):
            self._trt_init()
        B, res, bufs = self._trt_batch, self._trt_res, self._trt_bufs
        results: list[list[Detection]] = []
        with torch.no_grad():
            for i in range(0, len(frames_bgr), B):
                fr = frames_bgr[i : i + B]
                H, W = fr[0].shape[:2]
                x = _model_input(fr, "cuda", res)
                x = (x - self._trt_mean) / self._trt_std
                bufs["input"][: x.shape[0]].copy_(x)
                self._trt_ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
                n = x.shape[0]
                scores, cls = bufs["labels"][:n].float().sigmoid().max(-1)
                keep = scores > self.threshold
                boxes = bufs["dets"][:n].float()
                xyxy = torch.stack(
                    [
                        (boxes[..., 0] - boxes[..., 2] / 2) * W,
                        (boxes[..., 1] - boxes[..., 3] / 2) * H,
                        (boxes[..., 0] + boxes[..., 2] / 2) * W,
                        (boxes[..., 1] + boxes[..., 3] / 2) * H,
                    ],
                    -1,
                )
                keep_c, xyxy_c, sc_c, cls_c = (
                    keep.cpu().numpy(),
                    xyxy.cpu().numpy(),
                    scores.cpu().numpy(),
                    cls.cpu().numpy(),
                )
                sel = [np.nonzero(keep_c[b])[0] for b in range(n)]
                flat = [(b, q) for b in range(n) for q in sel[b]]
                if flat:
                    bi = torch.as_tensor([b for b, _ in flat], device=keep.device)
                    qi = torch.as_tensor([q for _, q in flat], device=keep.device)
                    mk_sel = (bufs["masks"][:n][bi, qi] > 0).cpu().numpy()
                else:
                    mk_sel = None
                k = 0
                for b in range(n):
                    idx = sel[b]
                    results.append(
                        [
                            Detection(
                                tuple(int(v) for v in xyxy_c[b, q]),
                                float(sc_c[b, q]),
                                int(cls_c[b, q]),
                                mk_sel[k + j].copy(),
                            )
                            for j, q in enumerate(idx)
                        ]
                    )
                    k += len(idx)
        return results

    def detect_frames_fast(self, frames_bgr: list, batch_size: int = DETECT_BATCH_SIZE) -> list[list[Detection]]:
        import torch
        import torch.nn.functional as F

        m = self.model
        if not getattr(self, "_warm", False):
            m.predict(np.zeros((1080, 1920, 3), np.uint8), threshold=self.threshold, include_source_image=False)
            self._warm = True
            if m.model.device.type == Device.MPS.value:
                try:
                    m.model.model.export()
                    _native_grid_sample()
                except (AttributeError, ImportError) as e:
                    logger.warning(f"detector speedups not applied: {e!r}")
        net, pp, dev = m.model.model, m.model.postprocess, m.model.device
        if dev.type == Device.MPS.value:
            batch_size = min(batch_size, MPS_BATCH)
        res = int(m.model.resolution)
        mean = torch.tensor(m.means, device=dev).view(1, 3, 1, 1)
        std = torch.tensor(m.stds, device=dev).view(1, 3, 1, 1)
        results: list[list[Detection]] = []
        with torch.no_grad():
            for i in range(0, len(frames_bgr), batch_size):
                fr = frames_bgr[i : i + batch_size]
                H, W = fr[0].shape[:2]
                x = _model_input(fr, dev, res)
                x = (x - mean) / std
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda" and not half_broken()):
                    pred = net(x)
                if isinstance(pred, tuple):
                    d = {"pred_logits": pred[1], "pred_boxes": pred[0]}
                    if len(pred) == 3:
                        d["pred_masks"] = pred[2]
                    pred = d
                sizes = torch.tensor([[H, W]] * x.shape[0], device=dev)
                outs = pp(pred, target_sizes=sizes, score_threshold=self.threshold)
                for r in outs:
                    keep = r["scores"] > self.threshold
                    boxes = r["boxes"][keep].cpu().numpy()
                    scores = r["scores"][keep].cpu().numpy()
                    labels = r["labels"][keep].cpu().numpy()
                    masks = r.get("masks")
                    masks = masks[keep].cpu().numpy() if masks is not None else None
                    results.append(
                        [
                            Detection(
                                (int(b[0]), int(b[1]), int(b[2]), int(b[3])),
                                float(s),
                                int(c),
                                (np.squeeze(masks[k]).astype(bool) if masks is not None else None),
                            )
                            for k, (b, s, c) in enumerate(zip(boxes, scores, labels))
                        ]
                    )
        return results

    def detect_frames(self, frames_bgr: list[np.ndarray], batch_size: int = DETECT_BATCH_SIZE) -> list[list[Detection]]:
        import torch

        if getattr(self, "trt", False):
            return self.detect_frames_trt(frames_bgr)
        if getattr(self, "fast", True):
            return self.detect_frames_fast(frames_bgr, batch_size)
        results: list[list[Detection]] = []
        dev = self.model.model.device
        for i in range(0, len(frames_bgr), batch_size):
            batch = torch.stack(
                [
                    _frame_tensor(f).to(dev, non_blocking=True)
                    for f in frames_bgr[i : i + batch_size]
                ]
            )
            batch = batch.flip(-1).permute(0, 3, 1, 2).float().div_(255.0)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda" and not half_broken()):
                dets_list = self.model.predict(list(batch), threshold=self.threshold, include_source_image=False)
            if not isinstance(dets_list, list):
                dets_list = [dets_list]
            for dets in dets_list:
                masks = getattr(dets, "mask", None)
                results.append(
                    [
                        Detection(
                            (int(a), int(b), int(c), int(d)),
                            float(s),
                            int(cid),
                            np.asarray(masks[i]).astype(bool) if masks is not None else None,
                        )
                        for i, ((a, b, c, d), s, cid) in enumerate(
                            zip(
                                dets.xyxy,
                                dets.confidence,
                                dets.class_id if dets.class_id is not None else [1] * len(dets.xyxy),
                            )
                        )
                    ]
                )
        return results

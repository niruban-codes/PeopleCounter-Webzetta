from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import onnxruntime as ort

from app.core.telemetry import compute_optimal_onnx_threads
from app.domain.models import BoundingBox

PERSON_CLASS_ID = 0


@dataclass(frozen=True, slots=True)
class Detection:
    bbox: BoundingBox
    confidence: float


class PersonDetector(Protocol):
    """Port interface for person detection on BGR video frames."""

    @property
    def model_name(self) -> str: ...

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]: ...


def letterbox_image(
    frame_bgr: np.ndarray,
    target_size: int = 640,
) -> tuple[np.ndarray, float, int, int]:
    """
    Resize and pad BGR frame to square (target_size, target_size) preserving aspect ratio.
    Returns (padded_image, scale, pad_left, pad_top) matching Ultralytics LetterBox geometry.
    """
    orig_h, orig_w = frame_bgr.shape[:2]
    scale = min(target_size / float(orig_w), target_size / float(orig_h))
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    if (orig_w, orig_h) != (new_w, new_h):
        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = frame_bgr

    pad_w = (target_size - new_w) / 2.0
    pad_h = (target_size - new_h) / 2.0
    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))
    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return padded, scale, left, top


class ONNXYOLODetector:
    """
    Lightweight, container-hardened CPU ONNX Runtime detector for YOLO11 / YOLOv8 models.
    Filters strictly for COCO class 0 ('person') prior to Non-Maximum Suppression.
    """

    def __init__(
        self,
        model_path: Path,
        conf_threshold: float = 0.20,
        iou_threshold: float = 0.55,
        input_size: int = 640,
        intra_op_threads: int = 0,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX YOLO model not found at '{model_path}'. Run scripts/export_onnx.py first.")
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        self.threads = compute_optimal_onnx_threads(intra_op_threads)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = self.threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Disable monotonic CPU memory arena retention to keep container RSS low (<250 MB)
        sess_opts.enable_cpu_mem_arena = False

        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        input_meta = self._session.get_inputs()[0]
        self._input_name = input_meta.name
        # Respect static ONNX input dimensions if baked into export
        if len(input_meta.shape) == 4 and isinstance(input_meta.shape[2], int) and input_meta.shape[2] > 0:
            self.input_size = int(input_meta.shape[2])

    @property
    def model_name(self) -> str:
        return f"{self.model_path.stem} (ONNX Runtime CPU, {self.threads} threads)"

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        orig_h, orig_w = frame_bgr.shape[:2]
        padded, scale, pad_left, pad_top = letterbox_image(frame_bgr, self.input_size)

        # OpenCV SIMD C++ BGR->RGB, HWC->NCHW, and 1/255 float32 scaling in a single pass
        blob = cv2.dnn.blobFromImage(padded, scalefactor=1.0 / 255.0, swapRB=True, crop=False)

        outputs = self._session.run(None, {self._input_name: blob})
        raw = outputs[0]
        return self._postprocess(raw, orig_w, orig_h, scale, pad_left, pad_top)

    def _postprocess(
        self,
        raw: np.ndarray,
        orig_w: int,
        orig_h: int,
        scale: float,
        pad_left: int,
        pad_top: int,
    ) -> list[Detection]:
        pred = raw[0] if raw.ndim == 3 else raw

        # Case A: End-to-end NMS-baked ONNX output of shape (N, 6) -> [x1, y1, x2, y2, score, cls]
        if pred.ndim == 2 and pred.shape[1] == 6:
            mask = (pred[:, 5].astype(np.int32) == PERSON_CLASS_ID) & (pred[:, 4] >= self.conf_threshold)
            kept = pred[mask]
            results: list[Detection] = []
            for row in kept:
                x1 = float(np.clip((row[0] - pad_left) / scale, 0.0, orig_w))
                y1 = float(np.clip((row[1] - pad_top) / scale, 0.0, orig_h))
                x2 = float(np.clip((row[2] - pad_left) / scale, 0.0, orig_w))
                y2 = float(np.clip((row[3] - pad_top) / scale, 0.0, orig_h))
                bw_orig = x2 - x1
                bh_orig = y2 - y1
                aspect = bw_orig / max(1e-6, bh_orig)
                if bw_orig >= 6.0 and bh_orig >= 14.0 and 0.17 <= aspect <= 2.0:
                    results.append(
                        Detection(
                            bbox=BoundingBox(x1, y1, x2, y2),
                            confidence=float(row[4]),
                        )
                    )
            return results

        # Case B: Standard Ultralytics YOLO11 / YOLOv8 raw output (84, 8400) or (8400, 84)
        if pred.shape[0] < pred.shape[1]:
            # (84, 8400): row 0..3 = cx,cy,w,h; row 4 = COCO class 0 (person)
            person_scores = pred[4 + PERSON_CLASS_ID, :]
            mask = person_scores >= self.conf_threshold
            if not np.any(mask):
                return []
            boxes_cxcywh = pred[:4, mask].T
            scores = person_scores[mask]
        else:
            # (8400, 84)
            person_scores = pred[:, 4 + PERSON_CLASS_ID]
            mask = person_scores >= self.conf_threshold
            if not np.any(mask):
                return []
            boxes_cxcywh = pred[mask, :4]
            scores = person_scores[mask]

        # Convert (cx, cy, w, h) -> (x_left, y_top, w, h) required by cv2.dnn.NMSBoxes
        x_left = boxes_cxcywh[:, 0] - 0.5 * boxes_cxcywh[:, 2]
        y_top = boxes_cxcywh[:, 1] - 0.5 * boxes_cxcywh[:, 3]
        widths = boxes_cxcywh[:, 2]
        heights = boxes_cxcywh[:, 3]

        bboxes_xywh = np.column_stack((x_left, y_top, widths, heights)).tolist()
        scores_list = scores.astype(float).tolist()

        indices = cv2.dnn.NMSBoxes(
            bboxes=bboxes_xywh,
            scores=scores_list,
            score_threshold=self.conf_threshold,
            nms_threshold=self.iou_threshold,
        )
        if indices is None or len(indices) == 0:
            return []

        flat_indices = np.asarray(indices).reshape(-1)
        detections: list[Detection] = []
        for idx in flat_indices:
            xl, yt, bw, bh = bboxes_xywh[int(idx)]
            x1 = float(np.clip((xl - pad_left) / scale, 0.0, orig_w))
            y1 = float(np.clip((yt - pad_top) / scale, 0.0, orig_h))
            x2 = float(np.clip((xl + bw - pad_left) / scale, 0.0, orig_w))
            y2 = float(np.clip((yt + bh - pad_top) / scale, 0.0, orig_h))
            bw_orig = x2 - x1
            bh_orig = y2 - y1
            aspect = bw_orig / max(1e-6, bh_orig)
            # Reject skinny vertical poles/signs (aspect < 0.17) and flat objects (aspect > 2.0)
            if bw_orig >= 6.0 and bh_orig >= 14.0 and 0.17 <= aspect <= 2.0:
                detections.append(
                    Detection(
                        bbox=BoundingBox(x1, y1, x2, y2),
                        confidence=round(scores_list[int(idx)], 4),
                    )
                )
        return _suppress_nested_duplicates(detections)


def _suppress_nested_duplicates(
    detections: list[Detection],
    containment_threshold: float = 0.82,
    x_overlap_threshold: float = 0.75,
) -> list[Detection]:
    """
    Suppress same-person nested upper-body / full-body duplicate boxes that survive
    standard IoU NMS during partial leg/umbrella occlusion.

    Requires high containment (inter / min_area >= 0.82), horizontal alignment
    (x_inter / min_width >= 0.75), and a shared head/shoulder top edge so distinct
    overlapping pedestrians (e.g. a shorter person in front of a taller one) are kept.
    """
    if len(detections) <= 1:
        return detections

    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []
    for cand in ordered:
        cb = cand.bbox
        ca = max(1e-6, cb.width * cb.height)
        duplicate = False
        for prev in kept:
            pb = prev.bbox
            ix1 = max(cb.x_min, pb.x_min)
            iy1 = max(cb.y_min, pb.y_min)
            ix2 = min(cb.x_max, pb.x_max)
            iy2 = min(cb.y_max, pb.y_max)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            inter_area = (ix2 - ix1) * (iy2 - iy1)
            min_area = min(ca, max(1e-6, pb.width * pb.height))
            if (inter_area / min_area) < containment_threshold:
                continue
            x_ratio = (ix2 - ix1) / max(1e-6, min(cb.width, pb.width))
            top_diff = abs(cb.y_min - pb.y_min)
            max_h = max(cb.height, pb.height)
            if x_ratio >= x_overlap_threshold and top_diff <= 0.25 * max_h:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept

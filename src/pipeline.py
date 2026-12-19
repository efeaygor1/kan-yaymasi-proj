"""The whole system: one blood smear image in, one result dictionary out (H5).

  quality check        focus + brightness                          src/quality.py          classical
  detection, counting  YOLO11n: WBC / RBC / platelet               (trained on TXL-PBC)    deep learning
   |- each WBC box     crop -> Reinhard -> DenseNet-121            src/wbc.py              both
   |- all RBC boxes    Otsu + guided watershed -> measurements     src/rbc_segmentation.py classical
   |                   -> Random Forest + ResNet-18 (hybrid)                               both
   '- platelets        counted only

The modules were trained on different datasets, in which the same cell has a different size in
pixels (RBC: about 48 px in Chula, 108 px in BCCD). Joining them without care fails silently, so
three steps bring every image to the scale a module knows:
  - detector  : small cells (< MIN_DET_PX at the network input) -> run again on a larger input
  - WBC type  : the crop is as wide as 3.73 red cells of the same image, as in the training crops
  - morphology: the image is resized until its median RBC box is RBC_BOX_PX wide (as in Chula)
Consequence: RBC size is judged relative to the other cells of the image. Without a scale bar the
true size (um) is unknown, so "all cells of this patient are too small" cannot be seen.
"""
import time

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision.models import resnet18
from ultralytics import YOLO

from src import wbc as wbc_mod
from src.config import DATA_ROOT, PROCESSED, TABLES
from src.datasets import CHULA_CLASSES, DET_CLASSES
from src.detection import counted_platelets, counted_rbc
from src.preprocessing import stretch_contrast
from src.quality import check_quality, focus_score, brightness
from src.rbc_segmentation import measure_cells, segment_rbc_guided

MODELS = DATA_ROOT / "models"
# YOLO11n on TXL-PBC, images with platelets shown 3 times (notebook 03). Model and confidence threshold
# chosen on validation data (scripts/32). The bigger plt_s counts better there but fails on other laboratories.
DETECTOR, DETECTOR_CONF = "plt_n", 0.70
# Trained with random stain colours (notebook 02). Best on the foreign sets PBC and, as an independent check,
# KU-Optofil (scripts/31); a little worse than the first EfficientNet-B0 on Raabin Test-B (other camera).
WBC_MODEL = "densenet121_renkart"

MIN_DET_PX = 100           # RBC size at the network input; the training images have 100-160 px
MAX_IMGSZ = 1280           # limit for the second detector pass (CPU time)
WBC_CONTEXT_RBC = 3.73     # crop width / median RBC box in the Raabin TRAINING crops (scripts/29)
WBC_CONTEXT = 2.13         # fallback without a red cell to measure: crop width / WBC box (575 / 270 px)
WBC_MIN_PROB = 0.60        # below this the subtype is reported as "uncertain"
RBC_BOX_PX = 48            # median RBC box on Chula, the scale the RBC classifiers were trained at
RBC_DIAMETER_PX = 38       # median diameter of the segmented cell at that scale
CROP_WIN, CROP_OUT = 80, 80  # no down-scaling: the cell keeps its 48 px, fine edges (burr) stay visible
MIN_BOX_IOU = 0.72         # segment and detector box must agree, otherwise the outline is not trusted. Detector-specific:
                           # plt_n draws ~4 % wider boxes than txl_ham (0.75); 0.72 drops the same 35 % (Chula folds 1-4)


def box_iou(a, b):
    """IoU of matching rows of two (n, 4) box arrays."""
    inter = np.clip(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0, None).prod(1)
    return inter / ((a[:, 2:] - a[:, :2]).prod(1) + (b[:, 2:] - b[:, :2]).prod(1) - inter + 1e-9)


def square_crop(rgb, box, factor):
    """Square around the box, `factor` times its longer side. At the image edge the window is moved
    inwards: mirroring there would show the same nucleus twice. Only a window larger than the whole
    image is filled by mirroring."""
    x1, y1, x2, y2 = box
    half = max(2, int(round(max(x2 - x1, y2 - y1) * factor / 2)))
    cx, cy = int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2))
    h, w = rgb.shape[:2]
    if 2 * half <= w:
        cx = min(max(cx, half), w - half)
    if 2 * half <= h:
        cy = min(max(cy, half), h - half)
    ys, xs = np.arange(cy - half, cy + half), np.arange(cx - half, cx + half)
    mirror = lambda i, n: (n - 1) - np.abs((n - 1) - np.mod(i, 2 * (n - 1)))  # noqa: E731
    return rgb[np.ix_(mirror(ys, h), mirror(xs, w))]


def rbc_ruler(rbc_boxes, shape):
    """Median box side of the whole red cells, the natural ruler of a smear (RBC size varies little).
    Cells within 1 % of the image edge may be cut and are left out. None if fewer than 2 remain."""
    h, w = shape[:2]
    m = 0.01 * max(h, w)
    b = rbc_boxes[(rbc_boxes[:, :2] > m).all(1) & (rbc_boxes[:, 2] < w - m) & (rbc_boxes[:, 3] < h - m)]
    return float(np.median((b[:, 2:] - b[:, :2]).max(1))) if len(b) >= 2 else None


def wbc_crop_factor(box, ruler):
    """Factor for square_crop. The window must NOT follow the WBC's own size: that enlarges a small
    lymphocyte until it looks as big as an eosinophil, and size is a main sign of the subtype."""
    if ruler is None:
        return WBC_CONTEXT
    return WBC_CONTEXT_RBC * ruler / max(box[2] - box[0], box[3] - box[1])


def cell_patches(im, seg, cells):
    """CNN input of every cell: light transmission of the green channel, the cell alone.

    value = green / background green, so 1 = empty glass and lower = more stain. Outside the cell the
    patch is set to 1. The first CNN (scripts/13) saw the colour crop with its surroundings and learned
    the background instead of the cell: it called 98 % of the cells of healthy PBC donors
    "Elliptocyte". Here neither the stain colour nor the surroundings reach the network.
    Returns float32 (n, CROP_OUT, CROP_OUT).
    """
    half = CROP_WIN // 2
    g = cv2.medianBlur(im[:, :, 1], 3).astype(np.float32)
    glass = ~seg["filled"] & ~seg["wbc"]
    v = np.pad(np.clip(g / max(np.median(g[glass]) if glass.any() else g.max(), 1.0), 0, 1), half, constant_values=1.0)
    lab = np.pad(seg["labels"], half)
    out = np.ones((len(cells), CROP_OUT, CROP_OUT), np.float32)
    for i, c in enumerate(cells.itertuples()):
        win = np.s_[round(c.cy):round(c.cy) + CROP_WIN, round(c.cx):round(c.cx) + CROP_WIN]
        own = cv2.dilate((lab[win] == c.cell_id).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        out[i] = cv2.resize(np.where(own, v[win], 1.0).astype(np.float32), (CROP_OUT, CROP_OUT), interpolation=cv2.INTER_AREA)
    return out


def patches_to_input(p):
    """(n, H, W) in 0..1 -> (n, 3, H, W), same grey image in the 3 channels of the pretrained network."""
    return (torch.as_tensor(p).unsqueeze(1) - 0.5) / 0.25 * torch.ones(1, 3, 1, 1)


class SmearAnalyzer:
    """Loads all models once; analyze() can then be called for many images.
    load_rbc=False: without the RBC classifiers (scripts/17 uses the rest to make their training data)."""

    def __init__(self, load_rbc=True):
        self.yolo = YOLO(str(MODELS / "yolo_hafta3" / f"{DETECTOR}.pt"))
        self.conf = DETECTOR_CONF

        self.wbc = wbc_mod.build_model(WBC_MODEL.split("_ren")[0], pretrained=False)
        self.wbc.load_state_dict(torch.load(MODELS / "lokosit_h3" / f"{WBC_MODEL}.pt", map_location="cpu"))
        self.wbc.eval()
        self.colour = dict(np.load(PROCESSED / "wbc_224" / "colour_targets.npz"))

        if load_rbc:
            self.rbc_cnn = resnet18()
            self.rbc_cnn.fc = nn.Linear(self.rbc_cnn.fc.in_features, len(CHULA_CLASSES))
            self.rbc_cnn.load_state_dict(torch.load(MODELS / "rbc_system_resnet18.pt", map_location="cpu"))
            self.rbc_cnn.eval()
            rf = joblib.load(MODELS / "rbc_system_rf.joblib")
            self.rbc_rf, self.rf_features, self.rbc_w = rf["model"].set_params(n_jobs=1), rf["features"], rf["w"]

        q = pd.read_csv(TABLES / "quality_thresholds.csv", index_col="score")["threshold"]
        self.quality_thr = (q["focus (Laplacian var.)"], q["brightness low (L)"], q["brightness high (L)"])

    # ------------------------------------------------------------------ steps
    def detect(self, rgb):
        """DataFrame: cls (WBC / RBC / Platelets), conf, x1, y1, x2, y2, counted.
        Over-bright images (quality check) get a contrast stretch first: their cells are too pale for the
        detector. Only the detector sees the stretched image, all measurements use the original.
        counted = False: thin slice of an RBC or platelet at the image edge (src/detection.py). It stays in the
        table because the segmentation needs it to separate the neighbouring cells."""
        im = stretch_contrast(rgb) if brightness(rgb) > self.quality_thr[2] else rgb

        def run(imgsz):
            r = self.yolo.predict(im[:, :, ::-1], conf=self.conf, imgsz=imgsz, device="cpu",
                                  max_det=1000, verbose=False)[0].boxes
            d = pd.DataFrame(r.xyxy.numpy(), columns=["x1", "y1", "x2", "y2"])
            d.insert(0, "conf", r.conf.numpy())
            d.insert(0, "cls", [DET_CLASSES[int(c)] for c in r.cls])
            return d

        det = run(640)
        rbc = det[det.cls == "RBC"]
        if len(rbc):
            side = np.median(np.maximum(rbc.x2 - rbc.x1, rbc.y2 - rbc.y1)) * 640 / max(rgb.shape[:2])
            if side < MIN_DET_PX:
                det = run(int(min(MAX_IMGSZ, np.ceil(640 * MIN_DET_PX / side / 32) * 32)))
        det["counted"] = True
        is_rbc = det.cls == "RBC"
        det.loc[is_rbc, "counted"] = counted_rbc(det.loc[is_rbc, ["x1", "y1", "x2", "y2"]].to_numpy(), rgb.shape)
        is_plt = det.cls == "Platelets"
        det.loc[is_plt, "counted"] = counted_platelets(det.loc[is_plt, ["x1", "y1", "x2", "y2"]].to_numpy(), rgb.shape)
        return det

    @torch.no_grad()
    def classify_wbc(self, rgb, boxes, rbc_boxes):
        """Class probabilities (n, 5) of the WBC boxes, plus the crops (before colour normalisation)."""
        if not len(boxes):
            return np.zeros((0, len(wbc_mod.CLASSES))), []
        ruler = rbc_ruler(rbc_boxes, rgb.shape)
        crops = [cv2.resize(square_crop(rgb, b, wbc_crop_factor(b, ruler)), (wbc_mod.SIZE, wbc_mod.SIZE),
                            interpolation=cv2.INTER_AREA) for b in boxes]
        norm = [wbc_mod.normalise(c, "reinhard", self.colour) for c in crops]
        x = wbc_mod.to_input(torch.from_numpy(np.stack(norm)), torch.device("cpu"))
        return torch.softmax(self.wbc(x), 1).numpy(), crops

    def measure_rbc(self, rgb, rbc_boxes, wbc_boxes):
        """Outline and measurements of every detected RBC.
        Returns (one row per measurable cell, segmentation dict at the working scale)."""
        if not len(rbc_boxes):
            return pd.DataFrame(), None
        scale = RBC_BOX_PX / np.median((rbc_boxes[:, 2:] - rbc_boxes[:, :2]).max(1))
        im = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        seg = segment_rbc_guided(im, rbc_boxes * scale, wbc_boxes * scale, r=RBC_DIAMETER_PX / 2)
        seg["image"], seg["scale"] = im, scale
        cells = pd.DataFrame(measure_cells(seg["labels"], seg["pallor"], im, ~seg["filled"] & ~seg["wbc"]))
        if cells.empty:
            return cells, seg

        # is the outline trustworthy? compare the segment's bounding box with the detector's box
        seg_box = np.zeros((len(cells), 4))
        for i, cid in enumerate(cells.cell_id):
            ys, xs = np.where(seg["labels"] == cid)
            seg_box[i] = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        cells["box_iou"] = box_iou(seg_box, rbc_boxes[cells.cell_id.to_numpy() - 1] * scale)
        cells["reliable"] = ~cells.border & (cells.box_iou >= MIN_BOX_IOU)

        return cells, seg

    @torch.no_grad()
    def classify_rbc(self, cells, seg):
        """Hybrid morphology class: measurements -> Random Forest, pixels -> ResNet-18, averaged."""
        if cells.empty:
            return cells
        p_rf = np.zeros((len(cells), len(CHULA_CLASSES)))
        p_rf[:, self.rbc_rf.classes_] = self.rbc_rf.predict_proba(cells[self.rf_features].to_numpy())
        p_cnn = torch.softmax(self.rbc_cnn(patches_to_input(cell_patches(seg["image"], seg, cells))), 1).numpy()
        p = self.rbc_w * p_cnn + (1 - self.rbc_w) * p_rf
        return cells.assign(morphology=[CHULA_CLASSES[k] for k in p.argmax(1)], prob=p.max(1).round(3))

    # ------------------------------------------------------------------ whole image
    def analyze(self, rgb):
        """rgb: uint8 H x W x 3. Returns a dict (see keys below); times in seconds."""
        times, t0 = {}, time.perf_counter()

        def lap(name):
            nonlocal t0
            now = time.perf_counter()
            times[name], t0 = now - t0, now

        ok, warnings = check_quality(rgb, *self.quality_thr)
        quality = {"reliable": ok, "warnings": warnings, "focus": focus_score(rgb), "brightness": brightness(rgb)}
        lap("quality")
        det = self.detect(rgb)
        boxes = {c: det.loc[det.cls == c, ["x1", "y1", "x2", "y2"]].to_numpy() for c in DET_CLASSES}
        lap("detection")
        prob, crops = self.classify_wbc(rgb, boxes["WBC"], boxes["RBC"])
        wbc = pd.DataFrame(boxes["WBC"], columns=["x1", "y1", "x2", "y2"])
        wbc["subtype"] = [wbc_mod.CLASSES[p.argmax()] if p.max() >= WBC_MIN_PROB else "uncertain" for p in prob]
        wbc["prob"] = prob.max(1) if len(prob) else []
        lap("wbc")
        cells, seg = self.measure_rbc(rgb, boxes["RBC"], boxes["WBC"])
        cells = self.classify_rbc(cells, seg)
        lap("rbc")
        times["total"] = sum(times.values())
        return {"quality": quality, "detections": det, "counts": {c: int(det.counted[det.cls == c].sum()) for c in DET_CLASSES},
                "wbc": wbc, "wbc_prob": prob, "wbc_crops": crops, "rbc": cells, "seg": seg, "times": times}

"""White blood cell (WBC) subtype classification (H3) and the cross-dataset test.

Train on Raabin-WBC, test on (a) Raabin's own test split and (b) other datasets/cameras
(PBC, Raabin Test-B). The second test shows how much accuracy drops when the stain and the
microscope change, and whether colour normalisation of the NEW images wins it back.

Colour normalisation is applied only to the test images, towards the colours of the training
set: the model stays the same, the new images are made to "look like" Raabin.
  - none      : image as it is
  - reinhard  : Reinhard (2001), match mean/std of each Lab channel        [colour spaces]
  - histmatch : histogram matching of each RGB channel to Raabin's pooled  [histogram]
                histogram (histogram specification, via a look-up table)

Everything that both the local scripts and the Colab notebook need is here, so the two
always use the same code.
"""
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from src.preprocessing import _from_lab, _to_lab, dataset_lab_stats, reinhard_normalize

# the 5 classes shared by Raabin, PBC and the ITU set (fixed order = class ids)
CLASSES = ["neutrophil", "lymphocyte", "monocyte", "eosinophil", "basophil"]
SIZE = 224  # input size of ImageNet-pretrained networks
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet statistics
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
NORMS = ["none", "reinhard", "histmatch"]


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"cannot read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- colour normalisation
def colour_targets(train_images):
    """Colour 'fingerprint' of the training set, computed from TRAINING images only.
    reinhard : average Lab mean / std
    histmatch: pooled cumulative histogram (CDF) of each RGB channel"""
    mean, std = dataset_lab_stats(train_images)
    hist = np.zeros((3, 256))
    for im in train_images:
        for c in range(3):
            hist[c] += np.bincount(im[..., c].ravel(), minlength=256)
    cdf = np.cumsum(hist, axis=1)
    return {"lab_mean": mean, "lab_std": std, "cdf": cdf / cdf[:, -1:]}


def histogram_match_lut(rgb, ref_cdf):
    """Histogram specification: map each grey level g of a channel to the reference level whose
    cumulative frequency equals the image's cumulative frequency at g (one 256-entry look-up
    table per channel). Same result as skimage's match_histograms against the pooled
    reference histogram, but the reference CDF is computed once, so it is fast."""
    out = np.empty_like(rgb)
    for c in range(3):
        h = np.bincount(rgb[..., c].ravel(), minlength=256)
        cdf = np.cumsum(h) / h.sum()
        lut = np.interp(cdf, ref_cdf[c], np.arange(256))
        out[..., c] = np.clip(np.round(lut), 0, 255).astype(np.uint8)[rgb[..., c]]
    return out


def normalise(rgb, method, targets):
    if method == "none":
        return rgb
    if method == "reinhard":
        return reinhard_normalize(rgb, targets["lab_mean"], targets["lab_std"])
    if method == "histmatch":
        return histogram_match_lut(rgb, targets["cdf"])
    raise ValueError(method)


# ---------------------------------------------------------------- colour (stain) augmentation
# Fixed a priori, NOT tuned on any test set: shift of the Lab channel means (L in [0,100],
# a/b in about [-127,127]) and per-channel contrast factor. Wide enough that the training
# images take colours from "pale pink" to "dark purple" stains.
LAB_SHIFT = np.array([12.0, 10.0, 10.0])
LAB_SCALE = (0.8, 1.25)
COLOUR_AUG_P = 0.8  # share of training crops that get a new colour (the rest stay as they are)


def lab_colour_jitter(rgb, rng=np.random):
    """Random 'stain': the inverse use of Reinhard. Reinhard moves an image's Lab mean/std to
    ONE fixed target; here every training crop is moved to a RANDOM target, so the network sees
    many stains of the same cell and has to rely on shape and texture instead of colour.
        lab' = (lab - mean) * scale + mean + shift      (per channel, mean = this crop's mean)"""
    lab = _to_lab(rgb)
    mean = lab.reshape(-1, 3).mean(axis=0)
    scale = rng.uniform(*LAB_SCALE, size=3)
    shift = rng.uniform(-1, 1, size=3) * LAB_SHIFT
    lab = (lab - mean) * scale + mean + shift
    lab[..., 0] = np.clip(lab[..., 0], 0, 100)
    return _from_lab(lab)


# ---------------------------------------------------------------- scale
ZOOM_RANGE = (0.7, 1.3)  # random zoom of the scale augmentation (a priori, symmetric)


def zoom(rgb, z):
    """Zoom about the centre, output keeps the input size. z > 1 magnifies (centre crop, then
    enlarge), z < 1 shrinks (reduce, then pad by mirroring the border). Different microscopes /
    cameras show the same cell at different sizes in pixels; this changes only that."""
    h, w = rgb.shape[:2]
    if z >= 1:
        ch, cw = round(h / z), round(w / z)
        y, x = (h - ch) // 2, (w - cw) // 2
        return cv2.resize(rgb[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_LINEAR)
    sh, sw = round(h * z), round(w * z)
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    t, l = (h - sh) // 2, (w - sw) // 2
    return cv2.copyMakeBorder(small, t, h - sh - t, l, w - sw - l, cv2.BORDER_REFLECT_101)


# ---------------------------------------------------------------- data
class CropSet(torch.utils.data.Dataset):
    """Single-cell crops listed in a manifest (columns: file, label).
    train=True adds the augmentations: flips and 90-degree rotations (a cell's orientation does
    not change its type). colour_aug=True (training only) also gives each crop a random stain
    (lab_colour_jitter); without it colour is only mildly jittered (see train_model).
    scale_aug=True (training only): random zoom in ZOOM_RANGE.
    test_zoom: one fixed zoom for every crop of a TEST set (scale normalisation, see script 23)."""

    def __init__(self, root, df, norm="none", targets=None, train=False, colour_aug=False, scale_aug=False,
                 test_zoom=1.0):
        self.paths = [Path(root) / f for f in df.file]
        self.labels = df.label.to_numpy()
        self.norm, self.targets, self.train = norm, targets, train
        self.colour_aug = colour_aug and train
        self.scale_aug = scale_aug and train
        self.test_zoom = test_zoom

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = read_rgb(self.paths[i])
        if im.shape[:2] != (SIZE, SIZE):
            im = cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        if self.test_zoom != 1.0:
            im = zoom(im, self.test_zoom)
        im = normalise(im, self.norm, self.targets)
        if self.scale_aug:
            im = zoom(im, np.random.uniform(*ZOOM_RANGE))
        if self.colour_aug and np.random.rand() < COLOUR_AUG_P:
            im = lab_colour_jitter(im)
        if self.train:
            if np.random.rand() < 0.5:
                im = im[:, ::-1]
            if np.random.rand() < 0.5:
                im = im[::-1]
            im = np.rot90(im, np.random.randint(4))
        return torch.from_numpy(np.ascontiguousarray(im)), int(self.labels[i])


def to_input(xb, device):
    """uint8 N x H x W x 3 -> float N x 3 x H x W, ImageNet-normalised, on device."""
    x = xb.to(device).permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN.to(device)) / STD.to(device)


# ---------------------------------------------------------------- models
def build_model(name, n_classes=len(CLASSES), pretrained=True):
    """ImageNet-pretrained backbone with a new classification head (transfer learning)."""
    from torchvision import models
    if name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    elif name == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, n_classes)
    else:
        raise ValueError(name)
    return m


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    for xb, _ in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out.append(torch.softmax(model(to_input(xb, device)).float(), 1).cpu())
    return torch.cat(out).numpy()


def train_model(model, train_loader, val_loader, epochs, out_path, device, lr=1e-3, log=print):
    """Fine-tune all layers. Class-weighted loss (rare basophils count as much as the many
    neutrophils), the epoch with the best VALIDATION macro F1 is kept (test data never chooses).
    Mild brightness/contrast jitter only: strong colour augmentation would itself be a
    stain-generalisation method and would hide the effect we want to measure."""
    model.to(device)
    y = train_loader.dataset.labels
    counts = np.bincount(y, minlength=len(CLASSES))
    w = torch.tensor(len(y) / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(train_loader))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    best, rows = -1.0, []
    for ep in range(1, epochs + 1):
        t0, tot, n = time.perf_counter(), 0.0, 0
        model.train()
        for xb, yb in train_loader:
            x, yb = to_input(xb, device), yb.to(device)
            k = x.shape[0]
            x = x * (1 + 0.2 * (torch.rand(k, 1, 1, 1, device=device) - 0.5)) \
                + 0.2 * (torch.rand(k, 1, 1, 1, device=device) - 0.5)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), yb)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot, n = tot + loss.item() * k, n + k
        pv = predict(model, val_loader, device)
        f1 = f1_score(val_loader.dataset.labels, pv.argmax(1), average="macro")
        rows.append({"epoch": ep, "train_loss": round(tot / n, 4), "val_macro_F1": round(100 * f1, 2),
                     "sec": round(time.perf_counter() - t0)})
        log(rows[-1])
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), out_path)
    model.load_state_dict(torch.load(out_path, map_location=device))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- explanation
def cam_layer(model):
    """Last convolutional block: its feature maps still keep the spatial layout of the cell."""
    return model.features[-1] if hasattr(model.features, "__getitem__") and not hasattr(model.features, "norm5") \
        else model.features


def grad_cam(model, x, target=None):
    """Grad-CAM (Selvaraju et al., 2017): which parts of the image raised the score of a class?
    weight of each feature map = mean gradient of the class score over that map; heat map =
    ReLU(weighted sum of the maps), upsampled to the input size and scaled to 0..1.
    x: (1, 3, H, W) network input. target: class id (default: the predicted class).
    Returns (heat map H x W, class probabilities)."""
    feats = {}
    layer = cam_layer(model)
    def keep(m, i, o):  # store the maps and, on the way back, their gradient
        feats["a"] = o
        o.register_hook(lambda g: feats.__setitem__("g", g))

    hook = layer.register_forward_hook(keep)
    try:
        model.eval()
        model.zero_grad()
        logits = model(x)
        target = int(logits.argmax(1)) if target is None else target
        logits[0, target].backward()
    finally:
        hook.remove()
    a, g = feats["a"][0], feats["g"][0]
    cam = torch.relu((g.mean(dim=(1, 2), keepdim=True) * a).sum(0)).detach()
    cam = torch.nn.functional.interpolate(cam[None, None], size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam / cam.max()).numpy() if cam.max() > 0 else cam.numpy()
    return cam, torch.softmax(logits.detach(), 1)[0].numpy()


# ---------------------------------------------------------------- metrics
def scores(y_true, prob, labels_present=None):
    """Accuracy (the form's metric) + macro F1 and balanced accuracy (fairer with imbalanced
    classes: a model that calls everything 'neutrophil' gets high accuracy on Raabin).
    labels_present: classes that exist in this test set (Raabin Test-B has only 2)."""
    y_pred = prob.argmax(1)
    labels = labels_present if labels_present is not None else sorted(set(y_true))
    return {"images": len(y_true),
            "accuracy_%": round(100 * accuracy_score(y_true, y_pred), 2),
            "balanced_acc_%": round(100 * recall_score(y_true, y_pred, labels=labels, average="macro"), 2),
            "macro_F1_%": round(100 * f1_score(y_true, y_pred, labels=labels, average="macro"), 2)}


def confusion(y_true, prob):
    return confusion_matrix(y_true, prob.argmax(1), labels=range(len(CLASSES)))


# ---------------------------------------------------------------- the H3 experiment
# test set -> (rows of the manifest, colour normalisations to try)
# Raabin's own test only 'as is'; the other camera / other lab with and without normalisation.
TEST_SETS = {
    "Raabin TestA": (lambda m: m.set == "raabin_testA", ["none"]),
    "Raabin TestA (paylaşılan foto hariç)": (lambda m: (m.set == "raabin_testA") & ~m.shared_photo, ["none"]),
    "Raabin Test-B (başka kamera)": (lambda m: m.set == "raabin_testB", NORMS),
    "PBC (başka laboratuvar)": (lambda m: m.set == "pbc", NORMS),
}


def evaluate(model, root, manifest, targets, device, batch=128, workers=2, test_sets=TEST_SETS):
    """Score one trained model on every test set x normalisation.
    Returns (table of scores, {(test set, norm): (y_true, prob)})."""
    rows, probs = [], {}
    for name, (select, norms) in test_sets.items():
        df = manifest[select(manifest)]
        if df.empty:          # e.g. PBC on Colab (it is scored on the local machine)
            continue
        present = sorted(df.label.unique())
        for norm in norms:
            dl = torch.utils.data.DataLoader(CropSet(root, df, norm, targets), batch_size=batch, num_workers=workers)
            p = predict(model, dl, device)
            probs[name, norm] = (df.label.to_numpy(), p)
            rows.append({"test_set": name, "norm": norm, **scores(df.label.to_numpy(), p, present)})
    return pd.DataFrame(rows), probs


NORM_TR = {"none": "ham", "reinhard": "Reinhard", "histmatch": "histogram eşleme"}


def confusion_figure(probs, scores_df, panels, title, path):
    """Row-normalised confusion matrices side by side: cell = % of the TRUE class (row) that
    went to the predicted class (column). A dark diagonal = good."""
    import matplotlib.pyplot as plt
    short = [c[:4] for c in CLASSES]
    panels = [k for k in panels if k in probs]
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.6), squeeze=False)
    for ax, key in zip(axes[0], panels):
        y, p = probs[key]
        cm = confusion(y, p).astype(float)
        cm = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(short)):
            for j in range(len(short)):
                if cm[i, j] >= 0.5:
                    ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if cm[i, j] > 50 else "black")
        row = scores_df[(scores_df.test_set == key[0]) & (scores_df.norm == key[1])].iloc[0]
        ax.set_title(f"{key[0].split(' (')[0]} – {NORM_TR[key[1]]}\n"
                     f"doğruluk %{row['accuracy_%']:.1f}, makro F1 %{row['macro_F1_%']:.1f}", fontsize=10)
        ax.set_xticks(range(len(short)), short, fontsize=8)
        ax.set_yticks(range(len(short)), short, fontsize=8)
        ax.set_xlabel("tahmin")
        ax.set_ylabel("gerçek")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig

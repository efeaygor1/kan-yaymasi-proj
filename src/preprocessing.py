"""Pre-processing steps for blood smear images (all inputs/outputs: uint8 RGB).

Steps (course topics in brackets):
  - reinhard_normalize : colour normalisation in Lab space   [colour spaces]
  - histogram_match    : match each channel to a reference   [histogram]
  - clahe_l            : CLAHE on the L channel only          [intensity transforms]
  - median_denoise     : median filter                        [spatial filtering]
"""
import cv2
import numpy as np
from skimage.exposure import match_histograms


def _to_lab(rgb):
    # float32 in [0,1] -> OpenCV gives L in [0,100], a/b in about [-127,127]
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def _from_lab(lab):
    rgb = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def lab_stats(rgb):
    """Per-channel mean and std in Lab. Used as the 'stain fingerprint' of an image."""
    lab = _to_lab(rgb).reshape(-1, 3)
    return lab.mean(axis=0), lab.std(axis=0)


def dataset_lab_stats(images):
    """Average Lab mean/std over many images -> target for Reinhard normalisation."""
    stats = [lab_stats(im) for im in images]
    means = np.mean([s[0] for s in stats], axis=0)
    stds = np.mean([s[1] for s in stats], axis=0)
    return means, stds


def reinhard_normalize(rgb, target_mean, target_std):
    """Reinhard et al. (2001): shift and scale each Lab channel so its
    mean/std equal the target's. Removes stain/illumination differences
    while keeping the image structure (it is a per-channel linear map)."""
    lab = _to_lab(rgb)
    mean = lab.reshape(-1, 3).mean(axis=0)
    std = lab.reshape(-1, 3).std(axis=0) + 1e-6
    lab = (lab - mean) / std * target_std + target_mean
    return _from_lab(lab)


def histogram_match(rgb, reference_rgb):
    """Match the full histogram of each RGB channel to a reference image.
    Stronger than Reinhard (matches the whole distribution, not just mean/std)."""
    out = match_histograms(rgb, reference_rgb, channel_axis=-1)
    return np.clip(out, 0, 255).astype(np.uint8)


def clahe_l(rgb, clip_limit=2.0, tile=8):
    """CLAHE only on L (lightness), so contrast improves but colours
    (a, b -> stain information) are not distorted."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def median_denoise(rgb, ksize=3):
    """Median filter removes salt-and-pepper / sensor noise while keeping
    cell edges sharper than a Gaussian filter would."""
    return cv2.medianBlur(rgb, ksize)


def preprocess(rgb, target_mean=None, target_std=None, use_clahe=True, use_median=True):
    """Full pipeline in the order used by the system:
    colour normalisation -> CLAHE (L) -> median."""
    out = rgb
    if target_mean is not None:
        out = reinhard_normalize(out, target_mean, target_std)
    if use_clahe:
        out = clahe_l(out)
    if use_median:
        out = median_denoise(out)
    return out


def stretch_contrast(rgb, low=60, high=230):
    """Linear contrast stretch of each channel: the 0.5th percentile goes to `low`, the 99.5th to `high`
    (percentiles instead of min/max, so a few extreme pixels do not decide)."""
    a, b = np.percentile(rgb, [0.5, 99.5], axis=(0, 1))
    out = (rgb - a) / np.maximum(b - a, 1) * (high - low) + low
    return np.clip(out, 0, 255).astype(np.uint8)

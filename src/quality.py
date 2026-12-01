"""Image quality check: focus (Laplacian variance) and brightness.

Thresholds are NOT guessed: they are measured in scripts/03_quality_threshold.py
by comparing sharp images with artificially blurred / darkened copies.
"""
import cv2
import numpy as np

# Laplacian variance depends on image size, so every image is resized
# to the same width before scoring -> scores are comparable across datasets.
SCORE_WIDTH = 640


def _resize(rgb, width=SCORE_WIDTH):
    h, w = rgb.shape[:2]
    if w == width:
        return rgb
    return cv2.resize(rgb, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)


def focus_score(rgb):
    """Variance of the Laplacian (2nd derivative). Sharp edges -> large
    responses -> high variance. Blur removes edges -> low variance."""
    gray = cv2.cvtColor(_resize(rgb), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness(rgb):
    """Mean L (lightness, 0-100) in Lab space."""
    lab = cv2.cvtColor(_resize(rgb).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    return float(lab[..., 0].mean())


def saturation(rgb):
    """Mean HSV saturation (0-255): a rough proxy for stain strength."""
    hsv = cv2.cvtColor(_resize(rgb), cv2.COLOR_RGB2HSV)
    return float(hsv[..., 1].mean())


def check_quality(rgb, focus_thr, bright_low, bright_high):
    """Return (is_reliable, list_of_warnings)."""
    warnings = []
    f, b = focus_score(rgb), brightness(rgb)
    if f < focus_thr:
        warnings.append(f"Bulanik goruntu (odak skoru {f:.0f} < {focus_thr:.0f})")
    if b < bright_low:
        warnings.append(f"Cok karanlik (parlaklik {b:.1f} < {bright_low:.1f})")
    if b > bright_high:
        warnings.append(f"Cok parlak / soluk (parlaklik {b:.1f} > {bright_high:.1f})")
    return len(warnings) == 0, warnings

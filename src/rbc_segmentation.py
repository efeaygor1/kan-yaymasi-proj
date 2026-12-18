"""Red blood cell (RBC) segmentation and per-cell measurements (classical, no training).

Pipeline (course topics in brackets):
  1. green channel + median filter          [colour spaces, spatial filtering]
       RBCs absorb green light most -> they are darkest in G, background is bright.
  2. Otsu threshold (inverted)              [thresholding]
       cells = 1, background = 0. The bright central pallor becomes a "hole".
  3. opening + hole filling                 [morphology]
       opening removes small debris; filling the holes closes the central pallor,
       so every cell becomes a solid disc. The filled holes are kept: they ARE
       the central pallor and are used for the pallor ratio.
  4. remove white blood cells (WBC)         [colour spaces: Lab]
       WBC nuclei are much darker (L*) and bluer (b*) than the RBCs of the same
       image; any blob that contains a large nucleus area is a WBC and is dropped.
  5. distance transform + watershed         [segmentation]
       touching cells form one blob. Distance to the background peaks at each
       cell centre; those peaks become markers and watershed cuts the blob
       along the "valleys" between them.
  6. measurements with regionprops: area, equivalent diameter, circularity
     (4*pi*A/P^2), eccentricity, central pallor ratio.
     Cells touching the image border are counted but flagged (`border=True`) and
     must be left out of size/shape statistics (they are cut in half).
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_multiotsu
from skimage.measure import regionprops
from skimage.morphology import remove_small_holes, remove_small_objects
from skimage.segmentation import watershed

# All sizes below are relative to the typical cell radius r of the image, so the same
# parameters work for images taken at slightly different zoom.
MIN_AREA_FRAC = 0.25      # blobs smaller than 0.25 * typical cell area -> platelet / debris
HOLE_AREA_FRAC = 1.0      # holes smaller than one typical cell are central pallor -> fill.
                          # Chosen on odd-numbered Chula images, checked on even ones:
                          # 0.5 -> 1.0 raises Target+Hypochromia split rate 78.2 -> 82.7 %;
                          # 1.5 adds only +0.2 pt overall and could fill gaps between cells.
PEAK_DIST_FRAC = 0.7      # two cell centres are at least 0.7 * r apart
PEAK_MIN_FRAC = 0.4       # a centre must be at least 0.4 * r away from the background
# Nucleus = pixels much darker AND bluer than this image's own RBCs. A fixed b* threshold
# does not work: in some Chula images the RBCs themselves are bluish (median b* = -12).
NUC_DL = 40.0             # L* at least 40 lower than the median RBC pixel
NUC_DB = 8.0              # b* at least 8 lower (more blue) than the median RBC pixel
NUC_AREA_FRAC = 0.3       # blob with nucleus area > 0.3 * typical cell area is a WBC
                          # (platelets are also dark-purple but much smaller)


def _typical_radius(mask):
    """Median of the max distance-to-background of each blob = typical cell radius.
    The median ignores the few merged clumps (whose max distance is larger)."""
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    lab, n = ndi.label(mask)
    if n == 0:
        return 20.0
    peaks = ndi.maximum(dist, lab, index=np.arange(1, n + 1))
    peaks = peaks[peaks > 3]  # ignore specks
    return float(np.median(peaks)) if len(peaks) else 20.0


def foreground_mask(rgb, multi_otsu=False):
    """Steps 1-3. Returns (filled cell mask, pallor mask = filled holes).
    multi_otsu=True: three-class Otsu (nucleus | RBC | background) and the upper threshold,
    for images where one big dark WBC would pull a two-class Otsu between "nucleus" and
    "everything else" (the RBCs then vanish). Off by default: Chula (H4) was tuned without it.
    Chosen on the TXL-PBC validation split (scripts/24): RBC count error 50.8 -> 35.6 %."""
    g = cv2.medianBlur(rgb[:, :, 1], 5)
    if multi_otsu:
        raw = (g <= threshold_multiotsu(g, classes=3)[1]).astype(np.uint8)
    else:
        _, raw = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    raw = raw.astype(bool)
    # rough radius: fill ALL holes first, otherwise a ring-shaped cell (big pallor)
    # would give the ring thickness instead of the cell radius
    r = _typical_radius(ndi.binary_fill_holes(raw))
    cell_area = np.pi * r * r
    filled = remove_small_holes(raw, max_size=int(HOLE_AREA_FRAC * cell_area))
    pallor = filled & ~raw
    filled = remove_small_objects(filled, max_size=int(MIN_AREA_FRAC * cell_area))
    return filled, pallor & filled, r


def nucleus_mask(rgb, cell_mask):
    """Pixels stained like a nucleus, judged RELATIVE to this image's cells.
    OpenCV 8-bit Lab: L scaled to 0..255, b* stored as b + 128 (the offset cancels in the difference)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, b = lab[:, :, 0], lab[:, :, 2]
    if not cell_mask.any():
        return np.zeros(cell_mask.shape, bool)
    return (np.median(L[cell_mask]) - L > NUC_DL) & (np.median(b[cell_mask]) - b > NUC_DB)


def remove_wbc(mask, rgb, r):
    """Step 4. Drop blobs that contain a large nucleus (WBC). Returns (rbc mask, wbc mask).
    Note: an RBC touching the WBC is dropped together with it (they form one blob)."""
    lab, n = ndi.label(mask)
    if n == 0:
        return mask, np.zeros_like(mask)
    nuc = nucleus_mask(rgb, mask) & mask
    nuc_area = ndi.sum(nuc, lab, index=np.arange(1, n + 1))
    wbc_ids = np.where(np.asarray(nuc_area) > NUC_AREA_FRAC * np.pi * r * r)[0] + 1
    wbc = np.isin(lab, wbc_ids)
    return mask & ~wbc, wbc


def split_touching(mask, r):
    """Step 5. Distance transform + marker-based watershed. Returns a label image."""
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    comps, _ = ndi.label(mask)
    peaks = peak_local_max(dist, min_distance=max(3, int(PEAK_DIST_FRAC * r)),
                           threshold_abs=PEAK_MIN_FRAC * r, labels=comps, exclude_border=False)
    markers = np.zeros(mask.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    labels = watershed(-dist, markers, mask=mask)
    # a blob that got no peak (e.g. very thin) still is one cell: keep it with a new id
    missed, n_missed = ndi.label(mask & (labels == 0))
    labels[missed > 0] = missed[missed > 0] + labels.max()
    return labels


def segment_rbc(rgb, multi_otsu=False):
    """Full pipeline. Returns dict with the label image and intermediate masks (for figures)."""
    filled, pallor, r = foreground_mask(rgb, multi_otsu)
    rbc, wbc = remove_wbc(filled, rgb, r)
    labels = split_touching(rbc, r)
    # second size filter after the split (small fragments from watershed)
    cell_area = np.pi * r * r
    for p in regionprops(labels):
        if p.area < MIN_AREA_FRAC * cell_area:
            labels[labels == p.label] = 0
    return {"labels": labels, "filled": filled, "pallor": pallor, "wbc": wbc, "radius": r}


def measure_cells(labels, pallor, rgb, background):
    """Step 6. One dict per cell: size, shape and colour measurements.

    size   : area, eq_diameter, rel_area (= area / median cell area of THIS image;
             micro-/macrocyte are judged against the neighbouring cells, and it also
             cancels small zoom differences between images)
    shape  : circularity 4*pi*A/P^2 (1 = perfect circle), eccentricity (0 = circle,
             -> 1 = elongated), solidity = A / convex hull area (spiky or fragmented
             cells such as burr cells and schistocytes have lower solidity)
    colour : L_rel  = mean L* of the cell minus the background L* (more negative =
                      more stained; hypochromic cells are closer to 0)
             L_std  = spread of L* inside the cell (texture)
             pallor_ratio    = share of the cell that is central pallor (filled hole)
             center_contrast = L* of the cell centre minus L* of the rim
                      (normal: pale centre > 0; target cell: dark spot in the centre)
    """
    h, w = labels.shape
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32) * (100 / 255)  # L* in 0..100
    bg_L = float(np.median(L[background])) if background.any() else float(L.max())
    props = regionprops(labels)
    inner = [p.area for p in props if p.bbox[0] > 0 and p.bbox[1] > 0 and p.bbox[2] < h and p.bbox[3] < w]
    med_area = float(np.median(inner)) if inner else 1.0
    rows = []
    for p in props:
        minr, minc, maxr, maxc = p.bbox
        perim = p.perimeter if p.perimeter > 0 else 1.0
        cell_L = L[p.slice][p.image]
        # centre vs rim, using the distance to the cell edge inside its own crop
        d = cv2.distanceTransform(np.pad(p.image, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        centre = p.image & (d > 0.6 * d.max())
        rim = p.image & (d <= 0.3 * d.max())
        crop_L = L[p.slice]
        cc = float(crop_L[centre].mean() - crop_L[rim].mean()) if centre.any() and rim.any() else 0.0
        rows.append({
            "cell_id": p.label,
            "cx": round(p.centroid[1], 1), "cy": round(p.centroid[0], 1),
            "area": int(p.area),
            "eq_diameter": round(p.equivalent_diameter_area, 2),
            "rel_area": round(p.area / med_area, 3),
            "circularity": round(min(4 * np.pi * p.area / perim ** 2, 1.0), 3),
            "eccentricity": round(p.eccentricity, 3),
            "solidity": round(p.solidity, 3),
            "pallor_ratio": round(float(pallor[p.slice][p.image].mean()), 3),
            "L_rel": round(float(cell_L.mean()) - bg_L, 2),
            "L_std": round(float(cell_L.std()), 2),
            "center_contrast": round(cc, 2),
            "border": bool(minr == 0 or minc == 0 or maxr == h or maxc == w),
        })
    return rows


def match_points(labels, points):
    """Compare segments with Chula's point labels (x, y, class).
    Each point should fall inside a segment, and no segment should hold two points
    (that would be two touching cells left unsplit).
    Returns per-point list: (segment id or 0, n points in that segment)."""
    h, w = labels.shape
    ids = [int(labels[min(int(y), h - 1), min(int(x), w - 1)]) for x, y, _ in points]
    counts = {}
    for i in ids:
        if i:
            counts[i] = counts.get(i, 0) + 1
    return [(i, counts.get(i, 0)) for i in ids]


def _ellipse_mask(shape, box, scale=1.0):
    """Filled ellipse inscribed in a box (x1, y1, x2, y2), optionally shrunk."""
    x1, y1, x2, y2 = box
    m = np.zeros(shape, np.uint8)
    axes = (max(1, int((x2 - x1) / 2 * scale)), max(1, int((y2 - y1) / 2 * scale)))
    cv2.ellipse(m, (int((x1 + x2) / 2), int((y1 + y2) / 2)), axes, 0, 0, 360, 1, -1)
    return m.astype(bool)


def segment_rbc_guided(rgb, rbc_boxes, wbc_boxes, r):
    """Segmentation guided by the detector, used by the full system (src/pipeline.py).

    segment_rbc() above works on Chula, but fails on images that look different:
      - a big dark WBC dominates the histogram, so Otsu separates "WBC / everything else" and the
        RBCs disappear                    -> WBC boxes are left out when Otsu is computed
      - overlapping cells with a pale centre are cut into pieces, because the distance transform
        has several peaks per cell        -> one watershed marker per detected RBC box
    The landscape that the watershed floods is the distance to the nearest box centre, divided by
    the box size (0 = centre, 1 = edge of the box), so the cut between two touching cells lies
    between their centres even if they have different sizes.

    rbc_boxes, wbc_boxes: arrays (n, 4) of x1, y1, x2, y2.  r: typical cell radius in pixels.
    Returns the same dict as segment_rbc(); label i + 1 = rbc_boxes[i].
    """
    shape = rgb.shape[:2]
    g = cv2.medianBlur(rgb[:, :, 1], 5)
    wbc = np.zeros(shape, bool)
    for box in wbc_boxes:
        wbc |= _ellipse_mask(shape, box)
    outside = g[~wbc] if (~wbc).any() else g.ravel()
    thr, _ = cv2.threshold(outside.reshape(-1, 1), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    raw = ((g <= thr) & ~wbc).astype(np.uint8)
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
    cell_area = np.pi * r * r
    filled = remove_small_holes(raw, max_size=int(HOLE_AREA_FRAC * cell_area))
    filled = remove_small_objects(filled, max_size=int(MIN_AREA_FRAC * cell_area))

    markers = np.zeros(shape, np.int32)
    landscape = np.full(shape, np.inf, np.float32)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    for i, box in enumerate(rbc_boxes):
        x1, y1, x2, y2 = box
        markers[_ellipse_mask(shape, box, 0.3)] = i + 1
        d = np.hypot((xx - (x1 + x2) / 2) / ((x2 - x1) / 2 + 1), (yy - (y1 + y2) / 2) / ((y2 - y1) / 2 + 1))
        landscape = np.minimum(landscape, d)
    # a cell may stick out of its box a little (1.25), but not more: undetected neighbours stay out
    mask = (filled | (markers > 0)) & ~wbc & (landscape < 1.25)
    markers[~mask] = 0
    labels = watershed(landscape, markers, mask=mask) if len(rbc_boxes) else markers
    return {"labels": labels, "filled": filled, "pallor": filled & ~raw, "wbc": wbc, "radius": r, "otsu": raw}

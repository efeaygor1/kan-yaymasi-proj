"""Make a pre-processed copy of a YOLO dataset (for the "with vs without pre-processing" experiment, H1/H2).

Pre-processing = Reinhard colour normalisation (Lab) + CLAHE on the L channel (src/preprocessing.py).
The median filter is left out: in week 1 the images turned out to have little noise, and the
median filter lowers edge sharpness (see the week-1 report).

Reinhard needs a target colour (Lab mean/std). It is computed ONLY from the TRAINING images of the
reference dataset -- the dataset the model is trained on -- so no information from val/test leaks into it.
The same target is applied to every split, and to any other dataset the model is later tested on:
that is exactly what a deployed system would do with a new image.

Boxes are not changed (the operations change colours, not geometry), so label files are copied.

Usage:  python scripts/09_make_preprocessed.py <dataset> <reference>
        e.g.  bccd_yolo bccd_yolo     -> processed/bccd_yolo_prep_bccd_yolo
              txlpbc_yolo bccd_yolo   -> TXL-PBC normalised to the BCCD colours
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED  # noqa: E402
from src.datasets import load_rgb  # noqa: E402
from src.preprocessing import clahe_l, dataset_lab_stats, reinhard_normalize  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png"}


def target_stats(reference):
    """Lab mean/std over the reference set's training images (cached in a json next to the data)."""
    cache = PROCESSED / reference / "reinhard_target.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        return d["mean"], d["std"]
    imgs = [load_rgb(p) for p in sorted((PROCESSED / reference / "images" / "train").iterdir())
            if p.suffix.lower() in IMG_EXT]
    mean, std = dataset_lab_stats(imgs)
    cache.write_text(json.dumps({"mean": mean.tolist(), "std": std.tolist(), "n_images": len(imgs)}))
    return mean.tolist(), std.tolist()


def main(dataset, reference):
    src = PROCESSED / dataset
    out = PROCESSED / f"{dataset}_prep_{reference}"
    mean, std = target_stats(reference)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src / "labels", out / "labels")
    for img in tqdm(sorted((src / "images").rglob("*")), desc=out.name):
        if img.suffix.lower() not in IMG_EXT:
            continue
        rgb = clahe_l(reinhard_normalize(load_rgb(img), mean, std))
        dst = out / img.relative_to(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    # per-source test lists (TXL-PBC): same file names, new folder
    for lst in src.glob("test_*.txt"):
        (out / lst.name).write_text(lst.read_text().replace(src.as_posix(), out.as_posix()))
    (out / "data.yaml").write_text((src / "data.yaml").read_text().replace(src.as_posix(), out.as_posix()))
    print("saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])

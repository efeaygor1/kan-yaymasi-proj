"""Convert BCCD (Pascal VOC XML) to YOLO format and split train/val/test.

Why YOLO format: Ultralytics YOLO expects one .txt per image with lines
    <class_id> <x_center> <y_center> <width> <height>   (all normalised to 0-1)
Why our own split: a fixed seed (config.SEED) makes the split reproducible;
the same split will be reused for the "with vs without pre-processing" experiment in week 3.

The script also reports label problems (out-of-image / empty boxes, images without labels)
because BCCD is known to contain annotation errors.
"""
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, RAW, SEED, TABLES  # noqa: E402

# class id = index. Same order as TXL-PBC (0 WBC, 1 RBC, 2 Platelets) so that
# both detection datasets share ONE label format (H1: "ortak format").
CLASSES = ["WBC", "RBC", "Platelets"]
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}

src = RAW / "bccd" / "BCCD"
out = PROCESSED / "bccd_yolo"


def parse(xml_path):
    root = ET.parse(xml_path).getroot()
    W = int(root.find("size/width").text)
    H = int(root.find("size/height").text)
    boxes, issues = [], Counter()
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in CLASSES:
            issues["unknown_class:" + name] += 1
            continue
        b = obj.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        if x1 < 0 or y1 < 0 or x2 > W or y2 > H:
            issues["clipped_out_of_image"] += 1
        # clip to the image so YOLO never receives coordinates outside 0-1
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 <= x1 or y2 <= y1:
            issues["empty_box_dropped"] += 1
            continue
        boxes.append((CLASSES.index(name), (x1 + x2) / 2 / W, (y1 + y2) / 2 / H,
                      (x2 - x1) / W, (y2 - y1) / H))
    return boxes, issues


def main():
    images = sorted((src / "JPEGImages").glob("*.jpg"))
    usable, issues, no_xml, no_box = [], Counter(), [], []
    for img in images:
        xml = src / "Annotations" / (img.stem + ".xml")
        if not xml.exists():
            no_xml.append(img.name)
            continue
        boxes, iss = parse(xml)
        issues.update(iss)
        if not boxes:
            no_box.append(img.name)
            continue
        usable.append((img, boxes))

    random.Random(SEED).shuffle(usable)
    n = len(usable)
    n_tr, n_va = round(n * SPLIT["train"]), round(n * SPLIT["val"])
    parts = {"train": usable[:n_tr], "val": usable[n_tr:n_tr + n_va], "test": usable[n_tr + n_va:]}

    if out.exists():
        shutil.rmtree(out)
    rows = []
    for split, items in parts.items():
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        cnt = Counter()
        for img, boxes in items:
            shutil.copy2(img, out / "images" / split / img.name)
            lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in boxes]
            (out / "labels" / split / (img.stem + ".txt")).write_text("\n".join(lines) + "\n")
            cnt.update(CLASSES[b[0]] for b in boxes)
        rows.append({"split": split, "images": len(items), **{c: cnt[c] for c in CLASSES}})

    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))

    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "bccd_yolo_split.csv", index=False)
    print(df.to_string(index=False))
    print(f"\nimages: {len(images)}  usable: {n}  no_xml: {len(no_xml)}  no_boxes: {len(no_box)}")
    print("label issues:", dict(issues))
    pd.Series({"total_images": len(images), "usable": n, "no_xml": len(no_xml),
               "no_boxes": len(no_box), **issues}).to_csv(TABLES / "bccd_label_issues.csv")


if __name__ == "__main__":
    main()

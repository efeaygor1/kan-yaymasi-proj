"""H5 step 2: find the WBC subtype of TXL-PBC test images, to test detector + classifier together.

TXL-PBC labels every white cell only as "WBC". But 500 of its images come from PBC (Acevedo) and 500
from Raabin-WBC, where the subtype is known (folder name). The files were renamed, so the original is
found by image content: 16 x 16 grey thumbnail, nearest neighbour. A match is accepted only if the
thumbnails are almost identical and clearly closer than the second best candidate.

Only the detector's TEST images are matched. Raabin images from Raabin's 'Train' part are marked
(in_wbc_train): the subtype CNN has seen them, so they must not be counted as test.

Output: tables/pipeline_wbc_labels.csv  (image, source, cls, in_wbc_train, distance)
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, TABLES  # noqa: E402
from src.datasets import list_images, raabin_subset  # noqa: E402

MAX_DIST = 3.0    # mean absolute grey difference of the thumbnails (0-255)
MIN_RATIO = 2.0   # second best candidate must be at least this much further away


def thumb(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(im, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


def main():
    rows = []
    for source, name in (("PBC", "pbc"), ("Raabin-WBC", "raabin")):
        originals = list_images(name)
        with ThreadPoolExecutor(8) as ex:
            ref = np.stack(list(ex.map(thumb, originals)))
        lst = (PROCESSED / "txlpbc_yolo" / f"test_{source}.txt").read_text().split("\n")
        for f in [x for x in lst if x.strip()]:
            d = np.abs(ref - thumb(f)).mean(1)
            a, b = np.argsort(d)[:2]
            if d[a] <= MAX_DIST and d[b] >= MIN_RATIO * d[a]:
                o = originals[a]
                rows.append({"image": Path(f).name, "source": source, "cls": o.parent.name.lower(),
                             "in_wbc_train": name == "raabin" and raabin_subset(o) == "Train", "distance": round(float(d[a]), 2)})
            else:
                print("no match:", source, Path(f).name, np.round(d[[a, b]], 2))
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "pipeline_wbc_labels.csv", index=False)
    print(df.groupby(["source", "in_wbc_train", "cls"]).size().to_string())
    print("largest accepted distance:", df.distance.max())


if __name__ == "__main__":
    main()

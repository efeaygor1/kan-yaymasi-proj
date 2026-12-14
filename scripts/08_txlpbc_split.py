"""Leak-free train/val/test split of TXL-PBC, aligned with our BCCD split.

Why not the official TXL-PBC split: 160 TXL-PBC images are re-labelled BCCD images.
The official split puts 11 of OUR BCCD test images into TXL-PBC train and 13 of our BCCD
train images into TXL-PBC test. A model trained on one set and tested on the other would
then be tested on images it has already seen (data leakage) and its score would be inflated.

Rule used here:
  - an image that comes from BCCD goes to the SAME split it has in our BCCD split (script 04);
  - every other image (BCDD, PBC, Raabin-WBC origin) keeps its official TXL-PBC split.
The source of every image comes from the dataset's own metadata_file.xlsx.

Output: processed/txlpbc_yolo/{images,labels}/{train,val,test}, data.yaml,
        test_<source>.txt lists (to score the models on each source separately),
        outputs/tables/txlpbc_split.csv
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, RAW, TABLES  # noqa: E402

CLASSES = ["WBC", "RBC", "Platelets"]  # same ids as BCCD-YOLO (script 04)
src = RAW / "txlpbc" / "TXL-PBC"
bccd = PROCESSED / "bccd_yolo"
out = PROCESSED / "txlpbc_yolo"


def main():
    if not (bccd / "images").exists():
        sys.exit("run scripts/04_bccd_to_yolo.py first (the TXL-PBC split follows the BCCD split)")

    meta = pd.read_excel(src / "metadata_file.xlsx")
    official = {p.name: p.parent.name for p in (src / "images").rglob("*.png")}
    bccd_split = {p.stem: p.parent.name for p in (bccd / "images").rglob("*.jpg")}

    meta["official_split"] = meta["New_Image_Name"].map(official)
    from_bccd = meta["Source_Dataset"] == "BCCD"
    meta["split"] = meta["official_split"]
    meta.loc[from_bccd, "split"] = meta.loc[from_bccd, "Original_Image_Name"].str.replace(
        ".jpg", "", regex=False).map(bccd_split)
    if meta["split"].isna().any():
        sys.exit(f"{meta['split'].isna().sum()} images could not be assigned to a split")

    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
    for _, r in meta.iterrows():
        name = r["New_Image_Name"]
        stem = Path(name).stem
        shutil.copy2(src / "images" / r["official_split"] / name, out / "images" / r["split"] / name)
        shutil.copy2(src / "labels" / r["official_split"] / f"{stem}.txt", out / "labels" / r["split"] / f"{stem}.txt")

    # one image list per source for the test split (Ultralytics accepts a .txt list as a split)
    for source, grp in meta[meta["split"] == "test"].groupby("Source_Dataset"):
        lst = [(out / "images" / "test" / n).as_posix() for n in grp["New_Image_Name"]]
        (out / f"test_{source}.txt").write_text("\n".join(lst) + "\n")

    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))

    moved = (from_bccd & (meta["split"] != meta["official_split"])).sum()
    table = pd.crosstab(meta["Source_Dataset"], meta["split"], margins=True, margins_name="toplam")
    table = table[["train", "val", "test", "toplam"]]
    table.to_csv(TABLES / "txlpbc_split.csv")
    print(table.to_string())
    print(f"\nBCCD-origin images moved to match the BCCD split: {moved} of {from_bccd.sum()}")


if __name__ == "__main__":
    main()

"""H3 step 1: prepare the white-cell crops for training on Colab.

Sets (5 common classes, see src/wbc.py):
  raabin_train / raabin_val : Raabin 'Train' split into train / validation (85 / 15 %)
  raabin_testA              : Raabin's own test split (same microscopes as Train)
  raabin_testB              : Raabin 'Test-B' (other camera, only lymphocyte + neutrophil)
  pbc                       : PBC (Acevedo), another lab, another stain -> cross-dataset test

Leakage check: Raabin crops are cut from microscope photos and one photo can give several crops
(file name = <photo>_<k>.jpg). The validation split keeps all crops of one photo together
(group split). The official TestA shares 278 photos with Train; those test crops are flagged
(shared_photo) so the notebook also reports the score WITHOUT them.

Every crop is resized to 224 x 224 (the networks' input size) and saved as JPEG, which makes
training faster. Colour normalisation is NOT done here (the notebook does it on
the fly), only the colour targets are computed, from the TRAINING crops.

Outputs
  PROCESSED/wbc_224/...            resized crops + manifest.csv + colour_targets.npz
  PROCESSED/wbc_train.zip          only with --zip: train + validation crops, to upload to Google Drive
                                   (the test sets stay here, scripts/16 scores them locally)
  tables/wbc_split.csv             crops per set and class
  tables/wbc_manifest_sha256.txt   fingerprint of the Raabin split: the Colab notebook checks that
                                   the uploaded package belongs to this split
  figures/wbc_colour_norm.png      the same classes in each set, before / after normalisation
"""
import argparse
import hashlib
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, PROCESSED, RAW, SEED, TABLES  # noqa: E402
from src.datasets import list_images  # noqa: E402
from src.wbc import CLASSES, SIZE, colour_targets, normalise, read_rgb  # noqa: E402

OUT = PROCESSED / "wbc_224"
JPEG_QUALITY = 85  # the SAME for every set, so compression is not a train/test difference
N_TARGET = 500  # training crops used for the colour targets


def collect():
    rows = []
    for p in list_images("raabin"):
        part = p.relative_to(RAW / "raabin").parts[0]          # Train / TestA / TestB
        rows.append({"src": p, "dataset": "raabin", "part": part, "cls": p.parent.name.lower(),
                     "photo": p.stem.rsplit("_", 1)[0]})
    for p in list_images("pbc"):
        rows.append({"src": p, "dataset": "pbc", "part": "all", "cls": p.parent.name.lower(), "photo": p.stem})
    df = pd.DataFrame(rows)
    df = df[df.cls.isin(CLASSES)]
    # canonical order (Windows and Linux sort paths differently): the split must not depend on the OS
    df["name"] = [Path(p).name for p in df.src]
    df = df.sort_values(["dataset", "part", "cls", "name"]).reset_index(drop=True)   # PBC: drop erythroblast, ig, platelet
    df["label"] = df.cls.map(CLASSES.index)
    return df


def assign_sets(df):
    df["set"] = df.part.map({"TestA": "raabin_testA", "TestB": "raabin_testB", "all": "pbc"})
    tr = df.part == "Train"
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)   # 1/7 ~ 14 % validation
    _, val_idx = next(sgkf.split(df[tr], df[tr].label, groups=df[tr].photo))
    df.loc[tr, "set"] = "raabin_train"
    df.loc[df[tr].index[val_idx], "set"] = "raabin_val"
    train_photos = set(df[df.part == "Train"].photo)
    df["shared_photo"] = (df.set == "raabin_testA") & df.photo.isin(train_photos)
    df["file"] = [f"{s}/{c}/{Path(p).stem}.jpg" for s, c, p in zip(df.set, df.cls, df.src)]
    assert df.file.is_unique
    return df


def resize_one(args):
    src, dst = args
    dst.parent.mkdir(parents=True, exist_ok=True)
    im = cv2.resize(cv2.imread(str(src)), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])


def colour_figure(df, targets):
    rng = np.random.default_rng(SEED)
    rows = [("Raabin (eğitim, hedef renk)", "raabin_train", "none"),
            ("PBC – ham", "pbc", "none"), ("PBC – Reinhard", "pbc", "reinhard"),
            ("PBC – histogram eşleme", "pbc", "histmatch"),
            ("Raabin Test-B – ham", "raabin_testB", "none"),
            ("Raabin Test-B – Reinhard", "raabin_testB", "reinhard"),
            ("Raabin Test-B – histogram eşleme", "raabin_testB", "histmatch")]
    pick = {}
    for s in ("raabin_train", "pbc", "raabin_testB"):
        for c in CLASSES:
            files = df[(df.set == s) & (df.cls == c)].file.to_numpy()
            pick[s, c] = OUT / rng.choice(files) if len(files) else None
    fig, axes = plt.subplots(len(rows), len(CLASSES), figsize=(2.0 * len(CLASSES) + 3.0, 2.0 * len(rows) + 0.8))
    for r, (title, s, norm) in enumerate(rows):
        for c, cls in enumerate(CLASSES):
            ax = axes[r, c]
            ax.axis("off")
            if pick[s, cls] is not None:
                ax.imshow(normalise(read_rgb(pick[s, cls]), norm, targets))
            if r == 0:
                ax.set_title(cls, fontsize=11)
        axes[r, 0].text(-0.08, 0.5, title, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=10)
    fig.suptitle("Aynı hücre tipleri, farklı veri setleri: renk normalizasyonu öncesi ve sonrası\n"
                 "(normalizasyon yalnızca test görüntülerine, Raabin eğitim setinin renklerine doğru uygulanır)",
                 fontsize=11)
    fig.subplots_adjust(left=0.25, right=0.99, bottom=0.01, top=0.92, wspace=0.05, hspace=0.06)
    fig.savefig(FIGURES / "wbc_colour_norm.png", dpi=130)
    plt.close(fig)


def fingerprint(df):
    # Raabin rows only: PBC is used whole, it has no split to reproduce
    text = df[df.dataset == "raabin"][["file", "set", "label", "shared_photo"]].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", action="store_true", help="also pack the train/val crops into wbc_train.zip")
    args = ap.parse_args()
    df = assign_sets(collect())
    if OUT.exists():
        shutil.rmtree(OUT)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(resize_one, [(s, OUT / f) for s, f in zip(df.src, df.file)]))
    df.drop(columns=["src", "name"]).to_csv(OUT / "manifest.csv", index=False)
    (TABLES / "wbc_manifest_sha256.txt").write_text(fingerprint(df) + "\n")

    rng = np.random.default_rng(SEED)
    tr_files = df[df.set == "raabin_train"].file.to_numpy()
    targets = colour_targets([read_rgb(OUT / f) for f in rng.choice(tr_files, N_TARGET, replace=False)])
    np.savez(OUT / "colour_targets.npz", **targets)

    table = df.pivot_table(index="cls", columns="set", values="file", aggfunc="count", fill_value=0)
    table = table.reindex(index=CLASSES, columns=["raabin_train", "raabin_val", "raabin_testA", "raabin_testB", "pbc"],
                          fill_value=0)
    table.loc["toplam"] = table.sum()
    table["raabin_testA (paylaşılan foto hariç)"] = (
        df[(df.set == "raabin_testA") & ~df.shared_photo].groupby("cls").size().reindex(CLASSES).fillna(0).astype(int))
    table.loc["toplam", "raabin_testA (paylaşılan foto hariç)"] = int(((df.set == "raabin_testA") & ~df.shared_photo).sum())
    table.to_csv(TABLES / "wbc_split.csv")
    print(table)
    val_photos, tr_photos = set(df[df.set == "raabin_val"].photo), set(df[df.set == "raabin_train"].photo)
    print("train/val shared photos:", len(val_photos & tr_photos),
          "| TestA crops from Train photos:", int(df.shared_photo.sum()))

    colour_figure(df, targets)
    if args.zip:
        zip_path = PROCESSED / "wbc_train.zip"
        with zipfile.ZipFile(zip_path, "w") as z:      # JPEGs are already compressed: store only
            z.write(OUT / "manifest.csv", "manifest.csv")
            for f in df[df.set.isin(["raabin_train", "raabin_val"])].file:
                z.write(OUT / f, f)
        print(f"{zip_path}: {zip_path.stat().st_size / 2**20:.0f} MB")


if __name__ == "__main__":
    main()

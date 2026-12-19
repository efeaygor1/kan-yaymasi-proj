"""H3: cross-dataset test on the Turkish data set KU-Optofil PBC (the "ITU" set of the project proposal).

Yarikan et al., Scientific Data 2026, https://doi.org/10.1038/s41597-026-06761-y
Data: https://doi.org/10.5281/zenodo.17333317 (CC BY 4.0), RAW/ku_optofil/{dataset.zip unpacked, *.csv}
Koc University Hospital, Sysmex DI-60, May-Gruenwald-Giemsa stain. No model has seen it and nothing is tuned on it.

  - only the authors' patient-level TEST split (other patients than in their training part)
  - 5 shared classes; neutrophil = segmented + band (as in PBC). Precursors, blasts, reactive
    lymphocytes and platelets have no counterpart in Raabin and are left out.
  1. every H3 model x {no normalisation, Reinhard, histogram matching} on the whole photo
  2. the prototype (detector + RBC-scaled crop + Reinhard), up to 60 images per class

--prototype: only the model the prototype uses now (figure) and step 2; the table of step 1 is kept.

Output: tables/wbc_ku_optofil.csv, tables/wbc_ku_optofil_prototype.csv, figures/wbc_confusion_ku_optofil.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import wbc  # noqa: E402
from src.config import DATA_ROOT, FIGURES, PROCESSED, RAW, SEED, TABLES  # noqa: E402
from src.datasets import load_rgb  # noqa: E402
from src.pipeline import WBC_MODEL, SmearAnalyzer  # noqa: E402

ROOT = RAW / "ku_optofil"
TO_CLASS = {"segmented_neutrophil": "neutrophil", "band_neutrophil": "neutrophil", "lymphocyte": "lymphocyte",
            "monocyte": "monocyte", "eosinophil": "eosinophil", "basophil": "basophil"}
MODELS = ["efficientnet_b0", "densenet121", "efficientnet_b0_renkart", "densenet121_renkart", "efficientnet_b0_renkolcek"]
NAME = "KU-Optofil (Türkiye)"


def test_images():
    meta = pd.read_csv(ROOT / "metadata_with_patient_level_splits.csv")
    meta = meta[(meta.split == "test") & meta.cell_type.isin(list(TO_CLASS))]
    files = {(p.parent.name.lower().replace(" ", "_"), p.name): p for p in ROOT.rglob("*.jpg")}
    df = pd.DataFrame({"cls": meta.cell_type.map(TO_CLASS), "patient": meta.patient_id,
                       "file": [files.get((c, n)) for c, n in zip(meta.cell_type, meta.image_name)]})
    print(f"{len(df)} images, {df.patient.nunique()} patients, not on disk: {df.file.isna().sum()}")
    df = df.dropna(subset="file").reset_index(drop=True)
    df["label"] = df.cls.map(wbc.CLASSES.index)
    return df


def main(prototype_only=False):
    df = test_images()
    print(df.cls.value_counts().to_string(), flush=True)
    targets, dev = dict(np.load(PROCESSED / "wbc_224" / "colour_targets.npz")), torch.device("cpu")
    rows, best = [], {}
    for name in [WBC_MODEL] if prototype_only else MODELS:
        model = wbc.build_model(name.split("_ren")[0], pretrained=False)
        model.load_state_dict(torch.load(DATA_ROOT / "models" / "lokosit_h3" / f"{name}.pt", map_location=dev))
        score, probs = wbc.evaluate(model, "", df, targets, dev, batch=64, workers=4,
                                    test_sets={NAME: (lambda m: m.label >= 0, wbc.NORMS)})
        score.insert(0, "model", name)
        print(score.to_string(index=False), flush=True)
        rows.append(score)
        best[name] = (probs, score)
    if not prototype_only:
        pd.concat(rows).to_csv(TABLES / "wbc_ku_optofil.csv", index=False)
    probs, score = best[WBC_MODEL]
    wbc.confusion_figure(probs, score, [(NAME, n) for n in wbc.NORMS], f"{WBC_MODEL} (prototipteki model)",
                         FIGURES / "wbc_confusion_ku_optofil.png")

    system, out = SmearAnalyzer(load_rbc=False), []
    for r in pd.concat([g.sample(min(60, len(g)), random_state=SEED) for _, g in df.groupby("cls")]).itertuples():
        rgb = load_rgb(r.file)
        d = system.detect(rgb)
        xy = {c: d.loc[d.cls == c, ["x1", "y1", "x2", "y2"]].to_numpy() for c in ("WBC", "RBC")}
        p, _ = system.classify_wbc(rgb, xy["WBC"], xy["RBC"])
        k = (xy["WBC"][:, 2:] - xy["WBC"][:, :2]).prod(1).argmax() if len(p) else None
        out.append({"image": Path(r.file).name, "cls": r.cls, "pred": wbc.CLASSES[p[k].argmax()] if len(p) else "not found"})
    out = pd.DataFrame(out)
    out.to_csv(TABLES / "wbc_ku_optofil_prototype.csv", index=False)
    print(f"prototype: {100 * (out.pred == out.cls).mean():.1f} % of {len(out)}")
    print(pd.crosstab(out.cls, out.pred).to_string())


if __name__ == "__main__":
    main("--prototype" in sys.argv)

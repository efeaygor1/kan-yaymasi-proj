"""H5 step 3: measure the full system (detector -> classifiers -> report) on whole images, on the CPU.

  1. warning limits : chosen on Chula VALIDATION images (fold 1), using the labels of their cells:
                      abnormal_pct = threshold that best separates "more than half of the labelled cells
                      abnormal" from the rest (Youden J, like the quality thresholds); diameter_cv = 95th
                      percentile of the images in which at most half of the cells are abnormal
  2. warning test   : sensitivity / specificity of abnormal_pct on the Chula TEST images (fold 0)
  3. healthy cells  : PBC (donors without disease) and Raabin (mostly normal blood): share of cells that
                      the RBC classifier calls abnormal although it should call almost none so
  4. WBC subtype    : detector box + crop + Reinhard + CNN on 50 PBC test images (labels: scripts/19) and
                      on Raabin TestA (up to 60 per class, no photo shared with training)
  5. time per image : goal < 5 s on a laptop CPU

Outputs: tables/pipeline_alert_limits.json, pipeline_images.csv, pipeline_summary.csv, pipeline_wbc.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, RAW, SEED, TABLES  # noqa: E402
from src.datasets import CHULA_CLASSES, crop_label, list_images, load_rgb, raabin_subset  # noqa: E402
from src.pipeline import SmearAnalyzer  # noqa: E402
from src.report import MIN_CELLS, rbc_summary  # noqa: E402
from src.wbc import CLASSES  # noqa: E402

TXL = PROCESSED / "txlpbc_yolo"
N_PER_CLASS = 60


def image_sets():
    sets = {}
    for src in ("PBC", "Raabin-WBC", "BCCD", "BCDD"):
        sets["test", src] = [Path(f) for f in (TXL / f"test_{src}.txt").read_text().split("\n") if f.strip()]
    sets["test", "BCCD (özgün)"] = sorted((PROCESSED / "bccd_yolo" / "images" / "test").iterdir())
    split = pd.read_csv(TABLES / "chula_split.csv")
    for part, fold in (("val", 1), ("test", 0)):
        sets[part, "Chula"] = [RAW / "chula" / "Dataset" / f"{s}.jpg" for s in split[split.fold == fold].image]
    return sets


def raabin_test_images():
    """Raabin TestA crops (whole files, so the detector has to find the cell first)."""
    man = pd.read_csv(PROCESSED / "wbc_224" / "manifest.csv")
    man = man[(man.set == "raabin_testA") & ~man.shared_photo]
    names = {(crop_label(p), p.stem): p for p in list_images("raabin") if raabin_subset(p) == "TestA"}
    pick = pd.concat([g.sample(min(N_PER_CLASS, len(g)), random_state=SEED) for _, g in man.groupby("cls")])
    return [(names[r.cls, Path(r.file).stem], r.cls) for r in pick.itertuples()]


def true_abnormal_pct(name):
    """Share of the labelled cells of a Chula image that are neither Normal nor Uncategorised."""
    lines = (RAW / "chula" / "Label" / f"{Path(name).stem}.txt").read_text().split("\n")
    cls = [CHULA_CLASSES[int(s.split()[2])] for s in lines if len(s.split()) >= 3]
    return 100 * np.mean([c not in ("Normal", "Uncategorised") for c in cls])


def biggest_wbc(r):
    """(class, reported class, prob) of the largest WBC box = the cell the photo was taken for."""
    w = r["wbc"]
    if not len(w):
        return None, None, None
    k = int(((w.x2 - w.x1) * (w.y2 - w.y1)).argmax())
    return CLASSES[int(r["wbc_prob"][k].argmax())], w.subtype.iloc[k], round(float(w.prob.iloc[k]), 3)


def main():
    system = SmearAnalyzer()
    rows, wbc_rows = [], []
    warm = load_rgb(list_images("bccd")[0])
    system.analyze(warm)                                   # first call is slower (library start-up)
    for (part, src), paths in image_sets().items():
        for p in tqdm(paths, desc=f"{part} {src}", mininterval=30):
            rgb = load_rgb(p)
            r = system.analyze(rgb)
            s = rbc_summary(r["rbc"])
            row = {"part": part, "source": src, "image": p.name, "reliable": r["quality"]["reliable"], **r["counts"],
                   "measured": s["measured"], **{f"t_{k}": round(v, 3) for k, v in r["times"].items()}}
            if s["measured"]:
                ab = s["classes"].drop(["Normal", "Uncategorised"], errors="ignore").sum()
                row |= {"diameter_cv": s["diameter_cv"], "abnormal_pct": 100 * ab / s["measured"],
                        "normal_pct": 100 * s["classes"].get("Normal", 0) / s["measured"]}
            rows.append(row)
            pred, reported, prob = biggest_wbc(r)
            wbc_rows.append({"image": p.name, "pred": pred, "reported": reported, "prob": prob})
    df = pd.DataFrame(rows)

    # 1-2: warning limits on Chula validation, then tested on Chula test
    chula = df[(df.source == "Chula") & df.reliable & (df.measured >= MIN_CELLS)].copy()
    chula["truth"] = chula.image.map(true_abnormal_pct) > 50
    val, test = chula[chula.part == "val"], chula[chula.part == "test"]
    fpr, tpr, thr = roc_curve(val.truth, val.abnormal_pct)
    limits = {"diameter_cv": round(float(np.percentile(val[~val.truth].diameter_cv, 95)), 1),
              "abnormal_pct": round(float(thr[np.argmax(tpr - fpr)]), 1)}
    (TABLES / "pipeline_alert_limits.json").write_text(json.dumps(limits, indent=1))
    alarm = test.abnormal_pct > limits["abnormal_pct"]
    print(f"limits {limits} (validation: {val.truth.sum()} abnormal, {(~val.truth).sum()} other images)")
    print(f"test: sensitivity {100 * alarm[test.truth].mean():.0f} % of {test.truth.sum()}, "
          f"specificity {100 * (~alarm)[~test.truth].mean():.0f} % of {(~test.truth).sum()}")

    # 3 and 5: per data set
    df.round(2).to_csv(TABLES / "pipeline_images.csv", index=False)
    t = df[df.part == "test"].assign(ab_cells=lambda d: d.abnormal_pct * d.measured)
    out = t.groupby("source").agg(images=("image", "size"), quality_ok_pct=("reliable", lambda v: 100 * v.mean()),
                                  measured_median=("measured", "median"), time_median=("t_total", "median"),
                                  time_max=("t_total", "max"), measured=("measured", "sum"), ab=("ab_cells", "sum"))
    out["cells_called_abnormal_pct"] = out.pop("ab") / out.pop("measured")
    out = out.round(2)
    out.to_csv(TABLES / "pipeline_summary.csv")
    print(out.to_string())
    print(t[[c for c in t if c.startswith("t_")]].max().to_string())

    # 4: WBC subtype, detector + classifier together. A cell that was not found counts as an error.
    lab = pd.read_csv(TABLES / "pipeline_wbc_labels.csv")
    lab = lab[~lab.in_wbc_train][["image", "source", "cls"]].merge(pd.DataFrame(wbc_rows), on="image", how="left")
    raabin = []
    for p, cls in tqdm(raabin_test_images(), desc="Raabin TestA", mininterval=30):
        raabin.append([p.name, "Raabin TestA", cls, *biggest_wbc(system.analyze(load_rgb(p)))])
    lab = pd.concat([lab, pd.DataFrame(raabin, columns=lab.columns)], ignore_index=True)
    lab.to_csv(TABLES / "pipeline_wbc.csv", index=False)
    for src, g in lab.groupby("source"):
        sure = g.reported.notna() & (g.reported != "uncertain")
        print(f"WBC subtype, {src}: {100 * (g.pred == g.cls).mean():.1f} % of {len(g)} images "
              f"(reported with prob >= 0.6: {sure.sum()}, correct {100 * (g.pred == g.cls)[sure].mean():.1f} %)")
        print(pd.crosstab(g.cls, g.pred.fillna("not found")).to_string())

if __name__ == "__main__":
    main()

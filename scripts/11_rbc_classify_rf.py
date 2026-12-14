"""H4 step 2: classify RBC morphology from classical measurements with a Random Forest.

Input : tables/rbc_cells_labelled.csv  (made by 10_rbc_segmentation.py)
Split : by IMAGE, not by cell (cells of one image share stain/light -> leakage otherwise).
        StratifiedGroupKFold, 5 folds. Fold 0 = fixed test set (also used later by the CNN,
        so the methods are compared on the same cells). All 5 folds -> mean +- std.
No hyper-parameter tuning: default-like settings, so the test set is never used to choose anything.
Cells touching the image border are left out (their shape is cut).

Outputs
  tables/chula_split.csv           image -> fold (shared with the CNN step)
  tables/rbc_rf_results.csv        macro F1 / accuracy: fixed test fold + 5-fold mean/std
  tables/rbc_rf_per_class.csv      precision / recall / F1 per class on the test fold
  figures/rbc_rf_confusion.png     row-normalised confusion matrix (test fold)
  figures/rbc_rf_importance.png    permutation importance (test fold)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, SEED, TABLES  # noqa: E402

FEATURES = ["area", "eq_diameter", "rel_area",                     # size
            "circularity", "eccentricity", "solidity",             # shape
            "pallor_ratio", "L_rel", "L_std", "center_contrast"]   # colour / pallor
FEATURE_TR = {"area": "alan", "eq_diameter": "eşdeğer çap", "rel_area": "göreli alan",
              "circularity": "dairesellik", "eccentricity": "eksantriklik", "solidity": "doluluk (solidity)",
              "pallor_ratio": "merkezî solukluk oranı", "L_rel": "göreli parlaklık (L*)",
              "L_std": "parlaklık sapması (doku)", "center_contrast": "merkez-kenar kontrastı"}
N_FOLDS = 5
TEST_FOLD = 0


def make_model():
    # class_weight: rare classes (Teardrop ~300 cells) count as much as Normal (~6000)
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=SEED)


def assign_folds(df):
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold = np.zeros(len(df), int)
    for k, (_, te) in enumerate(sgkf.split(df, df["class"], groups=df["image"])):
        fold[te] = k
    return fold


def run(df, tag):
    """Fixed test fold + 5-fold CV for one version of the data. Returns (summary row, test preds, model)."""
    X, y = df[FEATURES].values, df["class"].values
    scores = []
    for k in range(N_FOLDS):
        tr, te = df.fold != k, df.fold == k
        m = make_model().fit(X[tr], y[tr])
        p = m.predict(X[te])
        scores.append((f1_score(y[te], p, average="macro"), accuracy_score(y[te], p)))
        if k == TEST_FOLD:
            test_model, test_pred = m, p
    s = np.array(scores)
    row = {"data": tag, "n_cells": len(df), "n_classes": df["class"].nunique(),
           "test_macro_F1": round(100 * s[TEST_FOLD, 0], 1), "test_accuracy": round(100 * s[TEST_FOLD, 1], 1),
           "cv_macro_F1_mean": round(100 * s[:, 0].mean(), 1), "cv_macro_F1_std": round(100 * s[:, 0].std(), 1)}
    return row, test_pred, test_model


def main():
    df = pd.read_csv(TABLES / "rbc_cells_labelled.csv")
    n_all = len(df)
    df = df[~df.border].reset_index(drop=True)
    print(f"cells: {n_all}, after removing border cells: {len(df)}")
    df["fold"] = assign_folds(df)
    df[["image", "fold"]].drop_duplicates().sort_values("image").to_csv(TABLES / "chula_split.csv", index=False)

    # main experiment: all classes as labelled in Chula
    row_all, pred, model = run(df, "tüm sınıflar")
    # variant: without 'Uncategorised' (a left-over class with no single morphology)
    df_nu = df[df["class"] != "Uncategorised"].reset_index(drop=True)
    row_nu, _, _ = run(df_nu, "Uncategorised hariç")
    res = pd.DataFrame([row_all, row_nu])
    res.to_csv(TABLES / "rbc_rf_results.csv", index=False)
    print(res.to_string(index=False))

    te = df[df.fold == TEST_FOLD]
    rep = pd.DataFrame(classification_report(te["class"], pred, output_dict=True, zero_division=0)).T
    rep = rep.drop(index=["accuracy", "macro avg", "weighted avg"])
    rep = rep.assign(precision=(100 * rep.precision).round(1), recall=(100 * rep.recall).round(1),
                     f1=(100 * rep["f1-score"]).round(1), n=rep.support.astype(int))[["n", "precision", "recall", "f1"]]
    rep = rep.sort_values("n", ascending=False)
    rep.to_csv(TABLES / "rbc_rf_per_class.csv")
    print(f"\ntest fold: {te.image.nunique()} images, {len(te)} cells\n", rep.to_string())

    # confusion matrix (rows = true class, normalised -> each row shows where that class went)
    classes = list(rep.index)
    fig, ax = plt.subplots(figsize=(9.5, 8))
    ConfusionMatrixDisplay.from_predictions(te["class"], pred, labels=classes, normalize="true",
                                            values_format=".2f", cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Random Forest – Chula-RBC-12 test kümesi (makro F1 = {row_all['test_macro_F1']}%)")
    ax.set_xlabel("tahmin"); ax.set_ylabel("gerçek")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout(); fig.savefig(FIGURES / "rbc_rf_confusion.png", dpi=150); plt.close(fig)

    # permutation importance: shuffle one feature on the test fold, measure the macro-F1 drop
    pi = permutation_importance(model, te[FEATURES].values, te["class"].values, scoring="f1_macro",
                                n_repeats=5, random_state=SEED, n_jobs=-1)
    imp = pd.Series(100 * pi.importances_mean, index=[FEATURE_TR[f] for f in FEATURES]).sort_values()
    imp.round(2).to_csv(TABLES / "rbc_rf_importance.csv", header=["macro_F1_drop_pct"])
    fig, ax = plt.subplots(figsize=(7, 4))
    imp.plot.barh(ax=ax, color="#4a7ab5")
    ax.set_xlabel("özellik karıştırılınca makro F1 düşüşü (puan)")
    ax.set_title("Hangi ölçüm kararda ne kadar etkili? (permütasyon önemi)")
    fig.tight_layout(); fig.savefig(FIGURES / "rbc_rf_importance.png", dpi=150); plt.close(fig)
    print("\nimportance (macro-F1 drop, pt):\n", imp.sort_values(ascending=False).round(2).to_string())


if __name__ == "__main__":
    main()

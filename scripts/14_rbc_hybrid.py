"""H4 step 3c: compare classical (RF), CNN and hybrid on the SAME test cells.

Hybrid = late fusion: p = w * p_CNN + (1 - w) * p_RF  (average of class probabilities).
 - RF here is trained on the same folds as the CNN (2,3,4), so the comparison is fair.
 - w is chosen on the validation fold (1); the test fold (0) is only reported.
Why late fusion: simple, explainable (the RF part still has its feature importances),
and it shows directly whether the two models make different mistakes.

Outputs
  tables/rbc_h4_compare.csv          macro F1 / accuracy of RF, CNN, hybrid on the test fold
  tables/rbc_h4_per_class.csv        F1 per class for the three methods
  figures/rbc_hybrid_confusion.png   confusion matrix of the hybrid
  figures/rbc_fusion_weight.png      val macro F1 as a function of w
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import FIGURES, TABLES  # noqa: E402
from src.datasets import CHULA_CLASSES  # noqa: E402

rf_mod = __import__("11_rbc_classify_rf")
TRAIN_FOLDS, VAL_FOLD, TEST_FOLD = (2, 3, 4), 1, 0


def main():
    df = pd.read_csv(TABLES / "rbc_cells_labelled.csv")
    df = df[~df.border].reset_index(drop=True)          # same rows / order as the crops
    df["fold"] = df.image.map(pd.read_csv(TABLES / "chula_split.csv").set_index("image")["fold"])
    cnn = np.load(TABLES / "rbc_cnn_probs.npz")
    n_cls = cnn["test_prob"].shape[1]

    tr = df.fold.isin(TRAIN_FOLDS)
    rf = rf_mod.make_model().fit(df.loc[tr, rf_mod.FEATURES].values, df.loc[tr, "label"].values)

    def rf_prob(rows):
        p = np.zeros((len(rows), n_cls))
        p[:, rf.classes_] = rf.predict_proba(df.loc[rows, rf_mod.FEATURES].values)
        return p

    y_val, y_te = df.label.values[cnn["val_row"]], df.label.values[cnn["test_row"]]
    rf_val, rf_te = rf_prob(cnn["val_row"]), rf_prob(cnn["test_row"])
    cnn_val, cnn_te = cnn["val_prob"], cnn["test_prob"]

    ws = np.round(np.arange(0, 1.01, 0.05), 2)
    val_f1 = [f1_score(y_val, (w * cnn_val + (1 - w) * rf_val).argmax(1), average="macro") for w in ws]
    w_best = float(ws[int(np.argmax(val_f1))])
    hyb_te = w_best * cnn_te + (1 - w_best) * rf_te

    preds = {"Klasik ölçümler + RF": rf_te.argmax(1), "CNN (ResNet-18)": cnn_te.argmax(1),
             f"Hibrit (w={w_best})": hyb_te.argmax(1)}
    comp = pd.DataFrame([{"yöntem": k, "test_macro_F1": round(100 * f1_score(y_te, p, average="macro"), 1),
                          "test_accuracy": round(100 * accuracy_score(y_te, p), 1)} for k, p in preds.items()])
    comp.to_csv(TABLES / "rbc_h4_compare.csv", index=False)
    print(f"fusion weight w (chosen on val fold) = {w_best}\n")
    print(comp.to_string(index=False))

    labels = sorted(set(y_te))
    per = pd.DataFrame({k: 100 * f1_score(y_te, p, labels=labels, average=None) for k, p in preds.items()},
                       index=[CHULA_CLASSES[c] for c in labels]).round(1)
    per.insert(0, "n", [int((y_te == c).sum()) for c in labels])
    per = per.sort_values("n", ascending=False)
    per.to_csv(TABLES / "rbc_h4_per_class.csv")
    print("\nF1 per class (test):\n", per.to_string())

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(ws, 100 * np.array(val_f1), marker="o")
    ax.axvline(w_best, color="red", ls="--")
    ax.set_xlabel("w  (0 = yalnız RF, 1 = yalnız CNN)"); ax.set_ylabel("doğrulama makro F1 (%)")
    ax.set_title("Hibrit ağırlığının seçimi (doğrulama kümesi)")
    fig.tight_layout(); fig.savefig(FIGURES / "rbc_fusion_weight.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 8))
    ConfusionMatrixDisplay.from_predictions([CHULA_CLASSES[c] for c in y_te], [CHULA_CLASSES[c] for c in hyb_te.argmax(1)],
                                            labels=list(per.index), normalize="true", values_format=".2f",
                                            cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Hibrit (RF + CNN) – test kümesi (makro F1 = {comp.iloc[2].test_macro_F1}%)")
    ax.set_xlabel("tahmin"); ax.set_ylabel("gerçek")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout(); fig.savefig(FIGURES / "rbc_hybrid_confusion.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()

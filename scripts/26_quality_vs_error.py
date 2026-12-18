"""Does the quality warning point at images where the system really does worse?

The thresholds (scripts/03) were learned from sharp originals vs artificially blurred / darkened /
washed-out copies. Here they are checked against the real outcome: the per-image RBC count error
of the detector on the TXL-PBC test split (from scripts/24), split by TXL-PBC source and by
warning. Thresholds are NOT changed here (that would be tuning on the test split).

Also tried (TXL-PBC: 4 microscopes/cameras): a contrast-normalised focus score, Laplacian
variance / grey-level variance. It made things worse (false alarms on the held-out half 1.3 -> 21.3 %),
because Raabin's camera images really contain less fine detail, not just less contrast.

Input : tables/rbc_count_classical_per_image.csv (scripts/24), tables/quality_thresholds.csv
Output: tables/quality_vs_count_error.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, TABLES  # noqa: E402
from src.datasets import load_rgb  # noqa: E402
from src.quality import brightness, focus_score  # noqa: E402

TEST = PROCESSED / "txlpbc_yolo" / "images" / "test"


def main():
    thr = pd.read_csv(TABLES / "quality_thresholds.csv", index_col="score")["threshold"]
    per = pd.read_csv(TABLES / "rbc_count_classical_per_image.csv")
    per["focus"] = [focus_score(load_rgb(TEST / n)) for n in per.image]
    per["bright"] = [brightness(load_rgb(TEST / n)) for n in per.image]
    per["count_error_%"] = 100 * (per.yolo - per.true).abs() / per.true
    per["warning"] = "yok"
    per.loc[per.focus < thr["focus (Laplacian var.)"], "warning"] = "bulanık"
    per.loc[per.bright > thr["brightness high (L)"], "warning"] = "çok parlak"
    per.loc[per.bright < thr["brightness low (L)"], "warning"] = "çok karanlık"
    out = (per.groupby(["source", "warning"])["count_error_%"]
           .agg(images="size", mean_error_pct="mean", median_error_pct="median").round(1).reset_index())
    out.to_csv(TABLES / "quality_vs_count_error.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

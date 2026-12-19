"""H4 check: does the RBC network recognise elliptocytes by SHAPE or by the pale images they come from?

All labelled elliptocytes of Chula-RBC-12 come from 32 over-bright images that contain no other labelled
class. A network could learn "pale cell = elliptocyte" and still score well on the test fold. So the
stain strength of the test cells is changed and everything else is kept:

  1. elliptocytes stained as strongly as the other cells  -> recall should stay high
  2. all other cells made as pale as the elliptocytes      -> few should turn into "Elliptocyte"

Stain strength = mean optical density -log(value) of the cell; multiplying the density by k is value ** k.

Output: tables/rbc_elliptocyte_check.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision.models import resnet18

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, TABLES  # noqa: E402
from src.datasets import CHULA_CLASSES  # noqa: E402
from src.pipeline import MODELS, patches_to_input  # noqa: E402

ELL = CHULA_CLASSES.index("Elliptocyte")


def density(x):
    """Mean optical density of every cell (pixels outside the cell are exactly 1)."""
    d, cell = -torch.log(x.clamp(min=1 / 255)), x < 1
    return (d * cell).sum((1, 2)) / cell.sum((1, 2)).clamp(min=1)


@torch.no_grad()
def classify(net, x):
    return torch.cat([net(patches_to_input(x[i:i + 256])).argmax(1) for i in range(0, len(x), 256)]).numpy()


def main():
    df = pd.read_csv(TABLES / "rbc_system_cells.csv")
    test = (df.fold == 0).to_numpy()
    x = torch.from_numpy(np.load(PROCESSED / "chula_system.npz")["x"][test]).float() / 255
    ell = df.label.to_numpy()[test] == ELL
    net = resnet18()
    net.fc = nn.Linear(net.fc.in_features, len(CHULA_CLASSES))
    net.load_state_dict(torch.load(MODELS / "rbc_system_resnet18.pt", map_location="cpu"))
    net.eval()

    d = density(x)
    strong, pale = d[~ell].median(), d[ell].median()
    print(f"median density: elliptocytes {pale:.3f}, other cells {strong:.3f}")
    as_is = classify(net, x)
    swapped = classify(net, torch.where(torch.from_numpy(ell)[:, None, None], x ** (strong / d)[:, None, None],
                                        x ** (pale / d)[:, None, None]))
    rows = [{"cells": name, "n": int(m.sum()), "called_elliptocyte_%": round(100 * (as_is[m] == ELL).mean(), 1),
             "after_stain_swap_%": round(100 * (swapped[m] == ELL).mean(), 1)}
            for name, m in (("Elliptocyte", ell), ("other classes", ~ell),
                            ("Ovalocyte only", df.label.to_numpy()[test] == CHULA_CLASSES.index("Ovalocyte")))]
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "rbc_elliptocyte_check.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

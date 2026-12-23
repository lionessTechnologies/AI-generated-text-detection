"""Length only: the baseline that reads nothing of a text but its length.

The rule of the paper reads no label: it calls AI the longer half of the texts of a test set. The length of a text is
taken in steps of 50 bytes, step = 50 floor(n_bytes / 50), and the cut is the step that splits the texts of the set
most nearly in half: of the distinct steps c, the one whose share of texts with a step of at least c is nearest to one
half (the smaller of equal ones). A text is AI when its step is at least the cut, and the step itself is its score for
AUROC and TPR. In the paper the cut is 1,200 bytes in test set (a) (Dataset-macro Balanced ACC 50.00%) and 1,150 bytes
in test set (b) (45.59%, and 51.21% over all its texts at once, the value that this file prints).

Why it is in the tables: in a set that holds as many Human as AI texts at every length, as test set (a) and the
training set do, no rule on the length alone can do better than chance, and this rule gives exactly 50% accuracy.

    python length_only.py --texts TEST_TEXTS.csv [--subset in_a]

The table needs the column n_bytes, and label (1 = AI, 0 = Human) for the accuracy that is printed. The option
--subset names a 0/1 column that selects the texts (in_a: test set (a)), all the rows otherwise.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

STEP_BYTES = 50


def step(n_bytes) -> np.ndarray:
    """The length of every text in steps of 50 bytes: 50 floor(n_bytes / 50)."""
    return np.floor(np.asarray(n_bytes, dtype=float) / STEP_BYTES) * STEP_BYTES


def half_cut(steps) -> float:
    """The step that splits these texts most nearly in half: of the distinct steps c, the one whose share of texts
    with a step of at least c is nearest to 0.5 (the first, that is the smaller, of equal ones)."""
    s = np.sort(np.asarray(steps, dtype=float))
    cuts = np.unique(s)
    share = 1.0 - np.searchsorted(s, cuts, side="left") / len(s)
    return float(cuts[int(np.argmin(np.abs(share - 0.5)))])


def median_cut(n_bytes) -> tuple:
    """(the score of every text, its prediction 1 AI / 0 Human): the 50-byte step and whether it is at least the cut
    of these texts."""
    t = step(n_bytes)
    return t, (t >= half_cut(t)).astype(int)


def main() -> int:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--texts", required=True, help="a table with n_bytes and label")
    ap.add_argument("--subset", default="", help="a 0/1 column of the table that selects the texts (in_a)")
    args = ap.parse_args()
    table = pd.read_csv(args.texts)
    if args.subset:
        table = table[table[args.subset] == 1]
    score, pred = median_cut(table["n_bytes"])
    y = table["label"].to_numpy()
    fpr, fnr = 100 * np.mean(pred[y == 0] == 1), 100 * np.mean(pred[y == 1] == 0)
    print(f"{len(table):,} texts: AI when the length is at least {score[pred == 1].min():,.0f} bytes "
          f"(step of 50 bytes), {100 * pred.mean():.2f}% called AI, accuracy {100 * np.mean(pred == y):.2f}%, "
          f"balanced accuracy {100 - (fpr + fnr) / 2:.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())

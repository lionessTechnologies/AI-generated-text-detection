"""The validation score S and the choice of the language model of every method (Section III of the paper).

Every method that reads a language model runs the candidate with the highest validation score

    S = (TPR@FPR=1% + TPR@FPR=5% + balanced accuracy) / 3              (in %)

on its own validation texts, never on a test text:
  our method              the training texts not drawn, at its W and K (ours.validation): the mean of 10 draws, where
                          the texts that the combined IRC automaton calls rank above all others
  Fast-DetectGPT,         TPR on the scores of all the training texts (zero_shot_pair.py), and the balanced accuracy is
  Binoculars              the validation accuracy of their scan of W and K at the chosen cell (on a balanced set)
  fine-tuned classifiers  the 14,654 validation texts of the fine-tuning: the score logit(AI) - logit(Human), the
                          balanced accuracy at 0

TPR@FPR=f: the threshold is the (floor(f n_H) + 1)-th highest score of the n_H Human texts, and an AI text counts when
its score is above it. The balanced accuracy is 100 - (FPR + FNR) / 2.

The choice: per method, the language model of the row with the highest S (the first of equal ones). The fine-tuned
classifiers form one column of candidates (Fig. 4 of the paper): the column picks its highest row, Falcon-7B with
LoRA (the LoRA classifier), and GPTTrace, the Ettin encoders of the column, picks the highest of its own rows.

    python select_llm.py --validation VALIDATION_S.csv

The CSV has one row per method and candidate language model, with the columns method, language_model, tpr1, tpr5,
balanced_acc and S (in %). S is checked against the three measures. The picks of the paper: our method Ettin-150M,
Fast-DetectGPT Falcon-7B, Binoculars Ettin-150M, GPTTrace Ettin-1B, the LoRA classifier Falcon-7B.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

FINE_TUNED = "fine-tuned classifier"     # the column of Fig. 4 whose Ettin rows are GPTTrace
GPTTRACE = "GPTTrace"


def tpr_at(score, is_ai, fpr: float) -> float:
    """TPR at a fixed FPR, in %: the threshold is the (floor(fpr n_H) + 1)-th highest score of the n_H Human texts, and
    an AI text counts when its score is strictly above it. NaN when a label has fewer than 20 texts."""
    s, y = np.asarray(score, dtype=float), np.asarray(is_ai).astype(int)
    h = np.sort(s[y == 0])[::-1]
    a = s[y == 1]
    if len(h) < 20 or len(a) < 20:
        return float("nan")
    k = int(np.floor(fpr * len(h)))
    thr = h[k] if k < len(h) else -np.inf
    return 100.0 * float(np.mean(a > thr))


def score_S(tpr1: float, tpr5: float, balanced_acc: float) -> float:
    """S = (TPR@FPR=1% + TPR@FPR=5% + balanced accuracy) / 3, every value in %."""
    return (tpr1 + tpr5 + balanced_acc) / 3.0


def measures(score, is_ai, pred, called=None) -> dict:
    """The validation measures of a decision rule, in %: accuracy, FPR, FNR, balanced accuracy, TPR@FPR=1% and 5%.
    In ``pred``, 1 is AI and 0 is Human, and ``called`` marks the texts called AI before the score (the combined IRC
    automaton), which rank above all the other texts for the TPR, each group in the order of the score."""
    s, y = np.asarray(score, dtype=float), np.asarray(is_ai).astype(int)
    p = np.asarray(pred).astype(bool)
    if called is not None:
        called = np.asarray(called, dtype=bool)
        lo, hi = float(np.nanmin(s)), float(np.nanmax(s))
        s, p = np.where(called, s + (hi - lo + 1.0), s), called | p
    fpr, fnr = 100.0 * float(p[y == 0].mean()), 100.0 * float((~p[y == 1]).mean())
    return {"accuracy": 100.0 * float(np.mean(p == (y == 1))), "fpr": fpr, "fnr": fnr,
            "balanced_accuracy": 100 - (fpr + fnr) / 2, "tpr1": tpr_at(s, y, 0.01), "tpr5": tpr_at(s, y, 0.05)}


def choose(table) -> dict:
    """{method: the row (a dict) with the highest S among the rows of that method, the first of equal ones}. When a
    method named 'fine-tuned classifier' holds Ettin rows and GPTTrace has no rows of its own, GPTTrace is added: the
    Ettin row of that column with the highest S."""
    import pandas as pd

    t = pd.DataFrame(table).reset_index(drop=True)
    out = {}
    for method in dict.fromkeys(t["method"]):
        rows = t[t["method"] == method]
        out[method] = rows.loc[rows["S"].astype(float).idxmax()].to_dict()
    if not any(str(m).lower().startswith(GPTTRACE.lower()) for m in out):
        ft = t[(t["method"].str.lower() == FINE_TUNED) & t["language_model"].str.lower().str.startswith("ettin")]
        if len(ft):
            out[GPTTRACE] = ft.loc[ft["S"].astype(float).idxmax()].to_dict()
    return out


def main(argv=None) -> int:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--validation", required=True, help="a CSV: method, language_model, tpr1, tpr5, balanced_acc, S")
    args = ap.parse_args(argv)
    t = pd.read_csv(args.validation)
    missing = [c for c in ("method", "language_model", "tpr1", "tpr5", "balanced_acc", "S") if c not in t.columns]
    if missing:
        print(f"the columns {missing} are missing")
        return 2
    again = [score_S(a, b, c) for a, b, c in zip(t["tpr1"], t["tpr5"], t["balanced_acc"])]
    bad = t[np.abs(np.asarray(again) - t["S"].to_numpy(dtype=float)) > 1e-6]
    picks = choose(t)
    print(f"{'method':<28}{'language model':<20}{'S':>8}{'TPR@1%':>9}{'TPR@5%':>9}{'bal. ACC':>10}   candidates")
    for method, r in picks.items():
        n = int((t["method"] == method).sum()) if method in set(t["method"]) else \
            int(((t["method"].str.lower() == FINE_TUNED) & t["language_model"].str.lower().str.startswith("ettin")).sum())
        print(f"{method:<28}{r['language_model']:<20}{r['S']:>8.2f}{r['tpr1']:>9.2f}{r['tpr5']:>9.2f}"
              f"{r['balanced_acc']:>10.2f}   {n}")
    if len(bad):
        print(f"S differs from (TPR@1% + TPR@5% + balanced accuracy) / 3 in {len(bad)} rows:")
        print(bad[["method", "language_model", "S"]].to_string(index=False))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

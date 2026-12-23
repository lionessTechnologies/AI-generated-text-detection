"""Our method: the combined IRC automaton, then the calibrated pair of the compression ratio of H_adj and T*.

The values of a text come from one forward pass of the language model (ours_features.py, with Ettin-150M in float32 in
the paper): its size B = n_bytes, the adjusted code length H_adj, T* and the measures that the automaton reads (H(1),
H(a*), a*, EOF(a*), T* and the gain of T*). With x = 8 B bits:

    cr = 100 H_adj / x                     the compression ratio, in percent
    L  = ln x

Training (Section IV-B of the paper), on the training set only (the 244,062 MAGE texts matched by length, in the
order of their stored values: the draws are by position, so the order of the rows is part of the model):

  1. The combined IRC automaton (irc_pre_classification/combined_irc.py) is fitted on all the training texts, without
     labels. A text is called AI when either node of its branch calls it (both IRC stages).
  2. 10 refits. Refit r draws its CR sample, K Human and K AI texts from every W-byte window (n_bytes // W) of the
     training set, and, outside it, its T* sample, as many from the texts left (both draws with the generator of seed
     42 + 7919 (r + 1)). The texts that the automaton calls are taken out of both samples.
  3. Calibration against the length, per refit: a least-squares parabola of cr in L on what is left of the CR sample,
     and of T* in L on what is left of the T* sample (both labels together, and no label is read). The calibrated pair
     of a text is u = cr - curve_cr(L), w = T* - curve_T(L).
  4. The classifier, per refit: (u, w) standardized on the texts of both samples, then logistic regression with an L2
     penalty (C = 1, the intercept not penalized) on the terms of degree 2 (z1, z2, z1^2, z1 z2, z2^2). The decision
     value is d = b + weights . terms, and d > 0 means AI. No threshold is tuned.

Decision: a text is AI when the automaton calls it or, for the other texts, when d > 0. Every reported measure is the
mean over the 10 refits.

The window W and K (Section IV-B, Fig. 6(a)): scan() scores every window from 2,000 down to 50 bytes in steps of 25
(no window, W = 0, is never a candidate) and, for each window, 12 values of K on a logarithmic grid from 10 to a
quarter of the smaller class of its smallest window. A cell (W, K) is scored by 10 draws (seeds 42 + 1000 r + g, g the
place of K on its grid) of the two samples, the pair fitted on what the automaton leaves of them, and the whole method
scored on the training texts that are not drawn. The best K of a window is the one with the highest mean accuracy
(the smaller of equal values). The window with the highest score as printed with two decimals is chosen (the narrower
of equal ones). In the paper: W = 625 bytes and K = 105 (WINDOW, K), 87.53% on the 240,702 texts not drawn. The scan
of Ettin-150M took 809 s on a laptop with 3 workers. validation() gives the measures of one cell, with the validation
score S by which the language model of the method is chosen (select_llm.py): 78.04 for Ettin-150M.

    python ours.py scan  --values VALUES.csv --out scan.csv [--workers 3]
    python ours.py fit   --values VALUES.csv --out ours.json [--window 625 --k 105]
    python ours.py score --model ours.json --values VALUES.csv --out DECISIONS.csv

"scan" and "fit" read the rows of the training set in their order, with the columns of ours_features.py and label (1
AI, 0 Human): the rows with in_training_set = 1 when the file has that column (data/mage.csv, whose role is the split
of the fine-tuned classifiers), else those with role = train (csv/per_text: every row of train_values.csv.gz), else
every row. Both commands print how many rows they keep when they leave some out. "score" writes, per text: text_sha256,
irc_called (the call of the automaton), d_irc_0 .. d_irc_9 (the decision values of the 10 refits of the method) and
d_noirc_0 .. d_noirc_9 (the calibrated pair alone, trained without the automaton). AI when irc_called or d_irc > 0.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_BESIDE = _HERE.parents[1]          # the folder that holds train_and_test/ and irc_pre_classification/
for _p in (_BESIDE, _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from irc_pre_classification import CombinedIRC  # noqa: E402
import select_llm  # noqa: E402

LANGUAGE_MODEL = "Ettin-150M"  # jhu-clsp/ettin-decoder-150m, the model that the validation score S picks
WINDOW, K = 625, 105           # bytes, texts per class and window: the choice of the scan of the paper
IRC_COLUMNS = ("entropy_bits", "entropy_bits_alpha1", "eof_bits", "alpha_best", "temperature_star", "temperature_gain_pct")
# refit r draws with the seed SEED + REFIT_STEP (r + 1), and scan draw r at grid place g with SEED + 1000 r + g
SEED, REFIT_STEP = 42, 7919
REPEATS = 10                   # refits of the pair, and draws of a cell of the scan
GRID_POINTS, K_MIN = 12, 10    # the grid of K of the scan
WIDTHS = tuple(range(2000, 49, -25))   # the candidate windows of the scan: 2,000, 1,975, ..., 50 bytes
C = 1.0                        # the inverse strength of the L2 penalty
NEWTON_STEPS = 100


# ---------------------------------------------------------------------------------- the classifier
def logistic_fit(features: np.ndarray, is_ai: np.ndarray) -> np.ndarray:
    """[b, w]: the minimum of sum_i log(1 + exp(-s_i (b + w . f_i))) + ||w||^2 / (2 C), s_i = +1 for AI and -1 for
    Human. The intercept is not penalized. Newton steps from 0, each halved until the objective does not grow."""
    A = np.column_stack([np.ones(len(features)), np.asarray(features, dtype=float)])
    y = np.asarray(is_ai, dtype=float)
    sign = 2.0 * y - 1.0
    reg = np.eye(A.shape[1]) / C
    reg[0, 0] = 0.0

    def objective(w: np.ndarray) -> float:
        return float(np.logaddexp(0.0, -sign * (A @ w)).sum() + 0.5 * w @ reg @ w)

    w = np.zeros(A.shape[1])
    current = objective(w)
    for _ in range(NEWTON_STEPS):
        p = 0.5 * (1.0 + np.tanh(0.5 * (A @ w)))
        hess = (A * (p * (1.0 - p))[:, None]).T @ A + reg + 1e-12 * np.eye(A.shape[1])
        step = np.linalg.solve(hess, A.T @ (p - y) + reg @ w)
        t = 1.0
        new = objective(w - step)
        while new > current and t > 1e-8:
            t *= 0.5
            new = objective(w - t * step)
        if new > current:
            break
        w, current = w - t * step, new
        if np.max(np.abs(t * step)) < 1e-10:
            break
    return w


def terms(xy: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The terms of degree 2 of the two standardized values."""
    z = (np.asarray(xy, dtype=float) - center) / scale
    a, b = z[:, 0], z[:, 1]
    return np.column_stack([a, b, a * a, a * b, b * b])


class Logistic2:
    """Logistic regression of degree 2 on two values, standardized on its training texts. Training texts of one
    label only give that label to every text."""

    def __init__(self, xy: np.ndarray, is_ai: np.ndarray):
        xy, lab = np.asarray(xy, dtype=float), np.asarray(is_ai).astype(int)
        self.center, self.scale = xy.mean(axis=0), xy.std(axis=0)
        self.scale[~(self.scale > 0)] = 1.0
        self.constant = int(lab[0]) if lab.min() == lab.max() else None
        self.w = None if self.constant is not None else logistic_fit(terms(xy, self.center, self.scale), lab)

    def decision(self, xy: np.ndarray) -> np.ndarray:
        if self.w is None:
            return np.full(len(xy), 1.0 if self.constant else -1.0)
        return self.w[0] + terms(xy, self.center, self.scale) @ self.w[1:]


def calibrated_pair(a, b, L, cr, t):
    """(the two calibration parabolas, the calibrated pair (u, w) of every text): cr in L fitted on the texts a, T* in
    L on the texts b (least squares, both labels together)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", np.exceptions.RankWarning)
        c_cr, c_t = np.polyfit(L[a], cr[a], 2), np.polyfit(L[b], t[b], 2)
    return c_cr, c_t, np.column_stack([cr - np.polyval(c_cr, L), t - np.polyval(c_t, L)])


# ---------------------------------------------------------------------------------- the draws
def pools(window: np.ndarray, is_ai: np.ndarray, free: np.ndarray) -> list:
    """(the Human texts, the AI texts) of each window that has both, among the free texts, as positions in row order."""
    out = []
    for t in range(int(window.max()) + 1):
        human, ai = np.flatnonzero(free & (window == t) & (is_ai == 0)), np.flatnonzero(free & (window == t) & (is_ai == 1))
        if len(human) and len(ai):
            out.append((human, ai))
    return out


def grid(max_k: int, k_min: int = K_MIN) -> list:
    """GRID_POINTS log-spaced integers from k_min to the largest K. The list is empty when the largest K is below k_min
    (that window is not a candidate)."""
    k_min = max(int(k_min), 1)
    return (sorted({min(max(int(round(v)), k_min), max_k) for v in np.geomspace(k_min, max_k, num=GRID_POINTS)})
            if max_k >= k_min else [])


def draw(pools_: list, k: int, rng: np.random.Generator) -> np.ndarray:
    """K Human and K AI texts of every pool, without replacement, one generator, pool after pool, Human before AI."""
    out = []
    for human, ai in pools_:
        out.append(human[rng.choice(len(human), size=k, replace=False)])
        out.append(ai[rng.choice(len(ai), size=k, replace=False)])
    return np.concatenate(out)


def samples(window: np.ndarray, y: np.ndarray, k: int, seed: int) -> tuple:
    """(the CR sample, the T* sample) of one draw: K Human and K AI texts of every window, then as many from the texts
    outside the first sample, each with a new generator of the same seed."""
    everything = np.ones(len(y), dtype=bool)
    s_cr = draw(pools(window, y, everything), k, np.random.default_rng(seed))
    free = everything.copy()
    free[s_cr] = False
    return s_cr, draw(pools(window, y, free), k, np.random.default_rng(seed))


# ---------------------------------------------------------------------------------- the method
def values(table) -> tuple:
    """(x in bits, L = ln x, cr, T*) of every text of a table with the columns n_bytes, h_adj_bits, temperature_star."""
    x = 8.0 * np.asarray(table["n_bytes"], dtype=float)
    return x, np.log(x), 100.0 * np.asarray(table["h_adj_bits"], dtype=float) / x, np.asarray(table["temperature_star"], dtype=float)


def measures(table) -> list:
    """The values that the IRC automaton reads of every text: one dict per text."""
    return table[list(IRC_COLUMNS)].to_dict("records")


def fit(train, window: int = WINDOW, k: int = K, *, language_model: str = LANGUAGE_MODEL) -> dict:
    """The model from the training table (the columns of ours_features.py and label, with the rows in their stored
    order): the combined IRC automaton (fitted on all the rows without labels) and, for the method ("irc") and for the
    pair alone ("noirc"), the 10 refits of the calibrated pair at the window ``window`` (bytes) and ``k``."""
    y = np.asarray(train["label"]).astype(int)
    _x, L, cr, t = values(train)
    win = np.asarray(train["n_bytes"]).astype(np.int64) // int(window)
    draws = [samples(win, y, int(k), SEED + REFIT_STEP * (r + 1)) for r in range(REPEATS)]
    irc = CombinedIRC().fit(measures(train))                  # no label is read
    calls = irc.pool_result["called"]
    model = {"method": "calibrated pair (compression ratio of H_adj, T*), each of degree 2, pair of degree 2",
             "language_model": language_model, "n_train": int(len(y)), "tier_bytes": int(window),
             "tier_bytes_t": int(window), "n_train_cr": int(len(y)), "n_train_t": int(len(y)), "k_cr": int(k),
             "k_t": int(k), "irc": irc.to_dict(), "irc_called_train": int(calls.sum()),
             "refits": {"noirc": [], "irc": []}}
    for form in ("noirc", "irc"):
        for a, b in draws:
            if form == "irc":                                  # the pair is trained on the texts left to it
                a, b = a[~calls[a]], b[~calls[b]]
            c_cr, c_t, pair = calibrated_pair(a, b, L, cr, t)
            both = np.concatenate([a, b])
            clf = Logistic2(pair[both], y[both])
            model["refits"][form].append({"curve_cr": c_cr.tolist(), "curve_t": c_t.tolist(), "center": clf.center.tolist(),
                                          "scale": clf.scale.tolist(), "constant": clf.constant,
                                          "weights": None if clf.w is None else clf.w.tolist(), "n_fit": int(len(both))})
    return model


def decisions(model: dict, table, form: str = "irc") -> np.ndarray:
    """The decision values [texts, 10 refits] of a form ("irc" is the method, "noirc" the pair alone). A value above 0
    means AI. The texts that the automaton calls are not marked here (called())."""
    _x, L, cr, t = values(table)
    out = np.empty((len(L), len(model["refits"][form])))
    for r, m in enumerate(model["refits"][form]):
        pair = np.column_stack([cr - np.polyval(m["curve_cr"], L), t - np.polyval(m["curve_t"], L)])
        if m["weights"] is None:
            out[:, r] = 1.0 if m["constant"] else -1.0
        else:
            w = np.asarray(m["weights"], dtype=float)
            out[:, r] = w[0] + terms(pair, np.asarray(m["center"]), np.asarray(m["scale"])) @ w[1:]
    return out


def irc_of(model: dict) -> CombinedIRC:
    """The fitted automaton of a model."""
    return CombinedIRC.from_dict(model["irc"])


def called(model: dict, table) -> np.ndarray:
    """True for the texts that the automaton of the model calls AI (at either node of their branch)."""
    return np.asarray(irc_of(model).predict(measures(table))["called"], dtype=bool)


def predict(model: dict, table, use_irc: bool = True) -> np.ndarray:
    """1 (AI) or 0 (Human) per text and refit, [texts, 10]."""
    if not use_irc:
        return (decisions(model, table, "noirc") > 0).astype(int)
    return np.where(called(model, table)[:, None], 1, (decisions(model, table, "irc") > 0).astype(int))


# ---------------------------------------------------------------------------------- the scan of W and K
_SCAN = {}


def _scan_init(arrays: dict) -> None:
    _SCAN.clear()
    _SCAN.update(arrays)


def _scan_window(width: int) -> list:
    """The rows of one window: every K of its grid, 10 draws each, scored on the training texts not drawn."""
    y, size, L, cr, t, calls = (_SCAN[k] for k in ("y", "size", "L", "cr", "t", "called"))
    win = size // width
    base = pools(win, y, np.ones(len(y), dtype=bool))
    if not base:
        return []
    rows = []
    for g, k in enumerate(grid(min(min(len(h), len(a)) for h, a in base) // 4)):
        acc, acc_pair, n_fit, n_ai, n_val = [], [], [], [], 0
        for r in range(REPEATS):
            s_cr, s_t = samples(win, y, k, SEED + 1000 * r + g)
            rest = np.ones(len(y), dtype=bool)
            rest[s_cr] = False
            rest[s_t] = False
            a, b = s_cr[~calls[s_cr]], s_t[~calls[s_t]]
            _c1, _c2, pair = calibrated_pair(a, b, L, cr, t)
            both = np.concatenate([a, b])
            pred = np.where(calls, 1, (Logistic2(pair[both], y[both]).decision(pair) > 0).astype(int))
            acc.append(float(np.mean(pred[rest] == y[rest])))
            _c1, _c2, pair0 = calibrated_pair(s_cr, s_t, L, cr, t)
            both0 = np.concatenate([s_cr, s_t])
            acc_pair.append(float(np.mean((Logistic2(pair0[both0], y[both0]).decision(pair0)[rest] > 0).astype(int) == y[rest])))
            n_fit.append(len(both))
            n_ai.append(int(y[both].sum()))
            n_val = int(rest.sum())
        rows.append({"W": int(width), "K": int(k), "accuracy": 100.0 * float(np.mean(acc)),
                     "accuracy_sd": 100.0 * float(np.std(acc, ddof=1)),
                     "accuracy_pair_alone": 100.0 * float(np.mean(acc_pair)), "n_fit": float(np.mean(n_fit)),
                     "ai_share_fit": 100.0 * float(np.sum(n_ai) / np.sum(n_fit)), "n_val": n_val})
    return rows


def _arrays(train, irc: CombinedIRC | None) -> dict:
    """The values of the training texts and the calls of the automaton on them (fitted here without labels, or
    ``irc``: fitted on these texts already, or read from a model of them)."""
    y = np.asarray(train["label"]).astype(int)
    _x, L, cr, t = values(train)
    if irc is None:
        irc = CombinedIRC().fit(measures(train))                              # no label is read
    calls = irc.pool_result["called"] if hasattr(irc, "pool_result") else irc.predict(measures(train))["called"]
    return {"y": y, "size": np.asarray(train["n_bytes"]).astype(np.int64), "L": L, "cr": cr, "t": t,
            "called": np.asarray(calls, dtype=bool)}


def scan(train, widths=WIDTHS, *, workers: int = 0, irc: CombinedIRC | None = None):
    """(every cell of the scan as a DataFrame, the chosen cell). The columns of the DataFrame are W, K, accuracy of the
    whole method (the mean of the 10 draws) and its standard deviation over the draws (accuracy_sd, ddof 1), accuracy
    of the pair alone, texts and AI share of the pair's fit, and texts scored. The automaton is fitted on the training
    table without labels (or ``irc``: fitted on it already, or irc_of(model) of a model fitted on it). ``workers`` > 0
    runs the windows in that many processes."""
    import pandas as pd

    arrays = _arrays(train, irc)
    if workers > 0:
        with ProcessPoolExecutor(workers, initializer=_scan_init, initargs=(arrays,)) as ex:
            rows = [r for part in ex.map(_scan_window, [int(w) for w in widths]) for r in part]
    else:
        _scan_init(arrays)
        rows = [r for w in widths for r in _scan_window(int(w))]
    frame = pd.DataFrame(rows)
    return frame, choose(frame)


def choose(frame) -> dict:
    """The chosen window and K: the best K of every window (the first of equal accuracies, the smaller K), the score
    of a window as printed with two decimals, of equal scores the narrower window. Only windows (W > 0) are
    candidates."""
    g = frame[frame["W"] > 0]
    best = g.loc[g.groupby("W")["accuracy"].idxmax()]
    shown = best["accuracy"].map(lambda v: float(f"{v:.2f}"))
    row = best[shown == shown.max()].sort_values("W").iloc[0]
    return {"W": int(row["W"]), "K": int(row["K"]), "accuracy": float(row["accuracy"]), "n_val": int(row["n_val"])}


def validation(train, window: int = WINDOW, k: int = K, *, irc: CombinedIRC | None = None) -> dict:
    """The validation of the cell (window, k) of the scan, on the training texts not drawn, the mean of its 10 draws:
    accuracy (the value of the scan), FPR, FNR, balanced accuracy, TPR@FPR=1% and 5% (the texts that the automaton
    calls rank above all others), the accuracy of the pair alone, and S = (TPR@1% + TPR@5% + balanced accuracy) / 3
    of these means (select_llm.py). K must be on the grid of the window."""
    a = _arrays(train, irc)
    y, calls = a["y"], a["called"]
    win = a["size"] // int(window)
    base = pools(win, y, np.ones(len(y), dtype=bool))
    ks = grid(min(min(len(h), len(b)) for h, b in base) // 4) if base else []
    if int(k) not in ks:
        raise ValueError(f"K = {k} is not on the grid of the window {window}: {ks}")
    g = ks.index(int(k))
    rows, pair_alone, n_val = [], [], 0
    for r in range(REPEATS):
        s_cr, s_t = samples(win, y, int(k), SEED + 1000 * r + g)
        rest = np.ones(len(y), dtype=bool)
        rest[s_cr] = False
        rest[s_t] = False
        aa, bb = s_cr[~calls[s_cr]], s_t[~calls[s_t]]
        _c1, _c2, pair = calibrated_pair(aa, bb, a["L"], a["cr"], a["t"])
        both = np.concatenate([aa, bb])
        d = Logistic2(pair[both], y[both]).decision(pair)[rest]
        rows.append(select_llm.measures(d, y[rest], d > 0, calls[rest]))
        _c1, _c2, pair0 = calibrated_pair(s_cr, s_t, a["L"], a["cr"], a["t"])
        both0 = np.concatenate([s_cr, s_t])
        d0 = Logistic2(pair0[both0], y[both0]).decision(pair0)[rest]
        pair_alone.append(float(np.mean((d0 > 0).astype(int) == y[rest])))
        n_val = int(rest.sum())
    out = {m: float(np.mean([x[m] for x in rows])) for m in rows[0]}
    out.update({"W": int(window), "K": int(k), "accuracy_pair_alone": 100.0 * float(np.mean(pair_alone)), "n_val": n_val,
                "S": select_llm.score_S(out["tpr1"], out["tpr5"], out["balanced_accuracy"])})
    return out


# ---------------------------------------------------------------------------------- the command line
def _training_rows(table):
    """The rows of the training set, in their order: in_training_set = 1 when the table has that column (its role is
    then the split of the fine-tuned classifiers, as in data/mage.csv), else role = train, else every row."""
    if "in_training_set" in table:
        keep = (table["in_training_set"] == 1).to_numpy()
        rule = "in_training_set = 1"
    elif "role" in table:
        keep = (table["role"] == "train").to_numpy()
        rule = "role = train"
    else:
        return table
    if not keep.all():
        print(f"training rows ({rule}): {int(keep.sum()):,} of the {len(table):,} rows of the file")
    return table[keep].reset_index(drop=True)


def main(argv=None) -> int:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("scan", help="choose W and K by validation on the training texts not drawn")
    s.add_argument("--values", required=True, help="the values of ours_features.py with label. The command reads the "
                   "rows with in_training_set = 1, else those with role = train, else every row, in their order")
    s.add_argument("--out", required=True, help="a CSV with every (W, K) of the scan")
    s.add_argument("--workers", type=int, default=3)
    a = sub.add_parser("fit")
    a.add_argument("--values", required=True, help="the values of ours_features.py with label. The command reads the "
                   "rows with in_training_set = 1, else those with role = train, else every row, in their order")
    a.add_argument("--out", required=True)
    a.add_argument("--window", type=int, default=WINDOW, help="W in bytes (the paper: 625)")
    a.add_argument("--k", type=int, default=K, help="K Human and K AI texts per window and sample (the paper: 105)")
    a.add_argument("--language-model", default=LANGUAGE_MODEL)
    b = sub.add_parser("score")
    b.add_argument("--model", required=True)
    b.add_argument("--values", required=True)
    b.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    table = pd.read_csv(args.values, dtype={"text_sha256": str})
    if args.command == "scan":
        frame, chosen = scan(_training_rows(table), workers=args.workers)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.out, index=False, float_format="%.6f")
        print(f"scan of {frame['W'].nunique()} windows, {len(frame)} cells: chosen W = {chosen['W']} bytes, K = {chosen['K']} "
              f"(accuracy {chosen['accuracy']:.2f}% on the {chosen['n_val']:,} training texts not drawn)")
        return 0
    if args.command == "fit":
        model = fit(_training_rows(table), args.window, args.k, language_model=args.language_model)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(model, indent=1), encoding="utf-8")
        print(f"fitted on {model['n_train']:,} training texts (W = {model['tier_bytes']} bytes, K = {model['k_cr']}). "
              f"The automaton calls {model['irc_called_train']:,} of them")
        return 0
    model = json.loads(Path(args.model).read_text(encoding="utf-8"))
    out = pd.DataFrame({"text_sha256": table["text_sha256"], "irc_called": called(model, table).astype(int)})
    for form in ("irc", "noirc"):
        d = decisions(model, table, form)
        for r in range(d.shape[1]):
            out[f"d_{form}_{r}"] = d[:, r]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, float_format="%.17g")
    print(f"{len(out):,} texts scored, of which the automaton calls {int(out['irc_called'].sum()):,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

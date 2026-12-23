"""Checks of methods/ours.py on synthetic values (no stored file, no language model, about a minute on a CPU).

    python train_and_test/tests/test_ours.py

  1. The draws: K Human and K AI texts of every window in each sample, the two samples disjoint, the same draws for
     the same seed.
  2. fit(): the model holds the automaton and 10 refits of each form, the pair of the method is fitted without the
     texts that the automaton calls (at either node of their branch), and decisions() repeats the fitted classifiers.
  3. The decision: the texts that the automaton calls are AI, either node of a branch may call a text, and the model
     file (JSON) gives the same decisions.
  4. scan(): every window from the widest down, K on its grid from 10, the chosen cell the best one as printed, and
     scan with workers in processes = scan in this process.
  5. validation(): its accuracy is the scan's for that cell, its other measures follow their definitions on the texts
     not drawn, and S = (TPR@FPR=1% + TPR@FPR=5% + balanced accuracy) / 3.
  6. The command line: the training rows it reads (in_training_set = 1, else role = train), and fit, score and scan on
     a CSV of synthetic values.
"""
import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METHODS = HERE.parent / "methods"
sys.path.insert(0, str(METHODS))
import ours  # noqa: E402
import select_llm  # noqa: E402

FAILED = []
# the synthetic values need not let the order arc of the automaton converge within its 50 rounds
warnings.filterwarnings("ignore", message="the order arc did not converge")


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def synthetic(n: int, seed: int) -> pd.DataFrame:
    """Values with the columns of ours_features.py: AI texts are more predictable, colder and more often penalized."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.5).astype(int)
    n_bytes = rng.integers(60, 5000, n)
    h1 = 8.0 * n_bytes * rng.uniform(0.10, 0.16, n)
    gain_rp = np.where(rng.random(n) < np.where(y == 1, 0.35, 0.05), rng.gamma(2.0, 12.0, n), rng.gamma(1.0, 1.0, n))
    h = h1 - gain_rp
    alpha = np.where(gain_rp > 3.0, 1.0 + 0.01 * rng.integers(1, 60, n), 1.0)
    t_star = np.clip(rng.normal(np.where(y == 1, 0.92, 1.03), 0.06, n), 0.5, 2.0)
    gain_t = np.abs(rng.normal(np.where(y == 1, 1.5, 0.2), 0.3, n))
    eof = rng.uniform(2.0, 12.0, n)
    atemp = h + eof - np.abs(rng.normal(1.0, 0.5, n))
    h_adj = h - np.maximum(0.0, h + eof - atemp) - y * 0.01 * h
    return pd.DataFrame({"text_sha256": [f"{i:064x}" for i in range(n)], "role": "train", "label": y, "n_bytes": n_bytes,
                         "h_adj_bits": h_adj, "entropy_bits": h, "entropy_bits_alpha1": h1, "eof_bits": eof,
                         "atemp_bits": atemp, "alpha_best": alpha, "temperature_star": t_star,
                         "temperature_gain_pct": gain_t})


def main() -> int:
    train, test = synthetic(6000, 1), synthetic(3000, 2).assign(role="test")
    y = train["label"].to_numpy()
    W, K = 1000, 31                  # a window and K that the synthetic set allows (the paper: 625 and 105)

    # 1. the draws
    win = train["n_bytes"].to_numpy() // W
    s_cr, s_t = ours.samples(win, y, K, 42 + 7919)
    a2, b2 = ours.samples(win, y, K, 42 + 7919)
    per_cell = pd.crosstab(win[s_cr], y[s_cr])
    check(f"draws: K = {K} Human and {K} AI texts of every window in the CR sample, the samples disjoint and repeatable",
          (per_cell.to_numpy() == K).all() and not set(s_cr) & set(s_t) and np.array_equal(s_cr, a2)
          and np.array_equal(s_t, b2) and len(s_t) == len(s_cr), f"{len(s_cr)} + {len(s_t)} texts")

    # 2. fit
    model = ours.fit(train, W, K)
    irc = ours.irc_of(model)
    res = irc.predict(ours.measures(train))
    calls = np.asarray(res["called"], dtype=bool)
    ok = len(model["refits"]["irc"]) == len(model["refits"]["noirc"]) == 10 and model["irc_called_train"] == int(calls.sum())
    draws = [ours.samples(win, y, K, 42 + 7919 * (r + 1)) for r in range(10)]
    ok &= all(m["n_fit"] == int((~calls[a]).sum() + (~calls[b]).sum()) for m, (a, b) in zip(model["refits"]["irc"], draws))
    ok &= all(m["n_fit"] == len(a) + len(b) for m, (a, b) in zip(model["refits"]["noirc"], draws))
    check("fit: 10 refits of each form, the pair of the method fitted without the texts that the automaton calls", ok,
          f"the automaton calls {int(calls.sum())} training texts")
    a, b = draws[0]
    a, b = a[~calls[a]], b[~calls[b]]
    _c1, _c2, pair = ours.calibrated_pair(a, b, *ours.values(train)[1:])
    both = np.concatenate([a, b])
    by_hand = ours.Logistic2(pair[both], y[both]).decision(pair)
    check("decisions() repeats the classifier of a refit", np.allclose(ours.decisions(model, train)[:, 0], by_hand, atol=1e-9))

    # 3. the decision
    out = irc.predict(ours.measures(test))
    second = ((out["branch"] == 0) & (out["stage"] == 2)) | ((out["branch"] == 1) & (out["stage"] == 1))
    check("either node of a branch calls: called = called by an IRC-RP node or an IRC-OT node",
          np.array_equal(out["called"], out["rp"] | out["ot"]) and np.array_equal(out["called"], out["stage"] > 0),
          f"{int(out['called'].sum())} test texts called, {int(second.sum())} of them by the second node of their branch")
    pred = ours.predict(model, test)
    called = ours.called(model, test)
    check("predict: the texts that the automaton calls are AI in every refit", bool(pred[called].all())
          and np.array_equal(called, out["called"]))
    again = json.loads(json.dumps(model))
    check("the model file (JSON) gives the same decisions", np.array_equal(ours.predict(again, test), pred))

    # 4. the scan, on a few windows
    widths = (2000, 1500, 1000)
    frame, chosen = ours.scan(train, widths, irc=irc)
    frame2, chosen2 = ours.scan(train, widths, workers=2)
    best = frame.loc[frame.groupby("W")["accuracy"].idxmax()]
    shown = best["accuracy"].map(lambda v: float(f"{v:.2f}"))
    want = best[shown == shown.max()].sort_values("W").iloc[0]
    check("scan: K from 10 on the grid of every window, the chosen cell the best as printed (the narrower window "
          "of equal ones)", frame.groupby("W")["K"].min().eq(10).all() and (chosen["W"], chosen["K"]) == (want["W"], want["K"]),
          f"chosen W {chosen['W']}, K {chosen['K']}")
    check("scan: in worker processes = in this process", frame.equals(frame2) and chosen == chosen2)

    # 5. the validation of one cell
    cell = frame[(frame["W"] == W) & (frame["K"] == K)] if K in set(frame[frame["W"] == W]["K"]) else frame[frame["W"] == W].iloc[[0]]
    Wc, Kc = int(cell["W"].iloc[0]), int(cell["K"].iloc[0])
    v = ours.validation(train, Wc, Kc, irc=irc)
    g = ours.grid(min(min(len(h), len(a)) for h, a in ours.pools(train["n_bytes"].to_numpy() // Wc, y, np.ones(len(y), bool))) // 4).index(Kc)
    s_cr, s_t = ours.samples(train["n_bytes"].to_numpy() // Wc, y, Kc, 42 + 1000 * 0 + g)
    rest = np.ones(len(y), dtype=bool)
    rest[s_cr] = False
    rest[s_t] = False
    calls_train = calls                          # the automaton of the model on the training texts
    aa, bb = s_cr[~calls_train[s_cr]], s_t[~calls_train[s_t]]
    _c1, _c2, pair = ours.calibrated_pair(aa, bb, *ours.values(train)[1:])
    both = np.concatenate([aa, bb])
    d = ours.Logistic2(pair[both], y[both]).decision(pair)[rest]
    first = select_llm.measures(d, y[rest], d > 0, calls_train[rest])
    p = calls_train[rest] | (d > 0)
    check("validation: the accuracy is the scan's for the cell, S is the mean of TPR@1%, TPR@5% and the balanced "
          "accuracy, and the first draw's measures equal those by hand",
          abs(v["accuracy"] - float(cell["accuracy"].iloc[0])) < 1e-9 and v["n_val"] == int(cell["n_val"].iloc[0])
          and v["S"] == (v["tpr1"] + v["tpr5"] + v["balanced_accuracy"]) / 3.0
          and first["fpr"] == 100.0 * p[y[rest] == 0].mean() and first["balanced_accuracy"] == 100 - (first["fpr"] + first["fnr"]) / 2,
          f"W {Wc}, K {Kc}: accuracy {v['accuracy']:.2f}, S {v['S']:.2f}, TPR@1% {v['tpr1']:.2f}")
    try:
        ours.validation(train, Wc, Kc + 1, irc=irc)
        off_grid = False
    except ValueError:
        off_grid = True
    check("validation: a K that is not on the grid of the window is refused", off_grid)

    # 6. the command line
    split = np.where(np.arange(len(train)) % 20 == 0, "validation", "train")       # role as in data/mage.csv
    like_mage = pd.concat([train.assign(role=split, in_training_set=1), test.assign(role="train", in_training_set=0)])
    cols = [c for c in train.columns if c != "role"]
    rows_a, rows_b = ours._training_rows(like_mage), ours._training_rows(pd.concat([train, test]))
    check("command line: the training rows are those with in_training_set = 1 when the file has that column (its role "
          "is then the split of the fine-tuned classifiers), else those with role = train",
          rows_a[cols].equals(train[cols]) and rows_b[cols].equals(train[cols]))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pd.concat([train, test]).to_csv(tmp / "values.csv", index=False)
        run = lambda *a: subprocess.run([sys.executable, "-B", "-W", "ignore::RuntimeWarning", str(METHODS / "ours.py"), *a],  # noqa: E731
                                        capture_output=True, text=True, timeout=600)
        r1 = run("fit", "--values", str(tmp / "values.csv"), "--out", str(tmp / "ours.json"), "--window", str(W), "--k", str(K))
        r2 = run("score", "--model", str(tmp / "ours.json"), "--values", str(tmp / "values.csv"), "--out", str(tmp / "d.csv"))
        synthetic(3000, 3).to_csv(tmp / "small.csv", index=False)
        r3 = run("scan", "--values", str(tmp / "small.csv"), "--out", str(tmp / "scan.csv"), "--workers", "2")
        d = pd.read_csv(tmp / "d.csv") if r2.returncode == 0 else None
        fitted = json.loads((tmp / "ours.json").read_text()) if r1.returncode == 0 else None
        ok = (r1.returncode == 0 and r2.returncode == 0 and fitted["refits"] == json.loads(json.dumps(model))["refits"]
              and np.allclose(d.filter(like="d_irc_").to_numpy()[len(train):], ours.decisions(model, test))
              and np.array_equal(d["irc_called"].to_numpy()[len(train):], called.astype(int)))
        check("command line: fit and score", ok, (r1.stderr + r2.stderr)[-300:])
        scanned = pd.read_csv(tmp / "scan.csv") if r3.returncode == 0 else None
        ok = r3.returncode == 0 and set(scanned["W"]) <= set(ours.WIDTHS) and scanned["W"].max() == 2000
        if ok:
            pick = ours.choose(scanned)
            ok = scanned.groupby("W")["K"].min().eq(10).all() and f"W = {pick['W']} bytes, K = {pick['K']} " in r3.stdout
        check("command line: scan writes every window that has a grid of K, and prints its choice", ok,
              (r3.stdout.strip() if r3.returncode == 0 else r3.stderr[-300:]))
    print("all checks passed" if not FAILED else f"FAILED: {FAILED}")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())

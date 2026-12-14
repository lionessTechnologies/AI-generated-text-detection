"""Checks of methods/ours.py on synthetic values (no stored file, no language model; seconds on a CPU).

    python tests/test_ours.py

  1. the draws: K Human and K AI texts of every window in each sample, the two samples disjoint, the same draws for
     the same seed;
  2. fit(): the model holds the automaton and 10 refits of each form; the pair of the method is fitted without the
     texts that the automaton calls at either node of their branch; decisions() repeats the fitted classifiers;
  3. the decision: the texts that the automaton calls are AI; with one IRC stage per text (the default) a call of the
     second node of a branch is dropped; the model file (JSON) gives the same decisions;
  4. scan(): every window from the widest down, K on its grid from 10, the chosen cell the best one as printed, and
     scan with workers in processes = scan in this process;
  5. the command line: fit, score and scan on a CSV of synthetic values.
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

    # 1. the draws
    win = train["n_bytes"].to_numpy() // 775
    s_cr, s_t = ours.samples(win, y, 31, 42 + 7919)
    a2, b2 = ours.samples(win, y, 31, 42 + 7919)
    per_cell = pd.crosstab(win[s_cr], y[s_cr])
    check("draws: K = 31 Human and 31 AI texts of every window in the CR sample, the samples disjoint and repeatable",
          (per_cell.to_numpy() == 31).all() and not set(s_cr) & set(s_t) and np.array_equal(s_cr, a2)
          and np.array_equal(s_t, b2) and len(s_t) == len(s_cr), f"{len(s_cr)} + {len(s_t)} texts")

    # 2. fit
    model = ours.fit(train)
    irc = ours.irc_of(model)
    res = irc.predict(ours.measures(train))
    any_node = np.asarray(res["called_any_node"], dtype=bool)
    ok = len(model["refits"]["irc"]) == len(model["refits"]["noirc"]) == 10
    draws = [ours.samples(win, y, 31, 42 + 7919 * (r + 1)) for r in range(10)]
    ok &= all(m["n_fit"] == int((~any_node[a]).sum() + (~any_node[b]).sum()) for m, (a, b) in zip(model["refits"]["irc"], draws))
    ok &= all(m["n_fit"] == len(a) + len(b) for m, (a, b) in zip(model["refits"]["noirc"], draws))
    check("fit: 10 refits of each form; the pair of the method fitted without the texts called at either node", ok,
          f"the automaton calls {int(any_node.sum())} training texts at either node")
    a, b = draws[0]
    a, b = a[~any_node[a]], b[~any_node[b]]
    _c1, _c2, pair = ours.calibrated_pair(a, b, *ours.values(train)[1:])
    both = np.concatenate([a, b])
    by_hand = ours.Logistic2(pair[both], y[both]).decision(pair)
    check("decisions() repeats the classifier of a refit", np.allclose(ours.decisions(model, train)[:, 0], by_hand, atol=1e-9))

    # 3. the decision
    two = ours.irc_of(model, stages="two_stages").predict(ours.measures(test))
    one = ours.irc_of(model).predict(ours.measures(test))
    first = np.where(np.asarray(two["branch"]) == 0, 1, 2)
    check("one IRC stage per text: the calls of the second node of a branch are dropped",
          np.array_equal(one["called"], np.asarray(two["called"]) & (np.asarray(two["stage"]) == first)),
          f"two stages {int(np.sum(two['called']))}, one stage {int(np.sum(one['called']))}")
    pred = ours.predict(model, test)
    calls = ours.called(model, test)
    check("predict: the texts that the automaton calls are AI in every refit", bool(pred[calls].all()))
    again = json.loads(json.dumps(model))
    check("the model file (JSON) gives the same decisions", np.array_equal(ours.predict(again, test), pred))

    # 4. the scan, on a few windows
    widths = (2000, 1500, 775)
    frame, chosen = ours.scan(train, widths)
    frame2, chosen2 = ours.scan(train, widths, workers=2)
    best = frame.loc[frame.groupby("W")["accuracy"].idxmax()]
    shown = best["accuracy"].map(lambda v: float(f"{v:.2f}"))
    want = best[shown == shown.max()].sort_values("W").iloc[0]
    check("scan: K from 10 on the grid of every window; the chosen cell is the best as printed (the narrower window "
          "of equal ones)", frame.groupby("W")["K"].min().eq(10).all() and (chosen["W"], chosen["K"]) == (want["W"], want["K"]),
          f"chosen W {chosen['W']}, K {chosen['K']}")
    check("scan: in worker processes = in this process", frame.equals(frame2) and chosen == chosen2)

    # 5. the command line
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pd.concat([train, test]).to_csv(tmp / "values.csv", index=False)
        run = lambda *a: subprocess.run([sys.executable, "-B", "-W", "ignore::RuntimeWarning", str(METHODS / "ours.py"), *a], capture_output=True,  # noqa: E731
                                        text=True, timeout=600)
        r1 = run("fit", "--values", str(tmp / "values.csv"), "--out", str(tmp / "ours.json"))
        r2 = run("score", "--model", str(tmp / "ours.json"), "--values", str(tmp / "values.csv"), "--out", str(tmp / "d.csv"))
        d = pd.read_csv(tmp / "d.csv") if r2.returncode == 0 else None
        fitted = json.loads((tmp / "ours.json").read_text()) if r1.returncode == 0 else None
        ok = (r1.returncode == 0 and r2.returncode == 0 and fitted["refits"] == json.loads(json.dumps(model))["refits"]
              and np.allclose(d.filter(like="d_irc_").to_numpy()[len(train):], ours.decisions(model, test)))
        check("command line: fit and score", ok, (r1.stderr + r2.stderr)[-300:])
    print("all checks passed" if not FAILED else f"FAILED: {FAILED}")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())

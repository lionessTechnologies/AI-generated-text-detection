"""Checks of evaluate.py: on a folder of synthetic scores (always), and on the stored scores of the paper (when their
folder is given).

    python tests/test_evaluate.py [SCORES_DIR]

Synthetic (seconds on a CPU): every file of the folder of scores is made up with the columns that evaluate.py reads;
  1. the tables have every method and protocol; the counts per dataset are those of the protocols;
  2. Binoculars, the fine-tuned classifiers, gzip-kNN and Length only give the accuracies computed here by hand (the
     released threshold; the threshold fitted on the validation rows; k and its threshold chosen on validation; the
     longer half of the texts of each protocol, 50.00 on a protocol matched by length);
  3. a text without a finite score is left out of every measure of that method;
  4. Fast-DetectGPT: each measure is the mean over its 10 refits;
  5. our method: the model fitted here and the model read from a file (--ours-model) give the same tables;
  6. Fast-DetectGPT: the 10 draws that evaluate.py makes from z of the whole training set give the same rules as the
     same draws stored (the roles train_fdg_r0 .. r9).
With SCORES_DIR (the stored per-text scores of the paper): evaluate.py --check, which must give all 176 values of
Tables 1 and 2 of the paper at two decimals (a few minutes on a laptop CPU).
"""
import json
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import evaluate as E  # noqa: E402
from test_ours import synthetic  # noqa: E402

warnings.filterwarnings("ignore", message="the order arc did not converge")
FAILED = []
DATASETS = E.DATASETS


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def make_scores(folder: Path, seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    n = 4000
    test = synthetic(n, seed).drop(columns=["role"])
    test["dataset"] = np.array(DATASETS)[rng.integers(0, 5, n)]
    test["text_sha256"] = [f"{i + 10 ** 6:064x}" for i in range(n)]
    # protocol (b): matched by length within each dataset (every length as many Human as AI texts); (a): another subset
    test["n_bytes"] = np.where(rng.random(n) < 0.5, test["n_bytes"], (test["n_bytes"] // 100) * 100 + 7)
    in_b = np.zeros(n, dtype=int)
    for (_d, _l), g in test.groupby(["dataset", "n_bytes"]):
        h, a = g.index[g["label"] == 0], g.index[g["label"] == 1]
        m = min(len(h), len(a))
        in_b[h[:m]] = in_b[a[:m]] = 1
    in_a = (rng.random(n) < 0.8).astype(int)
    tt = test[["text_sha256", "dataset", "label", "n_bytes"]].assign(in_a=in_a, in_b=in_b)
    tt.to_csv(folder / "test_texts.csv.gz", index=False)
    y = tt["label"].to_numpy()
    train = synthetic(6000, seed + 1).assign(dataset="mage")
    vals = ["h_adj_bits", "entropy_bits", "entropy_bits_alpha1", "eof_bits", "atemp_bits", "alpha_best", "temperature_star",
            "temperature_gain_pct"]
    ov = pd.concat([train[["text_sha256", "role", "dataset", "label", "n_bytes"] + vals],
                    test.assign(role="test")[["text_sha256", "role", "dataset", "label", "n_bytes"] + vals]])
    ov.to_csv(folder / "ours_values.csv.gz", index=False)
    # Falcon: z higher for AI, the released Binoculars score lower for AI; two texts without scores
    z = rng.normal(np.where(y == 1, 1.0, -0.5), 1.0)
    b = rng.normal(np.where(y == 1, 0.85, 0.95), 0.05)
    z[[0, 1]] = np.nan
    b[2] = np.nan
    rows = [pd.DataFrame({"text_sha256": tt["text_sha256"], "role": "test", "dataset": tt["dataset"], "label": y,
                          "fast_detectgpt": z, "binoculars": b})]
    for r in range(10):
        yl = np.repeat([0, 1], 30)
        rows.append(pd.DataFrame({"text_sha256": [f"{r:02d}{i:062x}" for i in range(60)], "role": f"train_fdg_r{r}",
                                  "dataset": "mage", "label": yl, "fast_detectgpt": rng.normal(np.where(yl == 1, 1.0, -0.5), 1.0),
                                  "binoculars": np.nan}))
    pd.concat(rows).to_csv(folder / "falcon_scores.csv.gz", index=False)
    enc = {}
    for name in ("lora-falcon-7b", "gpttrace-1b", "deberta-v3-large"):
        yv = rng.integers(0, 2, 500)
        sv, st = rng.normal(2.0 * yv - 1.0, 1.5), rng.normal(2.0 * y - 1.0, 1.5)
        pd.concat([pd.DataFrame({"text_sha256": [f"v{i:063x}" for i in range(500)], "role": "validation", "dataset": "mage",
                                 "label": yv, "score": sv}),
                   pd.DataFrame({"text_sha256": tt["text_sha256"], "role": "test", "dataset": tt["dataset"], "label": y,
                                 "score": st})]).to_csv(folder / f"{name}_scores.csv.gz", index=False)
        enc[name] = (sv, yv, st)
    yv = rng.integers(0, 2, 300)
    gv = {f"k{k}": rng.normal((2.0 * yv - 1.0) * (1.0 if k == 3 else 0.3), 1.0) for k in E.GZIP_KS}
    gt = rng.normal(2.0 * y - 1.0, 2.0)
    pd.concat([pd.DataFrame({"text_sha256": [f"g{i:063x}" for i in range(300)], "role": "validation", "dataset": "mage",
                             "label": yv, **gv}),
               pd.DataFrame({"text_sha256": tt["text_sha256"], "role": "test", "dataset": tt["dataset"], "label": y,
                             **{f"k{k}": (gt if k == 3 else np.nan) for k in E.GZIP_KS}})]).to_csv(
        folder / "gzip_knn_scores.csv.gz", index=False)
    return {"test": tt, "z": z, "b": b, "enc": enc, "gzip": (gv, yv, gt)}


def synthetic_checks() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        made = make_scores(tmp)
        args = E.argparse.Namespace(ours_model="", models=str(tmp / "models"), irc_stages=None)
        res = E.evaluate(tmp, args)
        tt, y = made["test"], made["test"]["label"].to_numpy()
        ds = tt["dataset"].to_numpy()
        check("1. every method and protocol", all((k, p) in res for k in E.METHODS for p in E.PROTOCOLS))
        check("1. the counts per dataset", all(res["counts"][p][d] == int(((tt[c] == 1) & (ds == d)).sum())
                                               for p, (c, _t) in E.PROTOCOLS.items() for d in DATASETS))
        for p, (c, _t) in E.PROTOCOLS.items():
            m = tt[c].to_numpy() == 1
            b = made["b"]
            ok = np.isfinite(b) & m
            want = 100.0 * np.mean((b[ok] < E.BINOCULARS_THRESHOLD).astype(int) == y[ok])
            check(f"2. Binoculars ({p}): the released threshold", abs(res[("bino", p)][("All", "accuracy")] - want) < 1e-9)
            for key, name in E.ENCODERS.items():
                sv, yv, st = made["enc"][name]
                thr = E.fit_threshold(sv, yv)
                want = 100.0 * np.mean((st[m] > thr).astype(int) == y[m])
                check(f"2. {name} ({p}): the threshold of the validation rows",
                      abs(res[(key, p)][("All", "accuracy")] - want) < 1e-9 and E.RULES[key]["threshold"] == thr)
            gv, yv, gt = made["gzip"]
            check(f"2. gzip-kNN ({p}): k chosen on validation", E.RULES["gzip"]["k"] == 3,
                  f"k = {E.RULES['gzip']['k']}")
            want = 100.0 * np.mean((gt[m] > E.RULES["gzip"]["threshold"]).astype(int) == y[m])
            check(f"2. gzip-kNN ({p}): its threshold", abs(res[("gzip", p)][("All", "accuracy")] - want) < 1e-9)
            steps = np.floor(tt["n_bytes"].to_numpy()[m] / 50) * 50
            cut = E.length_only.half_cut(steps)
            want = 100.0 * np.mean((steps >= cut).astype(int) == y[m])
            check(f"2. Length only ({p}): the longer half of the protocol", abs(res[("length", p)][("All", "accuracy")] - want) < 1e-9
                  and 0.45 <= float(np.mean(steps >= cut)) <= 0.55, f"cut {cut:.0f}")
            z = made["z"]
            check(f"3. Fast-DetectGPT ({p}): the texts without a score are left out",
                  res[("fdg", p)][("texts", "scored")] == int((np.isfinite(z) & m).sum()))
        m = tt["in_b"].to_numpy() == 1
        check("2. Length only on a protocol matched by length: 50.00", abs(res[("length", "b")][("All", "accuracy")] - 50.0) < 1e-9
              and all(abs(res[("length", "b")][(d, "accuracy")] - 50.0) < 1e-9 for d in DATASETS if (m & (ds == d)).any()))
        # 4. Fast-DetectGPT: the mean of the refits
        f = pd.read_csv(tmp / "falcon_scores.csv.gz")
        z = made["z"]
        m = tt["in_a"].to_numpy() == 1
        accs = []
        for r in range(10):
            tr = f[f["role"] == f"train_fdg_r{r}"]
            rule = E.ScoreRule(tr["fast_detectgpt"].to_numpy(), tr["label"].to_numpy())
            ok = m & np.isfinite(z)
            accs.append(100.0 * np.mean((rule.decision(z[ok]) > 0).astype(int) == y[ok]))
        check("4. Fast-DetectGPT: the mean over its 10 refits", abs(res[("fdg", "a")][("All", "accuracy")] - np.mean(accs)) < 1e-9)
        # 5. our method from a model file
        args2 = E.argparse.Namespace(ours_model=str(tmp / "models" / "ours.json"), models="", irc_stages=None)
        res2 = E.evaluate(tmp, args2)
        check("5. our method: fitted here = read from its model file",
              all(res[("ours", p)] == res2[("ours", p)] for p in E.PROTOCOLS))
        # 6. Fast-DetectGPT from z of the whole training set: the draws made by evaluate.py = the stored draws
        ov = pd.read_csv(tmp / "ours_values.csv.gz")
        tr = ov[ov["role"] == "train"].reset_index(drop=True)
        rng = np.random.default_rng(11)
        ztr = rng.normal(np.where(tr["label"] == 1, 1.0, -0.5), 1.0)
        test_rows = f[f["role"] == "test"]
        whole = pd.DataFrame({"text_sha256": tr["text_sha256"], "role": "train", "dataset": "mage", "label": tr["label"],
                              "fast_detectgpt": ztr, "binoculars": np.nan})
        win, yy = tr["n_bytes"].to_numpy() // 1725, tr["label"].to_numpy()
        draws = [whole.iloc[E.ours.samples(win, yy, 10, 42 + 7919 * (r + 1))[0]].assign(role=f"train_fdg_r{r}") for r in range(10)]
        pd.concat([test_rows, whole.sample(frac=1.0, random_state=1)]).to_csv(tmp / "falcon_scores.csv.gz", index=False)
        t1 = E.method_fdg(tmp, tt, pd.read_csv(tmp / "falcon_scores.csv.gz", dtype={"text_sha256": str}))
        got_whole = E.summary(y[m], ds[m], t1["score"][m], t1["pred"][m])
        pd.concat([test_rows] + draws).to_csv(tmp / "falcon_scores.csv.gz", index=False)
        fd = pd.read_csv(tmp / "falcon_scores.csv.gz", dtype={"text_sha256": str})
        t2 = E.method_fdg(tmp, tt, fd)
        got_draws = E.summary(y[m], ds[m], t2["score"][m], t2["pred"][m])
        check("6. Fast-DetectGPT: the draws made from z of the training set = the same draws stored",
              got_whole == got_draws and len(draws[0]) == 2 * 10 * len(np.unique(win)))
        E.print_tables(res)


def main() -> int:
    synthetic_checks()
    paper = json.loads((HERE / "paper_tables.json").read_text(encoding="utf-8"))
    check("the values of the paper: 176 (Table 1: 8 methods x 5 datasets x 2 protocols; Table 2: 8 x 6 x 2)",
          len(paper["values"]) == 176)
    if len(sys.argv) > 1:
        code = E.main(["--scores", sys.argv[1], "--check"])
        check("the stored scores give every value of Tables 1 and 2 of the paper at two decimals", code == 0)
    print("all checks passed" if not FAILED else f"FAILED: {FAILED}")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())

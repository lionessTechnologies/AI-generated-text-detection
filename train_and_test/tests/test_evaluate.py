"""Checks of evaluate.py on a folder of synthetic per-text files (always, seconds on a CPU) and on the stored per-text
files of the paper (when their folder is given, a few minutes).

    python train_and_test/tests/test_evaluate.py [csv/per_text]

Synthetic: every file of csv/per_text is made up with its columns (no text anywhere), and test set (a) is matched by
length within each dataset, as in the paper.
  1. Every method and test set, and the texts per dataset. The numbers of the two tables have the keys of
     tests/paper_tables.json, which holds the 220 numbers printed in the paper.
  2. By hand: the fine-tuned classifiers (the threshold of their validation texts), gzip-kNN (the k and threshold that
     validation picks) and Length only (the longer half, which gives 50.00 on a set matched by length).
  3. Fast-DetectGPT: the texts without a score are left out, and each measure is the mean of its 10 refits.
  4. Our method: the accuracy by hand from ours.py, and the same tables from its model file (--ours-model).
  5. The command line: --check passes on the numbers of the computed tables and fails on one changed number, --results
     writes the values of the tables, and --models writes the fitted models.
  6. A test text missing from the test_values files stops the run.
  7. csv/results: its README.md names every CSV file there, and no cell holds more than a short label (no text).
With the folder of the paper: evaluate.py --check gives all 220 numbers of Tables 1 and 2 as printed, its table1.csv
and table2.csv equal csv/results, and the validation scores S of the chosen language models equal
csv/results/validation_S.csv.
"""
import contextlib
import io
import json
import re
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import evaluate as E  # noqa: E402
from test_ours import synthetic  # noqa: E402

warnings.filterwarnings("ignore", message="the order arc did not converge")
FAILED = []
DATASETS = E.DATASETS
OURS = ["h_adj_bits", "entropy_bits", "entropy_bits_alpha1", "eof_bits", "atemp_bits", "alpha_best", "temperature_star",
        "temperature_gain_pct"]


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def make_folder(folder: Path, seed: int = 3) -> dict:
    """Makes up the files of csv/per_text and returns what the checks need."""
    rng = np.random.default_rng(seed)
    train = synthetic(8000, seed + 1).assign(dataset="MAGE")
    y_tr = train["label"].to_numpy()
    train["fit_order"] = np.arange(len(train))
    train["fast_detectgpt"] = rng.normal(np.where(y_tr == 1, 1.0, -0.5), 1.0)
    train["binoculars"] = rng.normal(np.where(y_tr == 1, 0.85, 0.95), 0.05)
    train[["text_sha256", "role", "dataset", "label", "n_bytes", "fit_order"] + OURS + ["fast_detectgpt", "binoculars"]].to_csv(
        folder / "train_values.csv.gz", index=False)
    test = synthetic(4400, seed).assign(role="test")
    test = test.drop(index=test.index[test["label"] == 0][:400]).reset_index(drop=True)    # test set (b): more AI texts
    n = len(test)
    test["text_sha256"] = [f"{i + 10 ** 6:064x}" for i in range(n)]
    test["dataset"] = np.array(DATASETS)[rng.integers(0, 5, n)]
    test["n_bytes"] = np.where(rng.random(n) < 0.5, test["n_bytes"], (test["n_bytes"] // 100) * 100 + 7)
    in_a = np.zeros(n, dtype=int)                  # test set (a): as many Human as AI texts of every length in each dataset
    for _key, g in test.groupby(["dataset", "n_bytes"]):
        h, a = g.index[g["label"] == 0], g.index[g["label"] == 1]
        m = min(len(h), len(a))
        in_a[h[:m]] = in_a[a[:m]] = 1
    test["in_a"] = in_a
    y = test["label"].to_numpy()
    z = rng.normal(np.where(y == 1, 1.0, -0.5), 1.0)
    z[[0, 1]] = np.nan                             # two texts without a Fast-DetectGPT score
    test["fast_detectgpt"] = z
    test["binoculars"] = rng.normal(np.where(y == 1, 0.85, 0.95), 0.05)
    val = pd.DataFrame({"text_sha256": [f"v{i:063x}" for i in range(500)], "role": "validation", "dataset": "MAGE",
                        "label": rng.integers(0, 2, 500), "n_bytes": rng.integers(60, 5000, 500)})
    for col in E.CLASSIFIERS.values():
        val[col] = rng.normal(2.0 * val["label"] - 1.0, 1.5)
        test[col] = rng.normal(2.0 * y - 1.0, 1.5)
    val.to_csv(folder / "validation_scores.csv.gz", index=False)
    yg = rng.integers(0, 2, 300)                   # gzip-kNN: k = 3 separates the validation queries best
    gzv = pd.DataFrame({"text_sha256": [f"g{i:063x}" for i in range(300)], "role": "validation", "dataset": "MAGE",
                        "label": yg, "n_bytes": rng.integers(60, 5000, 300),
                        **{f"gzip_knn_k{k}": rng.normal((2.0 * yg - 1.0) * (1.0 if k == 3 else 0.3), 1.0) for k in E.GZIP_KS}})
    gzv.to_csv(folder / "gzip_knn_validation.csv.gz", index=False)
    test["gzip_knn_k3"] = rng.normal(2.0 * y - 1.0, 2.0)
    test = test.sort_values("text_sha256").reset_index(drop=True)
    test[["text_sha256", "dataset", "label", "n_bytes", "in_a"]].to_csv(folder / "test_texts.csv.gz", index=False)
    cols = ["text_sha256", "role", "dataset", "label", "n_bytes", "in_a"] + OURS + ["fast_detectgpt", "binoculars"] + \
        list(E.CLASSIFIERS.values()) + ["gzip_knn_k3"]
    for d in DATASETS:
        part = test[test["dataset"] == d][cols]
        if d == "RAID":                            # one dataset in two files, as RAID in the paper
            part.iloc[: len(part) // 2].to_csv(folder / "test_values_RAID_1.csv.gz", index=False)
            part.iloc[len(part) // 2:].to_csv(folder / "test_values_RAID_2.csv.gz", index=False)
        else:
            part.to_csv(folder / f"test_values_{d}.csv.gz", index=False)
    return {"train": train, "test": test, "val": val, "gzv": gzv}


def args(**kw):
    a = {"ours_model": "", "workers": 0}
    a.update(kw)
    return E.argparse.Namespace(**a)


def synthetic_checks() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        made = make_folder(tmp)
        train, test = made["train"], made["test"]
        # a window and K that the synthetic training set allows (the paper: 625 bytes and 105), K on the grid of the scan
        y_tr = train["label"].to_numpy()
        base = E.ours.pools(train["n_bytes"].to_numpy() // 1000, y_tr, np.ones(len(train), dtype=bool))
        E.OURS_WINDOW, E.OURS_K = 1000, E.ours.grid(min(min(len(h), len(a)) for h, a in base) // 4)[4]
        E.PAIR_WIDTHS = (0, 2000, 1500, 1000)
        t = time.time()
        res = quiet(E.evaluate, tmp, args())
        cells = E.table_cells(res)
        y, ds = test["label"].to_numpy(), test["dataset"].to_numpy()
        sets = {"a": test["in_a"].to_numpy() == 1, "b": np.ones(len(test), dtype=bool)}
        check("1. every method and test set", all((k, s) in res["tables"] for k in E.METHODS for s in E.TEST_SETS),
              f"{time.time() - t:.0f} s")
        check("1. the texts per dataset", all(res["counts"][s][d] == int((m & (ds == d)).sum()) for s, m in sets.items()
                                             for d in DATASETS))
        paper = json.loads((HERE / "paper_tables.json").read_text(encoding="utf-8"))
        keys = [(e["table"], e["test_set"], e["row"], e["column"]) for e in paper["values"]]
        check("1. tests/paper_tables.json: 220 numbers, each once, and the computed tables have exactly its keys",
              len(keys) == 220 == paper["count"] and len(set(keys)) == len(keys) and set(keys) == set(cells),
              f"{len(keys)} numbers. Keys only in the computed tables: {len(set(cells) - set(keys))}, only in the "
              f"paper: {len(set(keys) - set(cells))}")

        for s, m in sets.items():
            for key, col in E.CLASSIFIERS.items():
                thr = E.fit_threshold(made["val"][col].to_numpy(), made["val"]["label"].to_numpy())
                sc = test[col].to_numpy()
                want = 100.0 * np.mean((sc[m] > thr).astype(int) == y[m])
                check(f"2. {E.METHODS[key]} ({s}): the threshold of the validation texts",
                      abs(res["measures"][(key, s)][("All", "accuracy")] - want) < 1e-9 and res["rules"][key]["threshold"] == thr)
            g = res["rules"]["gzip"]
            want = 100.0 * np.mean((test["gzip_knn_k3"].to_numpy()[m] > g["threshold"]).astype(int) == y[m])
            check(f"2. gzip-kNN ({s}): k = 3 and its threshold, chosen on validation",
                  g["k"] == 3 and abs(res["measures"][("gzip", s)][("All", "accuracy")] - want) < 1e-9, f"k = {g['k']}")
            steps = E.length_only.step(test["n_bytes"].to_numpy()[m])
            cut = E.length_only.half_cut(steps)
            want = 100.0 * np.mean((steps >= cut).astype(int) == y[m])
            check(f"2. Length only ({s}): the longer half of the test set",
                  abs(res["measures"][("length", s)][("All", "accuracy")] - want) < 1e-9 and res["rules"]["length"][s]["cut_bytes"] == cut,
                  f"cut {cut:.0f} bytes")
            z = test["fast_detectgpt"].to_numpy()
            check(f"3. Fast-DetectGPT ({s}): the texts without a score are left out",
                  res["scored"][("fdg", s)] == int((np.isfinite(z) & m).sum()) == int(m.sum()) - int((~np.isfinite(z) & m).sum()))
        va = res["measures"][("length", "a")]
        check("2. Length only on test set (a), matched by length: 50.00 on all its texts and on each dataset",
              all(abs(va[(gr, "accuracy")] - 50.0) < 1e-9 for gr in ["All"] + DATASETS))

        m = sets["a"]
        rule = res["rules"]["fdg"]
        sign = E.zero_shot_pair.SIGN["fast_detectgpt"]
        refits = E.zero_shot_pair.fit(sign * train["fast_detectgpt"].to_numpy(), y_tr, train["n_bytes"].to_numpy(),
                                      rule["W"], rule["K"])
        z = sign * test["fast_detectgpt"].to_numpy()
        ok = m & np.isfinite(z)
        accs = [100.0 * np.mean((r["intercept"] + (z[ok] - r["center"]) / r["scale"] * r["weight"] > 0).astype(int) == y[ok])
                for r in refits]
        check("3. Fast-DetectGPT: W and K of its scan, each measure the mean of its 10 refits",
              abs(res["measures"][("fdg", "a")][("All", "accuracy")] - np.mean(accs)) < 1e-9 and len(rule["refits"]) == 10
              and rule["W"] in E.PAIR_WIDTHS[1:], f"W {rule['W']}, K {rule['K']}")

        model = res["models"]["ours"]
        tm = test[m]
        called = E.ours.called(model, tm)
        d = E.ours.decisions(model, tm, "irc")
        accs = [100.0 * np.mean(np.where(called, 1, (d[:, r] > 0).astype(int)) == y[m]) for r in range(d.shape[1])]
        check("4. our method: the accuracy of the automaton and the 10 refits, by hand",
              abs(res["measures"][("ours", "a")][("All", "accuracy")] - np.mean(accs)) < 1e-9 and d.shape[1] == 10
              and model["tier_bytes"] == E.OURS_WINDOW and model["k_cr"] == E.OURS_K, f"{int(called.sum())} texts called")
        v = res["rules"]["ours"]["validation_S"]
        check("4. our method: its validation score S at its W and K", v is not None and abs(
            v["S"] - (v["tpr1"] + v["tpr5"] + v["balanced_acc"]) / 3.0) < 1e-12, "" if v is None else f"S {v['S']:.2f}")

        # 5. the command line
        out = tmp / "out"
        paper_here = {"count": len(cells), "values": [{"table": k[0], "test_set": k[1], "row": k[2], "column": k[3],
                                                       "printed": p} for k, (_v, p) in cells.items()]}
        (tmp / "paper_here.json").write_text(json.dumps(paper_here), encoding="utf-8")
        code = quiet(E.main, ["--scores", str(tmp), "--check", str(tmp / "paper_here.json"), "--results", str(out / "results"),
                              "--models", str(out / "models"), "--out", str(out / "measures.csv"), "--workers", "0"])
        check("5. --check: the numbers of the computed tables pass (exit 0)", code == 0, f"exit {code}")
        changed = json.loads(json.dumps(paper_here))
        changed["values"][7]["printed"] = "1" + changed["values"][7]["printed"]
        (tmp / "paper_changed.json").write_text(json.dumps(changed), encoding="utf-8")
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = E.main(["--scores", str(tmp), "--check", str(tmp / "paper_changed.json"), "--workers", "0"])
        check("5. --check: one changed number gives exit 1 and one difference", code == 1 and printed.getvalue().count("differs:") == 1,
              f"exit {code}")
        t1, t2 = pd.read_csv(out / "results" / "table1.csv"), pd.read_csv(out / "results" / "table2.csv")
        r1 = t1[(t1["test_set"] == "b") & (t1["method"] == E.METHODS["ours"])].iloc[0]
        r2 = t2[(t2["test_set"] == "a") & (t2["method"] == E.METHODS["fdg"])].iloc[0]
        vb, va2 = res["tables"][("ours", "b")], res["tables"][("fdg", "a")]
        check("5. --results: table1.csv and table2.csv hold the values of the tables, unrounded",
              len(t1) == 18 and len(t2) == 16 and abs(r1["HC3"] - vb[("HC3", "balanced_accuracy")]) < 1e-9
              and abs(r1["HC3_ACC"] - vb[("HC3", "accuracy")]) < 1e-9 and abs(r2["S"] - va2["S"]) < 1e-9 and np.isnan(r2["ACC"])
              and abs(r2["balanced_ACC_macro"] - va2["balanced_accuracy_macro"]) < 1e-9)
        meas = pd.read_csv(out / "measures.csv")
        rules = json.loads((out / "models" / "decision_rules.json").read_text(encoding="utf-8"))
        scan = pd.read_csv(out / "models" / "scan_fdg.csv")
        best = scan[scan["W"] == rules["fdg"]["W"]].sort_values("accuracy", ascending=False, kind="stable").iloc[0]
        check("5. --out and --models: every measure, the fitted rules, ours.json and the scans of W and K",
              len(meas) == 8 * 2 * 56 and (out / "models" / "ours.json").is_file() and rules["gzip"]["k"] == 3
              and set(rules) == set(E.METHODS) and (out / "models" / "scan_bino.csv").is_file()
              and int(best["K"]) == rules["fdg"]["K"] and set(scan["W"]) == set(E.PAIR_WIDTHS))
        res2 = quiet(E.evaluate, tmp, args(ours_model=str(out / "models" / "ours.json")))
        check("4. our method: the model read from its file gives the same tables",
              all(res2["tables"][("ours", s)] == res["tables"][("ours", s)] for s in E.TEST_SETS))

        # 6. a test text missing from the test_values files
        p = tmp / "test_values_HC3.csv.gz"
        pd.read_csv(p, dtype={"text_sha256": str}).iloc[1:].to_csv(p, index=False)
        try:
            quiet(E.read_test, tmp)
            stopped = False
        except SystemExit:
            stopped = True
        check("6. a test text missing from the test_values files stops the run", stopped)


def results_checks() -> None:
    folder = REPO / "csv" / "results"
    if not folder.is_dir():
        check("7. csv/results is there", False)
        return
    files = sorted(p.name for p in folder.glob("*.csv"))
    readme = (folder / "README.md").read_text(encoding="utf-8") if (folder / "README.md").is_file() else ""
    named = sorted(set(re.findall(r"`([\w.-]+\.csv)`", readme)))
    check("7. csv/results/README.md names every CSV file of csv/results, and only those", files == named and len(files) > 0,
          f"{len(files)} files. Not named: {sorted(set(files) - set(named))}, named but missing: "
          f"{sorted(set(named) - set(files))}")
    longest, where = 0, ""
    for name in files:
        t = pd.read_csv(folder / name, dtype=str, keep_default_na=False)
        for c in t.columns:
            n = int(t[c].str.len().max()) if len(t) else 0
            if n > longest:
                longest, where = n, f"{name}, {c}"
    check("7. csv/results: no cell longer than 80 characters (labels and numbers only)", longest <= 80,
          f"longest {longest} ({where})")


def paper_checks(folder: Path) -> None:
    E.OURS_WINDOW, E.OURS_K, E.PAIR_WIDTHS = E.ours.WINDOW, E.ours.K, E.zero_shot_pair.WIDTHS     # the paper's
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        t = time.time()
        code = E.main(["--scores", str(folder), "--check", "--results", str(tmp), "--models", str(tmp / "models")])
        check("paper: evaluate.py --check gives every number of Tables 1 and 2 as printed", code == 0,
              f"exit {code}, {time.time() - t:.0f} s")
        for name in ("table1.csv", "table2.csv"):
            stored = REPO / "csv" / "results" / name
            if not stored.is_file():
                check(f"paper: {name} = csv/results/{name}", False, "csv/results holds no such file")
                continue
            if (tmp / name).read_bytes() == stored.read_bytes():
                check(f"paper: {name} = csv/results/{name}", True, "bit for bit")
                continue
            # another machine may differ in the last bits of a float (its linear algebra): compare to 1e-9
            a, b = pd.read_csv(tmp / name), pd.read_csv(stored)
            same = list(a.columns) == list(b.columns) and a.shape == b.shape
            diff = float("inf")
            if same:
                num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])]
                same = all(a[c].astype(str).equals(b[c].astype(str)) for c in a.columns if c not in num) and all(
                    (a[c].isna() == b[c].isna()).all() for c in num)
                diff = max([float(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))) for c in num
                            if a[c].notna().any()] + [0.0])
            check(f"paper: {name} = csv/results/{name}", same and diff <= 1e-9, f"largest difference {diff:.1e}")
        vs = REPO / "csv" / "results" / "validation_S.csv"
        if vs.is_file():
            t = pd.read_csv(vs)
            rules = json.loads((tmp / "models" / "decision_rules.json").read_text(encoding="utf-8"))
            rows = {"ours": ("Our method", "Ettin-150M"), "fdg": ("Fast-DetectGPT", "Falcon-7B-Base"),
                    "bino": ("Binoculars", "Ettin-150M"), "lora": ("fine-tuned classifier", "Falcon-7B-Base"),
                    "gpttrace": ("fine-tuned classifier", "Ettin-1B"), "deberta": ("DeBERTa-v3-large", "DeBERTa-v3-large")}
            diffs = []
            for key, (method, lm) in rows.items():
                r = t[(t["method"] == method) & (t["language_model"] == lm)].iloc[0]
                v = rules[key]["validation_S"]
                diffs += [abs(r[c] - v[k]) for c, k in (("tpr1", "tpr1"), ("tpr5", "tpr5"), ("balanced_acc", "balanced_acc"), ("S", "S"))]
            check("paper: the validation S of the six chosen language models = csv/results/validation_S.csv",
                  max(diffs) < 1e-9, f"largest difference {max(diffs):.1e}")


def main() -> int:
    synthetic_checks()
    results_checks()
    if len(sys.argv) > 1:
        paper_checks(Path(sys.argv[1]))
    print("all checks passed" if not FAILED else f"FAILED: {FAILED}")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())

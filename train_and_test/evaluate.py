"""Tables 1 and 2 of the paper, computed again from the stored per-text values and scores of every method.

    python train_and_test/evaluate.py --scores csv/per_text [--check] [--results DIR] [--models DIR] [--out FILE]
                                      [--ours-model FILE] [--workers N]

NumPy and pandas only: nothing here reads a text or runs a language model. --scores is the folder csv/per_text (one
row per text, keyed by the SHA-256 digest of the text), whose README.md lists the files. On the training and validation
texts only, this script fits every method as the runs of the paper did, then prints Tables 1 and 2 on test set (a),
the 325,766 test texts matched by length within each dataset (in_a = 1), and test set (b), all the 1,062,979 test
texts of the five unseen datasets.

The methods, each with the language model that its validation score S picks (methods/select_llm.py):
  Our method (Ettin-150M)       ours.fit on the 244,062 training texts in their stored order: the combined IRC automaton
                                (no label read) and 10 refits of the calibrated pair at W = 625 bytes, K = 105. A text is
                                AI when either node of its branch calls it (both IRC stages), else when the decision
                                value of the refit is above 0. For AUROC and TPR the texts that the automaton calls rank
                                above all others, each group in the order of the decision value.
  LoRA classifier (Falcon-7B), DeBERTa-v3-large, GPTTrace-1B (Ettin-1B)
                                the score logit(AI) - logit(Human). A text is AI when its score is above the threshold
                                with the highest accuracy on the 14,654 validation texts of the fine-tuning
                                (fit_threshold).
  Fast-DetectGPT (Falcon-7B), Binoculars (Ettin-150M)
                                W and K by validation on the training texts not drawn (zero_shot_pair.scan), then 10
                                refits of a logistic regression on the standardized score (zero_shot_pair.fit). A text
                                is AI when the decision value is above 0. AUROC and TPR rank the score.
  gzip-kNN                      for every k from 1 to 64, the threshold with the highest accuracy on the 10,000 validation
                                queries, then the k with the highest of these accuracies (the smaller of equal ones). AI
                                when the decision value with that k is above its threshold.
  Length only                   no fit: AI when the 50-byte length step of a text is at least the step that splits the
                                texts of the test set most nearly in half (methods/length_only.py).
A method with refits gives the mean of every measure over its 10 refits. A text without a finite score is left out of
every measure of that method (Fast-DetectGPT: 30 texts of test set (a), 48 of test set (b)). The script also prints the
validation score S of the language model of each method, on its own validation texts (select_llm.py).

The measures, in %, on all the texts of a test set and on each dataset alone: ACC, FPR, FNR, the balanced accuracy
100 - (FPR + FNR) / 2, F1 (the F1 score of the AI class), Macro-F1 (the mean of the F1 scores of the AI and of the
Human class), AUROC (the rank statistic, tied scores sharing their average rank) and TPR@FPR=f (the share of
the AI texts whose score is above the (floor(f n_H) + 1)-th highest score of the n_H Human texts). A dataset-macro
value is the mean over the five datasets, and S = (TPR@FPR=1% + TPR@FPR=5% + balanced accuracy) / 3 on all the texts.
Table 1: the balanced accuracy on each dataset (printed here with the ACC in parentheses, which is not in the paper's table).
Table 2: FPR, the dataset-macro values (balanced accuracy, F1 and Macro-F1), TPR@FPR=1%, TPR@FPR=5% and S. Beside it,
not in the paper's table: the dataset-macro ACC, the pooled ACC, balanced accuracy, F1 and Macro-F1, that is, the
values on all the texts of a test set at once, and AUROC (dataset-macro and pooled).

  --check [FILE]   compare every number of the two tables with the numbers printed in the paper (default
                   tests/paper_tables.json), as printed, and exit 1 on any difference
  --results DIR    write table1.csv and table2.csv: the values of the two tables, unrounded
  --models DIR     write the fitted models, numbers only: ours.json, decision_rules.json, and scan_fdg.csv and
                   scan_bino.csv (every cell W, K of the scans of Fast-DetectGPT and Binoculars)
  --out FILE       write every measure of every method: test_set, method, group, measure, value
  --ours-model F   read the model of our method (an ours.json) instead of fitting it
  --workers N      processes for the scans of Fast-DetectGPT and Binoculars (default 3, and 0 runs them in this process)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "methods"))
import length_only  # noqa: E402
import ours  # noqa: E402
import select_llm  # noqa: E402
import zero_shot_pair  # noqa: E402

DATASETS = ["GPT-wiki-intro", "HC3", "IDMGSP", "M4GT-Bench", "RAID"]
GROUPS = ["All"] + DATASETS
TEST_SETS = {"a": "(a) Matched by length within each dataset", "b": "(b) All the test texts, without balancing"}
METHODS = {"ours": "Our method (Ettin-150M)", "lora": "LoRA classifier (Falcon-7B)", "deberta": "DeBERTa-v3-large",
           "gpttrace": "GPTTrace-1B (Ettin-1B)", "fdg": "Fast-DetectGPT (Falcon-7B)", "bino": "Binoculars (Ettin-150M)",
           "gzip": "gzip-kNN", "length": "Length only"}                 # the order of the tables of the paper
LANGUAGE_MODELS = {"ours": "Ettin-150M", "lora": "Falcon-7B", "deberta": "DeBERTa-v3-large", "gpttrace": "Ettin-1B",
                   "fdg": "Falcon-7B", "bino": "Ettin-150M"}
CLASSIFIERS = {"lora": "lora_falcon_7b", "deberta": "deberta_v3_large", "gpttrace": "gpttrace_1b"}   # score columns
PAIRS = {"fdg": "fast_detectgpt", "bino": "binoculars"}
OURS_WINDOW, OURS_K = ours.WINDOW, ours.K       # 625 bytes and 105 texts: the choice of the scan of the paper (ours.scan)
PAIR_WIDTHS = zero_shot_pair.WIDTHS             # the candidate windows of Fast-DetectGPT and Binoculars
GZIP_KS = range(1, 65)
CHUNK = 200_000                                 # texts per call of the automaton
TABLE2 = [("FPR", "FPR"), ("Dataset-macro Balanced ACC", "balanced_accuracy_macro"),
          ("Dataset-macro F1", "F1_macro"), ("Dataset-macro Macro-F1", "Macro-F1_macro"), ("TPR@FPR=1%", "TPR@FPR=1%"),
          ("TPR@FPR=5%", "TPR@FPR=5%"), ("S", "S")]                              # (column of the paper, value)
BESIDE2 = [("Dataset-macro ACC", "accuracy_macro"), ("ACC", "accuracy"), ("Balanced ACC", "balanced_accuracy"), ("F1", "F1"), ("Macro-F1", "Macro-F1"),
           ("Dataset-macro AUROC", "AUROC_macro"), ("AUROC", "AUROC")]           # not in the paper's table: see above
T0 = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - T0:6.0f} s] {message}", flush=True)


# ---------------------------------------------------------------------------------- the measures
def auroc(is_ai, score) -> float:
    """The rank statistic: (sum of the ranks of the AI texts - n_AI (n_AI + 1) / 2) / (n_AI n_HUMAN), tied scores
    sharing their average rank. It is NaN without texts of both labels."""
    y = np.asarray(is_ai).astype(int)
    s = np.asarray(score, dtype=float)
    n_ai = int(np.sum(y == 1))
    n_human = int(len(y)) - n_ai
    if not n_ai or not n_human:
        return float("nan")
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[np.ravel(inverse)]
    return float((ranks[y == 1].sum() - n_ai * (n_ai + 1) / 2.0) / (n_ai * n_human))


def tpr_at(y, s, fpr) -> float:
    """TPR at a fixed FPR: the threshold is the (floor(fpr x n_HUMAN) + 1)-th highest HUMAN score, and an AI text counts
    when its score is strictly above it. The TPR is NaN when a label has fewer than 20 texts."""
    h = np.sort(s[y == 0])[::-1]
    a = s[y == 1]
    if len(h) < 20 or len(a) < 20:
        return float("nan")
    k = int(np.floor(fpr * len(h)))
    thr = h[k] if k < len(h) else -np.inf
    return float(np.mean(a > thr))


def f1_scores(y, p) -> tuple:
    """(F1, Macro-F1) in %: the F1 score of the AI class, 2 TP / (2 TP + FP + FN), and the mean of the F1 scores of the AI
    and of the Human class. The F1 score of a class that no text has and no text is called is 0."""
    tp, tn = float(np.sum((y == 1) & (p == 1))), float(np.sum((y == 0) & (p == 0)))
    wrong = float(len(y)) - tp - tn                                                     # FP + FN
    ai = 2.0 * tp / (2.0 * tp + wrong) if tp + wrong else 0.0
    human = 2.0 * tn / (2.0 * tn + wrong) if tn + wrong else 0.0
    return 100.0 * ai, 100.0 * (ai + human) / 2.0


def measures(y, score, called, ds, pred) -> dict:
    """{(group, measure): value in %} of one decision rule: the texts that the IRC automaton calls are AI and, for
    AUROC and TPR, stand above every other text in the order of the score. A text without a finite score is left out."""
    ok = np.isfinite(score)
    lo, hi = float(np.nanmin(score)), float(np.nanmax(score))
    g = np.where(called, score + (hi - lo + 1.0), score)
    p = np.where(called, 1, pred)
    out = {}
    for grp in GROUPS:
        m = ok & (np.ones(len(y), dtype=bool) if grp == "All" else ds == grp)
        hu, ai = m & (y == 0), m & (y == 1)
        out[(grp, "accuracy")] = 100.0 * float(np.mean(p[m] == y[m]))
        out[(grp, "FPR")] = 100.0 * float(np.mean(p[hu] == 1)) if hu.any() else float("nan")
        out[(grp, "FNR")] = 100.0 * float(np.mean(p[ai] == 0)) if ai.any() else float("nan")
        out[(grp, "F1")], out[(grp, "Macro-F1")] = f1_scores(y[m], p[m])
        out[(grp, "AUROC")] = 100.0 * auroc(y[m], g[m])
        out[(grp, "TPR@FPR=5%")] = 100.0 * tpr_at(y[m], g[m], 0.05)
        out[(grp, "TPR@FPR=1%")] = 100.0 * tpr_at(y[m], g[m], 0.01)
    return out


def with_macro(vals: dict) -> dict:
    out = dict(vals)
    for metric in sorted({k[1] for k in vals}):
        out[("Macro-average", metric)] = float(np.mean([vals[(d, metric)] for d in DATASETS]))
    return out


def summary(y, ds, score, pred, called=None) -> dict:
    """The measures of a method on some texts: score and pred are [texts] or [texts, refits]. Every measure is the
    mean over the refits, and the dataset-macro value is taken of these means."""
    score = np.asarray(score, dtype=float).reshape(len(y), -1)
    pred = np.asarray(pred).reshape(len(y), -1)
    called = np.zeros(len(y), dtype=bool) if called is None else np.asarray(called, dtype=bool)
    per = [measures(y, score[:, min(r, score.shape[1] - 1)], called, ds, pred[:, r]) for r in range(pred.shape[1])]
    return with_macro({k: float(np.mean([p[k] for p in per])) for k in per[0]})


def table_values(v: dict) -> dict:
    """The values of Tables 1 and 2 from the measures of a method on one test set."""
    out = {"FPR": v[("All", "FPR")], "accuracy": v[("All", "accuracy")], "accuracy_macro": v[("Macro-average", "accuracy")],
           "TPR@FPR=1%": v[("All", "TPR@FPR=1%")], "TPR@FPR=5%": v[("All", "TPR@FPR=5%")],
           "AUROC": v[("All", "AUROC")], "AUROC_macro": v[("Macro-average", "AUROC")],
           "F1": v[("All", "F1")], "F1_macro": v[("Macro-average", "F1")],
           "Macro-F1": v[("All", "Macro-F1")], "Macro-F1_macro": v[("Macro-average", "Macro-F1")],
           "balanced_accuracy": 100.0 - (v[("All", "FPR")] + v[("All", "FNR")]) / 2.0}
    per = [100.0 - (v[(d, "FPR")] + v[(d, "FNR")]) / 2.0 for d in DATASETS]
    out["balanced_accuracy_macro"] = sum(per) / 5.0
    out["S"] = select_llm.score_S(out["TPR@FPR=1%"], out["TPR@FPR=5%"], out["balanced_accuracy"])
    for d, b in zip(DATASETS, per):
        out[(d, "balanced_accuracy")], out[(d, "accuracy")] = b, v[(d, "accuracy")]
    return out


def fit_threshold(score, is_ai) -> float:
    """The threshold with the highest accuracy on these texts, a text being AI when its score is ABOVE it. Candidates:
    just below the smallest score, the midpoints between consecutive distinct scores, the largest score. Among equal
    bests, the one nearest to 0 is chosen, then the smaller."""
    s = np.asarray(score, dtype=np.float64)
    y = np.asarray(is_ai).astype(int)
    values, inverse = np.unique(s, return_inverse=True)
    inverse = np.ravel(inverse)
    ai = np.bincount(inverse, weights=(y == 1).astype(float), minlength=len(values))
    human = np.bincount(inverse, weights=(y == 0).astype(float), minlength=len(values))
    right = np.concatenate([[0.0], np.cumsum(human)]) + np.concatenate([np.cumsum(ai[::-1])[::-1], [0.0]])
    mid = (values[:-1] + values[1:]) / 2.0
    mid = np.where(mid < values[1:], mid, values[:-1])
    cand = np.concatenate([[np.nextafter(values[0], -np.inf)], mid, [values[-1]]])
    tied = np.flatnonzero(right == right.max())
    k = int(tied[np.lexsort((cand[tied], np.abs(cand[tied])))[0]])
    return float(cand[k])


# ---------------------------------------------------------------------------------- the files
def read(folder: Path, name: str) -> pd.DataFrame:
    path = folder / name
    if not path.is_file():
        raise SystemExit(f"STOP: {path} is missing")
    return pd.read_csv(path, dtype={"text_sha256": str})


def read_test(folder: Path) -> pd.DataFrame:
    """All the test texts with their values and scores (test_values_*.csv.gz), in the order of test_texts.csv.gz and
    checked against it."""
    texts = read(folder, "test_texts.csv.gz")
    parts = sorted(folder.glob("test_values_*.csv.gz"))
    if not parts:
        raise SystemExit(f"STOP: no test_values_*.csv.gz in {folder}")
    test = pd.concat([pd.read_csv(p, dtype={"text_sha256": str}) for p in parts], ignore_index=True)
    if not test["text_sha256"].is_unique or len(test) != len(texts) or set(test["text_sha256"]) != set(texts["text_sha256"]):
        raise SystemExit("STOP: the test_values files do not hold exactly the texts of test_texts.csv.gz, once each")
    test = test.set_index("text_sha256").reindex(texts["text_sha256"]).reset_index()
    for c in ("dataset", "label", "n_bytes", "in_a"):
        if not (test[c].to_numpy() == texts[c].to_numpy()).all():
            raise SystemExit(f"STOP: the column {c} of the test_values files differs from test_texts.csv.gz")
    if set(test["dataset"]) - set(DATASETS):
        raise SystemExit(f"STOP: unknown datasets {sorted(set(test['dataset']) - set(DATASETS))}")
    return test


# ---------------------------------------------------------------------------------- the methods
def fit_ours(train: pd.DataFrame, args) -> dict:
    if args.ours_model:
        model = json.loads(Path(args.ours_model).read_text(encoding="utf-8"))
        say(f"our method: the model of {args.ours_model} (W = {model['tier_bytes']} bytes, K = {model['k_cr']})")
    else:
        model = ours.fit(train, OURS_WINDOW, OURS_K)
        say(f"our method: fitted on {model['n_train']:,} training texts (W = {model['tier_bytes']} bytes, "
            f"K = {model['k_cr']}, {len(model['refits']['irc'])} refits). The automaton calls "
            f"{model['irc_called_train']:,} of them")
    return model


def ours_validation(model: dict, train: pd.DataFrame) -> dict | None:
    """The validation of the model's cell (W, K) on the training texts not drawn, with its score S (ours.validation),
    or None when K is not on the grid of the window."""
    try:
        return ours.validation(train, int(model["tier_bytes"]), int(model["k_cr"]), irc=ours.irc_of(model))
    except ValueError:
        return None


def apply_ours(model: dict, test: pd.DataFrame) -> dict:
    irc = ours.irc_of(model)
    called = np.concatenate([np.asarray(irc.predict(ours.measures(test.iloc[a:a + CHUNK]))["called"], dtype=bool)
                             for a in range(0, len(test), CHUNK)])
    d = ours.decisions(model, test, "irc")
    return {"score": d, "pred": np.where(called[:, None], 1, (d > 0).astype(int)), "called": called}


def fit_pair(key: str, train: pd.DataFrame, workers: int) -> tuple:
    """(the decision rule of Fast-DetectGPT or Binoculars (W and K by the scan, the 10 refits and the validation
    score S), every cell of the scan)."""
    col = PAIRS[key]
    sign = zero_shot_pair.SIGN[col]
    s = sign * train[col].to_numpy(dtype=float)
    y, size = train["label"].to_numpy(dtype=int), train["n_bytes"].to_numpy(dtype=np.int64)
    frame, chosen = zero_shot_pair.scan(s, y, size, PAIR_WIDTHS, workers=workers)
    refits = zero_shot_pair.fit(s, y, size, chosen["W"], chosen["K"])
    ok = np.isfinite(s)
    tpr1, tpr5 = select_llm.tpr_at(s[ok], y[ok], 0.01), select_llm.tpr_at(s[ok], y[ok], 0.05)
    say(f"{METHODS[key]}: W = {chosen['W']:,} bytes, K = {chosen['K']} (validation {chosen['accuracy']:.2f}% on "
        f"{chosen['n_val']:,} training texts not drawn, {len(frame)} cells in the scan)")
    return {"column": col, "sign": sign, "W": chosen["W"], "K": chosen["K"], "validation_accuracy": chosen["accuracy"],
            "n_validation": chosen["n_val"], "n_train": int(ok.sum()), "refits": refits,
            "thresholds": [zero_shot_pair.threshold(r, sign) for r in refits],
            "validation_S": {"tpr1": tpr1, "tpr5": tpr5, "balanced_acc": chosen["accuracy"],
                             "S": select_llm.score_S(tpr1, tpr5, chosen["accuracy"])}}, frame


def apply_pair(rule: dict, test: pd.DataFrame) -> dict:
    s = rule["sign"] * test[rule["column"]].to_numpy(dtype=float)
    return {"score": s, "pred": (zero_shot_pair.decisions(rule["refits"], s) > 0).astype(int)}


def fit_classifier(key: str, val: pd.DataFrame) -> dict:
    """The threshold of a fine-tuned classifier on its validation texts, and its validation score S (at 0)."""
    s, y = val[CLASSIFIERS[key]].to_numpy(dtype=np.float64), val["label"].to_numpy(dtype=int)
    m = select_llm.measures(s, y, s > 0)
    return {"column": CLASSIFIERS[key], "threshold": fit_threshold(s, y), "n_validation": int(len(s)),
            "validation_S": {"tpr1": m["tpr1"], "tpr5": m["tpr5"], "balanced_acc": m["balanced_accuracy"],
                             "S": select_llm.score_S(m["tpr1"], m["tpr5"], m["balanced_accuracy"])}}


def fit_gzip(val: pd.DataFrame) -> dict:
    """k and its threshold, chosen on the validation queries."""
    y = val["label"].to_numpy(dtype=int)
    best = None
    for k in GZIP_KS:
        dv = val[f"gzip_knn_k{k}"].to_numpy(dtype=np.float64)
        thr = fit_threshold(dv, y)
        acc = 100.0 * float(np.mean((dv > thr).astype(int) == y))
        if best is None or acc > best[2]:
            best = (k, thr, acc)
    k, thr, acc = best
    say(f"gzip-kNN: k = {k}, threshold {thr!r} (validation {acc:.2f}% on {len(y):,} queries)")
    return {"column": f"gzip_knn_k{k}", "k": k, "threshold": thr, "validation_accuracy": acc, "n_validation": int(len(y))}


# ---------------------------------------------------------------------------------- the tables
def evaluate(folder: Path, args) -> dict:
    """{"tables": {(method, test set): values}, "measures": {(method, test set): measures}, "rules", "models", "scans",
    "counts", "windows", "scored"} for the eight methods and the two test sets."""
    train = read(folder, "train_values.csv.gz")
    if "fit_order" in train and not np.array_equal(train["fit_order"].to_numpy(), np.arange(len(train))):
        raise SystemExit("STOP: the rows of train_values.csv.gz are not in the order of the fit (fit_order)")
    val = read(folder, "validation_scores.csv.gz")
    gzv = read(folder, "gzip_knn_validation.csv.gz")
    say(f"read {len(train):,} training texts, {len(val):,} validation texts of the classifiers, {len(gzv):,} validation "
        "queries of gzip-kNN")
    rules, models, scans = {}, {}, {}
    model = fit_ours(train, args)
    models["ours"] = model
    v = ours_validation(model, train)
    rules["ours"] = {"language_model": LANGUAGE_MODELS["ours"], "model": "ours.json", "W": int(model["tier_bytes"]),
                     "K": int(model["k_cr"]), "refits": len(model["refits"]["irc"]),
                     "automaton_calls_training": int(model["irc_called_train"]),
                     "validation_S": None if v is None else {"tpr1": v["tpr1"], "tpr5": v["tpr5"],
                                                             "balanced_acc": v["balanced_accuracy"], "S": v["S"],
                                                             "n_validation": v["n_val"]}}
    for key in PAIRS:
        rule, scans[key] = fit_pair(key, train, args.workers)
        rules[key] = {"language_model": LANGUAGE_MODELS[key], **rule}
    for key in CLASSIFIERS:
        rules[key] = {"language_model": LANGUAGE_MODELS[key], **fit_classifier(key, val)}
    rules["gzip"] = fit_gzip(gzv)
    del train, val, gzv

    test = read_test(folder)
    say(f"read {len(test):,} test texts")
    if rules["gzip"]["column"] not in test:
        raise SystemExit(f"STOP: the test files hold no {rules['gzip']['column']}, the k that validation picks")
    per_text = {"ours": apply_ours(model, test)}
    for key in PAIRS:
        per_text[key] = apply_pair(rules[key], test)
    for key in CLASSIFIERS:
        s = test[CLASSIFIERS[key]].to_numpy(dtype=float)
        per_text[key] = {"score": s, "pred": (s > rules[key]["threshold"]).astype(int)}
    s = test[rules["gzip"]["column"]].to_numpy(dtype=float)
    per_text["gzip"] = {"score": s, "pred": (s > rules["gzip"]["threshold"]).astype(int)}
    say("decisions of every method on the test texts")

    y, ds = test["label"].to_numpy(dtype=int), test["dataset"].astype(str).to_numpy().astype(object)
    size = test["n_bytes"].to_numpy()
    sets = {"a": test["in_a"].to_numpy() == 1, "b": np.ones(len(test), dtype=bool)}
    res = {"measures": {}, "tables": {}, "rules": rules, "models": models, "scans": scans, "counts": {}, "scored": {},
           "windows": {k: (None, None) for k in METHODS}}
    res["windows"]["ours"] = (int(model["tier_bytes"]), int(model["k_cr"]))
    for key in PAIRS:
        res["windows"][key] = (int(rules[key]["W"]), int(rules[key]["K"]))
    rules["length"] = {}
    for s_name, m in sets.items():
        res["counts"][s_name] = {"All": int(m.sum()), "AI": int((m & (y == 1)).sum()),
                                 **{d: int((m & (ds == d)).sum()) for d in DATASETS}}
        calls = per_text["ours"]["called"][m]
        say(f"test set ({s_name}): {int(m.sum()):,} texts. The automaton of our method calls {int(calls.sum()):,} of "
            f"them ({int((calls & (y[m] == 0)).sum()):,} Human)")
        for key in METHODS:
            if key == "length":
                score, pred = length_only.median_cut(size[m])
                rules["length"][s_name] = {"cut_bytes": float(score[pred == 1].min())}
                vals = summary(y[m], ds[m], score, pred)
            else:
                t = per_text[key]
                vals = summary(y[m], ds[m], t["score"][m], t["pred"][m], None if "called" not in t else t["called"][m])
                res["scored"][(key, s_name)] = int(np.isfinite(np.asarray(t["score"], dtype=float).reshape(len(y), -1)[m, 0]).sum())
            res["measures"][(key, s_name)] = vals
            res["tables"][(key, s_name)] = table_values(vals)
        say(f"test set ({s_name}): the measures of the eight methods")
    for (key, s_name), n in res["scored"].items():
        if n < res["counts"][s_name]["All"]:
            print(f"  {METHODS[key]}: {res['counts'][s_name]['All'] - n:,} texts of test set ({s_name}) have no score "
                  "and are left out of its measures")
    return res


def table_cells(res: dict) -> dict:
    """{(table, test set, row, column): (value, as printed in the paper)}: every number of Tables 1 and 2, keyed as in
    tests/paper_tables.json."""
    out = {}

    def put(t, s, row, col, value, printed=None):
        out[(t, s, row, col)] = (value, f"{value:.2f}" if printed is None else printed)

    for s in TEST_SETS:
        c = res["counts"][s]
        for t in (1, 2):
            put(t, s, "Test set", "texts", c["All"], f"{c['All']:,}")
            if c["AI"] != c["All"] - c["AI"]:                  # a set that is not balanced gives its share of AI texts
                put(t, s, "Test set", "AI (%)", 100.0 * c["AI"] / c["All"], f"{100.0 * c['AI'] / c['All']:.1f}")
        for d in DATASETS:
            put(1, s, "Texts", d, c[d], f"{c[d]:,}")
        for key, name in METHODS.items():
            v = res["tables"][(key, s)]
            w, k = res["windows"][key]
            if w is not None:
                put(1, s, name, "window (bytes)", w, f"{w:,}")
                put(1, s, name, "K", k, f"{k}")
            for d in DATASETS:
                if s == "a":
                    put(1, s, name, d, v[(d, "accuracy")])
                else:
                    put(1, s, name, d, v[(d, "balanced_accuracy")])
            for col, m in TABLE2:
                put(2, s, name, col, v[m])
    return out


def heading(res: dict, s: str) -> str:
    c = res["counts"][s]
    share = f" ({100.0 * c['AI'] / c['All']:.1f}% AI)" if c["AI"] != c["All"] - c["AI"] else ""
    return f"{TEST_SETS[s]}: {c['All']:,} texts{share}"


def print_tables(res: dict, cells: dict) -> None:
    print("\nTable 1. Balanced accuracy (%) on each of the five unseen datasets. The accuracy (ACC) on test set (b), "
          "in parentheses, is not in the paper's table")
    print(f"{'':<29}{'TRAIN':>13}   TEST Balanced ACC (ACC)")
    print(f"{'Method':<29}{'window':>8}{'K':>5}" + "".join(f"{d:>15}" for d in DATASETS))
    for s in TEST_SETS:
        print(heading(res, s))
        print(f"{'Texts':<29}{'':>13}" + "".join(f"{cells[(1, s, 'Texts', d)][1]:>15}" for d in DATASETS))
        for key, name in METHODS.items():
            w, k = res["windows"][key]
            w, k = (f"{w:,}", str(k)) if w is not None else ("n/a" if key == "length" else "none", "n/a")
            row = [cells[(1, s, name, d)][1] + ("" if s == "a" else f" ({res['tables'][(key, s)][(d, 'accuracy')]:.2f})")
                   for d in DATASETS]
            print(f"{name:<29}{w:>8}{k:>5}" + "".join(f"{x:>15}" for x in row))
    print("\nTable 2. All the texts of each test set (%). A dataset-macro value is the mean over the five datasets")
    print(f"{'':<29}{'':>7}" + f"{'Dataset-macro':>15}" * 3)
    print(f"{'Method':<29}{'FPR':>7}{'Balanced ACC':>15}{'F1':>15}{'Macro-F1':>15}{'TPR@FPR=1%':>12}"
          f"{'TPR@FPR=5%':>12}{'S':>8}")
    for s in TEST_SETS:
        print(heading(res, s))
        for name in METHODS.values():
            g = [cells[(2, s, name, col)][1] for col, _m in TABLE2]
            print(f"{name:<29}" + "".join(f"{x:>{w}}" for x, w in zip(g, (7, 15, 15, 15, 12, 12, 8))))
    print("\nBeside Table 2, not in the paper's table (%): the values on all the texts of a test set at once, and AUROC")
    print(f"{'':<29}{'Dataset-macro':>15}{'':>9}{'':>14}{'':>9}{'':>10}{'Dataset-macro':>15}")
    print(f"{'Method':<29}{'ACC':>15}{'ACC':>9}{'Balanced ACC':>14}{'F1':>9}{'Macro-F1':>10}{'AUROC':>15}{'AUROC':>9}")
    for s in TEST_SETS:
        print(heading(res, s))
        for key, name in METHODS.items():
            v = res["tables"][(key, s)]
            print(f"{name:<29}" + "".join(f"{v[m]:>{w}.2f}" for (_c, m), w in zip(BESIDE2, (15, 9, 14, 9, 10, 15, 9))))


def print_validation(res: dict) -> None:
    print("\nValidation score S of the language model of each method, in % (S = (TPR@FPR=1% + TPR@FPR=5% + balanced "
          "accuracy) / 3 on its validation texts, select_llm.py)")
    print(f"{'Method':<29}{'TPR@FPR=1%':>12}{'TPR@FPR=5%':>12}{'Bal. ACC':>10}{'S':>8}")
    for key in LANGUAGE_MODELS:
        v = res["rules"][key].get("validation_S")
        if v is not None:
            print(f"{METHODS[key]:<29}{v['tpr1']:>12.2f}{v['tpr5']:>12.2f}{v['balanced_acc']:>10.2f}{v['S']:>8.2f}")


def check_paper(cells: dict, path: Path) -> list:
    """The numbers of the paper (tests/paper_tables.json) that the computed ones do not give as printed."""
    paper = json.loads(path.read_text(encoding="utf-8"))
    values = paper["values"]
    bad = []
    for e in values:
        key = (e["table"], e["test_set"], e["row"], e["column"])
        got = cells.get(key, (None, "(missing)"))[1]
        if got != e["printed"]:
            bad.append(f"Table {key[0]}, test set ({key[1]}), {key[2]}, {key[3]}: {got} against {e['printed']}")
    if len(values) != paper.get("count", len(values)):
        bad.append(f"{path.name} holds {len(values)} values, not {paper['count']}")
    print(f"\ncheck against the paper ({path.name}): {len(values) - len(bad)} of {len(values)} numbers of Tables 1 and 2 "
          "equal as printed")
    for line in bad:
        print("  differs:", line)
    return bad


def write_results(res: dict, folder: Path) -> None:
    """table1.csv and table2.csv: the values of the two tables, unrounded (the paper prints two decimals)."""
    folder.mkdir(parents=True, exist_ok=True)

    def num(x):
        return "" if x is None else str(int(x)) if isinstance(x, (int, np.integer)) else repr(float(x))

    rows1 = []
    for s in TEST_SETS:
        c = res["counts"][s]
        rows1.append([s, "Texts", None, None] + [c[d] for d in DATASETS] + [None] * 5)
        for key, name in METHODS.items():
            v = res["tables"][(key, s)]
            w, k = res["windows"][key]
            first = [v[(d, "accuracy" if s == "a" else "balanced_accuracy")] for d in DATASETS]
            rows1.append([s, name, w, k] + first + [None if s == "a" else v[(d, "accuracy")] for d in DATASETS])
    head1 = ["test_set", "method", "train_window_bytes", "train_K"] + DATASETS + [f"{d}_ACC" for d in DATASETS]
    rows2 = [[s, name] + [None if (s == "a" and m in ("accuracy", "accuracy_macro")) else res["tables"][(key, s)][m]
                          for _c, m in TABLE2 + BESIDE2] for s in TEST_SETS for key, name in METHODS.items()]
    head2 = ["test_set", "method", "FPR", "balanced_ACC_macro", "F1_macro", "MacroF1_macro", "TPR_at_FPR_1", "TPR_at_FPR_5",
             "S", "ACC_macro", "ACC", "balanced_ACC", "F1", "MacroF1", "AUROC_macro", "AUROC"]
    for name, head, rows in (("table1.csv", head1, rows1), ("table2.csv", head2, rows2)):
        lines = [",".join(head)] + [",".join(str(x) if isinstance(x, str) else num(x) for x in r) for r in rows]
        (folder / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    say(f"written {folder / 'table1.csv'} and {folder / 'table2.csv'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", required=True, help="the folder of the per-text values and scores (csv/per_text)")
    ap.add_argument("--check", nargs="?", const=str(HERE / "tests" / "paper_tables.json"), default="",
                    help="compare with the numbers printed in the paper (default file: tests/paper_tables.json)")
    ap.add_argument("--results", default="", help="a folder for table1.csv and table2.csv")
    ap.add_argument("--models", default="", help="a folder for the fitted models (ours.json, decision_rules.json)")
    ap.add_argument("--out", default="", help="a CSV of every measure")
    ap.add_argument("--ours-model", default="", help="the model of our method (default: fitted here)")
    ap.add_argument("--workers", type=int, default=3, help="processes for the scans of W and K (0: none)")
    args = ap.parse_args(argv)
    res = evaluate(Path(args.scores), args)
    cells = table_cells(res)
    print_tables(res, cells)
    print_validation(res)
    if args.results:
        write_results(res, Path(args.results))
    if args.out:
        rows = [{"test_set": s, "method": METHODS[k], "group": g, "measure": m, "value": v}
                for (k, s), vals in res["measures"].items() for (g, m), v in vals.items()]
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
    if args.models:
        folder = Path(args.models)
        folder.mkdir(parents=True, exist_ok=True)
        if not args.ours_model:
            (folder / "ours.json").write_text(json.dumps(res["models"]["ours"], indent=1), encoding="utf-8")
        (folder / "decision_rules.json").write_text(json.dumps(res["rules"], indent=1), encoding="utf-8")
        for key, frame in res["scans"].items():
            frame.to_csv(folder / f"scan_{key}.csv", index=False)
        say(f"written the fitted models into {folder}")
    if args.check:
        return 1 if check_paper(cells, Path(args.check)) else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Tables 1 and 2 of the paper, computed from the stored per-text values and scores of every method.

Needs numpy and pandas only: nothing here reads a text or runs a language model. The folder of scores (--scores)
holds, for the 425,160 test texts of the two test protocols and for the training and validation texts of the
methods, the SHA-256 digest of every text, its label (1 AI, 0 Human), its dataset and the values or scores of every
method (the files are listed below). From them this script fits our method (methods/ours.py: the combined IRC
automaton and the 10 refits of the calibrated pair at W = 775 bytes and K = 31) and the decision rules of the other
methods, and reports on each protocol the accuracy on each of the five test datasets (Table 1) and, on all its
texts, TPR@FPR=1%, TPR@FPR=5%, the dataset-macro accuracy, the accuracy, the dataset-macro AUROC and the AUROC
(Table 2).

The two test protocols: (a) the 386,586 test texts balanced between Human and AI in every 1,000-byte window
(in_a = 1) and (b) the 325,766 test texts matched by length within each dataset (in_b = 1).

The methods and their decision rules (every method except Binoculars and Length only is trained on MAGE only):
  Our method (Ettin-150M)      ours.fit on the training rows of ours_values (or the model of --ours-model). A text is
                               AI when the automaton calls it (one IRC stage per text) or when the decision value of
                               the calibrated pair is above 0; each measure is the mean over the 10 refits. For AUROC
                               and TPR, the texts that the automaton calls rank above all the others, and each of the
                               two groups is ordered by the decision value.
  Binoculars (Falcon-7B)       the released score (lower = AI) with the released threshold of its accuracy mode,
                               0.9015310749276843: AI below it. Nothing is fitted.
  LoRA classifier (Falcon-7B), GPTTrace-1B (Ettin-1B), DeBERTa-v3-large
                               the score of the fine-tuned classifier (the logit of AI minus the logit of Human): AI
                               above the threshold with the highest accuracy on the validation hold-out of the
                               fine-tuning (14,582 MAGE texts).
  Fast-DetectGPT (Falcon-7B)   the criterion z (higher = AI). 10 refits, each a logistic regression (C = 1, the
                               intercept not penalized) on the standardized z of its draw of K = 10 Human and 10 AI
                               texts from every 1,725-byte window of the training set (the CR sample of refit r of
                               our method at that window and K: the rows train_fdg_r0 .. train_fdg_r9); AI when its
                               decision value is above 0; each measure is the mean over the refits.
  gzip-kNN                     the decision value of methods/gzip_knn.py. For every k from 1 to 64, the threshold with
                               the highest accuracy on the 10,000 validation queries (MAGE texts scored without
                               themselves); the k with the highest of these accuracies (the smallest of equal ones)
                               and its threshold decide: AI above the threshold.
  Length only                  no label is read: AI when the 50-byte length step of a text, 50 floor(n_bytes / 50), is
                               at least the step that splits the texts of the protocol most nearly in half
                               (methods/length_only.py).
A text without a finite score is left out of every measure of that method (Fast-DetectGPT: 11 texts of protocol (a)
and 9 of (b); Binoculars: 1 text of (a)).

The measures, in %: ACC, FPR and FNR; AUROC, the rank statistic with tied scores sharing their average rank;
TPR@FPR=f, the share of the AI texts whose score is above the (floor(f n_H) + 1)-th highest score of the n_H Human
texts. Each is computed on all the texts of a protocol and on each dataset alone; a dataset-macro value is the mean
over the five datasets.

Files of the folder of scores (csv.gz; label 1 = AI, 0 = Human; role train / validation / test):
  test_texts.csv.gz             text_sha256, dataset, label, n_bytes, in_a, in_b
  ours_values.csv.gz            text_sha256, role, dataset, label, n_bytes and the values of ours_features.py
                                (h_adj_bits, entropy_bits, entropy_bits_alpha1, eof_bits, atemp_bits, alpha_best,
                                temperature_star, temperature_gain_pct); the training rows in the order of the fit
  falcon_scores.csv.gz          text_sha256, role (test, and train_fdg_r0 .. train_fdg_r9 or train), dataset, label,
                                fast_detectgpt, binoculars (the rows train: z of the training set, from which the
                                10 draws are made here; the stored scores of the paper hold the draws themselves)
  lora-falcon-7b_scores.csv.gz, gpttrace-1b_scores.csv.gz, deberta-v3-large_scores.csv.gz
                                text_sha256, role (validation, test), dataset, label, score
  gzip_knn_scores.csv.gz        text_sha256, role (validation, test), dataset, label, k1 .. k64 (the decision value
                                with k neighbours; the test rows need only the column of the k that validation picks)

    python evaluate.py --scores SCORES_DIR [--out results.csv] [--models models] [--ours-model models/ours.json]
                       [--check tests/paper_tables.json] [--irc-stages one_stage|two_stages]

--out writes every measure (method, protocol, group, metric, value); --models writes the fitted rules
(decision_rules.json, and ours.json when our method is fitted here); --ours-model reads the model of our method
instead of fitting it; --check compares the two tables with the values printed in the paper and exits with 1 when
one of them differs at two decimals; --irc-stages decides our method with another rule of the automaton (see
irc_pre_classification/combined_irc.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "methods"))
import length_only  # noqa: E402
import ours  # noqa: E402

DATASETS = ["GPT-wiki-intro", "HC3", "IDMGSP", "M4GT-Bench", "RAID"]
GROUPS = ["All"] + DATASETS
METRICS = ["accuracy", "FPR", "FNR", "AUROC", "TPR@FPR=5%", "TPR@FPR=1%"]
PROTOCOLS = {"a": ("in_a", "(a) Balanced in 1,000-byte windows"), "b": ("in_b", "(b) Matched by length within each dataset")}
METHODS = {"ours": "Our method (Ettin-150M)", "bino": "Binoculars (Falcon-7B)", "lora": "LoRA classifier (Falcon-7B)",
           "gpttrace": "GPTTrace-1B (Ettin-1B)", "fdg": "Fast-DetectGPT (Falcon-7B)", "deberta": "DeBERTa-v3-large",
           "gzip": "gzip-kNN", "length": "Length only"}           # the order of the tables of the paper
TRAIN_WINDOW = {"ours": ("775", "31"), "bino": ("n/a", "n/a"), "lora": ("none", "n/a"), "gpttrace": ("none", "n/a"),
                "fdg": ("1,725", "10"), "deberta": ("none", "n/a"), "gzip": ("none", "n/a"), "length": ("n/a", "n/a")}
ENCODERS = {"lora": "lora-falcon-7b", "gpttrace": "gpttrace-1b", "deberta": "deberta-v3-large"}
BINOCULARS_THRESHOLD = 0.9015310749276843      # the released threshold of the 'accuracy' mode of Binoculars
FDG_REFITS, FDG_WINDOW, FDG_K = 10, 1725, 10   # the refits of Fast-DetectGPT and the window and K of their draws
GZIP_KS = range(1, 65)
C = 1.0                 # the inverse L2 strength of the logistic regression of Fast-DetectGPT
NEWTON_STEPS = 100
RULES = {}              # the fitted decision rules, as plain numbers (written with --models)


# ---------------------------------------------------------------------------------- the measures
def auroc(is_ai, score) -> float:
    """The rank statistic: (sum of the ranks of the AI texts - n_AI (n_AI + 1) / 2) / (n_AI n_HUMAN), tied scores
    sharing their average rank; NaN without texts of both labels."""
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
    when its score is strictly above it; NaN when a label has fewer than 20 texts."""
    h = np.sort(s[y == 0])[::-1]
    a = s[y == 1]
    if len(h) < 20 or len(a) < 20:
        return float("nan")
    k = int(np.floor(fpr * len(h)))
    thr = h[k] if k < len(h) else -np.inf
    return float(np.mean(a > thr))


def measures(y, score, called, ds, pred) -> dict:
    """{(group, measure): value in %} of one decision rule: the texts that the IRC automaton calls are AI and, for
    AUROC and TPR, stand above every other text in the order of the score; a text without a finite score is left out."""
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
    """The measures of a method on some texts: score and pred are [texts] or [texts, refits]; each measure is the
    mean over the refits, and the macro-average is taken of these means."""
    score = np.asarray(score, dtype=float).reshape(len(y), -1)
    pred = np.asarray(pred).reshape(len(y), -1)
    called = np.zeros(len(y), dtype=bool) if called is None else np.asarray(called, dtype=bool)
    per = [measures(y, score[:, min(r, score.shape[1] - 1)], called, ds, pred[:, r]) for r in range(pred.shape[1])]
    return with_macro({k: float(np.mean([p[k] for p in per])) for k in per[0]})


# ---------------------------------------------------------------------------------- the small decision rules
def logistic_fit(features, is_ai) -> np.ndarray:
    """[b, w]: the minimum of sum_i log(1 + exp(-s_i (b + w . f_i))) + ||w||^2 / (2 C), s_i = +1 for AI and -1 for
    Human, the intercept not penalized; Newton steps from 0, each halved until the objective does not grow."""
    A = np.column_stack([np.ones(len(features)), np.asarray(features, dtype=float)])
    y = np.asarray(is_ai, dtype=float)
    sign = 2.0 * y - 1.0
    reg = np.eye(A.shape[1]) / C
    reg[0, 0] = 0.0

    def objective(w):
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


class ScoreRule:
    """A logistic regression on one standardized score: AI when its decision value is above 0."""

    def __init__(self, score, is_ai):
        x = np.asarray(score, dtype=float)[:, None]
        lab = np.asarray(is_ai).astype(int)
        self.center, self.scale = x.mean(axis=0), x.std(axis=0)
        self.scale[~(self.scale > 0)] = 1.0
        self.w = logistic_fit((x - self.center) / self.scale, lab)

    def decision(self, score) -> np.ndarray:
        x = np.asarray(score, dtype=float)[:, None]
        return self.w[0] + ((x - self.center) / self.scale) @ self.w[1:]


def fit_threshold(score, is_ai) -> float:
    """The threshold with the highest accuracy on these texts, a text being AI when its score is ABOVE it. Candidates:
    just below the smallest score, the midpoints between consecutive distinct scores, the largest score; among equal
    bests the one nearest to 0, then the smaller."""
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


# ---------------------------------------------------------------------------------- the methods
def read(scores: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(scores / name, dtype={"text_sha256": str})


def test_part(frame: pd.DataFrame, test: pd.DataFrame, columns) -> pd.DataFrame:
    """The test rows of a file in the order of test_texts.csv.gz (a text that has no row gets NaN scores)."""
    t = frame[frame["role"] == "test"].drop_duplicates("text_sha256").set_index("text_sha256")
    part = t.reindex(test["text_sha256"])[list(columns)].reset_index()
    return part


def method_ours(scores: Path, test: pd.DataFrame, args) -> dict:
    v = read(scores, "ours_values.csv.gz")
    train = v[v["role"] == "train"].reset_index(drop=True)
    path = Path(args.ours_model) if args.ours_model else None
    if path is not None and path.is_file():
        model = json.loads(path.read_text(encoding="utf-8"))
        print(f"our method: the model of {path.name}", flush=True)
    else:
        model = ours.fit(train)
        print(f"our method: fitted on {len(train):,} training texts (W = {model['tier_bytes']} bytes, K = {model['k_cr']}); "
              f"the automaton calls {model['irc_called_train']:,} of them", flush=True)
        if args.models:
            Path(args.models).mkdir(parents=True, exist_ok=True)
            (Path(args.models) / "ours.json").write_text(json.dumps(model, indent=1), encoding="utf-8")
    part = test_part(v, test, list(ours.IRC_COLUMNS) + ["h_adj_bits"])
    part["n_bytes"] = test["n_bytes"].to_numpy()
    if not np.isfinite(part[["h_adj_bits"] + list(ours.IRC_COLUMNS)].to_numpy(dtype=float)).all():
        raise SystemExit("STOP: a test text has no values of our method")
    d = ours.decisions(model, part, "irc")
    calls = ours.called(model, part, stages=args.irc_stages)
    RULES["ours"] = {"model": "ours.json (methods/ours.py)", "window": model["tier_bytes"], "K": model["k_cr"],
                     "refits": d.shape[1], "irc_stages": args.irc_stages or "as stored (one_stage by default)"}
    return {"score": d, "pred": np.where(calls[:, None], 1, (d > 0).astype(int)), "called": calls}


def method_binoculars(scores: Path, test: pd.DataFrame, f: pd.DataFrame) -> dict:
    raw = test_part(f, test, ["binoculars"])["binoculars"].to_numpy(dtype=float)
    RULES["bino"] = {"rule": "AI when the released Binoculars score is below the threshold", "threshold": BINOCULARS_THRESHOLD}
    return {"score": -raw, "pred": (raw < BINOCULARS_THRESHOLD).astype(int)}


def fdg_draws(scores: Path, f: pd.DataFrame) -> list:
    """The training texts of the 10 refits of Fast-DetectGPT: the stored draws (role train_fdg_r0 .. r9) or, when the
    file holds z for the training set instead (role train), the draws made here: refit r takes the CR sample of
    ours.samples, K = 10 Human and 10 AI texts from every 1,725-byte window of the training set in the order of the fit
    (the order of the training rows of ours_values), with the seed of refit r of our method. The stored draws of the
    paper are these samples."""
    stored = [f[f["role"] == f"train_fdg_r{r}"] for r in range(FDG_REFITS)]
    if all(len(d) for d in stored):
        return stored
    train = read(scores, "ours_values.csv.gz")
    train = train[train["role"] == "train"][["text_sha256", "label", "n_bytes"]].reset_index(drop=True)
    z = f[f["role"] == "train"].drop_duplicates("text_sha256").set_index("text_sha256")["fast_detectgpt"]
    train["fast_detectgpt"] = z.reindex(train["text_sha256"]).to_numpy()
    win, y = train["n_bytes"].to_numpy() // FDG_WINDOW, train["label"].to_numpy(dtype=int)
    return [train.iloc[ours.samples(win, y, FDG_K, ours.SEED + ours.REFIT_STEP * (r + 1))[0]] for r in range(FDG_REFITS)]


def method_fdg(scores: Path, test: pd.DataFrame, f: pd.DataFrame) -> dict:
    z = test_part(f, test, ["fast_detectgpt"])["fast_detectgpt"].to_numpy(dtype=float)
    pred = np.empty((len(z), FDG_REFITS), dtype=int)
    RULES["fdg"] = {"rule": "logistic regression on the standardized z; AI when the decision value is above 0",
                    "window": FDG_WINDOW, "K": FDG_K, "refits": []}
    for r, tr in enumerate(fdg_draws(scores, f)):
        s, y = tr["fast_detectgpt"].to_numpy(dtype=float), tr["label"].to_numpy(dtype=int)
        has = np.isfinite(s)
        rule = ScoreRule(s[has], y[has])
        pred[:, r] = (rule.decision(np.where(np.isfinite(z), z, 0.0)) > 0).astype(int)
        RULES["fdg"]["refits"].append({"n_fit": int(has.sum()), "center": float(rule.center[0]), "scale": float(rule.scale[0]),
                                       "intercept": float(rule.w[0]), "weight": float(rule.w[1])})
    return {"score": z, "pred": pred}


def method_encoder(scores: Path, test: pd.DataFrame, key: str) -> dict:
    f = read(scores, f"{ENCODERS[key]}_scores.csv.gz")
    va = f[f["role"] == "validation"]
    thr = fit_threshold(va["score"].to_numpy(dtype=float), va["label"].to_numpy(dtype=int))
    s = test_part(f, test, ["score"])["score"].to_numpy(dtype=float)
    RULES[key] = {"rule": "AI when the score is above the threshold", "threshold": thr, "n_validation": int(len(va))}
    return {"score": s, "pred": (s > thr).astype(int)}


def method_gzip(scores: Path, test: pd.DataFrame) -> dict:
    f = read(scores, "gzip_knn_scores.csv.gz")
    va = f[f["role"] == "validation"]
    y = va["label"].to_numpy(dtype=int)
    best = None
    for k in GZIP_KS:
        dv = va[f"k{k}"].to_numpy(dtype=float)
        thr = fit_threshold(dv, y)
        acc = float(np.mean((dv > thr).astype(int) == y))
        if best is None or acc > best[2]:
            best = (k, thr, acc)
    k, thr, acc = best
    dec = test_part(f, test, [f"k{k}"])[f"k{k}"].to_numpy(dtype=float)
    if not np.isfinite(dec).all():
        raise SystemExit(f"STOP: the test rows have no decision values for k = {k}, the k that validation picks")
    RULES["gzip"] = {"rule": "AI when the decision value is above the threshold", "k": k, "threshold": thr,
                     "validation_accuracy": 100.0 * acc, "n_validation": int(len(va))}
    return {"score": dec, "pred": (dec > thr).astype(int)}


# ---------------------------------------------------------------------------------- the tables
def evaluate(scores: Path, args) -> dict:
    """{(method, protocol): {(group, metric): value}} for the eight methods and the two protocols."""
    test = read(scores, "test_texts.csv.gz")
    f = read(scores, "falcon_scores.csv.gz")
    per_text = {"ours": method_ours(scores, test, args), "bino": method_binoculars(scores, test, f)}
    for key in ENCODERS:
        per_text[key] = method_encoder(scores, test, key)
    per_text["fdg"] = method_fdg(scores, test, f)
    per_text["gzip"] = method_gzip(scores, test)
    y, ds = test["label"].to_numpy(dtype=int), test["dataset"].astype(str).to_numpy().astype(object)
    out, counts = {}, {}
    for p, (column, _title) in PROTOCOLS.items():
        m = test[column].to_numpy(dtype=int) == 1
        counts[p] = {d: int((m & (ds == d)).sum()) for d in DATASETS} | {"All": int(m.sum())}
        for key in METHODS:
            if key == "length":
                score, pred = length_only.median_cut(test["n_bytes"].to_numpy()[m])
                RULES.setdefault("length", {})[p] = {"rule": "AI when the 50-byte length step is at least the cut",
                                                     "cut_bytes": float(score[pred == 1].min())}
                out[(key, p)] = summary(y[m], ds[m], score, pred)
                continue
            t = per_text[key]
            called = None if t.get("called") is None else t["called"][m]
            out[(key, p)] = summary(y[m], ds[m], t["score"][m], t["pred"][m], called)
            out[(key, p)][("texts", "scored")] = int(np.isfinite(np.asarray(t["score"], dtype=float).reshape(len(y), -1)[m, 0]).sum())
    out["counts"] = counts
    return out


def print_tables(res: dict) -> None:
    counts = res["counts"]
    print("\nTable 1. Accuracy (ACC, %) on each of the five unseen datasets")
    head = f"{'Method':<29}{'window':>8}{'K':>5}" + "".join(f"{d:>16}" for d in DATASETS)
    for p, (_c, title) in PROTOCOLS.items():
        print(f"\n{title}: {counts[p]['All']:,} texts")
        print(head)
        print(f"{'Texts':<29}{'':>8}{'':>5}" + "".join(f"{counts[p][d]:>16,}" for d in DATASETS))
        for key, name in METHODS.items():
            w, k = TRAIN_WINDOW[key]
            print(f"{name:<29}{w:>8}{k:>5}" + "".join(f"{res[(key, p)][(d, 'accuracy')]:>16.2f}" for d in DATASETS))
    print("\nTable 2. All the texts of each protocol (%)")
    cols = [("All", "TPR@FPR=1%"), ("All", "TPR@FPR=5%"), ("Macro-average", "accuracy"), ("All", "accuracy"),
            ("Macro-average", "AUROC"), ("All", "AUROC")]
    head = f"{'Method':<29}" + "".join(f"{h:>14}" for h in ("TPR@FPR=1%", "TPR@FPR=5%", "macro ACC", "ACC", "macro AUROC", "AUROC"))
    for p, (_c, title) in PROTOCOLS.items():
        print(f"\n{title}: {counts[p]['All']:,} texts")
        print(head)
        for key, name in METHODS.items():
            print(f"{name:<29}" + "".join(f"{res[(key, p)][c]:>14.2f}" for c in cols))


def check_paper(res: dict, path: Path) -> list:
    """The values of the paper (a JSON of the two tables) that the computed ones do not give at two decimals."""
    paper = json.loads(path.read_text(encoding="utf-8"))
    bad, n = [], 0
    for entry in paper["values"]:
        got = res[(entry["method"], entry["protocol"])][(entry["group"], entry["metric"])]
        n += 1
        if f"{got:.2f}" != f"{entry['value']:.2f}":
            bad.append(f"{METHODS[entry['method']]}, ({entry['protocol']}), {entry['group']} {entry['metric']}: "
                       f"{got:.4f} against {entry['value']:.2f}")
    print(f"\ncheck against the paper ({path.name}): {n - len(bad)} of {n} values equal at two decimals")
    for line in bad:
        print("  differs:", line)
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", required=True, help="the folder of the stored per-text values and scores")
    ap.add_argument("--out", default="", help="a CSV of every measure")
    ap.add_argument("--models", default="", help="a folder for the fitted rules (decision_rules.json, ours.json)")
    ap.add_argument("--ours-model", default="", help="the model of our method (default: fitted here)")
    ap.add_argument("--check", nargs="?", const=str(HERE / "tests" / "paper_tables.json"), default="",
                    help="compare with the values of the paper (default file: tests/paper_tables.json)")
    ap.add_argument("--irc-stages", default=None, choices=("one_stage", "two_stages"),
                    help="the rule of the IRC automaton for the decisions (default: as stored, one_stage)")
    args = ap.parse_args(argv)
    res = evaluate(Path(args.scores), args)
    print_tables(res)
    if args.out:
        rows = [{"method": METHODS[k], "protocol": p, "group": g, "metric": m, "value": v}
                for key, vals in res.items() if isinstance(key, tuple) for k, p in [key] for (g, m), v in vals.items()]
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False, float_format="%.17g")
    if args.models:
        Path(args.models).mkdir(parents=True, exist_ok=True)
        (Path(args.models) / "decision_rules.json").write_text(json.dumps(RULES, indent=1), encoding="utf-8")
    if args.check:
        return 1 if check_paper(res, Path(args.check)) else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

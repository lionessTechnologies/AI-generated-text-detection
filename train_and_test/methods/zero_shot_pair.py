"""Fast-DetectGPT and Binoculars, each with one base language model in both of its roles (Section III of the
paper): Falcon-7B (tiiuae/falcon-7b, in float16) for Fast-DetectGPT and Ettin-150M (jhu-clsp/ettin-decoder-150m, in
float32) for Binoculars, the models that their validation on MAGE picks (select_llm.py). One run of this file gives
both scores of every text with one model.

Fast-DetectGPT, the analytic criterion of Bao et al. (ICLR 2024). The token ids x_0 .. x_{n-1} are those of the whole
text, cut only at the 2,048 tokens of the context, without special tokens (a model whose tokenizer puts start tokens
before a text by default, as the Ettin decoders put [CLS], reads the text behind them, and x_0 is then a label too).
The logits of the model at the positions 0 .. n-2 predict the labels x_1 .. x_{n-1}, and every sum is in float64:

    lprobs = log_softmax(logits)           p = softmax(logits)
    ll     = sum_t lprobs_t[x_{t+1}]
    mean   = sum_t sum_v p_t[v] lprobs_t[v]
    var    = sum_t ( sum_v p_t[v] lprobs_t[v]^2 - (sum_v p_t[v] lprobs_t[v])^2 )
    z      = (ll - mean) / sqrt(var)                                       higher = AI

A text has no z when its tokens do not give the text back byte for byte, when the end-of-sequence token occurs in it,
or when it has fewer than two tokens.

Binoculars, Hans et al. (ICML 2024), as its released code computes the score (github.com/ahans30/Binoculars, written
here again from its description): the tokens of the tokenizer with its defaults, cut to the first 512, and one text
per forward pass, so nothing is padded:

    ppl    = the mean over the L - 1 positions of the cross-entropy of the logits at t against the token at t + 1
    x_ppl  = the mean over the L positions of the cross-entropy of the logits against the softmax of the logits (with
             one model in both roles, the entropy of its prediction)
    score  = ppl / x_ppl                                                    lower = AI

The threshold released with Binoculars is not used.

The decision rule of both methods (NumPy only, applied by evaluate.py): a logistic regression (C = 1, the intercept
not penalized) on the standardized score with the sign of SIGN (so that it grows with AI), fitted on K Human and K AI
texts of every W-byte window of the training set. There are 10 refits (seeds 42 + 7919 (r + 1)), and a text is AI when
the decision value is above 0. scan() and choose() pick W and K by validation on the training texts not drawn: every
window from 2,000 down to 50 bytes in steps of 25 (W = 0 is computed, never chosen), 12 values of K from 10 to half
the smaller class of the smallest window, 10 draws per cell (seeds 42 + 1000 r + g). The choice is the best K of a
window (the smaller of equal accuracies), then the best window rounded to two decimals (the narrower of equal ones). A
training text without a finite score is left out first. In the paper (PAPER), Fast-DetectGPT (Falcon-7B) has W = 1,825
bytes, K = 25 and validation 67.75%, and Binoculars (Ettin-150M) has W = 1,750 bytes, K = 26 and validation 66.22%.

    python zero_shot_pair.py --model tiiuae/falcon-7b --dtype fp16 --texts ../data/test.csv --out falcon-7b_test.csv
    python zero_shot_pair.py --model jhu-clsp/ettin-decoder-150m --texts ../data/test.csv --out ettin-150m_test.csv

The input CSV has the columns text_sha256 and text. The output has one row per text: text_sha256, n_labels, ll, mean,
var, fast_detectgpt, binoculars, ppl, x_ppl, n_tokens (the tokens of the Binoculars score, at most 512). A run that is
started again goes on after the rows already written.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ours  # noqa: E402   the draws (pools, grid, draw), the seeds and the logistic fit, shared with our method

MAX_TOKENS = 2048              # Fast-DetectGPT: the whole text, up to the context of the model
BINOCULARS_TOKENS = 512        # Binoculars: max_token_observed of its released code
NAN = float("nan")
COLUMNS = ["text_sha256", "n_labels", "ll", "mean", "var", "fast_detectgpt", "binoculars", "ppl", "x_ppl", "n_tokens"]
SIGN = {"fast_detectgpt": 1.0, "binoculars": -1.0}         # the score of the rule grows with AI
PAPER = {"fast_detectgpt": {"model": "tiiuae/falcon-7b", "dtype": "fp16", "W": 1825, "K": 25},
         "binoculars": {"model": "jhu-clsp/ettin-decoder-150m", "dtype": "fp32", "W": 1750, "K": 26}}
WIDTHS = (0,) + ours.WIDTHS    # W = 0 (no window: computed, never chosen) and 2,000, 1,975, ..., 50 bytes


# ---------------------------------------------------------------------------------- the released Binoculars score
def perplexity(input_ids, attention_mask, logits):
    """Per text: the mean over its L - 1 positions of the cross-entropy of the logits at t against the token at t + 1
    (metrics.perplexity of the released code)."""
    import torch

    shifted_logits = logits[..., :-1, :].contiguous()
    shifted_labels = input_ids[..., 1:].contiguous()
    shifted_mask = attention_mask[..., 1:].contiguous()
    ce = torch.nn.functional.cross_entropy(shifted_logits.transpose(1, 2), shifted_labels, reduction="none")
    return ((ce * shifted_mask).sum(1) / shifted_mask.sum(1)).to("cpu").float().numpy()


def cross_perplexity(observer_logits, performer_logits, input_ids, pad_token_id):
    """Per text: the mean over its positions that are not the pad token of the cross-entropy of the performer's
    logits against the observer's probabilities (metrics.entropy of the released code)."""
    import torch

    vocab, total = observer_logits.shape[-1], performer_logits.shape[-2]
    p = torch.nn.functional.softmax(observer_logits, dim=-1).view(-1, vocab)
    ce = torch.nn.functional.cross_entropy(input=performer_logits.view(-1, vocab), target=p, reduction="none")
    mask = (input_ids != pad_token_id).type(torch.uint8)
    return ((ce.view(-1, total) * mask).sum(1) / mask.sum(1)).to("cpu").float().numpy()


# ---------------------------------------------------------------------------------- the scores of a text
class ModelPair:
    """One causal language model in both roles of Fast-DetectGPT and Binoculars."""

    def __init__(self, model: str, dtype: str = "fp32", device: str | None = None, max_tokens: int = MAX_TOKENS,
                 binoculars_tokens: int = BINOCULARS_TOKENS):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kind = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        kw = {"dtype": kind} if int(transformers.__version__.split(".")[0]) >= 5 else {"torch_dtype": kind}
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        net = AutoModelForCausalLM.from_pretrained(model, **kw).to(device).eval()
        self._setup(net, AutoTokenizer.from_pretrained(model), max_tokens, binoculars_tokens)

    @classmethod
    def from_loaded(cls, tokenizer, model, max_tokens: int = MAX_TOKENS, binoculars_tokens: int = BINOCULARS_TOKENS):
        """A pair around a model that is loaded already and its tokenizer (which is copied, not changed)."""
        self = object.__new__(cls)
        self._setup(model, tokenizer, max_tokens, binoculars_tokens)
        return self

    def _setup(self, net, tokenizer, max_tokens: int, binoculars_tokens: int) -> None:
        import torch

        self.torch, self.model = torch, net
        self.device = next(net.parameters()).device
        self.tokenizer = copy.deepcopy(tokenizer)        # Fast-DetectGPT: byte-exact tokens, no Unicode normalization
        backend = getattr(self.tokenizer, "backend_tokenizer", None)
        if backend is not None and backend.normalizer is not None:
            backend.normalizer = None
        self.released_tokenizer = copy.deepcopy(tokenizer)   # Binoculars: the tokenizer as released, its defaults
        if not self.released_tokenizer.pad_token:
            self.released_tokenizer.pad_token = self.released_tokenizer.eos_token
        self.max_tokens, self.binoculars_tokens = int(max_tokens), int(binoculars_tokens)
        self._start = None

    def start_ids(self) -> list:
        """The ids that the tokenizer puts before a text by default: none for Falcon, [CLS] for the Ettin decoders
        (found from the default form of a short string, and none when that form does not hold the plain one)."""
        if self._start is None:
            tok = self.tokenizer
            plain = list(tok("a b", add_special_tokens=False)["input_ids"])
            full = list(tok("a b")["input_ids"])
            self._start = []
            for j in range(len(full) - len(plain) + 1):
                if full[j:j + len(plain)] == plain:
                    self._start = full[:j]
                    break
        return self._start

    def token_ids(self, text: str):
        """The ids that the model reads for Fast-DetectGPT (the start tokens, then the tokens of the text), or None when
        the text gets no score (see the first lines)."""
        tok = self.tokenizer
        try:
            ids = tok(text, add_special_tokens=False, split_special_tokens=True)["input_ids"]
        except TypeError:
            ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) < 2 or (tok.eos_token_id is not None and tok.eos_token_id in ids):
            return None
        if tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
            return None
        start = self.start_ids()
        return start + ids[:self.max_tokens - len(start)]

    def fast_detectgpt(self, text: str) -> dict:
        """{"n_labels", "ll", "mean", "var", "fast_detectgpt"} of one text (NaN values without a score)."""
        torch = self.torch
        ids = self.token_ids(text)
        if ids is None:
            return {"n_labels": 0, "ll": NAN, "mean": NAN, "var": NAN, "fast_detectgpt": NAN}
        x = torch.tensor([ids], device=self.device)
        with torch.inference_mode():
            k = max(1, len(self.start_ids()))                         # the first label: the token after the start tokens
            logits = self.model(input_ids=x).logits[0, k - 1:-1].double()     # every sum in float64
            labels = x[0, k:]
            lprobs = torch.log_softmax(logits, dim=-1)
            p = torch.softmax(logits, dim=-1)
            ll = float(lprobs.gather(-1, labels[:, None]).squeeze(-1).sum())
            m_t = (p * lprobs).sum(-1)
            mean = float(m_t.sum())
            var = float(((p * lprobs * lprobs).sum(-1) - m_t * m_t).sum())
        return {"n_labels": len(ids) - k, "ll": ll, "mean": mean, "var": var,
                "fast_detectgpt": (ll - mean) / math.sqrt(max(var, 1e-300))}

    def binoculars(self, text: str) -> dict:
        """{"binoculars", "ppl", "x_ppl", "n_tokens"} of one text: the released score on its first 512 tokens."""
        torch = self.torch
        tok = self.released_tokenizer
        enc = tok([text], return_tensors="pt", padding=False, truncation=True, max_length=self.binoculars_tokens,
                  return_token_type_ids=False)
        with torch.inference_mode():
            ids, mask = enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
            logits = self.model(input_ids=ids, attention_mask=mask).logits
            ppl = perplexity(ids, mask, logits)
            x_ppl = cross_perplexity(logits, logits, ids, tok.pad_token_id)
        return {"binoculars": float(ppl[0] / x_ppl[0]), "ppl": float(ppl[0]), "x_ppl": float(x_ppl[0]),
                "n_tokens": int(enc["attention_mask"].sum())}

    def score(self, text: str) -> dict:
        """Both scores of one text (the columns of COLUMNS but text_sha256)."""
        return {**self.fast_detectgpt(text), **self.binoculars(text)}


# ---------------------------------------------------------------------------------- the decision rule (NumPy only)
class ScoreRule:
    """A logistic regression on one standardized score: AI when its decision value is above 0."""

    def __init__(self, score, is_ai):
        x = np.asarray(score, dtype=float)[:, None]
        self.center, self.scale = x.mean(axis=0), x.std(axis=0)
        self.scale[~(self.scale > 0)] = 1.0
        self.w = ours.logistic_fit((x - self.center) / self.scale, np.asarray(is_ai).astype(int))

    def decision(self, score) -> np.ndarray:
        x = np.asarray(score, dtype=float)[:, None]
        return self.w[0] + ((x - self.center) / self.scale) @ self.w[1:]


def _finite(score, is_ai, n_bytes) -> tuple:
    """The training texts with a finite score, in their order (the others are left out first)."""
    s = np.asarray(score, dtype=float)
    ok = np.isfinite(s)
    return s[ok], np.asarray(is_ai).astype(int)[ok], np.asarray(n_bytes).astype(np.int64)[ok]


_SCAN = {}


def _scan_init(arrays: dict) -> None:
    _SCAN.clear()
    _SCAN.update(arrays)


def _scan_window(width: int) -> list:
    """Every K of the grid of one window: the mean accuracy of 10 draws on the training texts not drawn."""
    s, y, size = _SCAN["s"], _SCAN["y"], _SCAN["size"]
    groups = size // width if width else np.zeros(len(size), dtype=np.int64)
    base = ours.pools(groups, y, np.ones(len(y), dtype=bool))
    if not base:
        return []
    rows = []
    for g, k in enumerate(ours.grid(min(min(len(h), len(a)) for h, a in base) // 2)):
        accs = []
        for r in range(ours.REPEATS):
            idx = ours.draw(base, k, np.random.default_rng(ours.SEED + 1000 * r + g))
            val = np.ones(len(y), dtype=bool)
            val[idx] = False
            if 2 * int(val.sum()) < len(y):
                raise ValueError(f"window {width}, K {k}: fewer than half of the training texts are left for validation")
            right = (ScoreRule(s[idx], y[idx]).decision(s) > 0).astype(int) == y
            accs.append(float(right[val].mean()))
        rows.append({"W": int(width), "K": int(k), "accuracy": 100.0 * float(np.mean(accs)),
                     "accuracy_sd": 100.0 * float(np.std(accs, ddof=1)), "n_val": int(val.sum())})
    return rows


def scan(score, is_ai, n_bytes, widths=WIDTHS, *, workers: int = 0):
    """(a DataFrame with every cell (W, K) of the scan, the chosen cell). The columns are W, K, accuracy (the mean of
    the 10 draws), accuracy_sd (its standard deviation over the draws, ddof 1) and n_val. ``score``: the score of
    every training text in the order of the fit, with the sign of SIGN. With ``workers`` > 0 the windows run in that
    many processes."""
    import pandas as pd

    s, y, size = _finite(score, is_ai, n_bytes)
    arrays = {"s": s, "y": y, "size": size}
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
    of a window rounded to two decimals, and of equal scores the narrower window. Only windows are chosen (W > 0)."""
    g = frame[frame["W"] > 0]
    best = g.loc[g.groupby("W")["accuracy"].idxmax()]
    shown = best["accuracy"].round(2)
    row = best[shown == shown.max()].sort_values("W").iloc[0]
    return {"W": int(row["W"]), "K": int(row["K"]), "accuracy": float(row["accuracy"]), "n_val": int(row["n_val"])}


def fit(score, is_ai, n_bytes, window: int, k: int) -> list:
    """The 10 refits of the rule: refit r draws K Human and K AI texts of every window (n_bytes // window) of the
    training set (the generator of seed 42 + 7919 (r + 1)). ``score`` with the sign of SIGN. Returns one dict per
    refit: center, scale (of the standardization), intercept, weight, n_fit."""
    s, y, size = _finite(score, is_ai, n_bytes)
    base = ours.pools(size // int(window), y, np.ones(len(y), dtype=bool))
    out = []
    for r in range(ours.REPEATS):
        idx = ours.draw(base, int(k), np.random.default_rng(ours.SEED + ours.REFIT_STEP * (r + 1)))
        rule = ScoreRule(s[idx], y[idx])
        out.append({"center": float(rule.center[0]), "scale": float(rule.scale[0]), "intercept": float(rule.w[0]),
                    "weight": float(rule.w[1]), "n_fit": int(len(idx))})
    return out


def decisions(refits: list, score) -> np.ndarray:
    """The decision values [texts, refits] of the rule on scores with the sign of SIGN. A value above 0 means AI. A
    text without a finite score gets the value of the score 0 (evaluate.py leaves it out of every measure)."""
    x = np.asarray(score, dtype=float)
    x = np.where(np.isfinite(x), x, 0.0)
    return np.column_stack([r["intercept"] + ((x - r["center"]) / r["scale"]) * r["weight"] for r in refits])


def threshold(refit: dict, sign: float) -> float:
    """The score (as stored, before the sign) at which the decision value of a refit is 0."""
    return sign * float(refit["center"] - refit["intercept"] * refit["scale"] / refit["weight"])


# ---------------------------------------------------------------------------------- the command line
def main(argv=None) -> int:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--texts", required=True, help="a CSV with the columns text_sha256 and text")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, help="the language model of both roles: a folder or a Hub name")
    ap.add_argument("--dtype", default="fp32", choices=("fp32", "fp16", "bf16"),
                    help="the precision of the model (the paper: fp16 for Falcon-7B, fp32 for Ettin-150M)")
    ap.add_argument("--device", default=None, help="cuda, cpu, ... (default: cuda when there is one)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    fresh = not out.is_file() or out.stat().st_size == 0
    done = set() if fresh else set(pd.read_csv(out, usecols=["text_sha256"], dtype=str)["text_sha256"])
    pair = ModelPair(args.model, args.dtype, args.device)
    n = 0
    with open(out, "a", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        if fresh:
            w.writerow(COLUMNS)
        for chunk in pd.read_csv(args.texts, usecols=["text_sha256", "text"], dtype=str, keep_default_na=False,
                                 chunksize=2000):
            for sha, text in zip(chunk["text_sha256"], chunk["text"]):
                if sha in done:
                    continue
                s = pair.score(text)
                w.writerow([sha, s["n_labels"]] + [repr(float(s[c])) for c in COLUMNS[2:9]] + [s["n_tokens"]])
                done.add(sha)
                n += 1
                if args.limit and n >= args.limit:
                    break
            fh.flush()
            if args.limit and n >= args.limit:
                break
    print(f"{n:,} texts scored, {len(done) - n:,} were there already")
    return 0


if __name__ == "__main__":
    sys.exit(main())

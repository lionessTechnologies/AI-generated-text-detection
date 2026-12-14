"""Fast-DetectGPT and Binoculars from one pass of two language models.

Both scores of a text come from the same two forward passes: a reference model (the sampling model of Fast-DetectGPT,
the observer of Binoculars; tiiuae/falcon-7b in the paper) and a scoring model (the scoring model of Fast-DetectGPT,
the performer of Binoculars; tiiuae/falcon-7b-instruct).

For the token ids x_0 .. x_{n-1} of a text (no special token is added; the first token is never a label), the logits
of both models at the positions 0 .. n-2, and labels x_1 .. x_{n-1}:
(A model whose tokenizer puts start tokens before a text by default reads the text behind them, as in the released
code of both methods, which tokenizes with the tokenizer's defaults: the Ettin decoder has one, [CLS], and does not
predict text without it; then x_0 is a label too. Falcon and Qwen have none. No end token is ever added.)

    lprobs = log_softmax(scoring logits)           p = softmax(reference logits)
    ll     = sum_t lprobs_t[x_{t+1}]               (the log-likelihood of the text under the scoring model, nats)
    mean   = sum_t sum_v p_t[v] lprobs_t[v]        (its expectation under the reference model)
    var    = sum_t ( sum_v p_t[v] lprobs_t[v]^2 - (sum_v p_t[v] lprobs_t[v])^2 )

    Fast-DetectGPT (the analytic criterion of Bao et al., ICLR 2024):  z = (ll - mean) / sqrt(var), higher = AI
    Binoculars (Hans et al., ICML 2024), in this setting:              B = ll / mean,              lower  = AI

Setting of the paper: whole texts, cut only at the 2,048 tokens of the models' context; one text per forward pass, no
padding; every sum in float64; both models in bfloat16 for most texts (B200 GPUs) and in float16 (--dtype fp16) for
the other test texts of the two protocols (RTX 6000 GPUs, on which bfloat16 is nine times slower); a text has no score when its tokens do not give the text
back byte for byte, when the end-of-sequence token occurs in it, or when it has fewer than two tokens.
(The released Binoculars code differs: the first 512 tokens, batches with padding, the cross-entropy averaged over
one more position, bfloat16 sums, fixed thresholds. It is in binoculars_released.py.)

    python zero_shot_pair.py --texts ../data/test.csv --out falcon_test.csv [--reference DIR] [--scoring DIR]
                             [--dtype bf16] [--limit N]

The output has one row per text: text_sha256, n_labels, ll, mean, var, fast_detectgpt, binoculars. A run that is
started again goes on after the rows already written.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

REFERENCE, SCORING = "tiiuae/falcon-7b", "tiiuae/falcon-7b-instruct"
MAX_TOKENS = 2048
NAN = float("nan")
COLUMNS = ["text_sha256", "n_labels", "ll", "mean", "var", "fast_detectgpt", "binoculars"]


class ModelPair:
    def __init__(self, reference: str = REFERENCE, scoring: str = SCORING, dtype: str = "bf16", device: str | None = None,
                 max_tokens: int = MAX_TOKENS):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        kind = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(reference)
        other = AutoTokenizer.from_pretrained(scoring)
        if self.tokenizer.get_vocab() != other.get_vocab():
            raise ValueError("the two models do not share one tokenizer")
        backend = getattr(self.tokenizer, "backend_tokenizer", None)
        if backend is not None and backend.normalizer is not None:
            backend.normalizer = None            # byte-exact tokens: no Unicode normalization of the text
        kw = {"dtype": kind} if int(transformers.__version__.split(".")[0]) >= 5 else {"torch_dtype": kind}
        # with two GPUs each model has its own (two 7B models in bfloat16 do not fit one 24 GB card)
        second = "cuda:1" if (self.device.startswith("cuda") and torch.cuda.device_count() >= 2) else self.device
        self.reference = AutoModelForCausalLM.from_pretrained(reference, **kw).to(self.device).eval()
        self.scoring = (self.reference if scoring == reference else
                        AutoModelForCausalLM.from_pretrained(scoring, **kw).to(second).eval())
        self.max_tokens = max_tokens

    @classmethod
    def from_loaded(cls, tokenizer, reference, scoring, max_tokens: int = MAX_TOKENS):
        """A pair around models that are loaded already (the tokenizer without its normalizer)."""
        import torch

        self = object.__new__(cls)
        self.torch, self.tokenizer, self.reference, self.scoring, self.max_tokens = torch, tokenizer, reference, scoring, max_tokens
        self.device = str(next(reference.parameters()).device)
        return self

    def start_ids(self) -> list:
        """The ids that the tokenizer puts before a text by default: none for Falcon and Qwen, [CLS] for the Ettin
        decoder (found from the default form of a short string; none when that form does not hold the plain one)."""
        start = getattr(self, "_start", None)
        if start is None:
            tok = self.tokenizer
            plain = list(tok("a b", add_special_tokens=False)["input_ids"])
            full = list(tok("a b")["input_ids"])
            start = []
            for j in range(len(full) - len(plain) + 1):
                if full[j:j + len(plain)] == plain:
                    start = full[:j]
                    break
            self._start = start
        return start

    def token_ids(self, text: str):
        """The ids that the models read (the start tokens, then the tokens of the text), or None when the text gets no
        score (see the module's first lines)."""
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

    def score(self, text: str) -> dict:
        """{"n_labels", "ll", "mean", "var", "fast_detectgpt", "binoculars"} of one text (NaN values without a score)."""
        torch = self.torch
        ids = self.token_ids(text)
        if ids is None:
            return {"n_labels": 0, "ll": NAN, "mean": NAN, "var": NAN, "fast_detectgpt": NAN, "binoculars": NAN}
        x = torch.tensor([ids], device=self.device)
        with torch.inference_mode():
            k = max(1, len(self.start_ids()))                                 # the first label: the token after the start tokens
            ref = self.reference(input_ids=x).logits[0, k - 1:-1].double()  # every sum in float64
            sco = self.scoring(input_ids=x.to(next(self.scoring.parameters()).device)).logits[0, k - 1:-1].double().to(ref.device)
            v = min(ref.shape[-1], sco.shape[-1])
            ref, sco = ref[:, :v], sco[:, :v]
            labels = x[0, k:]
            lprobs = torch.log_softmax(sco, dim=-1)
            p = torch.softmax(ref, dim=-1)
            ll = float(lprobs.gather(-1, labels[:, None]).squeeze(-1).sum())
            m_t = (p * lprobs).sum(-1)
            mean = float(m_t.sum())
            var = float(((p * lprobs * lprobs).sum(-1) - m_t * m_t).sum())
        return {"n_labels": len(ids) - k, "ll": ll, "mean": mean, "var": var,
                "fast_detectgpt": (ll - mean) / math.sqrt(max(var, 1e-300)),
                "binoculars": ll / mean if mean != 0 else NAN}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--texts", required=True, help="a CSV with the columns text_sha256 and text")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default=REFERENCE)
    ap.add_argument("--scoring", default=SCORING)
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    import pandas as pd

    out = Path(args.out)
    done = set(pd.read_csv(out)["text_sha256"]) if out.is_file() else set()
    pair = ModelPair(args.reference, args.scoring, args.dtype)
    n = 0
    with open(out, "a", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        if not done:
            w.writerow(COLUMNS)
        for chunk in pd.read_csv(args.texts, usecols=["text_sha256", "text"], dtype=str, keep_default_na=False, chunksize=2000):
            for sha, text in zip(chunk["text_sha256"], chunk["text"]):
                if sha in done:
                    continue
                s = pair.score(text)
                w.writerow([sha, s["n_labels"]] + [repr(float(s[k])) for k in COLUMNS[2:]])
                n += 1
                if args.limit and n >= args.limit:
                    print(f"{n:,} texts scored (the limit)")
                    return 0
            fh.flush()
    print(f"{n:,} texts scored; {len(done):,} were there already")
    return 0


if __name__ == "__main__":
    sys.exit(main())

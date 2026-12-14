"""Binoculars as its authors released it (Hans et al., ICML 2024; github.com/ahans30/Binoculars).

The score follows the released code (binoculars/detector.py and metrics.py), written here again from its description;
nothing of that repository is run:

    observer  = tiiuae/falcon-7b            (its probabilities)
    performer = tiiuae/falcon-7b-instruct   (its log-probabilities)
    tokens    = the observer's tokenizer, padding to the longest text of a batch, cut to the first 512 tokens; the pad
                token is the end-of-sequence token
    ppl       = the mean over the L - 1 positions of a text of the cross-entropy of the performer's logits at t
                against the token at t + 1
    x_ppl     = the mean over ALL L positions of a text of the cross-entropy of the performer's logits against the
                observer's probabilities softmax(observer logits)
    score     = ppl / x_ppl;  AI when the score is BELOW the threshold

Both models in bfloat16, as released; the paper ran them in float16 (--dtype fp16) on RTX 6000 GPUs, on which
bfloat16 is nine times slower (on 64 texts scored in both precisions, no decision changed). The two thresholds are the authors' own, chosen by them with these two models:
0.9015310749276843 ("accuracy" mode) and 0.8536432310785527 ("low-fpr" mode, the default of the released code).

This differs from the Binoculars score of zero_shot_pair.py (the setting of the paper's own runs): there the whole
text up to 2,048 tokens is scored, one text per forward pass, both means over the same L - 1 positions, every sum in
float64. The paper decides Binoculars with the released score and the threshold of the "accuracy" mode.

    python binoculars_released.py --texts ../data/test.csv --out binoculars_released_test.csv
                                  [--observer DIR] [--performer DIR] [--batch 16] [--dtype bf16] [--limit N]

The output has one row per text: text_sha256, score, ppl, x_ppl, n_tokens (the tokens scored, at most 512). A run that
is started again goes on after the rows already written. With two GPUs each model has its own.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

OBSERVER, PERFORMER = "tiiuae/falcon-7b", "tiiuae/falcon-7b-instruct"
MAX_TOKENS = 512                              # max_token_observed of the released code
THRESHOLD_ACCURACY = 0.9015310749276843       # BINOCULARS_ACCURACY_THRESHOLD of the released code
THRESHOLD_LOW_FPR = 0.8536432310785527        # BINOCULARS_FPR_THRESHOLD of the released code
COLUMNS = ["text_sha256", "score", "ppl", "x_ppl", "n_tokens"]


def perplexity(input_ids, attention_mask, performer_logits):
    """Per text: the mean over its L - 1 positions of the cross-entropy of the performer's logits at t against the
    token at t + 1 (metrics.perplexity of the released code)."""
    import torch

    logits = performer_logits[..., :-1, :].contiguous()
    labels = input_ids[..., 1:].contiguous()
    mask = attention_mask[..., 1:].contiguous()
    ce = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    return ((ce * mask).sum(1) / mask.sum(1)).to("cpu").float().numpy()


def cross_perplexity(observer_logits, performer_logits, input_ids, pad_token_id):
    """Per text: the mean over its positions that are not the pad token of the cross-entropy of the performer's
    logits against the observer's probabilities (metrics.entropy of the released code)."""
    import torch

    vocab, total = observer_logits.shape[-1], performer_logits.shape[-2]
    p = torch.nn.functional.softmax(observer_logits, dim=-1).view(-1, vocab)
    ce = torch.nn.functional.cross_entropy(input=performer_logits.view(-1, vocab), target=p, reduction="none")
    mask = (input_ids != pad_token_id).type(torch.uint8)
    return ((ce.view(-1, total) * mask).sum(1) / mask.sum(1)).to("cpu").float().numpy()


class BinocularsReleased:
    def __init__(self, observer: str = OBSERVER, performer: str = PERFORMER, dtype: str = "bf16",
                 max_tokens: int = MAX_TOKENS):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        kind = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.dev1, self.dev2 = ("cuda:0", "cuda:1") if n_gpu >= 2 else ("cuda:0", "cuda:0") if n_gpu else ("cpu", "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(observer)
        if self.tokenizer.get_vocab() != AutoTokenizer.from_pretrained(performer).get_vocab():
            raise ValueError("the two models do not share one tokenizer")
        if not self.tokenizer.pad_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kw = {"dtype": kind} if int(transformers.__version__.split(".")[0]) >= 5 else {"torch_dtype": kind}
        self.observer = AutoModelForCausalLM.from_pretrained(observer, **kw).to(self.dev1).eval()
        same = os.path.realpath(performer) == os.path.realpath(observer)
        self.performer = self.observer if same else AutoModelForCausalLM.from_pretrained(performer, **kw).to(self.dev2).eval()
        self.max_tokens = max_tokens

    def score(self, texts: list) -> tuple:
        """(score, ppl, x_ppl, tokens scored) of every text of the batch, as arrays."""
        torch = self.torch
        enc = self.tokenizer(texts, return_tensors="pt", padding="longest" if len(texts) > 1 else False,
                             truncation=True, max_length=self.max_tokens, return_token_type_ids=False)
        with torch.inference_mode():
            ids, mask = enc["input_ids"].to(self.dev1), enc["attention_mask"].to(self.dev1)
            observer_logits = self.observer(input_ids=ids, attention_mask=mask).logits
            performer_logits = self.performer(input_ids=ids.to(self.dev2), attention_mask=mask.to(self.dev2)).logits
            ppl = perplexity(ids.to(self.dev2), mask.to(self.dev2), performer_logits)
            x_ppl = cross_perplexity(observer_logits, performer_logits.to(self.dev1), ids, self.tokenizer.pad_token_id)
        return ppl / x_ppl, ppl, x_ppl, enc["attention_mask"].sum(1).numpy()

    def predict(self, texts: list, mode: str = "low-fpr") -> list:
        """1 (AI) or 0 (Human) per text with a released threshold: "low-fpr" (the default of the released code) or
        "accuracy"."""
        threshold = THRESHOLD_LOW_FPR if mode == "low-fpr" else THRESHOLD_ACCURACY
        return [int(s < threshold) for s in self.score(texts)[0]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--texts", required=True, help="a CSV with the columns text_sha256 and text")
    ap.add_argument("--out", required=True)
    ap.add_argument("--observer", default=OBSERVER)
    ap.add_argument("--performer", default=PERFORMER)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    import pandas as pd

    out = Path(args.out)
    done = set(pd.read_csv(out, usecols=["text_sha256"], dtype=str)["text_sha256"]) if out.is_file() else set()
    detector = BinocularsReleased(args.observer, args.performer, args.dtype, args.max_tokens)
    n = 0
    with open(out, "a", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        if not done:
            w.writerow(COLUMNS)
        for chunk in pd.read_csv(args.texts, usecols=["text_sha256", "text"], dtype=str, keep_default_na=False, chunksize=4096):
            chunk = chunk[~chunk["text_sha256"].isin(done)]
            if args.limit:
                chunk = chunk.iloc[:max(args.limit - n, 0)]
            # the texts of a batch have similar lengths, so that little is padded; a score does not depend on its batch
            chunk = chunk.iloc[chunk["text"].str.len().argsort(kind="stable")]
            for i in range(0, len(chunk), args.batch):
                part = chunk.iloc[i:i + args.batch]
                score, ppl, x_ppl, n_tok = detector.score(part["text"].tolist())
                for row in zip(part["text_sha256"], score, ppl, x_ppl, n_tok):
                    w.writerow([row[0], repr(float(row[1])), repr(float(row[2])), repr(float(row[3])), int(row[4])])
                n += len(part)
            fh.flush()
            if args.limit and n >= args.limit:
                break
    print(f"{n:,} texts scored; {len(done):,} were there already")
    return 0


if __name__ == "__main__":
    sys.exit(main())

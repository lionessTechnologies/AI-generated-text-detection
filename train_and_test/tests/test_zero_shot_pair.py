"""Checks of methods/zero_shot_pair.py on the CPU, without a download: tiny causal models with random weights, one model
in both roles as in the paper, and made-up sentences.

    python train_and_test/tests/test_zero_shot_pair.py [TOKENIZER] [--model MODEL]

Always: a tiny Falcon with a byte-level tokenizer built here (no start token, and the end-of-text token pads). With
TOKENIZER (a folder or a cached Hub name, for example jhu-clsp/ettin-decoder-150m): a tiny Ettin-like decoder with that
tokenizer ([CLS] before a text, [SEP] after it by default). With --model, a real model (for example Ettin-150M, the
model of Binoculars in the paper) is checked as well.
  1. Fast-DetectGPT: ll, mean, var and z equal a plain computation from the logits (float64).
  2. Binoculars: ppl, x_ppl and the score equal a plain computation of the released definitions on the tokens of the
     tokenizer's defaults, cut to the first binoculars_tokens.
  3. Fast-DetectGPT gives no score to a text of one token, reads the string of the end-of-sequence token inside a text
     as plain text, and cuts a long text at max_tokens.
  4. The rule (no model): scan, choose, fit, decisions and threshold against their definitions. A training text without
     a finite score is left out first, and scan in worker processes = scan in this process.
  5. The command line: one row per text with the values of the class, and a second run adds only the missing rows.
"""
import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # never download
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "methods"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import ours  # noqa: E402
import zero_shot_pair as Z  # noqa: E402

SENTENCES = ["The quick brown fox jumps over the lazy dog.",
             "In 1905 a patent clerk published four papers that changed physics: on the photoelectric effect, on "
             "Brownian motion, on special relativity and on the equivalence of mass and energy.",
             "A list: one, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve.",
             "Caf\u00e9 cre\u0301me and na\u00efve r\u00e9sum\u00e9s."]
LONG = " ".join(["The committee met on Tuesday and decided nothing of note."] * 30)
OK = []


def check(name, ok, detail=""):
    OK.append(bool(ok))
    print(f"CHECK {'OK' if ok else 'FAILED'}: {name}" + (f": {detail}" if detail else ""), flush=True)


def byte_falcon(folder: Path):
    """A tiny random Falcon and a byte-level tokenizer (every byte a token: any text comes back whole), saved."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import FalconConfig, FalconForCausalLM, PreTrainedTokenizerFast

    vocab = {ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab["<|endoftext|>"] = len(vocab)
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>").save_pretrained(folder)
    torch.manual_seed(2)
    FalconForCausalLM(FalconConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                   multi_query=True, parallel_attn=True, bias=False, new_decoder_architecture=False,
                                   alibi=False, bos_token_id=len(vocab) - 1, eos_token_id=len(vocab) - 1)
                      ).float().eval().save_pretrained(folder)


def ettin_like(folder: Path, tokenizer: str):
    """A tiny random decoder of the Ettin class (ModernBertDecoderForCausalLM) with the given tokenizer, saved."""
    from transformers import AutoTokenizer, ModernBertDecoderConfig, ModernBertDecoderForCausalLM

    tok = AutoTokenizer.from_pretrained(tokenizer)
    tok.save_pretrained(folder)
    torch.manual_seed(1)
    ModernBertDecoderForCausalLM(ModernBertDecoderConfig(
        vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=1024, pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id)).float().eval().save_pretrained(folder)


def plain_fdg(pair, text):
    ids = pair.token_ids(text)
    k = max(1, len(pair.start_ids()))
    with torch.inference_mode():
        logits = pair.model(input_ids=torch.tensor([ids])).logits[0, k - 1:-1].double().numpy()
    logits = logits - logits.max(axis=1, keepdims=True)
    lp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    p = np.exp(lp)
    ll = float(sum(lp[i, ids[k + i]] for i in range(len(ids) - k)))
    m_t = (p * lp).sum(axis=1)
    mean, var = float(m_t.sum()), float(((p * lp * lp).sum(axis=1) - m_t ** 2).sum())
    return {"ll": ll, "mean": mean, "var": var, "fast_detectgpt": (ll - mean) / math.sqrt(var), "n_labels": len(ids) - k}


def plain_binoculars(pair, text):
    tok = pair.released_tokenizer
    ids = tok(text, truncation=True, max_length=pair.binoculars_tokens)["input_ids"]
    with torch.inference_mode():
        logits = pair.model(input_ids=torch.tensor([ids])).logits[0].double()
    logq = torch.log_softmax(logits, dim=-1)
    ppl = float(-logq[:-1].gather(1, torch.tensor(ids[1:])[:, None]).mean())        # L - 1 positions
    x_ppl = float(-(torch.softmax(logits, dim=-1) * logq).sum(-1).mean())            # all L positions
    return {"ppl": ppl, "x_ppl": x_ppl, "binoculars": ppl / x_ppl, "n_tokens": len(ids)}


def check_model(label: str, folder: str):
    pair = Z.ModelPair(folder, "fp32", device="cpu", max_tokens=48, binoculars_tokens=64)
    worst_f = worst_b = 0.0
    for text in SENTENCES + [LONG]:
        s = pair.score(text)
        f, b = plain_fdg(pair, text), plain_binoculars(pair, text)
        worst_f = max([worst_f] + [abs(s[k] - f[k]) / max(1.0, abs(f[k])) for k in ("ll", "mean", "var", "fast_detectgpt")])
        worst_b = max([worst_b] + [abs(s[k] - b[k]) / abs(b[k]) for k in ("ppl", "x_ppl", "binoculars")])
        assert s["n_labels"] == f["n_labels"] and s["n_tokens"] == b["n_tokens"]
    check(f"{label}: 1. Fast-DetectGPT equals a plain computation from the logits (float64)", worst_f < 1e-9,
          f"largest relative difference {worst_f:.1e}, start ids {pair.start_ids()}")
    check(f"{label}: 2. Binoculars equals the released definitions on the default tokens (ppl over L - 1 positions, "
          f"x_ppl over L)", worst_b < 5e-4, f"largest relative difference {worst_b:.1e} (the released computation sums "
          "over the vocabulary in float32, the plain one in float64)")
    one = pair.score("a")
    eos = pair.tokenizer.eos_token
    inside = "Some words." + eos + " More words."
    ids = pair.token_ids(inside)
    s_long = pair.score(LONG)
    check(f"{label}: 3. no Fast-DetectGPT score for one token, the end-of-sequence string inside a text is plain text, "
          f"and a long text is cut at max_tokens (48) and at binoculars_tokens (64)",
          math.isnan(one["fast_detectgpt"]) and one["n_labels"] == 0
          and ids is not None and pair.tokenizer.eos_token_id not in ids and math.isfinite(pair.score(inside)["fast_detectgpt"])
          and s_long["n_labels"] == 47 and s_long["n_tokens"] == 64,
          f"long text: {s_long['n_labels']} labels, {s_long['n_tokens']} tokens of Binoculars")
    return pair


def check_rule():
    rng = np.random.default_rng(7)
    n = 4000
    y = (rng.random(n) < 0.5).astype(int)
    size = rng.integers(60, 5000, n)
    s = rng.normal(0.8 * y, 1.0)
    widths = (0, 2000, 1500, 1000)
    frame, chosen = Z.scan(s, y, size, widths)
    frame2, chosen2 = Z.scan(s, y, size, widths, workers=2)
    g = frame[frame["W"] > 0]
    best = g.loc[g.groupby("W")["accuracy"].idxmax()]
    want = best[best["accuracy"].round(2) == best["accuracy"].round(2).max()].sort_values("W").iloc[0]
    check("4. scan: W = 0 computed and never chosen, K from 10, the best K of a window, the best window rounded to two "
          "decimals, the same with workers as in this process",
          0 in set(frame["W"]) and frame.groupby("W")["K"].min().eq(10).all()
          and (chosen["W"], chosen["K"]) == (want["W"], want["K"]) and frame.equals(frame2) and chosen == chosen2,
          f"chosen W {chosen['W']}, K {chosen['K']}, {chosen['accuracy']:.2f}%")
    W, K = chosen["W"], chosen["K"]
    refits = Z.fit(s, y, size, W, K)
    base = ours.pools(size // W, y, np.ones(n, dtype=bool))
    idx = ours.draw(base, K, np.random.default_rng(42 + 7919 * 4))
    x = s[idx]
    c, sc = x.mean(), x.std()
    w = ours.logistic_fit(((x - c) / sc)[:, None], y[idx])
    r3 = refits[3]
    d = Z.decisions(refits, s)
    thr = Z.threshold(r3, 1.0)
    check("4. fit: 10 refits of K Human and K AI texts of every window (seed 42 + 7919 (r + 1)), the rule by hand, "
          "and decisions above 0 exactly above the threshold",
          len(refits) == 10 and all(r["n_fit"] == 2 * K * len(base) for r in refits)
          and abs(r3["center"] - c) < 1e-12 and abs(r3["intercept"] - w[0]) < 1e-12 and abs(r3["weight"] - w[1]) < 1e-12
          and np.array_equal(d[:, 3] > 0, s > thr) and r3["weight"] > 0,
          f"threshold of refit 3: {thr:.4f}")
    s_nan = np.insert(s, 17, np.nan)
    with_nan = Z.fit(s_nan, np.insert(y, 17, 1), np.insert(size, 17, 900), W, K)
    check("4. a training text without a finite score is left out first, and a test text without one gets the "
          "value of 0",
          with_nan == refits and np.array_equal(Z.decisions(refits, np.array([np.nan]))[0], Z.decisions(refits, np.array([0.0]))[0])
          and Z.threshold(r3, -1.0) == -thr)


def check_cli(folder: str, pair):
    with tempfile.TemporaryDirectory() as tmp:
        texts, out = Path(tmp) / "texts.csv", Path(tmp) / "scores.csv"
        pd.DataFrame({"text_sha256": [f"{i:064x}" for i in range(len(SENTENCES))], "text": SENTENCES}).to_csv(texts, index=False)
        args = ["--texts", str(texts), "--out", str(out), "--model", folder, "--device", "cpu"]
        c1 = Z.main(args + ["--limit", "2"])
        first = pd.read_csv(out)
        c2 = Z.main(args)
        t = pd.read_csv(out, dtype={"text_sha256": str})
        same = all(abs(float(r["fast_detectgpt"]) - pair.score(txt)["fast_detectgpt"]) < 1e-12 and
                   float(r["binoculars"]) == pair.score(txt)["binoculars"]
                   for (_, r), txt in zip(t.iterrows(), SENTENCES))
        check("5. command line: one row per text with the values of the class, and a second run adds only the "
              "missing rows",
              c1 == 0 and c2 == 0 and len(first) == 2 and len(t) == len(SENTENCES) and t["text_sha256"].is_unique
              and list(t.columns) == Z.COLUMNS and same, f"{len(first)} rows after --limit 2, {len(t)} after the second run")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tokenizer", nargs="?", default="", help="also a tiny Ettin-like decoder with this tokenizer")
    ap.add_argument("--model", default="", help="also check this model (a folder or a cached Hub name)")
    args = ap.parse_args()
    torch.set_num_threads(2)
    check_rule()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "tiny_falcon"
        byte_falcon(folder)
        pair = check_model("tiny Falcon, byte-level tokenizer", str(folder))
        pair_cli = Z.ModelPair(str(folder), "fp32", device="cpu")
        check_cli(str(folder), pair_cli)
        if args.tokenizer:
            folder = Path(tmp) / "tiny_ettin"
            ettin_like(folder, args.tokenizer)
            check_model(f"tiny Ettin-like decoder with the tokenizer {args.tokenizer}", str(folder))
    if args.model:
        check_model(args.model, args.model)
    print(f"checks passed: {sum(OK)} of {len(OK)}")
    return 0 if all(OK) else 1


if __name__ == "__main__":
    sys.exit(main())

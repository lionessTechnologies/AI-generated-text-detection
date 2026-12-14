"""Checks of methods/zero_shot_pair.py on a small language model given as both models (CPU, float32; public sentences
written here). Run: python tests/test_zero_shot_pair.py <folder or name of a small causal language model>
  1. ll, mean, var, z and B equal a plain computation from the logits, written apart;
  2. with the same model twice, mean is minus the entropy sum, so B is the log-likelihood over the entropy;
  3. a text of one token gets no score; the string of the end-of-sequence token inside a text is plain text;
  4. a text longer than the limit is cut to its first max_tokens tokens."""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "methods"))
import zero_shot_pair as Z  # noqa: E402

MODEL = sys.argv[1]
OK = []


def check(name, ok, detail):
    OK.append(bool(ok))
    print(f"CHECK {'OK' if ok else 'FAILED'}: {name}: {detail}", flush=True)


pair = Z.ModelPair(MODEL, MODEL, "fp32", device="cpu", max_tokens=48)
texts = ["The quick brown fox jumps over the lazy dog.",
         "In 1905 a patent clerk published four papers that changed physics: on the photoelectric effect, on Brownian motion, on special relativity and on the equivalence of mass and energy.",
         "A list: one, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve."]
worst = 0.0
for t in texts:
    s = pair.score(t)
    ids = pair.token_ids(t)
    with torch.inference_mode():
        logits = pair.reference(input_ids=torch.tensor([ids])).logits[0, :-1].double().numpy()
    logits = logits - logits.max(axis=1, keepdims=True)
    lp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    p = np.exp(lp)
    ll = float(sum(lp[i, ids[i + 1]] for i in range(len(ids) - 1)))
    m_t = (p * lp).sum(axis=1)
    mean, var = float(m_t.sum()), float(((p * lp * lp).sum(axis=1) - m_t ** 2).sum())
    z, b = (ll - mean) / math.sqrt(var), ll / mean
    worst = max(worst, abs(s["ll"] - ll), abs(s["mean"] - mean), abs(s["var"] - var), abs(s["fast_detectgpt"] - z),
                abs(s["binoculars"] - b))
    assert s["n_labels"] == len(ids) - 1
check("ll, mean, var, z and B equal a plain computation from the logits", worst < 1e-8, f"largest difference {worst:.1e}")
s = pair.score(texts[0])
check("same model twice: B = log-likelihood / (minus the entropy sum), a positive number", s["mean"] < 0 and s["ll"] < 0
      and abs(s["binoculars"] - s["ll"] / s["mean"]) < 1e-12 and s["binoculars"] > 0, f"B {s['binoculars']:.4f}, z {s['fast_detectgpt']:.4f}")
eos = pair.tokenizer.eos_token or ""
one = pair.score("a")
plain = pair.score("Some words." + eos + " More words.")   # the string of a special token is plain text here
ids = pair.token_ids("Some words." + eos + " More words.")
check("a text of one token gets no score; the string of the end-of-sequence token inside a text is plain text",
      math.isnan(one["fast_detectgpt"]) and one["n_labels"] == 0 and ids is not None
      and pair.tokenizer.eos_token_id not in ids and not math.isnan(plain["fast_detectgpt"]),
      f"one token: no score; with the string {eos!r}: {plain['n_labels']} labels, the end-of-sequence id is not among its tokens")
long = "To be, or not to be, that is the question. " * 20
check("a long text is cut to its first max_tokens tokens", pair.score(long)["n_labels"] == 47, f"n_labels {pair.score(long)['n_labels']}")
print(f"checks passed: {sum(OK)} of {len(OK)}")
sys.exit(0 if all(OK) else 1)

"""Unsupervised IRC-RP: the first stage of the IRC pre-classification (Incremental Residual Compression, the
repetition penalty).

A text is coded by a causal language model. The coder may code it with a constant repetition penalty a* (the
logit z of a token that already occurred is replaced by z / a when z > 0 and by z * a when z <= 0) instead of no
penalty. The saving of the text is

    s = max(H(1) - H(a*), 0)            in bits, H(a) = the code length of the text's tokens at the penalty a,

and its residual is the place of a* on the grid of the penalty, v = round((a* - 1) / 0.01) (0: a* = 1). An automaton
fitted on a pool of texts WITHOUT LABELS gives the cost of signalling "yes, with the value v" against "no":

    "no"     c_0   = -log2((N - n + 1) / (N + 2))
    "yes"    c(v)  = -log2((n + 1) / (N + 2)) - log2((c_v + 1) / (n + V))
    cost(v)  = c(v) - c_0

with N the pool texts, n of them kept, c_v of them with the value v and V values. The kept set is found by rounds:
first the candidates that save more than 8 bits; then the costs from the kept texts and a new kept set (a candidate is
kept when s > cost(v)); until the kept set no longer changes or 10 rounds. Every text, of the pool or not, is then
decided with these costs; a kept text is CALLED AI. Candidates: both code lengths finite, v >= 1 and s > 1e-9.

It is UNSUPERVISED: the automaton is fitted on unlabeled texts.

    from unsupervised_irc_rp import UnsupervisedIRCRP, measure
    rp = UnsupervisedIRCRP().fit(pool_measures)          # list of dicts of measure() (or the stored columns)
    called = rp.predict(measures)                        # bool array: the texts called AI
"""
from __future__ import annotations

import math

import numpy as np

A_STEP = 0.01      # the grid of the penalty a*: 1.00, 1.01, ..., 2.00
START = 8.0        # bits: the first kept set is the candidates that save more than this
ROUNDS = 10        # at most this many rounds after the first
EPS = 1e-9         # a candidate saves more than this


# ---- the measures of a text -------------------------------------------------------------------------------------------
def measure(coder, text_or_tokens, profile=None) -> dict:
    """What IRC-RP needs of a text, from a coder object with the methods tokenize, entropy_profile and
    choose_alpha (an arithmetic coder of a language model; not part of this repository, whose
    train_and_test/methods/ours_features.py computes the same values in one pass): entropy_bits_alpha1 = H(1), entropy_bits = H(a*) (the text's tokens; the end-of-file symbol apart), alpha_best =
    a* (searched on 1.00 .. alpha_max by the coder), eof_bits = the end-of-file symbol at a*."""
    tokens = coder.tokenize(text_or_tokens) if isinstance(text_or_tokens, str) else [int(t) for t in text_or_tokens]
    prof = profile if profile is not None else coder.entropy_profile(tokens)
    alpha, _mode = coder.choose_alpha(tokens, None, None, coder.alpha_max, profile=prof)
    h, eof = prof.bits([float(alpha), 1.0])
    return {"n_tokens": len(tokens), "alpha_best": float(alpha), "entropy_bits": float(h[0]),
            "entropy_bits_alpha1": float(h[1]), "eof_bits": float(eof[0])}


def values(measures, alpha_max: float = 2.0) -> dict:
    """The saving s, the place v of a*, whether the text has both code lengths (ok), and V (as s3_irc_values)."""
    def col(name):
        return np.asarray([float(m.get(name, np.nan)) if m.get(name) is not None else np.nan for m in measures])

    one, star, best = col("entropy_bits_alpha1"), col("entropy_bits"), col("alpha_best")
    with np.errstate(invalid="ignore"):
        dl = one - star
        ok = np.isfinite(dl)
        s = np.where(ok, np.maximum(dl, 0.0), 0.0)
        place = np.where(np.isfinite(best), np.round((np.nan_to_num(best, nan=1.0) - 1.0) * 100.0), 0.0)   # the app's
    n_values = max(1, int(round((alpha_max - 1.0) / A_STEP)) if alpha_max > 1.0 else int(np.max(place, initial=1.0)))
    v = np.clip(place, 0, n_values).astype(np.int64)
    return {"s": s, "v": v, "ok": ok, "cand": ok & (v >= 1) & (s > EPS), "values": n_values}


# ---- the automaton ------------------------------------------------------------------------------------------------
def automaton_costs(s, v, cand, n_values: int, start: float = START, rounds_max: int = ROUNDS):
    """(cost [V + 1] in bits, cost(v) = c(v) - c_0, infinite at the place 0; the rounds made; the counts) from a pool:
    ``s`` the savings of its texts, ``v`` the places of their values, ``cand`` its candidates. No label is read."""
    s, v, cand = np.asarray(s, dtype=float), np.asarray(v, dtype=np.int64), np.asarray(cand, dtype=bool)
    n_pool, kept, rounds = len(s), cand & (s > start), 0
    while True:
        count = np.bincount(v[kept], minlength=n_values + 1).astype(np.int64)
        count[0] = 0
        n = int(count[1:].sum())
        cost = np.full(n_values + 1, np.inf)
        cost[1:] = -np.log2((n + 1) / (n_pool + 2)) - np.log2((count[1:] + 1.0) / (n + n_values))
        cost = cost - float(-np.log2((n_pool - n + 1) / (n_pool + 2)))
        new = cand & (s > cost[v])
        if rounds == rounds_max or np.array_equal(new, kept):
            return cost, rounds, count
        kept, rounds = new, rounds + 1


class UnsupervisedIRCRP:
    """IRC-RP fitted on a pool of texts without labels; ``predict`` gives the texts it calls AI."""

    def __init__(self, alpha_max: float = 2.0):
        self.alpha_max = float(alpha_max)
        self.cost = None

    def fit(self, pool_measures):
        x = values(pool_measures, self.alpha_max)
        pool = x["ok"]                                   # the pool: the texts with both code lengths
        self.cost, self.rounds, self.counts = automaton_costs(x["s"][pool], x["v"][pool], x["cand"][pool], x["values"])
        self.values, self.pool_size = x["values"], int(pool.sum())
        return self

    def predict(self, measures) -> np.ndarray:
        if self.cost is None:
            raise RuntimeError("fit the automaton on a pool first")
        x = values(measures, self.alpha_max)
        return x["cand"] & (x["s"] > self.cost[np.clip(x["v"], 0, self.values)])

    def summary(self) -> dict:
        return {"stage": "Unsupervised IRC-RP", "pool": self.pool_size, "kept_in_pool": int(self.counts[1:].sum()),
                "values": self.values, "rounds": self.rounds,
                "no_bits": float(-math.log2((self.pool_size - int(self.counts[1:].sum()) + 1) / (self.pool_size + 2)))}


if __name__ == "__main__":   # a self-test on synthetic values: the rounds end and the rule is the cost rule
    rng = np.random.default_rng(1)
    ms = [{"entropy_bits_alpha1": 1000.0, "entropy_bits": 1000.0 - float(rng.gamma(1.0, 6.0)),
           "alpha_best": 1.0 + 0.01 * int(rng.integers(0, 40))} for _ in range(2000)]
    rp = UnsupervisedIRCRP().fit(ms)
    called = rp.predict(ms)
    x = values(ms)
    assert np.array_equal(called, x["cand"] & (x["s"] > rp.cost[x["v"]]))
    print(f"self-test passed: {int(called.sum())} of {len(ms)} called; {rp.summary()}")

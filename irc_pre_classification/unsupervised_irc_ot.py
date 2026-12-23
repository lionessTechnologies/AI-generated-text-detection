"""IRC-OT: the optimal-temperature stage of the IRC pre-classification (Incremental Residual Compression).

In the cascade and on the branch IRC-RP first, it follows IRC-RP. On the branch IRC-OT first, it is the first node
(combined_irc.py). A text may be coded with a constant softmax temperature T (its logits, with the text's own
repetition penalty a*, divided by T before the softmax) instead of T = 1. T* is the temperature that
minimizes the code length of the text's N + 1 symbols (its tokens and the end-of-file symbol): the vertex of the
parabola through the best temperature of the grid 0.50 .. 2.00 (step 0.05) and its two neighbours. The gain is the
shortening at T* in percent of the code length at T = 1.

    s = max(gain, 0) / 100 x (H(a*) + EOF)           the saving of the text in bits
    q = round((T* - 1) / 0.05), from -10 to 20       the place of T* counted from T = 1 (negative: below 1)

The value of a text is 1 .. 10 for q = -1 .. -10 and 11 .. 30 for q = 1 .. 20 (V = 30 values). The automaton is the
one of IRC-RP (the same costs and the same rounds), fitted WITHOUT LABELS on the pool texts that reach this stage, that
is, without the texts that IRC-RP calls AI when it comes first. A candidate reaches this stage with T*, its gain and the
code length finite, q != 0 and s > 1e-9. It is kept when s > cost(value). IRC-OT CALLS AI a kept text whose T* is
BELOW 1 (a text more predictable than the model expects). A kept text with T* above 1 is coded with its temperature
and is not called.

It is UNSUPERVISED: the automaton is fitted on unlabeled texts.

    from unsupervised_irc_ot import UnsupervisedIRCOT, measure
    ot = UnsupervisedIRCOT().fit(pool_measures, called_before=rp_called_pool)
    called = ot.predict(measures, called_before=rp_called)
"""
from __future__ import annotations

import numpy as np

T_GRID = [round(0.50 + 0.05 * i, 2) for i in range(31)]   # 0.50 .. 2.00, the grid of ours_features.py
T_STEP = 0.05
T_BELOW, T_ABOVE = 10, 20      # the grid values below 1 and above 1
VALUES = T_BELOW + T_ABOVE     # V = 30
START = 8.0                    # bits: the first kept set is the candidates that save more than this
ROUNDS = 10                    # at most this many rounds after the first
EPS = 1e-9                     # a candidate saves more than this


# ---- the measures of a text -------------------------------------------------------------------------------------------
def parabola_min(grid, cost) -> tuple:
    """(T, code length) at the vertex of the parabola through the grid minimum and its two neighbours, or at the grid
    minimum itself on the edge of the grid (as in ours_features.py)."""
    k = min(range(len(cost)), key=lambda i: cost[i])
    if k == 0 or k == len(cost) - 1:
        return float(grid[k]), float(cost[k])
    c0, c1, c2 = float(cost[k - 1]), float(cost[k]), float(cost[k + 1])
    den = c0 - 2.0 * c1 + c2
    if den <= 0:
        return float(grid[k]), c1
    h = float(grid[k + 1] - grid[k])
    return float(grid[k]) + 0.5 * h * (c0 - c2) / den, c1 - (c0 - c2) ** 2 / (8.0 * den)


def measure(coder, text_or_tokens, profile=None, base: dict | None = None) -> dict:
    """What IRC-OT needs of a text, from a coder object with the methods tokenize, entropy_profile and
    temperature_bits (an arithmetic coder of a language model, not part of this repository, whose
    train_and_test/methods/ours_features.py computes the same values in one pass): temperature_star = T* and
    temperature_gain_pct = its gain, both at the text's own penalty a*, with entropy_bits = H(a*) and eof_bits.
    ``base``: the measures of unsupervised_irc_rp.measure of the same text, when they exist (else they are computed
    here: one forward pass serves both stages)."""
    tokens = coder.tokenize(text_or_tokens) if isinstance(text_or_tokens, str) else [int(t) for t in text_or_tokens]
    prof = profile if profile is not None else coder.entropy_profile(tokens)
    out = dict(base) if base else {}
    if "alpha_best" not in out or "entropy_bits" not in out or "eof_bits" not in out:
        alpha, _mode = coder.choose_alpha(tokens, None, None, coder.alpha_max, profile=prof)
        h, eof = prof.bits([float(alpha), 1.0])
        out.update({"n_tokens": len(tokens), "alpha_best": float(alpha), "entropy_bits": float(h[0]),
                    "entropy_bits_alpha1": float(h[1]), "eof_bits": float(eof[0])})
    curve = coder.temperature_bits(prof, float(out["alpha_best"] or 1.0), T_GRID)
    t_star, low = parabola_min(T_GRID, curve)
    at1 = float(curve[T_GRID.index(1.0)])
    out["temperature_star"] = float(t_star)
    out["temperature_gain_pct"] = 100.0 * (at1 - low) / at1
    return out


def values(measures) -> dict:
    """The saving s, the place q of T* from T = 1, the place of its value in the costs, ok and the candidates."""
    def col(name):
        return np.asarray([float(m.get(name, np.nan)) if m.get(name) is not None else np.nan for m in measures])

    star, eof, t_star, gain = col("entropy_bits"), col("eof_bits"), col("temperature_star"), col("temperature_gain_pct")
    with np.errstate(invalid="ignore", over="ignore"):
        at1 = star + np.nan_to_num(eof, nan=0.0)   # the code length at T = 1: the text and its end
        ok = np.isfinite(t_star) & np.isfinite(gain) & np.isfinite(at1)
        s = np.where(ok, np.maximum(np.nan_to_num(gain), 0.0) / 100.0 * np.nan_to_num(at1), 0.0)
        q = np.where(ok, np.round((np.nan_to_num(t_star, nan=1.0) - 1.0) / T_STEP), 0.0)
    q = np.clip(q, -T_BELOW, T_ABOVE).astype(np.int64)
    place = np.where(q < 0, -q, np.where(q > 0, T_BELOW + q, 0))
    return {"s": s, "q": q, "place": place, "ok": ok, "cand": ok & (q != 0) & (s > EPS)}


# ---- the automaton ------------------------------------------------------------------------------------------------
def automaton_costs(s, v, cand, n_values: int, start: float = START, rounds_max: int = ROUNDS):
    """(cost [V + 1] in bits (cost(v) = c(v) - c_0, infinite at the place 0), the rounds made, the counts) from a pool:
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


class UnsupervisedIRCOT:
    """IRC-OT fitted on a pool of texts without labels. The method ``predict`` gives the texts that IRC-OT calls AI."""

    def __init__(self):
        self.cost = None

    @staticmethod
    def _before(called_before, n):
        return np.zeros(n, dtype=bool) if called_before is None else np.asarray(called_before, dtype=bool)

    def fit(self, pool_measures, called_before=None):
        """``called_before``: the pool texts that IRC-RP calls AI, which are left out of the pool."""
        x = values(pool_measures)
        pool = x["ok"] & ~self._before(called_before, len(x["s"]))
        self.cost, self.rounds, self.counts = automaton_costs(x["s"][pool], x["place"][pool], x["cand"][pool], VALUES)
        self.pool_size = int(pool.sum())
        return self

    def kept(self, measures, called_before=None) -> np.ndarray:
        """The texts over their cost on either side of T = 1 (coded with their temperature)."""
        if self.cost is None:
            raise RuntimeError("fit the automaton on a pool first")
        x = values(measures)
        return x["cand"] & (x["s"] > self.cost[x["place"]]) & ~self._before(called_before, len(x["s"]))

    def predict(self, measures, called_before=None) -> np.ndarray:
        """The texts that IRC-OT calls AI: kept, with T* below 1."""
        return self.kept(measures, called_before) & (values(measures)["q"] < 0)

    def temperature(self, measures, called_before=None) -> np.ndarray:
        """The temperature each text is coded with after this stage: its grid value when kept, else 1."""
        x = values(measures)
        return np.where(self.kept(measures, called_before), 1.0 + T_STEP * x["q"], 1.0)

    def summary(self) -> dict:
        return {"stage": "IRC-OT", "pool": self.pool_size, "kept_in_pool": int(self.counts[1:].sum()),
                "kept_below_1": int(self.counts[1:T_BELOW + 1].sum()), "values": VALUES, "rounds": self.rounds}


if __name__ == "__main__":   # a self-test on synthetic values: the rounds end and the rule is the cost rule
    rng = np.random.default_rng(2)
    ms = [{"entropy_bits": 2000.0, "eof_bits": 8.0, "temperature_star": float(np.clip(rng.normal(1.0, 0.08), 0.5, 2.0)),
           "temperature_gain_pct": float(rng.gamma(1.0, 0.4))} for _ in range(3000)]
    ot = UnsupervisedIRCOT().fit(ms)
    x = values(ms)
    assert np.array_equal(ot.predict(ms), x["cand"] & (x["s"] > ot.cost[x["place"]]) & (x["q"] < 0))
    assert parabola_min([0.95, 1.0, 1.05], [10.0, 9.0, 10.0]) == (1.0, 9.0)
    print(f"self-test passed: {int(ot.predict(ms).sum())} of {len(ms)} called. {ot.summary()}")

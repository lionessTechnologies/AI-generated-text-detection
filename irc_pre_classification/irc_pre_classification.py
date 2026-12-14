"""IRC pre-classification (unsupervised): the stages of Incremental Residual Compression that call a text AI before
any classifier sees it, one after the other.

    1. Unsupervised IRC-RP   (unsupervised_irc_rp.py)   the repetition penalty a*
    2. Unsupervised IRC-OT   (unsupervised_irc_ot.py)   the optimal softmax temperature T*, on the texts IRC-RP leaves

Each stage fits an automaton on a POOL OF UNLABELED TEXTS (training texts, without their labels) and
then decides every text with the pool's costs: a text whose saving exceeds the cost of signalling it is kept, and a
kept text is called AI (IRC-OT: only when its T* is below 1). A text is called by the first stage that calls it; the
texts that no stage calls go on to the classifier. No label is read anywhere: the stages are UNSUPERVISED.

The default, stages ("rp", "ot"), is the cascade "IRC-RP, then IRC-OT". Our method uses the combined automaton of
combined_irc.py, of which this cascade is the special case CombinedIRC(force="RO", stages="two_stages").

    from irc_pre_classification import IRCPreClassification

    pre = IRCPreClassification()                                    # stages ("rp", "ot")
    pre.fit(pool_measures)                                          # the measures of unlabeled training texts
    result = pre.predict(measures)
    result["called"]                                                # bool array: the texts called AI

The measures of a text are plain numbers (a dict): the columns entropy_bits_alpha1, entropy_bits, alpha_best,
eof_bits, temperature_star and temperature_gain_pct of train_and_test/methods/ours_features.py.
"""
from __future__ import annotations

import numpy as np

try:   # as a package (import irc_pre_classification) or as plain files of one folder
    from . import unsupervised_irc_ot as _ot
    from . import unsupervised_irc_rp as _rp
except ImportError:
    import unsupervised_irc_ot as _ot
    import unsupervised_irc_rp as _rp

ORDER = ("rp", "ot")
NAMES = {"rp": "Unsupervised IRC-RP", "ot": "Unsupervised IRC-OT"}


class IRCPreClassification:
    """The stages in their order; ``fit`` on the measures of unlabeled pool texts, ``predict`` on any texts."""

    def __init__(self, stages=("rp", "ot"), alpha_max: float = 2.0):
        stages = tuple(stages)
        if not stages or any(s not in ORDER for s in stages) or len(set(stages)) != len(stages):
            raise ValueError(f"stages must be distinct names of {ORDER}")
        self.stages = tuple(s for s in ORDER if s in stages)       # always in the order of the cascade
        self.alpha_max = float(alpha_max)
        self.rp = self.ot = None

    # ---- the measures of one text -------------------------------------------------------------------------------
    def measure(self, coder, text_or_tokens) -> dict:
        """The measures that the chosen stages need of one text: one forward pass of the model."""
        tokens = coder.tokenize(text_or_tokens) if isinstance(text_or_tokens, str) else [int(t) for t in text_or_tokens]
        prof = coder.entropy_profile(tokens)
        m = _rp.measure(coder, tokens, profile=prof)
        if "ot" in self.stages:
            m = _ot.measure(coder, tokens, profile=prof, base=m)
        return m

    # ---- the decisions --------------------------------------------------------------------------------------------
    def _run(self, measures, fit: bool) -> dict:
        n = len(measures)
        called = np.zeros(n, dtype=bool)
        out = {s: np.zeros(n, dtype=bool) for s in ORDER}
        if "rp" in self.stages:
            if fit:
                self.rp = _rp.UnsupervisedIRCRP(self.alpha_max).fit(measures)
            out["rp"] = self.rp.predict(measures)
            called = called | out["rp"]
        if "ot" in self.stages:
            if fit:
                self.ot = _ot.UnsupervisedIRCOT().fit(measures, called_before=called)
            kept = self.ot.kept(measures, called_before=called)
            q = _ot.values(measures)["q"]
            out["ot"] = kept & (q < 0)
            called = called | out["ot"]
        stage = np.where(out["rp"], 1, np.where(out["ot"], 2, 0))
        return {**out, "called": called, "stage": stage}

    def fit(self, pool_measures):
        """Fit every stage on the measures of the pool texts (no label is read): IRC-RP on all of them, each later
        stage on the pool texts that the earlier stages do not call AI."""
        self.pool_result = self._run(list(pool_measures), fit=True)
        return self

    def predict(self, measures) -> dict:
        """{"rp", "ot": the texts each stage calls AI; "called": the texts any stage calls; "stage": the number of the
        stage that calls a text (1 IRC-RP, 2 IRC-OT; 0: not called)}, bool / int arrays."""
        if any(getattr(self, s) is None for s in self.stages):
            raise RuntimeError("fit the stages on a pool first")
        return self._run(list(measures), fit=False)

    def summary(self) -> list:
        return [getattr(self, s).summary() for s in self.stages]

    # ---- the fitted automata as plain numbers ---------------------------------------------------------------------
    def to_dict(self) -> dict:
        """The fitted stages IRC-RP and IRC-OT as plain numbers (for a JSON file): the cost in bits of every value
        (None where it is infinite), with the pool size, the rounds and the counts of each automaton."""
        out = {"stages": list(self.stages), "alpha_max": self.alpha_max}
        for name in self.stages:
            a = getattr(self, name)
            if a is None:
                raise RuntimeError("fit the stages on a pool first")
            out[name] = {"cost": [float(c) if np.isfinite(c) else None for c in a.cost], "rounds": int(a.rounds),
                         "pool": int(a.pool_size), "counts": [int(c) for c in a.counts]}
            if name == "rp":
                out[name]["values"] = int(a.values)
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "IRCPreClassification":
        """The pre-classification of to_dict again: it decides every text as the fitted one did."""
        self = cls(tuple(d["stages"]), float(d.get("alpha_max", 2.0)))
        for name in self.stages:
            a = _rp.UnsupervisedIRCRP(self.alpha_max) if name == "rp" else _ot.UnsupervisedIRCOT()
            a.cost = np.array([np.inf if c is None else c for c in d[name]["cost"]], dtype=float)
            a.rounds, a.pool_size = int(d[name]["rounds"]), int(d[name]["pool"])
            a.counts = np.array(d[name]["counts"], dtype=np.int64)
            if name == "rp":
                a.values = int(d[name]["values"])
            setattr(self, name, a)
        return self


if __name__ == "__main__":   # a self-test on synthetic measures: the cascade is the stages composed by hand
    rng = np.random.default_rng(4)
    ms = []
    for _ in range(4000):
        ai = rng.random() < 0.5
        ms.append({"entropy_bits_alpha1": 2000.0,
                   "entropy_bits": 2000.0 - float(rng.gamma(1.0, 14.0 if ai else 3.0)),
                   "alpha_best": 1.0 + 0.01 * int(rng.integers(0, 45 if ai else 12)), "eof_bits": 9.0,
                   "temperature_star": float(np.clip(rng.normal(0.93 if ai else 1.03, 0.07), 0.5, 2.0)),
                   "temperature_gain_pct": float(rng.gamma(1.0, 0.9 if ai else 0.25))})
    pool, rest = ms[:2500], ms[2500:]
    pre = IRCPreClassification().fit(pool)
    got = pre.predict(rest)
    rp = _rp.UnsupervisedIRCRP().fit(pool)
    ot = _ot.UnsupervisedIRCOT().fit(pool, called_before=rp.predict(pool))
    by_hand_rp = rp.predict(rest)
    by_hand_ot = ot.predict(rest, called_before=by_hand_rp)
    assert np.array_equal(got["rp"], by_hand_rp) and np.array_equal(got["ot"], by_hand_ot)
    assert np.array_equal(got["called"], by_hand_rp | by_hand_ot) and not (got["rp"] & got["ot"]).any()
    import json
    again = IRCPreClassification.from_dict(json.loads(json.dumps(pre.to_dict()))).predict(rest)
    assert all(np.array_equal(got[k], again[k]) for k in ("rp", "ot", "called", "stage"))   # written and read again
    print(f"self-test passed: of {len(rest)} texts IRC-RP calls {int(got['rp'].sum())}, IRC-OT {int(got['ot'].sum())}; "
          f"{pre.summary()}")

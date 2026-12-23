"""The combined IRC automaton, the IRC pre-classification of our method. The stages IRC-RP (the repetition penalty
a*) and IRC-OT (the softmax temperature T*) form ONE automaton, and the order of the two stages is itself an arc that
every text chooses.

    Start --(RP first)--> IRC-RP --(no)--> IRC-OT --(no)--> the calibrated pair
      |                     |                 |
      |                     +--(yes)--> AI    +--(yes, T* below 1)--> AI
      +--(OT first)---> IRC-OT --(no, or yes with T* above 1)--> IRC-RP --(no)--> the calibrated pair
                            |                                     |
                            +--(yes, T* below 1)--> AI            +--(yes)--> AI

The automaton has four nodes, two per branch: RO (IRC-RP first, then IRC-OT) and OR (IRC-OT first, then IRC-RP). Each
node is the automaton of its stage (the costs of unsupervised_irc_rp / unsupervised_irc_ot, unchanged): the first
node of a branch is fitted on the pool texts of the branch, the second on those of them that the first does not call.
Every text takes the branch of its shorter code and is called AI when EITHER node of that branch calls it (both IRC
stages, Section IV-C of the paper). The texts that neither node calls go on to the calibrated pair with their values
unchanged. No label is read anywhere.

The code length of a text on a branch, in bits, counted from its code without any arc (the order arc included):

    branch RO (IRC-RP, then IRC-OT)
        IRC-RP keeps it (AI):                c(RO) + c0_RP - net_RP
        otherwise:                           c(RO) + c0_RP + c0_OT - max(net_OT, 0)
    branch OR (IRC-OT, then IRC-RP)
        IRC-OT keeps it with T* below 1 (AI): c(OR) + c0_OT - net_OT
        otherwise:                           c(OR) + c0_OT - max(net_OT, 0) + c0_RP - max(net_RP, 0)

    net   = s - cost(v)   of the text at that node (s its saving, cost(v) = c(v) - c0 of the node's automaton), or
                          minus infinity when the text is not a candidate. The node keeps the text when net > 0
    c0    = -log2((N - n + 1) / (N + 2))   the 'no' arc of the node (N its pool, n the texts it keeps)
    c(b)  = -log2((n_b + 1) / (N + 2))     the order arc (N the pool, n_b of its texts on the branch b)

A text kept at IRC-OT with T* above 1 is coded with its temperature (its saving counts) and is not called. A text
takes OR only when OR is shorter by more than TIE bits (a tie, within rounding: RO).

The fit runs by rounds: first both branches are fitted on the whole pool and c(RO) = c(OR). Then every pool text takes
its branch, every node is fitted again on the pool texts that reach it, the order arc is counted again, and the texts
choose again. These steps are repeated until no text changes its branch, or for ROUNDS rounds (a warning then: the
nodes were fitted on the branches of the round before the last choice). On the training set of the paper (244,062 MAGE
texts matched by length) with the values of Ettin-150M, the fit converges after 21 rounds and calls 82,331 texts AI.
A text without values passes a node at its 'no' arc c0.

``force`` = "RO" or "OR" puts every text on one branch: CombinedIRC(force="RO") is the cascade IRC-RP, then IRC-OT of
irc_pre_classification.py, call for call (the self-test checks it). The paper uses the free automaton (force None).

    from irc_pre_classification import CombinedIRC
    irc = CombinedIRC().fit(pool_measures)   # the measures of unlabeled pool texts, one dict per text
    out = irc.predict(measures)              # "called" (AI), "branch" (0 RO, 1 OR), "stage" (1 IRC-RP, 2 IRC-OT)
    saved = irc.to_dict()                    # plain numbers (kind "combined_irc"), read by CombinedIRC.from_dict(saved)

The measures of a text are the stored columns entropy_bits_alpha1, entropy_bits, alpha_best, eof_bits,
temperature_star and temperature_gain_pct of train_and_test/methods/ours_features.py.
"""
from __future__ import annotations

import math
import warnings

import numpy as np

try:   # as a package (import irc_pre_classification) or as plain files of one folder
    from . import unsupervised_irc_ot as _ot
    from . import unsupervised_irc_rp as _rp
except ImportError:
    import unsupervised_irc_ot as _ot
    import unsupervised_irc_rp as _rp

KIND = "combined_irc"        # the kind of the automaton in a model file (to_dict / from_dict)
BRANCHES = ("RO", "OR")      # 0 (IRC-RP, then IRC-OT) and 1 (IRC-OT, then IRC-RP)
ROUNDS = 50                  # at most this many rounds of the order arc after the first choice
TIE = 1e-9                   # bits: OR is taken only when it is shorter than RO by more than this


def no_bits(pool_size: int, kept: int) -> float:
    """c0 of a node: the cost of its 'no' arc."""
    return float(-math.log2((pool_size - kept + 1) / (pool_size + 2)))


def arc_bits(n_branch, n_pool: int) -> np.ndarray:
    """c(b) of the order arc for the counts n_branch of the two branches."""
    return -np.log2((np.asarray(n_branch, dtype=float) + 1.0) / (n_pool + 2.0))


class CombinedIRC:
    """The combined automaton, with ``fit`` on the measures of unlabeled pool texts and ``predict`` on any measures.
    ``force`` = "RO" or "OR" puts every text on one branch, and ``rounds`` is the largest number of rounds of the
    order arc."""

    def __init__(self, alpha_max: float = 2.0, force: str | None = None, rounds: int = ROUNDS):
        if force not in (None, "RO", "OR"):
            raise ValueError("force: None, 'RO' or 'OR'")
        self.alpha_max, self.force, self.rounds_max = float(alpha_max), force, int(rounds)
        self.nodes = None

    # ---- the measures of one text -------------------------------------------------------------------------------
    def measure(self, coder, text_or_tokens) -> dict:
        """The measures that the four nodes need of one text, from one forward pass of a coder object (see the
        stage modules)."""
        tokens = coder.tokenize(text_or_tokens) if isinstance(text_or_tokens, str) else [int(t) for t in text_or_tokens]
        prof = coder.entropy_profile(tokens)
        return _ot.measure(coder, tokens, profile=prof, base=_rp.measure(coder, tokens, profile=prof))

    # ---- the nodes of one branch, fitted on the pool texts of that branch --------------------------------------------
    def _fit_branch(self, b: str, meas):
        if b == "RO":
            rp = _rp.UnsupervisedIRCRP(self.alpha_max).fit(meas)
            ot = _ot.UnsupervisedIRCOT().fit(meas, called_before=rp.predict(meas) if len(meas) else None)
        else:
            none = np.zeros(len(meas), dtype=bool)
            ot = _ot.UnsupervisedIRCOT().fit(meas, called_before=none)
            first = ot.predict(meas, called_before=none) if len(meas) else none
            rp = _rp.UnsupervisedIRCRP(self.alpha_max).fit([meas[i] for i in np.flatnonzero(~first)])
        return {"rp": rp, "ot": ot}

    # ---- the code lengths of the texts on both branches -------------------------------------------------------------
    def _codes(self, meas, arc) -> dict:
        xr, xo = _rp.values(meas, self.alpha_max), _ot.values(meas)
        n = len(xr["s"])
        L = np.zeros((2, n))
        ai = np.zeros((2, n), dtype=bool)
        stage = np.zeros((2, n), dtype=np.int8)         # the node that calls the text: 1 IRC-RP, 2 IRC-OT, 0 none
        below = xo["q"] < 0
        with np.errstate(invalid="ignore"):
            for k, b in enumerate(BRANCHES):
                rp, ot = self.nodes[b]["rp"], self.nodes[b]["ot"]
                net_rp = np.where(xr["cand"], xr["s"] - rp.cost[np.clip(xr["v"], 0, rp.values)], -np.inf)
                net_ot = np.where(xo["cand"], xo["s"] - ot.cost[xo["place"]], -np.inf)
                c0_rp = no_bits(rp.pool_size, int(rp.counts[1:].sum()))
                c0_ot = no_bits(ot.pool_size, int(ot.counts[1:].sum()))
                if b == "RO":
                    first = net_rp > 0
                    second = ~first & (net_ot > 0) & below
                    L[k] = arc[k] + c0_rp + np.where(first, -net_rp, c0_ot - np.maximum(net_ot, 0.0))
                    stage[k] = np.where(first, 1, np.where(second, 2, 0))
                else:
                    first = (net_ot > 0) & below
                    second = ~first & (net_rp > 0)
                    L[k] = arc[k] + c0_ot + np.where(first, -net_ot,
                                                     -np.maximum(net_ot, 0.0) + c0_rp - np.maximum(net_rp, 0.0))
                    stage[k] = np.where(first, 2, np.where(second, 1, 0))
                ai[k] = first | second
        return {"L": L, "ai": ai, "stage": stage}

    def _choose(self, codes) -> np.ndarray:
        n = codes["L"].shape[1]
        if self.force is not None:
            return np.full(n, BRANCHES.index(self.force), dtype=np.int8)
        return (codes["L"][0] - codes["L"][1] > TIE).astype(np.int8)    # a tie stays on RO

    @staticmethod
    def _take(codes, branch) -> dict:
        """The result of every text on its branch."""
        i = np.arange(len(branch))
        stage = codes["stage"][branch, i]
        return {"called": codes["ai"][branch, i], "branch": branch, "stage": stage, "bits": codes["L"][branch, i],
                "rp": stage == 1, "ot": stage == 2}

    # ---- fit and predict ---------------------------------------------------------------------------------------------
    def fit(self, pool_measures):
        """Fit the four nodes and the order arc on the measures of the pool texts (no label is read), by rounds. The
        result on the pool (as predict gives it) is kept in pool_result."""
        meas = list(pool_measures)
        n = len(meas)
        self.pool_size = n
        if self.force is not None:
            branch = np.full(n, BRANCHES.index(self.force), dtype=np.int8)
            self.nodes = {b: self._fit_branch(b, meas if b == self.force else []) for b in BRANCHES}
            self.arc = np.array([0.0, np.inf]) if self.force == "RO" else np.array([np.inf, 0.0])
            self.rounds, self.converged, self.history = 0, True, []
        else:
            self.nodes = {b: self._fit_branch(b, meas) for b in BRANCHES}        # both branches on the whole pool
            self.arc = arc_bits([n / 2.0, n / 2.0], n)                          # c(RO) = c(OR) at the start
            branch = self._choose(self._codes(meas, self.arc))
            self.history, self.rounds, self.converged = [int(branch.sum())], 0, False
            while self.rounds < self.rounds_max:
                self.nodes = {b: self._fit_branch(b, [meas[i] for i in np.flatnonzero(branch == k)])
                              for k, b in enumerate(BRANCHES)}
                self.arc = arc_bits([int((branch == 0).sum()), int((branch == 1).sum())], n)
                new = self._choose(self._codes(meas, self.arc))
                self.rounds += 1
                self.history.append(int(new.sum()))
                if np.array_equal(new, branch):
                    self.converged = True
                    break
                branch = new
            if not self.converged:
                warnings.warn(f"the order arc did not converge in {self.rounds_max} rounds: the nodes were fitted on the "
                              "branches of the round before the last choice", RuntimeWarning, stacklevel=2)
        self.pool_result = self._take(self._codes(meas, self.arc), branch)
        return self

    def predict(self, measures) -> dict:
        """{"called": AI (either node of the branch), "branch": 0 RO / 1 OR, "stage": the node that calls a text
        (1 IRC-RP, 2 IRC-OT, 0 not called), "bits": the code length of the chosen path (counted from the code without
        any arc), "rp" and "ot": the texts called by an IRC-RP node and by an IRC-OT node}, NumPy arrays."""
        if self.nodes is None:
            raise RuntimeError("fit the automaton on a pool first")
        codes = self._codes(list(measures), self.arc)
        return self._take(codes, self._choose(codes))

    def summary(self) -> dict:
        if self.nodes is None:
            raise RuntimeError("fit the automaton on a pool first")
        out = {"pool": self.pool_size, "force": self.force, "rounds": self.rounds, "converged": self.converged,
               "texts_on_OR_by_round": self.history,
               "order_arc_bits": {b: (None if not np.isfinite(c) else round(float(c), 4)) for b, c in zip(BRANCHES, self.arc)}}
        for b in BRANCHES:
            out[b] = {}
            for name in ("rp", "ot"):
                a = self.nodes[b][name]
                out[b].update({f"{name}_pool": a.pool_size, f"{name}_kept": int(a.counts[1:].sum()),
                               f"{name}_rounds": a.rounds})
        return out

    # ---- the fitted automaton as plain numbers (for the model file of the method) ----------------------------------
    def to_dict(self) -> dict:
        """The fitted automaton as plain numbers (for a JSON file): the order arc and, for every node, the cost in bits
        of every value (None where it is infinite) with its pool size, rounds and counts. The kind is "combined_irc"."""
        if self.nodes is None:
            raise RuntimeError("fit the automaton on a pool first")

        def node(a, values=None):
            d = {"cost": [float(c) if np.isfinite(c) else None for c in a.cost], "rounds": int(a.rounds),
                 "pool": int(a.pool_size), "counts": [int(c) for c in a.counts]}
            if values is not None:
                d["values"] = int(values)
            return d
        return {"kind": KIND, "alpha_max": self.alpha_max, "force": self.force,
                "arc": [float(c) if np.isfinite(c) else None for c in self.arc], "summary": self.summary(),
                "nodes": {b: {"rp": node(self.nodes[b]["rp"], self.nodes[b]["rp"].values),
                              "ot": node(self.nodes[b]["ot"])} for b in BRANCHES}}

    @classmethod
    def from_dict(cls, d: dict) -> "CombinedIRC":
        """The automaton of to_dict again: it decides every text as the fitted one did. A dict of another kind (the
        cascade's: IRCPreClassification.from_dict), or of a version of this code with one node per branch, is
        refused."""
        if d.get("kind") != KIND:
            raise ValueError(f"not a combined IRC automaton (kind {d.get('kind')!r}). The cascade IRC-RP, then IRC-OT "
                             "is read by IRCPreClassification.from_dict")
        if d.get("stages", "two_stages") != "two_stages" or any(d["nodes"][b][x] is None for b in BRANCHES
                                                               for x in ("rp", "ot")):
            raise ValueError("an automaton of an earlier version of this code (one node per branch): not the "
                             "automaton of the paper")
        self = cls(float(d.get("alpha_max", 2.0)), d.get("force"))
        self.nodes = {}
        for b in BRANCHES:
            self.nodes[b] = {}
            for name in ("rp", "ot"):
                nd = d["nodes"][b][name]
                a = _rp.UnsupervisedIRCRP(self.alpha_max) if name == "rp" else _ot.UnsupervisedIRCOT()
                a.cost = np.array([np.inf if c is None else c for c in nd["cost"]], dtype=float)
                a.rounds, a.pool_size = int(nd["rounds"]), int(nd["pool"])
                a.counts = np.array(nd["counts"], dtype=np.int64)
                if name == "rp":
                    a.values = int(nd["values"])
                self.nodes[b][name] = a
        self.arc = np.array([np.inf if c is None else c for c in d["arc"]], dtype=float)
        s = d.get("summary", {})
        self.pool_size, self.rounds = int(s.get("pool", 0)), int(s.get("rounds", 0))
        self.converged, self.history = bool(s.get("converged", True)), list(s.get("texts_on_OR_by_round", []))
        return self


if __name__ == "__main__":   # a self-test on synthetic measures (the generator of the cascade's self-test)
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the folder that holds the package
    import irc_pre_classification as package  # noqa: E402
    from irc_pre_classification import IRCPreClassification  # noqa: E402

    rng = np.random.default_rng(4)
    ms = []
    for _ in range(6000):
        ai = rng.random() < 0.5
        ms.append({"entropy_bits_alpha1": 2000.0,
                   "entropy_bits": 2000.0 - float(rng.gamma(1.0, 14.0 if ai else 3.0)),
                   "alpha_best": 1.0 + 0.01 * int(rng.integers(0, 45 if ai else 12)), "eof_bits": 9.0,
                   "temperature_star": float(np.clip(rng.normal(0.93 if ai else 1.03, 0.07), 0.5, 2.0)),
                   "temperature_gain_pct": float(rng.gamma(1.0, 0.9 if ai else 0.25))})
    pool, rest = ms[:4000], ms[4000:]
    KEYS = ("called", "branch", "stage", "bits", "rp", "ot")

    # 1. every text on RO: the cascade of the package (IRCPreClassification), call for call and stage for stage
    ro = CombinedIRC(force="RO").fit(pool)
    built = IRCPreClassification().fit(pool)
    for got, ref in ((ro.pool_result, built.pool_result), (ro.predict(rest), built.predict(rest))):
        assert all(np.array_equal(got[k], ref[k]) for k in ("rp", "ot", "called", "stage"))
    # 2. every text on OR: IRC-OT on the whole pool, then IRC-RP on the texts it does not call
    zero = np.zeros(len(pool), dtype=bool)
    ot1 = _ot.UnsupervisedIRCOT().fit(pool, called_before=zero)
    o_pool = ot1.predict(pool, called_before=zero)
    rp2 = _rp.UnsupervisedIRCRP().fit([pool[i] for i in np.flatnonzero(~o_pool)])
    o_rest = ot1.predict(rest, called_before=np.zeros(len(rest), dtype=bool))
    by_hand = o_rest | (rp2.predict(rest) & ~o_rest)
    orr = CombinedIRC(force="OR").fit(pool)
    assert np.array_equal(orr.predict(rest)["called"], by_hand)
    # 3. the free automaton (the paper's) against a walk through the nodes, text by text, with the stage modules' own
    #    rules (not with _codes): the code length of each branch, the branch taken and the call of either node
    arc = CombinedIRC().fit(pool)
    out = arc.predict(rest)

    def walk(m):
        res = []
        for k, b in enumerate(BRANCHES):
            rp, ot = arc.nodes[b]["rp"], arc.nodes[b]["ot"]
            c0r, c0o = no_bits(rp.pool_size, int(rp.counts[1:].sum())), no_bits(ot.pool_size, int(ot.counts[1:].sum()))
            xr, xo = _rp.values([m], arc.alpha_max), _ot.values([m])
            kept_r, kept_o, below = bool(rp.predict([m])[0]), bool(ot.kept([m])[0]), bool(xo["q"][0] < 0)
            yes_r = c0r + rp.cost[min(int(xr["v"][0]), rp.values)] - float(xr["s"][0])   # its 'yes' arc, less its saving
            yes_o = c0o + ot.cost[int(xo["place"][0])] - float(xo["s"][0])
            if b == "RO":
                bits, ai = (yes_r, True) if kept_r else (c0r + (yes_o if kept_o else c0o), kept_o and below)
            else:
                bits, ai = (yes_o, True) if (kept_o and below) else ((yes_o if kept_o else c0o) + (yes_r if kept_r else c0r),
                                                                     kept_r)
            res.append((float(arc.arc[k]) + bits, ai))
        return res

    for i, m in enumerate(rest):
        (l_ro, ai_ro), (l_or, ai_or) = walk(m)
        b = int(l_ro - l_or > TIE)
        assert abs(min(l_ro, l_or) - out["bits"][i]) < 1e-6 and b == out["branch"][i], i
        assert (ai_or if b else ai_ro) == bool(out["called"][i]), i
    assert np.array_equal(out["called"], out["rp"] | out["ot"]) and not (out["rp"] & out["ot"]).any()
    # 4. the pool's result is the prediction on the pool. At convergence each node is the fit on the texts that reach it
    on_pool = arc.predict(pool)
    assert all(np.array_equal(arc.pool_result[k], on_pool[k]) for k in KEYS)
    assert arc.converged
    for k, b in enumerate(BRANCHES):
        refit = arc._fit_branch(b, [pool[i] for i in np.flatnonzero(arc.pool_result["branch"] == k)])
        assert all(np.array_equal(refit[n].cost, arc.nodes[b][n].cost) for n in ("rp", "ot"))
    # 5. written (JSON) and read again: the same decisions. A dict of the cascade or with one node per branch is refused
    saved = json.loads(json.dumps(arc.to_dict()))
    assert saved["kind"] == KIND
    again = CombinedIRC.from_dict(saved)
    assert all(np.array_equal(out[k], again.predict(rest)[k]) for k in KEYS) and again.summary() == arc.summary()
    for bad in (built.to_dict(), dict(saved, stages="one_node"), dict(saved, stages="one_stage")):
        try:
            CombinedIRC.from_dict(bad)
            raise AssertionError("a dict that is not the automaton of the paper was read")
        except ValueError:
            pass
    # 6. the class that the package exports is this automaton: the same fit, the same dict, the same decisions
    assert "CombinedIRC" in package.__all__ and package.CombinedIRC.__module__ == "irc_pre_classification.combined_irc"
    pk = package.CombinedIRC().fit(pool)
    assert pk.to_dict() == arc.to_dict() and all(np.array_equal(pk.predict(rest)[k], out[k]) for k in KEYS)
    assert all(np.array_equal(package.CombinedIRC.from_dict(saved).predict(rest)[k], out[k]) for k in KEYS)
    # 7. the largest number of rounds reached: a warning, and the result of the last fit
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        short = CombinedIRC(rounds=0).fit(pool)
    assert not short.converged and short.rounds == 0
    assert any(issubclass(w.category, RuntimeWarning) and "did not converge" in str(w.message) for w in caught)

    # 8. the measures of a text: those of the cascade (a stand-in coder, no language model)
    class _Profile:
        def __init__(self, n):
            self.n = n

        def bits(self, alphas):
            return np.array([2.0 * self.n / a for a in alphas]), np.array([9.0 + a for a in alphas])

    class _Coder:
        alpha_max = 2.0

        def tokenize(self, text):
            return list(range(len(text)))

        def entropy_profile(self, tokens):
            return _Profile(len(tokens))

        def choose_alpha(self, tokens, _a, _b, alpha_max, profile=None):
            return 1.07, "stand-in"

        def temperature_bits(self, prof, alpha, grid):
            return [prof.n * (1.0 + (t - 0.9) ** 2) for t in grid]

    sentence = "a made-up sentence of the self-test"
    m_comb, m_casc = CombinedIRC().measure(_Coder(), sentence), IRCPreClassification().measure(_Coder(), sentence)
    assert m_comb == m_casc and set(m_comb) >= set(pool[0])
    second = int(((out["branch"] == 0) & (out["stage"] == 2)).sum() + ((out["branch"] == 1) & (out["stage"] == 1)).sum())
    print(f"self-test passed: cascade {int(built.predict(rest)['called'].sum())}, IRC-OT first {int(by_hand.sum())}, "
          f"combined automaton {int(out['called'].sum())} of {len(rest)} texts called ({second} by a second node), "
          f"{int(out['branch'].sum())} on OR. {arc.summary()}")

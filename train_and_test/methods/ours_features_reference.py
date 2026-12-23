"""The plain implementation of the values of ours_features.py, operation by operation as their definitions read
(see the first lines of ours_features.py). It is used to check the faster implementation of that module.

ReferenceFeatures reads the text once with the transformer and applies the output layer to its last hidden states in
blocks of 256 positions (128 for C) in float32. It computes H(a) and EOF(a) at all 101 penalties on the processor
(the logits of the ids of the text in float64, with one float32 log-sum-exp of all the other ids of a position),
C(T) at all 31 temperatures, and the online temperature A one symbol after the other, as float64 sums over the whole
vocabulary.

Its own arrangement takes model.get_decoder() as the transformer and model.get_output_embeddings() as the head: the
logits of Qwen and of most causal models, but not those of the Ettin decoders (see "The output head" in
ours_features.py). reference_for(feat) therefore runs this code on the transformer, the head and the symbols that the
fast class chose, so that a comparison covers every step after the logits (the logits themselves are covered by the
self-test of the head when the fast class is built).

    from ours_features import OursFeatures
    from ours_features_reference import compare
    feat = OursFeatures("jhu-clsp/ettin-decoder-150m", device="cpu")
    summary = compare(feat, texts)            # counts and differences only, with summary["passed"]
"""
from __future__ import annotations

import math
import struct

import numpy as np
import torch

MODEL = "jhu-clsp/ettin-decoder-150m"
ALPHAS = [round(1.0 + 0.01 * i, 2) for i in range(101)]            # repetition penalties 1.00, 1.01, ..., 2.00
TEMPERATURES = [round(0.50 + 0.05 * i, 2) for i in range(31)]      # temperatures 0.50, 0.55, ..., 2.00
ETA, B_MIN, B_MAX = 0.002, 0.6, 1.7                                # online temperature: step and bounds of b
BLOCK, BLOCK_C = 256, 128                                          # positions per call of the output layer
LN2 = math.log(2.0)
NAN = float("nan")
COLUMNS = ["text_sha256", "n_bytes", "n_tokens", "entropy_bits", "entropy_bits_alpha1", "eof_bits", "alpha_best",
           "temperature_star", "temperature_gain_pct", "atemp_bits", "h_adj_bits"]


def penalise(z, seen, a: float):
    """The logits z under the repetition penalty a, where seen marks the ids that occur at an earlier position."""
    return torch.where(seen, torch.where(z > 0, z / a, z * a), z)


def parabola_minimum(grid, cost) -> tuple[float, float]:
    """(T*, C*): the vertex of the parabola through the first minimum of the grid and its two neighbours, or the grid
    minimum itself when it is an end of the grid or when the three points do not bend upwards."""
    k = int(np.argmin(cost))
    if k == 0 or k == len(cost) - 1:
        return float(grid[k]), float(cost[k])
    c0, c1, c2 = float(cost[k - 1]), float(cost[k]), float(cost[k + 1])
    den = c0 - 2.0 * c1 + c2
    if den <= 0:
        return float(grid[k]), c1
    return float(grid[k]) + 0.5 * (grid[k + 1] - grid[k]) * (c0 - c2) / den, c1 - (c0 - c2) ** 2 / (8.0 * den)


class ReferenceFeatures:
    def __init__(self, model: str = MODEL, device: str | None = None):
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kw = {"dtype": torch.float32} if int(transformers.__version__.split(".")[0]) >= 5 else {"torch_dtype": torch.float32}
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._bind(AutoTokenizer.from_pretrained(model), AutoModelForCausalLM.from_pretrained(model, **kw).to(device).eval())

    @classmethod
    def from_loaded(cls, tokenizer, model):
        """Around a tokenizer and a float32 model that are loaded already."""
        self = object.__new__(cls)
        self._bind(tokenizer, model)
        return self

    def _bind(self, tokenizer, model) -> None:
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None and backend.normalizer is not None:
            backend.normalizer = None            # byte-exact tokens: no Unicode normalization of the text
        self.tokenizer, self.model = tokenizer, model
        self.device = next(model.parameters()).device
        self.eos = int(tokenizer.eos_token_id)   # the end-of-file symbol
        self.bos = self.eos if tokenizer.bos_token_id is None else int(tokenizer.bos_token_id)   # the start symbol

    def token_ids(self, text: str):
        """The token ids of the whole text, or None when the text gets no values (see the module's first lines)."""
        tok = self.tokenizer
        try:
            ids = tok(text, add_special_tokens=False, split_special_tokens=True)["input_ids"]
        except TypeError:
            ids = tok(text, add_special_tokens=False)["input_ids"]
        if self.eos in ids or tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
            return None
        return list(ids)

    def logits(self, hidden, block: int):
        """The float32 logits of all positions, one block of positions after the other: (first position, logits)."""
        head = self.model.get_output_embeddings()
        for s in range(0, hidden.shape[0], block):
            yield s, head(hidden[s:s + block]).float()

    @torch.inference_mode()
    def features(self, text: str) -> dict:
        """The values of one text under the names of COLUMNS (without the hash), or nan for a text that has none."""
        n_bytes = len(text.encode("utf-8"))
        tokens = self.token_ids(text)
        if tokens is None:
            return dict(zip(COLUMNS[1:], [n_bytes, 0] + [NAN] * (len(COLUMNS) - 3)))
        n, dev = len(tokens), self.device
        decoder = self.model.get_decoder() if hasattr(self.model, "get_decoder") else self.model.model
        ids = torch.tensor([[self.bos] + tokens], device=dev)
        hidden = decoder(input_ids=ids, use_cache=False).last_hidden_state[0]    # [N+1, d]: row t is for symbol t

        # the N+1 coded symbols, the ids that occur among them, and per position which of these ids occurred earlier
        symbols = np.append(np.asarray(tokens, dtype=np.int64), self.eos)
        uniq, first, target = np.unique(symbols, return_index=True, return_inverse=True)
        seen = torch.from_numpy(first)[None, :] < torch.arange(n + 1)[:, None]
        target = torch.from_numpy(target)[:, None]           # the symbol of every position as an index into uniq
        uniq_d = torch.from_numpy(uniq).to(dev)
        in_text = torch.zeros(self.model.get_output_embeddings().weight.shape[0], dtype=torch.bool, device=dev)
        in_text[uniq_d] = True

        # per position: the logits of these ids (float64) and the log-sum-exp of the logits of all the other ids
        own = torch.empty(n + 1, len(uniq), dtype=torch.float64)
        rest = torch.empty(n + 1, dtype=torch.float64)
        for s, z in self.logits(hidden, BLOCK):
            own[s:s + len(z)] = z[:, uniq_d].double().cpu()
            rest[s:s + len(z)] = torch.logsumexp(z.masked_fill(in_text, -math.inf), dim=-1).double().cpu()

        # H(a) and EOF(a) on the grid of penalties
        lp = np.empty((len(ALPHAS), n + 1))                  # log2 p_t(a)[x_t]
        for i, a in enumerate(ALPHAS):
            z = penalise(own, seen, a)
            lse = torch.logaddexp(rest, torch.logsumexp(z, dim=-1))
            lp[i] = ((z.gather(1, target).squeeze(1) - lse) / LN2).numpy()
        h, eof = -lp[:, :-1].sum(axis=1), -lp[:, -1]
        k = int(np.argmin(h))                                # the first minimum: a* = ALPHAS[k]

        # at a*: a block of logits of the whole vocabulary in float64, and the logit of the coded symbol of each row
        seen_d, symbols_d = seen.to(dev), torch.from_numpy(symbols).to(dev)[:, None]

        def at_a_star(s: int, z):
            q, rows = z.double(), slice(s, s + len(z))
            q[:, uniq_d] = penalise(q[:, uniq_d], seen_d[rows], ALPHAS[k])
            return q, q.gather(1, symbols_d[rows]).squeeze(1)

        curve = torch.zeros(len(TEMPERATURES), dtype=torch.float64, device=dev)      # C(T) in nats
        for s, z in self.logits(hidden, BLOCK_C):
            q, x = at_a_star(s, z)
            for j, t in enumerate(TEMPERATURES):
                curve[j] += (torch.logsumexp(q / t, dim=1) - x / t).sum()

        b, online = 1.0, 0.0                                 # the online temperature, one symbol after the other
        for s, z in self.logits(hidden, BLOCK):
            q, x = at_a_star(s, z)
            for i in range(len(q)):
                bq, x_i = b * q[i], float(x[i])
                online += float(torch.logsumexp(bq, dim=0)) - b * x_i
                mean = float((torch.softmax(bq, dim=0) * q[i]).sum())
                b = min(B_MAX, max(B_MIN, b - ETA * (mean - x_i)))

        c = (curve / LN2).cpu().numpy()
        t_star, c_star = parabola_minimum(TEMPERATURES, c)
        c_one = float(c[TEMPERATURES.index(1.0)])
        H, EOF, A = float(h[k]), float(eof[k]), online / LN2
        return {"n_bytes": n_bytes, "n_tokens": n, "entropy_bits": H, "entropy_bits_alpha1": float(h[0]), "eof_bits": EOF,
                "alpha_best": ALPHAS[k], "temperature_star": t_star, "temperature_gain_pct": 100.0 * (c_one - c_star) / c_one,
                "atemp_bits": A, "h_adj_bits": H - max(0.0, H + EOF - A)}


# ---------------------------------------------------------------------------------- the check of the fast class
COMPARED = ["n_bytes", "n_tokens", "entropy_bits", "entropy_bits_alpha1", "eof_bits", "alpha_best", "temperature_star",
            "temperature_gain_pct", "atemp_bits", "h_adj_bits"]
BIT_COLUMNS = ["entropy_bits", "entropy_bits_alpha1", "eof_bits", "atemp_bits", "h_adj_bits"]
EXACT_REL, APPROX_BITS_REL, APPROX_T_STAR = 1e-9, 1e-5, 1e-3        # the limits of the check


def relative_difference(a: float, b: float) -> float:
    """|a - b| / max(|a|, |b|), but 0 for equal values and for two missing values, and inf when only one is a number."""
    if a == b or (a != a and b != b):
        return 0.0
    d, m = abs(a - b), max(abs(a), abs(b))
    return d / m if math.isfinite(d) and m > 0 else math.inf


def same_bits(a: float, b: float) -> bool:
    return (a != a and b != b) or struct.pack("<d", a) == struct.pack("<d", b)


class _HeadForReference:
    """What the reference calls the output embeddings: the head that the fast class chose."""

    def __init__(self, feat):
        self._head, self.weight = feat._head, feat.model.get_output_embeddings().weight

    def __call__(self, hidden):
        return self._head(hidden)


class _ModelForReference:
    """The model as the reference needs it: get_decoder() is the transformer and get_output_embeddings() the head that
    the fast class chose."""

    def __init__(self, feat):
        self._body, self._out, self._model = feat._body, _HeadForReference(feat), feat.model

    def get_decoder(self):
        return self._body

    def get_output_embeddings(self):
        return self._out

    def parameters(self):
        return self._model.parameters()


def reference_for(feat) -> tuple:
    """(the reference for the loaded model of the fast class feat, whether it had to be adapted). Not adapted: the
    reference as it stands (its own arrangement gives the logits, and the tokenizer has an end-of-sequence token).
    Adapted: its code on the transformer, the head and the symbols of the fast class."""
    if feat.reference_arrangement and feat.tokenizer.eos_token_id is not None:
        return ReferenceFeatures.from_loaded(feat.tokenizer, feat.model), False
    ref = object.__new__(ReferenceFeatures)
    ref.tokenizer, ref.model, ref.device = feat.tokenizer, _ModelForReference(feat), feat.device
    ref.eos, ref.bos = feat.eos, feat.bos
    return ref, True


def compare(feat, texts, mode: str | None = None) -> dict:
    """The values of every text by the fast class feat and by the reference, on the same loaded model. Returns a
    summary of counts and differences only (no value of a single text): per column the largest relative difference and
    the number of values that are not bit-identical, the texts whose a* differs, the largest |T* difference|, the
    failures, and "passed" with the "reasons" when it fails. Mode "exact" fails when a value differs by more than 1e-9
    relative, and mode "approx" when a code length differs by more than 1e-5 relative or T* by more than 1e-3. Both
    fail when a* or the number of tokens differs, or when a text fails in either implementation."""
    mode = mode or feat.mode
    ref, adapted = reference_for(feat)
    s = {"mode": mode, "n": 0, "reference_adapted": adapted, "head": f"{feat.body_name} + {feat.head_name}",
         "max_relative_difference": {c: 0.0 for c in COMPARED}, "not_bit_identical": {c: 0 for c in COMPARED},
         "alpha_mismatches": 0, "max_abs_t_star_difference": 0.0, "texts_without_values": 0, "failures": 0}
    for i, text in enumerate(texts):
        s["n"] += 1
        values = {}
        runs = [("reference", ref.features), ("fast", feat.features)]
        for name, f in (runs if i % 2 == 0 else runs[::-1]):           # each runs first on every second text
            try:
                values[name] = f(text)
            except Exception:  # noqa: BLE001
                s["failures"] += 1
        if len(values) < 2:
            continue
        v_ref, v_fast = values["reference"], values["fast"]
        s["texts_without_values"] += int(v_ref["n_tokens"] == 0)
        for c in COMPARED:
            a, b = float(v_ref[c]), float(v_fast[c])
            s["max_relative_difference"][c] = max(s["max_relative_difference"][c], relative_difference(a, b))
            s["not_bit_identical"][c] += int(not same_bits(a, b))
        s["alpha_mismatches"] += int(relative_difference(float(v_ref["alpha_best"]), float(v_fast["alpha_best"])) != 0)
        d = abs(float(v_ref["temperature_star"]) - float(v_fast["temperature_star"]))
        s["max_abs_t_star_difference"] = max(s["max_abs_t_star_difference"], d if d == d else 0.0)
    rel, reasons = s["max_relative_difference"], []
    if s["failures"]:
        reasons.append(f"{s['failures']} computations failed")
    if s["n"] and s["texts_without_values"] >= s["n"]:
        reasons.append("no text has values: nothing was compared")
    if s["alpha_mismatches"]:
        reasons.append(f"a* differs in {s['alpha_mismatches']} texts")
    for c in ("n_bytes", "n_tokens"):
        if rel[c] > 0:
            reasons.append(f"{c} differs")
    if mode == "exact":
        reasons += [f"{c}: relative difference {rel[c]:.3g}" for c in COMPARED if not rel[c] <= EXACT_REL]
    else:
        reasons += [f"{c}: relative difference {rel[c]:.3g}" for c in BIT_COLUMNS if not rel[c] <= APPROX_BITS_REL]
        if not s["max_abs_t_star_difference"] <= APPROX_T_STAR:
            reasons.append(f"T*: difference {s['max_abs_t_star_difference']:.3g}")
    s["passed"], s["reasons"] = not reasons, reasons
    return s

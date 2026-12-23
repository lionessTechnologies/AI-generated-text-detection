"""The values of our method for one text, from one forward pass of a causal language model.

The language model (Ettin-150M, jhu-clsp/ettin-decoder-150m, in float32 in the paper) reads the whole text once.
x_1 .. x_N are the tokens of the text. They follow a start symbol (the BOS token, which is [CLS] for the Ettin
decoders, or the end-of-sequence token when the tokenizer has no BOS, as for Qwen), and the end-of-file symbol
x_{N+1} = EOS ([SEP] for the Ettin decoders) is coded after them. z_t is the vector of logits of symbol t given the
start symbol and x_1 .. x_{t-1}, for t = 1 .. N+1.

Repetition penalty a >= 1 (the Hugging Face convention): at position t, the logit z of every token id that occurs
among x_1 .. x_{t-1} (the start symbol does not count) becomes z / a if z > 0, else z * a. p_t(a) is the softmax of
the logits of position t after this change.

    H(a)   = - sum_{t=1..N} log2 p_t(a)[x_t]            code length of the N tokens, in bits
    EOF(a) = - log2 p_{N+1}(a)[EOS]                     code length of the end-of-file symbol
    a*     = the first minimum of H(a) on the grid 1.00, 1.01, ..., 2.00

The next three values are taken at a* over all N+1 symbols, where q_t is z_t after the penalty a*.

    C(T)   = - sum_{t=1..N+1} log2 softmax(q_t / T)[x_t]         code length at the temperature T
    T*     : T_k is the first minimum of C on the grid 0.50, 0.55, ..., 2.00. The values c-, c, c+ are C at
             T_{k-1}, T_k, T_{k+1}, and d = c- - 2 c + c+. The vertex of the parabola through these three points:
                 T* = T_k + (T_{k+1} - T_k) (c- - c+) / (2 d)         C* = c - (c- - c+)^2 / (8 d)
             and T* = T_k, C* = c when T_k is an end of the grid or d <= 0.
    gain   = 100 (C(1) - C*) / C(1)                              shortening of the code at T*, in percent
    A      = - sum_{t=1..N+1} log2 softmax(b_t q_t)[x_t]         code length with the online temperature:
                 b_1 = 1        b_{t+1} = min(1.7, max(0.6, b_t - 0.002 (m_t - q_t[x_t])))
                 m_t = sum_v softmax(b_t q_t)[v] q_t[v]
             (b is an inverse temperature that moves after every symbol, by the symbols already coded only)

    H_adj  = H(a*) - max(0, H(a*) + EOF(a*) - A)

The calibrated pair of our method reads the compression ratio 100 H_adj / (8 n_bytes) and T*. The combined IRC
automaton reads H(1), H(a*), a*, EOF(a*), T* and the gain (methods/ours.py).

Setting of the paper: whole texts (up to 4,999 bytes), never cut. The tokenizer works without its Unicode normalizer,
so that the tokens give the text back byte for byte. The string of a special token inside a text is plain text. A
text has no values (nan) when its tokens do not give the text back byte for byte, or when the end-of-sequence token
is among them.

The computation. The transformer reads the text once, and the output layer is applied to its last hidden states in
blocks of 256 positions (128 for C), in float32. For H and EOF, the logits of the ids that occur in the text (the only
ones a penalty changes) are summed in float64, with one float32 log-sum-exp of all the other ids of a position. C and
A are float64 sums over the whole vocabulary. ours_features_reference.py computes these definitions plainly. In mode
"exact", the default and the mode of the paper, this module gives the same values with less work, and on one machine
the same bits, which --self-check verifies. The work is reduced as follows:
  (a) C(T) is a convex function of 1 / T, so C is evaluated only where a search from T = 1.00 towards its first grid
      minimum needs it (the minimum, its two neighbours and T = 1.00 always). When a check of the search fails, the
      whole grid is evaluated and np.argmin decides, as in the reference.
  (b) The inverse temperature of A and its running sum stay on the device as float64 tensors and come to the host
      once per text (the loop of the reference is run for a text whose sum is not a number).
  (c) On a GPU, the 101 penalties are screened on the device in float64, and the code of the reference then runs on
      the processor for the penalties that can hold the minimum and for a = 1.00 only, so H(a*), EOF(a*), H(1) and
      a* are those of the reference. On the processor every penalty runs the code of the reference.
Mode "approx" sums the ids that do not occur in the text in float32 for C and A. It is faster and was not used in the
paper (A and H_adj agree with the exact values to about 1e-9 relative, T* to better than 1e-6).

The output head. Most causal models (Qwen) apply their output embeddings to the last hidden states. The Ettin
decoders (ModernBertDecoderForCausalLM) apply lm_head (dense, activation, norm) first, and their get_decoder()
returns the output layer instead of the transformer. At construction the arrangements of a transformer
(get_decoder(), else model.base_model, else model.model) and a head (the output embeddings, else the output
embeddings after lm_head) are tried in this order on twelve random ids, and the first one whose block-by-block logits
are those of model(input_ids).logits (within head_tolerance, 1e-4 of the largest |logit|) is used. If there is none,
a RuntimeError is raised.

Symbols: the end-of-file symbol is tokenizer.eos_token_id, or model.config.eos_token_id when the tokenizer has none.
The start symbol is tokenizer.bos_token_id, else the end-of-sequence id when the tokenizer has one (Qwen), else
model.config.bos_token_id.

Half precision: dtype "fp16" loads the model in float16, for a model whose float32 form does not fit the GPU (such as
Falcon-7B on 24 GB). The logits are raised to float32 as they leave the head, and every sum is as above. The values
of Ettin-150M in the paper are float32.

    feat = OursFeatures("jhu-clsp/ettin-decoder-150m", device=None, mode="exact")
    feat = OursFeatures.from_loaded(tokenizer, model)
    values = feat.features(text)                         # the names of COLUMNS without text_sha256
    feat.stats                                           # counts only: evaluated temperatures, fallbacks, ...

    python ours_features.py --texts data/texts.csv --out out/ours_features.csv
                            [--model jhu-clsp/ettin-decoder-150m] [--device cpu|cuda] [--limit N]
                            [--self-check N] [--mode exact|approx] [--dtype fp32|fp16]

The input CSV has the columns text_sha256 and text. The output has one row per text: text_sha256, n_bytes (the size
of the text in UTF-8), n_tokens (N), entropy_bits (H(a*)), entropy_bits_alpha1 (H(1)), eof_bits (EOF(a*)),
alpha_best (a*), temperature_star (T*), temperature_gain_pct (gain), atemp_bits (A), h_adj_bits (H_adj). A text
without values has n_tokens 0 and nan in the eight value columns. A run that is started again goes on after the rows
already written. --self-check N first computes the first N texts of the input with the reference on the same loaded
model (ours_features_reference.compare) and stops with exit code 5, before any row is written, when a value differs
by more than 1e-9 relative (mode "exact") or when a* differs. The check prints counts and differences only.
"""
from __future__ import annotations

import argparse
import csv
import gc
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

MODEL = "jhu-clsp/ettin-decoder-150m"     # Ettin-150M, the model of the paper
ALPHAS = [round(1.0 + 0.01 * i, 2) for i in range(101)]            # repetition penalties 1.00, 1.01, ..., 2.00
TEMPERATURES = [round(0.50 + 0.05 * i, 2) for i in range(31)]      # temperatures 0.50, 0.55, ..., 2.00
ETA, B_MIN, B_MAX = 0.002, 0.6, 1.7                                # online temperature: step and bounds of b
BLOCK, BLOCK_C = 256, 128                                          # positions per call of the output layer
LN2 = math.log(2.0)
NAN = float("nan")
COLUMNS = ["text_sha256", "n_bytes", "n_tokens", "entropy_bits", "entropy_bits_alpha1", "eof_bits", "alpha_best",
           "temperature_star", "temperature_gain_pct", "atemp_bits", "h_adj_bits"]

ONE = TEMPERATURES.index(1.0)        # the grid point T = 1.00: the search starts there, and the gain needs C(1)
MARGIN_EXACT = 1e-9                  # exact search: a step of C below this part of C is not taken as a proof
TIE_APPROX = 2e-6                    # approx search: below this part of C the exact search decides the grid minimum
SCREEN_TOL = 1e-9                    # penalties within this of the smallest device value go to the reference code
SCREEN_ELEMENTS = 1 << 22            # elements (penalties x positions x ids of the text) of one screening chunk
WALK = 8                             # steps of one grid point from the start before the search halves the interval
FILL = -1.0e4                        # float32 "logit minus the largest" of an id that is not part of the rest
HEAD_TOLERANCE = 1e-4                # self-test of the output head: largest difference allowed, as a part of the largest |logit|
MODEL_DTYPES = {"fp32": "float32", "fp16": "float16"}       # the precision a model is loaded in (fp32: the paper)
HEAD_TEST_LENGTH, HEAD_TEST_BLOCK = 12, 5
_OOM = tuple({e for e in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None))
              if e is not None})


def penalise(z, seen, a: float):
    """The logits z under the repetition penalty a, where seen marks the ids that occur at an earlier position."""
    return torch.where(seen, torch.where(z > 0, z / a, z * a), z)


def parabola_at(grid, cost, k: int) -> tuple[float, float]:
    """(T*, C*) of the reference (parabola_minimum) for the first minimum k of the grid, which is known already."""
    if k == 0 or k == len(cost) - 1:
        return float(grid[k]), float(cost[k])
    c0, c1, c2 = float(cost[k - 1]), float(cost[k]), float(cost[k + 1])
    den = c0 - 2.0 * c1 + c2
    if den <= 0:
        return float(grid[k]), c1
    return float(grid[k]) + 0.5 * (grid[k + 1] - grid[k]) * (c0 - c2) / den, c1 - (c0 - c2) ** 2 / (8.0 * den)


def first_minimum(n: int, start: int, evaluate, margin: float, require=(), step: int = 1):
    """The index np.argmin would give for c_0 .. c_{n-1}, the values on a grid of a convex function, from as few
    values as possible.

    evaluate(indices) computes the values at these new indices and returns the array of all n values (an entry is
    meaningful once its index was asked for). The search starts at ``start``, moves one grid point at a time (WALK
    steps at most, then it halves what is left), and ends with c[k-1] > c[k] <= c[k+1]. Points that were not
    evaluated lie further out. They cannot hold a smaller value when the step next to k exceeds margin * |c[k]|
    (convexity). Otherwise one more point outwards must show such a step. Any failed check, or a value that is not a
    number: the whole grid is evaluated and np.argmin decides. ``require``: indices that are evaluated in any case.
    ``step`` 2 asks for one more point in the direction of the walk whenever a round is needed (for callers whose
    rounds are dear: three points in the first round, then two at a time).

    Returns (k, values, evaluated, whole): the index, the last array, which entries are evaluated, and whether the
    whole grid had to be evaluated."""
    known = np.zeros(n, dtype=bool)
    box = [None, False]

    def need(indices):
        new = sorted({int(i) for i in indices if 0 <= int(i) < n and not known[int(i)]})
        if new:
            box[0] = evaluate(new)
            known[new] = True
        return box[0]

    def whole() -> int:
        c = need(range(n))
        box[1] = True
        return int(np.argmin(c))

    def search() -> int:
        if n == 1:
            need([0])
            return 0
        lo, hi, direction, probes = 0, n - 1, 0, 0       # the first minimum is in lo .. hi
        while lo < hi:
            if direction == 0:
                i = min(max(start, 0), n - 2)
                wanted = [i, i + 1] if step == 1 else [i - 1, i, i + 1]
            elif probes <= WALK:
                i = lo if direction > 0 else hi - 1
                wanted = [i, i + 1]
                if step > 1 and not (known[i] and known[i + 1]):
                    wanted.append(i + 2 if direction > 0 else i - 1)
            else:
                i = (lo + hi - 1) // 2
                wanted = [i, i + 1]
            c = need(wanted)
            if c[i + 1] < c[i]:                           # still falling: the first minimum is after i
                lo, direction = max(lo, i + 1), direction or 1
            elif c[i + 1] >= c[i]:                        # not falling: the first minimum is i or before it
                hi, direction = min(hi, i), direction or -1
            else:
                return whole()
            probes += 1
        k, c = lo, box[0]
        ck = c[k]
        if not ck == ck:
            return whole()
        m = margin * abs(ck)
        if k > 0:
            if not (known[k - 1] and c[k - 1] > ck):
                return whole()
            if not known[:k - 1].all() and not c[k - 1] - ck > m:
                c = need([k - 2])
                if not c[k - 2] - c[k - 1] > m:
                    return whole()
        if k < n - 1:
            if not (known[k + 1] and ck <= c[k + 1]):
                return whole()
            if not known[k + 2:].all() and not c[k + 1] - ck > m:
                c = need([k + 2])
                if not c[k + 2] - c[k + 1] > m:
                    return whole()
        c = need(require)
        idx = np.flatnonzero(known)
        if int(idx[int(np.argmin(c[idx]))]) != k:         # the first minimum of what was evaluated must be k
            return whole()
        return k

    with np.errstate(invalid="ignore"):                   # differences of infinite values are not numbers: whole grid
        k = search()
    return k, box[0], known, box[1]


def _one_id(value):
    """An id of a configuration, which may hold a list of ids: the first one, or None when there is none."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return int(value[0]) if len(value) else None
    return int(value)


class OursFeatures:
    def __init__(self, model: str = MODEL, device: str | None = None, mode: str = "exact", dtype: str = "fp32",
                 **options):
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if dtype not in MODEL_DTYPES:
            raise ValueError("dtype is 'fp32' or 'fp16'")
        precision = getattr(torch, MODEL_DTYPES[dtype])
        kw = {"dtype": precision} if int(transformers.__version__.split(".")[0]) >= 5 else {"torch_dtype": precision}
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._bind(AutoTokenizer.from_pretrained(model), AutoModelForCausalLM.from_pretrained(model, **kw).to(device).eval(),
                   mode, **options)

    @classmethod
    def from_loaded(cls, tokenizer, model, mode: str = "exact", **options):
        """Around a tokenizer and a model that are loaded already (float32 in the paper, see "Half precision")."""
        self = object.__new__(cls)
        self._bind(tokenizer, model, mode, **options)
        return self

    def _bind(self, tokenizer, model, mode: str, penalty_grid: str = "auto", cache_gib: float | None = None,
              head_tolerance: float = HEAD_TOLERANCE) -> None:
        if mode not in ("exact", "approx"):
            raise ValueError("mode is 'exact' or 'approx'")
        if penalty_grid not in ("auto", "reference", "screen"):
            raise ValueError("penalty_grid is 'auto', 'reference' or 'screen'")
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None and backend.normalizer is not None:
            backend.normalizer = None            # byte-exact tokens: no Unicode normalization of the text
        self.tokenizer, self.model, self.mode = tokenizer, model, mode
        self.device = next(model.parameters()).device
        self.model_dtype = str(next(model.parameters()).dtype).replace("torch.", "")       # "float32" in the paper

        config = getattr(model, "config", None)
        tok_eos, tok_bos = tokenizer.eos_token_id, tokenizer.bos_token_id
        self.eos = int(tok_eos) if tok_eos is not None else _one_id(getattr(config, "eos_token_id", None))
        if self.eos is None:
            raise ValueError("no end-of-file symbol: the tokenizer and the configuration of the model have no "
                             "end-of-sequence token")
        if tok_bos is not None:
            self.bos = int(tok_bos)              # the start symbol
        elif tok_eos is not None:
            self.bos = self.eos                  # the Qwen case, as in the reference
        else:
            self.bos = _one_id(getattr(config, "bos_token_id", None))
            if self.bos is None:
                raise ValueError("no start symbol: the tokenizer has no BOS and no EOS token and the configuration "
                                 "of the model has no BOS token")

        self._choose_head(float(head_tolerance))
        cuda = self.device.type == "cuda"
        self.penalty_grid = penalty_grid if penalty_grid != "auto" else ("screen" if cuda else "reference")
        self.cache_bytes = int((2.0 if cuda else 0.5) * 2 ** 30) if cache_gib is None else int(float(cache_gib) * 2 ** 30)
        self._alphas = torch.tensor(ALPHAS, dtype=torch.float64, device=self.device)
        self.profile = False                     # True: seconds per phase are added up in self.seconds
        self.reset_stats()

    def reset_stats(self) -> None:
        """Counts since the last reset (no text, no value of a text)."""
        self.stats = {"texts": 0,                    # texts with values
                      "curve_points": 0,             # temperatures at which C was evaluated in float64
                      "curve_points_approx": 0,      # temperatures at which the split C was evaluated (approx)
                      "curve_whole_grid": 0,         # texts whose search ended with the whole grid
                      "tie_guards": 0,               # approx: texts whose grid minimum the exact search decided
                      "penalties_reference": 0,      # penalties computed with the code of the reference
                      "penalty_fallbacks": 0,        # screened texts sent to the reference loop over 101 penalties
                      "online_reference": 0,         # texts whose online loop was run again as in the reference
                      "uncached_texts": 0,           # texts whose blocks did not fit in the cache
                      "oom_retries": 0}              # texts computed again without the cache after CUDA ran out
        self.seconds = {"forward": 0.0, "first_pass": 0.0, "penalties": 0.0, "curve": 0.0, "online": 0.0}
        self._lap_start = time.perf_counter()

    def _lap(self, phase: str | None) -> None:
        """With profile on: add the time since the last call to a phase (None: only start the clock). The device is
        waited for first, so that a phase is charged with its own work. Without profile nothing happens."""
        if self.profile:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            if phase is not None:
                self.seconds[phase] += now - self._lap_start
            self._lap_start = now

    # ------------------------------------------------------------------ the output head

    @torch.inference_mode()
    def _choose_head(self, tolerance: float) -> None:
        """Find the transformer and the head whose block-by-block logits are those of the model (see the first lines)."""
        model = self.model
        out = model.get_output_embeddings()
        if out is None:
            raise RuntimeError("the model has no output embeddings")
        bodies, of_reference = [], None
        for index, get in enumerate((lambda: model.get_decoder() if hasattr(model, "get_decoder") else model.model,
                                     lambda: model.base_model, lambda: model.model)):
            try:
                body = get()
            except Exception:
                continue
            if index == 0:
                of_reference = body              # the object that the reference takes as the transformer
            if body is not None and body is not out and body is not model and all(body is not b for b in bodies):
                bodies.append(body)
        heads = [("output embeddings", out)]
        inner = getattr(model, "lm_head", None)
        if inner is not None and inner is not out:
            heads.append(("output embeddings after lm_head", lambda h: out(inner(h))))

        n_ids = int(model.get_input_embeddings().weight.shape[0])
        ids = torch.randint(0, n_ids, (1, HEAD_TEST_LENGTH), generator=torch.Generator().manual_seed(20261203))
        ids = ids.to(self.device)
        full = model(input_ids=ids, use_cache=False).logits[0].float()
        size = float(full.abs().max())           # the limit grows with the logits, and is the tolerance itself below 1
        limit = tolerance * (size if math.isfinite(size) and size > 1.0 else 1.0)
        tried = []
        for body in bodies:
            try:
                hidden = body(input_ids=ids, use_cache=False).last_hidden_state[0]
            except Exception as e:
                tried.append(f"{type(body).__name__}: {type(e).__name__}")
                continue
            for name, head in heads:
                try:
                    z = torch.cat([head(hidden[s:s + HEAD_TEST_BLOCK]).float()
                                   for s in range(0, hidden.shape[0], HEAD_TEST_BLOCK)])
                    diff = float((z - full).abs().max()) if z.shape == full.shape else math.inf
                except Exception as e:
                    tried.append(f"{type(body).__name__} + {name}: {type(e).__name__}")
                    continue
                tried.append(f"{type(body).__name__} + {name}: largest difference {diff:.3g}")
                if diff <= limit:
                    self._body, self._head = body, head
                    self.body_name, self.head_name, self.head_difference = type(body).__name__, name, diff
                    self.head_limit, self.head_logit_size = limit, size
                    self.reference_arrangement = body is of_reference and head is out     # the arrangement of the reference
                    self.vocab = int(full.shape[-1])
                    return
        raise RuntimeError("the logits of the model are not reproduced from its last hidden states within "
                           f"{limit:g} ({tolerance:g} of the largest logit, {size:g}): "
                           + ", ".join(tried or ["no transformer found"]))

    def token_ids(self, text: str):
        """The token ids of the whole text, or None when the text gets no values (the rule of ours_features_reference.py)."""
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
        head = self._head
        for s in range(0, hidden.shape[0], block):
            yield s, head(hidden[s:s + block]).float()

    # ------------------------------------------------------------------ the values of one text

    def features(self, text: str) -> dict:
        """The values of one text under the names of COLUMNS (without the hash), or nan for a text that has none."""
        n_bytes = len(text.encode("utf-8"))
        tokens = self.token_ids(text)
        if tokens is None:
            return dict(zip(COLUMNS[1:], [n_bytes, 0] + [NAN] * (len(COLUMNS) - 3)))
        return self.features_from_ids(tokens, n_bytes)

    def features_from_ids(self, token_ids, n_bytes: int) -> dict:
        """The values of the text whose tokens are token_ids (without start and end symbols) and whose size is n_bytes."""
        tokens = [int(t) for t in token_ids]
        try:
            return self._compute(tokens, n_bytes, self.cache_bytes)
        except _OOM:
            pass                                 # the failed attempt and its tensors are released before the retry
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.stats["oom_retries"] += 1
        return self._compute(tokens, n_bytes, 0)

    @torch.inference_mode()
    def _compute(self, tokens: list, n_bytes: int, cache_bytes: int) -> dict:
        # a text without tokens is computed as in "exact" in both modes: its H_adj is the difference of two code
        # lengths of the end symbol that are equal up to rounding, so it has no digits that an approximation could keep
        approx = self.mode == "approx" and len(tokens) > 0
        self._lap(None)
        t = self._prepare(tokens, cache_bytes, approx)
        if self.penalty_grid == "screen":
            k, H, EOF, H1 = self._penalties_screened(t)
        else:
            k, H, EOF, H1 = self._penalties_reference(t)
        self._lap("penalties")
        t.a = ALPHAS[k]
        c, kc, online = self._approx(t) if approx else self._exact(t)
        t_star, c_star = parabola_at(TEMPERATURES, c, kc)
        c_one = float(c[ONE])
        A = online / LN2
        self.stats["texts"] += 1
        return {"n_bytes": n_bytes, "n_tokens": t.n, "entropy_bits": H, "entropy_bits_alpha1": H1, "eof_bits": EOF,
                "alpha_best": ALPHAS[k], "temperature_star": t_star, "temperature_gain_pct": 100.0 * (c_one - c_star) / c_one,
                "atemp_bits": A, "h_adj_bits": H - max(0.0, H + EOF - A)}

    def _prepare(self, tokens: list, cache_bytes: int, approx: bool) -> SimpleNamespace:
        """The forward pass, the coded symbols, and per position the float64 logits of the ids of the text and the
        float32 log-sum-exp of all the other ids (the first loop over the blocks of the reference)."""
        n, dev, vocab = len(tokens), self.device, self.vocab
        ids = torch.tensor([[self.bos] + tokens], device=dev)
        hidden = self._body(input_ids=ids, use_cache=False).last_hidden_state[0]     # [N+1, d]: row t is for symbol t
        self._lap("forward")

        symbols = np.append(np.asarray(tokens, dtype=np.int64), self.eos)
        uniq, first, target = np.unique(symbols, return_index=True, return_inverse=True)
        seen = torch.from_numpy(first)[None, :] < torch.arange(n + 1)[:, None]
        target = torch.from_numpy(target)[:, None]           # the symbol of every position as an index into uniq
        uniq_d = torch.from_numpy(uniq).to(dev)
        in_text = torch.zeros(vocab, dtype=torch.bool, device=dev)
        in_text[uniq_d] = True
        has_rest = len(uniq) < vocab

        # what is kept of the blocks of 256: in approx "logit minus the largest" of the rest (float32), in exact the
        # float32 logits for the online loop, after the room of the float64 blocks of C (the dearer ones to recompute)
        cells = (n + 1) * vocab
        keep_rest = approx and has_rest and 4 * cells <= cache_bytes
        keep_q = not approx and 8 * cells <= cache_bytes
        keep_z = not approx and 12 * cells <= cache_bytes
        if not (keep_rest or keep_q or (approx and not has_rest)):
            self.stats["uncached_texts"] += 1

        own = torch.empty(n + 1, len(uniq), dtype=torch.float64)
        rest = torch.empty(n + 1, dtype=torch.float64)
        own_parts, rest_parts, rest_blocks, z_blocks = [], [], [], []
        for s, z in self.logits(hidden, BLOCK):
            o = z[:, uniq_d].double()
            zr = z.masked_fill(in_text, -math.inf)
            r = torch.logsumexp(zr, dim=-1).double()
            own[s:s + len(z)] = o.cpu()
            rest[s:s + len(z)] = r.cpu()
            own_parts.append(o)                  # the same numbers, left on the device
            rest_parts.append(r)
            if keep_rest:
                rest_blocks.append(self._rest_block(s, zr))
            if keep_z:
                z_blocks.append((s, z))
        self._lap("first_pass")
        return SimpleNamespace(
            n=n, hidden=hidden, symbols=symbols, uniq_d=uniq_d, in_text=in_text, has_rest=has_rest,
            own=own, rest=rest, seen=seen, target=target,                              # on the processor, as in the reference
            own_d=torch.cat(own_parts), rest_d=torch.cat(rest_parts),                  # on the device
            seen_d=seen.to(dev), target_d=target.to(dev), symbols_d=torch.from_numpy(symbols).to(dev)[:, None],
            rest_blocks=rest_blocks, z_blocks=z_blocks, keep_q=keep_q, a=None)

    @staticmethod
    def _rest_block(s: int, zr):
        """For a block of float32 logits with -inf at the ids of the text: (first row, end row, d, m), m the largest
        logit of the other ids per row (float64) and d = logit - m (float32, in place), FILL at the ids of the text."""
        m = zr.amax(dim=1)
        zr.sub_(m[:, None]).clamp_(min=FILL)
        return s, s + zr.shape[0], zr, m.double()

    # ------------------------------------------------------------------ H(a) and EOF(a) on the grid of penalties

    @staticmethod
    def _penalty_rows(t, indices) -> tuple:
        """H and EOF in bits at the penalties ALPHAS[i], i in indices: the statements of the reference, on the processor."""
        lp = np.empty((len(indices), t.n + 1))               # log2 p_t(a)[x_t]
        for r, i in enumerate(indices):
            z = penalise(t.own, t.seen, ALPHAS[i])
            lse = torch.logaddexp(t.rest, torch.logsumexp(z, dim=-1))
            lp[r] = ((z.gather(1, t.target).squeeze(1) - lse) / LN2).numpy()
        return -lp[:, :-1].sum(axis=1), -lp[:, -1]

    def _penalties_reference(self, t) -> tuple:
        """(index of a*, H(a*), EOF(a*), H(1)) from all 101 penalties, as the reference computes them."""
        h, eof = self._penalty_rows(t, range(len(ALPHAS)))
        self.stats["penalties_reference"] += len(ALPHAS)
        k = int(np.argmin(h))                                # the first minimum: a* = ALPHAS[k]
        return k, float(h[k]), float(eof[k]), float(h[0])

    def _penalties_screened(self, t) -> tuple:
        """The same four values. The device computes H at all penalties (float64, natural logarithm) only to find the
        penalties that can hold the minimum. The code of the reference then gives the values that are returned."""
        n1, u = t.own_d.shape
        positive = t.own_d > 0
        h_dev = torch.empty(len(ALPHAS), dtype=torch.float64, device=self.device)
        chunk = max(1, min(len(ALPHAS), SCREEN_ELEMENTS // max(1, n1 * u)))
        for c0 in range(0, len(ALPHAS), chunk):
            a = self._alphas[c0:c0 + chunk].view(-1, 1, 1)
            z = torch.where(t.seen_d, torch.where(positive, t.own_d / a, t.own_d * a), t.own_d)      # [penalties, N+1, U]
            lse = torch.logaddexp(t.rest_d, torch.logsumexp(z, dim=-1))
            lp = z.gather(2, t.target_d.expand(z.shape[0], -1, -1)).squeeze(2) - lse
            h_dev[c0:c0 + chunk] = -lp[:, :-1].sum(dim=1)
        h_dev = h_dev.cpu().numpy()
        if not np.isfinite(h_dev).all():
            self.stats["penalty_fallbacks"] += 1
            return self._penalties_reference(t)
        smallest = float(h_dev.min())
        tol = SCREEN_TOL * max(abs(smallest), float(n1))
        indices = sorted(set(np.flatnonzero(h_dev <= smallest + tol).tolist()) | {0})     # increasing, a = 1.00 first
        h, eof = self._penalty_rows(t, indices)
        self.stats["penalties_reference"] += len(indices)
        if not (np.abs(h * LN2 - h_dev[indices]) <= 0.01 * tol).all():    # the device must agree far inside the tolerance
            self.stats["penalty_fallbacks"] += 1
            return self._penalties_reference(t)
        r = int(np.argmin(h))                                # the first minimum among the penalties that can hold it
        return indices[r], float(h[r]), float(eof[r]), float(h[0])

    # ------------------------------------------------------------------ mode "exact": C and A as in the reference

    @staticmethod
    def _at_a_star(t, s: int, z):
        """A block of logits of the whole vocabulary in float64 at a*, and the logit of the coded symbol of each row."""
        q, rows = z.double(), slice(s, s + len(z))
        q[:, t.uniq_d] = penalise(q[:, t.uniq_d], t.seen_d[rows], t.a)
        return q, q.gather(1, t.symbols_d[rows]).squeeze(1)

    def _exact_curve(self, t, cache: bool):
        """evaluate(indices) for first_minimum (C in bits at the temperatures TEMPERATURES[j], j in indices, with the
        statements of the reference) and the list of kept blocks (None when they are computed again in each round)."""
        curve = torch.zeros(len(TEMPERATURES), dtype=torch.float64, device=self.device)      # C(T) in nats
        store = [] if cache else None
        filled = [False]

        def blocks():
            if store is not None and filled[0]:
                yield from store
                return
            for s, z in self.logits(t.hidden, BLOCK_C):
                item = self._at_a_star(t, s, z)
                if store is not None:
                    store.append(item)
                yield item
            filled[0] = True

        def evaluate(indices):
            for q, x in blocks():
                for j in indices:
                    tau = TEMPERATURES[j]
                    curve[j] += (torch.logsumexp(q / tau, dim=1) - x / tau).sum()
            self.stats["curve_points"] += len(indices)
            return (curve / LN2).cpu().numpy()

        return evaluate, store

    def _exact(self, t) -> tuple:
        """(C in bits on the grid where it was evaluated, index of the grid minimum, A in nats)."""
        evaluate, store = self._exact_curve(t, t.keep_q)
        kc, c, _, whole = first_minimum(len(TEMPERATURES), ONE, evaluate, MARGIN_EXACT, require=(ONE,),
                                        step=1 if store is not None else 2)
        self.stats["curve_whole_grid"] += int(whole)
        if store is not None:
            store.clear()
        self._lap("curve")

        dev = self.device
        b = torch.ones((), dtype=torch.float64, device=dev)          # the online temperature, on the device
        online = torch.zeros((), dtype=torch.float64, device=dev)
        for s, z in (t.z_blocks or self.logits(t.hidden, BLOCK)):
            q, x = self._at_a_star(t, s, z)
            for q_i, x_i in zip(q.unbind(0), x.unbind(0)):
                bq = b * q_i
                online = online + (torch.logsumexp(bq, dim=0) - b * x_i)
                mean = (torch.softmax(bq, dim=0) * q_i).sum()
                b = torch.clamp(b - ETA * (mean - x_i), B_MIN, B_MAX)
        online = float(online)
        if online != online:                     # not a number: min and max of the reference treat it differently
            self.stats["online_reference"] += 1
            online = self._online_reference(t)
        self._lap("online")
        return c, kc, online

    def _online_reference(self, t) -> float:
        """A in nats with the loop of the reference (the host takes part after every symbol)."""
        b, online = 1.0, 0.0
        for s, z in self.logits(t.hidden, BLOCK):
            q, x = self._at_a_star(t, s, z)
            for i in range(len(q)):
                bq, x_i = b * q[i], float(x[i])
                online += float(torch.logsumexp(bq, dim=0)) - b * x_i
                mean = float((torch.softmax(bq, dim=0) * q[i]).sum())
                b = min(B_MAX, max(B_MIN, b - ETA * (mean - x_i)))
        return online

    # ------------------------------------------------------------------ mode "approx": the rest in float32

    def _approx(self, t) -> tuple:
        """As _exact, with the vocabulary split into the ids of the text (float64) and the rest (float32)."""
        dev, n1, n_grid = self.device, t.n + 1, len(TEMPERATURES)
        own_q = penalise(t.own_d, t.seen_d, t.a)                     # [N+1, U]: the ids of the text at a*, float64
        x_all = own_q.gather(1, t.target_d).squeeze(1)               # the logit of the coded symbol of each row

        def blocks():                                                # (first row, end row, d, m) of _rest_block
            if t.rest_blocks:
                yield from t.rest_blocks
            elif not t.has_rest:
                for s in range(0, n1, BLOCK):
                    yield s, min(n1, s + BLOCK), None, None
            else:
                for s, z in self.logits(t.hidden, BLOCK):
                    yield self._rest_block(s, z.masked_fill(t.in_text, -math.inf))

        curve = torch.zeros(n_grid, dtype=torch.float64, device=dev)                 # C(T) in nats

        def evaluate(indices):
            for s, e, d, m in blocks():
                oq, xx = own_q[s:e], x_all[s:e]
                for j in indices:
                    tau = TEMPERATURES[j]
                    lse = torch.logsumexp(oq / tau, dim=1)
                    if d is not None:
                        inv = 1.0 / tau
                        inv32 = float(np.float32(inv))               # the factor the float32 product really uses
                        w = (d * inv32).exp_()
                        s0 = w.sum(dim=1, dtype=torch.float64)
                        s1 = w.mul_(d).sum(dim=1, dtype=torch.float64)
                        lse = torch.logaddexp(m * inv + torch.log(s0) + (inv - inv32) * (s1 / s0), lse)
                    curve[j] += (lse - xx / tau).sum()
            self.stats["curve_points_approx"] += len(indices)
            return (curve / LN2).cpu().numpy()

        kept = bool(t.rest_blocks) or not t.has_rest
        kc, c, _, whole = first_minimum(n_grid, ONE, evaluate, TIE_APPROX, require=(ONE,), step=1 if kept else 2)
        self.stats["curve_whole_grid"] += int(whole)
        near = [j for j in (kc - 1, kc + 1) if 0 <= j < n_grid]
        if any(c[j] - c[kc] <= TIE_APPROX * abs(c[kc]) for j in near):
            # two grid points hold nearly the same value: the float64 computation decides which one is the minimum,
            # and its values (those of the grid minimum and of its neighbours are among them) replace the split ones
            self.stats["tie_guards"] += 1
            exact, _ = self._exact_curve(t, False)
            kc, c_exact, known_exact, _ = first_minimum(n_grid, kc, exact, MARGIN_EXACT, step=2)
            c = np.where(known_exact, c_exact, c)
        self._lap("curve")

        b, online = 1.0, 0.0                                         # the online temperature, on the host
        for s, e, d, m in blocks():
            own_np, x_np = own_q[s:e].cpu().numpy(), x_all[s:e].cpu().numpy()
            m_np = None if d is None else m.cpu().numpy()
            for i in range(e - s):
                q_o = own_np[i]
                bq = b * q_o
                top = float(bq.max())
                w_o = np.exp(bq - top)
                s_o = float(w_o.sum())
                lse = top + math.log(s_o)                            # the ids of the text
                mean = float(w_o.dot(q_o)) / s_o
                if d is not None:
                    d_i, m_i = d[i], float(m_np[i])
                    b32 = float(np.float32(b))
                    w = (d_i * b32).exp_()
                    s0 = w.sum(dtype=torch.float64)
                    s1 = w.mul_(d_i).sum(dtype=torch.float64)
                    s0, s1 = s0.item(), s1.item()
                    if not s0 > 0.0:
                        s0 = NAN
                    g = s1 / s0                                      # mean of (logit - m) over the rest at b32
                    lse_rest = b * m_i + math.log(s0) + (b - b32) * g
                    hi, lo = (lse, lse_rest) if lse >= lse_rest else (lse_rest, lse)
                    total = hi + math.log1p(math.exp(lo - hi))
                    mean = math.exp(lse - total) * mean + math.exp(lse_rest - total) * (m_i + g)
                    lse = total
                x_i = float(x_np[i])
                online += lse - b * x_i
                b = min(B_MAX, max(B_MIN, b - ETA * (mean - x_i)))
        self._lap("online")
        return c, kc, online


# ---------------------------------------------------------------------------------- the command line
def rows_done(out: Path) -> set:
    """The hashes of the rows already in the output file. A last line that an interrupted run left without its end is
    removed first, so that the next row starts on a line of its own."""
    if not out.is_file():
        return set()
    data = out.read_bytes()
    whole = data[:data.rfind(b"\n") + 1]
    if len(whole) < len(data):
        out.write_bytes(whole)
    return {line.split(",")[0] for line in whole.decode("utf-8").splitlines()[1:]}


def read_texts(path: str, limit: int = 0):
    """(text_sha256, text) of the rows of a CSV, in their order."""
    csv.field_size_limit(2 ** 31 - 1)            # a text may be longer than the default limit of a field
    with open(path, encoding="utf-8", newline="") as src:
        for i, row in enumerate(csv.DictReader(src)):
            if limit and i >= limit:
                return
            yield row["text_sha256"], row["text"]


EXIT_SELF_CHECK = 5


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--texts", required=True, help="a CSV with the columns text_sha256 and text")
    ap.add_argument("--out", required=True, help="the CSV of the values (appended to when it exists)")
    ap.add_argument("--model", default=MODEL, help="the folder or the Hub name of the language model")
    ap.add_argument("--device", default=None, choices=("cpu", "cuda"), help="default: cuda when there is one")
    ap.add_argument("--limit", type=int, default=0, help="stop after this number of new texts")
    ap.add_argument("--self-check", type=int, default=0, metavar="N",
                    help="compare the first N texts with the reference before any row is written")
    ap.add_argument("--mode", default="exact", choices=("exact", "approx"))
    ap.add_argument("--dtype", default="fp32", choices=tuple(MODEL_DTYPES), help="the precision of the model (fp32: the paper)")
    args = ap.parse_args(argv)

    feat = OursFeatures(args.model, args.device, mode=args.mode, dtype=args.dtype)
    if args.self_check > 0:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from ours_features_reference import compare

        s = compare(feat, [text for _sha, text in read_texts(args.texts, args.self_check)], args.mode)
        worst = max(s["max_relative_difference"], key=lambda c: s["max_relative_difference"][c])
        print(f"self-check ({args.mode}, {s['head']}{', the reference on the head of this class' if s['reference_adapted'] else ''}): "
              f"{s['n']} texts, largest relative difference {s['max_relative_difference'][worst]:.3g} ({worst}), "
              f"values not bit-identical {sum(s['not_bit_identical'].values())}, a* differs in "
              f"{s['alpha_mismatches']}, " + ("passed" if s["passed"] else "FAILED: " + ", ".join(s["reasons"])),
              flush=True)
        if not s["passed"]:
            return EXIT_SELF_CHECK
        feat.reset_stats()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = rows_done(out)
    n = 0
    with open(out, "a", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        if out.stat().st_size == 0:
            w.writerow(COLUMNS)
        for sha, text in read_texts(args.texts):
            if sha in done:
                continue
            f = feat.features(text)
            w.writerow([sha, f["n_bytes"], f["n_tokens"]] + [repr(float(f[name])) for name in COLUMNS[3:]])
            fh.flush()
            n += 1
            if args.limit and n >= args.limit:
                break
    print(f"{n:,} texts done, {len(done):,} were there already", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

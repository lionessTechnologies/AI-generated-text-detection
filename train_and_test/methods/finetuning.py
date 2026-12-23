"""The shared fine-tuning and scoring of the three fine-tuned classifiers of the comparison: GPTTrace-1B (gpttrace.py),
DeBERTa-v3-large (deberta.py) and the LoRA classifier of Falcon-7B (lora_classifier.py). Run them through their own
files. This module holds their recipe, their presets and the code they share.

Each detector is a pre-trained model with a new two-class head (class 0 = Human, class 1 = AI), fine-tuned once on
the MAGE texts of the training data (one run, one seed, no search over settings) and then applied to any text. Its
score is logit(AI) - logit(Human). This module writes scores only: the evaluation fits the threshold of a detector on
the scores of the validation hold-out of its fine-tuning.

Presets (base models on the Hugging Face Hub). The revision is the commit of the files, "main" where none was recorded.

    name              kind     base model                    revision   tokens   peak learning rate   epochs
    gpttrace-150m     encoder  jhu-clsp/ettin-encoder-150m   45d08642    2,048   5e-5                 1
    gpttrace-1b       encoder  jhu-clsp/ettin-encoder-1b     befd76be    2,048   5e-5                 3
    deberta-v3-large  encoder  microsoft/deberta-v3-large    64a8c8ea      512   1e-5                 3
    lora-falcon-7b    LoRA     tiiuae/falcon-7b              main        2,048   5e-5                 3

GPTTrace-1B (and GPTTrace-150M) are the Ettin encoders fine-tuned in the manner of the GPTTrace detector
(github.com/andrewnakas/gpttrace), from their plain pre-trained checkpoints: the released GPTTrace weights are not
used, since their training data include RAID, one of the test datasets. The LoRA classifier is Falcon-7B with
low-rank adapters (LoRA): rank 16, alpha 32 and dropout 0.05 on the four linear layers of every block
(query_key_value, dense, dense_h_to_4h, dense_4h_to_h).

The recipe (every preset)
  Texts       whole and unchanged. The model reads the tokens of a text with the special tokens of its tokenizer. A
              text longer than the token limit keeps its first tokens and its closing special tokens.
  Hold-out    the texts with role = validation: never given to the optimizer. They serve the evaluations, early
              stopping and, later, the threshold. In the paper: 14,654 of the 293,274 MAGE texts (7,327 per class),
              the texts that the rule holdout_mask draws (5% of every cell (label, tier = min(n_bytes // 1000, 4)), by
              numpy.random.default_rng([20261120, label, tier])) from the 293,818 balanced MAGE texts before the last
              check of the data, which removed 272 pairs of texts, 38 of them held out. The script prepare_data.py
              writes the column role. The other 278,620 texts are trained on. Without a column role, train draws the
              hold-out by holdout_mask over the rows of the file.
  Order       epoch e trains the other texts in the order numpy.random.default_rng([20261120, e]).permutation(n) of
              their places in the file, 64 texts per optimizer step (the last step of an epoch takes the rest).
  Loss        the cross-entropy of the two logits, summed over the texts of a step and divided by their number,
              computed in micro-batches (the longest texts first) whose gradients add up. The limits of a micro-batch
              (texts, padded tokens) bound the memory and do not change the step.
  Optimizer   AdamW (betas 0.9 and 0.999, eps 1e-8, weight decay 0.01 on the weight matrices only), with the norm of
              the gradient clipped at 1.0.
  Schedule    a linear warm-up over the first 5% of the planned steps, then a cosine decay to 0 at the planned end
              (steps per epoch x epochs).
  Evaluation  8 per epoch (every ceil(steps per epoch / 8) steps, and at the last planned step) on every hold-out text:
              the validation loss (the mean cross-entropy), the accuracy at 0 and the AUROC.
  Stopping    the weights of the lowest validation loss are kept, and the training ends after 3 evaluations in a row
              without a lower one.
  Seed        20261120: the hold-out, the new head (and the adapters), the order of the texts and the dropout.

Precision
  encoder     every weight trained in float32: float32 weights and arithmetic, no autocast, no gradient scaler. The
              kept weights are written in float32. (--amp fp16 or bf16 runs float32 weights with autocast, and fp16
              with a gradient scaler: not the setting of the paper's scores.)
  LoRA        every weight of Falcon-7B frozen in float16 (its published weights are bfloat16, and --base-dtype bf16
              keeps that precision, while --base-dtype fp32 needs 28 GB of GPU memory). The adapters and the head are
              in float32 and trained with a gradient scaler, since the backward pass runs through the float16 base. An
              adapted layer computes y = W x + (alpha / r) B A dropout(x) in float32 and rounds it once to the
              precision of W x. The matrix A (r x in) is drawn as Kaiming uniform with a = sqrt(5), B (out x r) starts
              at zero, and A and B are never merged into W. The head reads the hidden state of the last real token of
              a text (the batches are padded on the right, and the tokenizer of Falcon-7B has no padding token, so its
              end-of-text token pads and is never read).

Commands (from the folder train_and_test). The file of a method sets its preset.

    python methods/gpttrace.py train --train TRAIN.csv --out DETECTOR
    python methods/gpttrace.py score --detector DETECTOR --texts TEXTS.csv --out SCORES.csv

for example with TRAIN.csv = data/mage.csv (the 293,274 MAGE texts of prepare_data.py), DETECTOR =
detectors/gpttrace-1b, TEXTS.csv = data/test.csv and SCORES.csv = out/gpttrace-1b_test.csv. The files deberta.py and
lora_classifier.py work in the same way (python methods/finetuning.py train --model PRESET does the same). train reads
a CSV with the columns text, label (1 = AI, 0 = Human) and role (train or validation, read from another column with
--role-column). Other columns are ignored, and the order of the rows is the order of the recipe. The command train
writes into the folder DETECTOR the kept model, with all weights in float32, and detector.json (the preset and its
settings, the evaluations, the counts, the versions). The kept model of an encoder is config.json, model.safetensors
and the tokenizer, and that of the LoRA classifier is adapters.safetensors (the adapters and the head) and the
tokenizer. While train runs, checkpoint.pt in that folder holds the state at the best evaluation so far (the weights,
the optimizer, the gradient scaler, the random generators, the evaluations): train started again with the same
arguments continues from it (the steps after that evaluation are done again, in the same order), and it is removed at
the end. --stop-after-hours ends a run cleanly before a time limit (exit code 3). --base reads the plain model from a
folder (or another name) instead of the preset's name on the Hub.

score reads a CSV with the columns text_sha256 and text and writes text_sha256, score: one row per text, in the order
of the input. Started again, it skips the texts whose rows are written (a last line cut by a killed run is removed
first). The evaluation fits the threshold on the scores of the hold-out texts: --role validation with the training
file as --texts scores those texts only.

Hardware and time of the paper's runs: one Quadro RTX 6000 (24 GB) for an encoder, GPTTrace-1B 21.9 h (peak GPU memory
19.3 GB), DeBERTa-v3-large 9.6 h and GPTTrace-150M 3.2 h. The LoRA classifier took 23.8 h on two RTX 6000 GPUs, with
every optimizer step split over the two (each took half of the 64 texts, and the gradients were summed). The peak
memory was 19.2 GB per GPU. This module runs one process on one GPU: the same optimizer steps up to the order of
floating-point sums, in more hours for the LoRA classifier.

The paper's runs (278,620 texts trained on, 4,354 optimizer steps per epoch, an evaluation every 545 steps), at the
best evaluation on the 14,654 hold-out texts:

    name              best evaluation   steps run (planned)   validation loss   accuracy at 0
    gpttrace-150m     step 4,354        4,354 (4,354)         0.0593            97.83%
    gpttrace-1b       step 4,905        6,540 (13,062)        0.0593            98.08%
    deberta-v3-large  step 1,635        3,270 (13,062)        0.1033            96.62%
    lora-falcon-7b    step 5,995        7,630 (13,062)        0.0406            98.74%

Their float32 weights were not kept (a float16 copy was kept for DeBERTa-v3-large and for the adapters and the head of
the LoRA classifier), so a new run repeats the recipe but not the exact scores: GPU kernels that are not deterministic
and other library versions change the last digits, and early stopping may then keep another evaluation.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

RECIPE = {"batch": 64, "evals_per_epoch": 8, "patience": 3, "warmup": 0.05, "weight_decay": 0.01, "clip": 1.0,
          "adam_betas": (0.9, 0.999), "adam_eps": 1e-8, "seed": 20261120, "holdout": 0.05}
LORA = {"r": 16, "alpha": 32.0, "dropout": 0.05,
        "targets": ("query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h")}
# base: the plain pre-trained model on the Hugging Face Hub and its revision (None: the main branch). The token limit
# of a text is max_tokens, special tokens included. A micro-batch of the training holds at most micro_texts texts and
# micro_tokens padded tokens, a batch of the scoring at most score_texts texts and score_tokens padded tokens: the
# sizes of the paper's runs on a GPU of 24 GB, which bound the memory and do not change the recipe.
PRESETS = {
    "gpttrace-150m": {"kind": "encoder", "base": "jhu-clsp/ettin-encoder-150m",
                      "revision": "45d08642849e5c5701b162671ac811b7654bfd9f", "max_tokens": 2048, "lr": 5e-5,
                      "epochs": 1, "micro_texts": 16, "micro_tokens": 16384, "score_texts": 128,
                      "score_tokens": 32768, "grad_checkpointing": False},
    "gpttrace-1b": {"kind": "encoder", "base": "jhu-clsp/ettin-encoder-1b",
                    "revision": "befd76be43d08b89ff9957012f3ff29d0842780b", "max_tokens": 2048, "lr": 5e-5,
                    "epochs": 3, "micro_texts": 4, "micro_tokens": 4096, "score_texts": 128, "score_tokens": 16384,
                    "grad_checkpointing": True},
    "deberta-v3-large": {"kind": "encoder", "base": "microsoft/deberta-v3-large",
                         "revision": "64a8c8eab3e352a784c658aef62be1662607476f", "max_tokens": 512, "lr": 1e-5,
                         "epochs": 3, "micro_texts": 4, "micro_tokens": 4096, "score_texts": 128,
                         "score_tokens": 16384, "grad_checkpointing": True},
    "lora-falcon-7b": {"kind": "lora", "base": "tiiuae/falcon-7b", "revision": None, "max_tokens": 2048, "lr": 5e-5,
                       "epochs": 3, "micro_texts": 16, "micro_tokens": 4096, "score_texts": 64, "score_tokens": 16384,
                       "grad_checkpointing": True, "base_dtype": "fp16", "lora": LORA},
}
# the settings that a training and its checkpoint are identified by (with the precision and a digest of the texts)
SETTING_KEYS = ("kind", "base", "revision", "max_tokens", "lr", "epochs", "batch", "evals_per_epoch", "patience",
                "warmup", "weight_decay", "clip", "adam_betas", "adam_eps", "seed", "holdout")
RECORD, CHECKPOINT, ADAPTERS = "detector.json", "checkpoint.pt", "adapters.safetensors"
SCORE_CHUNK = 4096          # texts that score reads, scores and writes together
EXIT_STOPPED = 3            # train ended before its end (--stop-after-hours, --stop-after-steps): start it again


def say(message: str) -> None:
    print(message, flush=True)


# ---------------------------------------------------------------- the recipe, piece by piece (NumPy only)
def holdout_mask(labels, n_bytes, share: float = RECIPE["holdout"], seed: int = RECIPE["seed"]) -> np.ndarray:
    """The hold-out rule of the paper: True for the validation texts. In every cell (label, tier = min(n_bytes //
    1000, 4)), round(share x cell size) texts (ties to even) are drawn without replacement by numpy's generator
    default_rng([seed, label, tier]) from the places of the cell's texts, in the order of the texts."""
    labels = np.asarray(labels).astype(np.int64)
    tiers = np.minimum(np.asarray(n_bytes).astype(np.int64) // 1000, 4)
    out = np.zeros(len(labels), dtype=bool)
    for label in np.unique(labels):
        for tier in np.unique(tiers):
            cell = np.flatnonzero((labels == label) & (tiers == tier))
            k = int(round(float(share) * len(cell)))
            if k:
                rng = np.random.default_rng([int(seed), int(label), int(tier)])
                out[rng.choice(cell, size=k, replace=False)] = True
    return out


def plan(n_train: int, epochs: int, batch: int = 64, evals_per_epoch: int = 8, warmup: float = 0.05) -> dict:
    """The optimizer steps of a training: per epoch, in all, of the warm-up, and between two evaluations."""
    per_epoch = max(1, math.ceil(int(n_train) / int(batch)))
    total = per_epoch * int(epochs)
    return {"steps_per_epoch": per_epoch, "total_steps": total, "warmup_steps": int(round(float(warmup) * total)),
            "eval_every": max(1, math.ceil(per_epoch / max(1, int(evals_per_epoch))))}


def lr_factor(step: int, total: int, warmup: int) -> float:
    """The learning rate of optimizer step ``step`` (0, 1, ...) as a share of its peak: a linear warm-up over
    ``warmup`` steps, then a cosine decay to 0 at ``total`` steps."""
    if step < warmup:
        return step / max(1.0, float(warmup))
    progress = min(1.0, (step - warmup) / max(1.0, float(total - warmup)))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def epoch_order(n: int, seed: int, epoch: int) -> np.ndarray:
    """The order of the n training texts in an epoch (0, 1, ...): a permutation fixed by the seed and the epoch."""
    return np.random.default_rng([abs(int(seed)), int(epoch)]).permutation(int(n))


def length_batches(lengths, max_texts: int, max_tokens: int) -> list:
    """The positions 0 .. n-1 in batches, the longest texts first: a batch holds at most max_texts texts and at most
    max_tokens padded tokens (its number of texts times its longest text), and a longer text is a batch of its own."""
    lengths = np.asarray(lengths, dtype=np.int64)
    order = np.argsort(-lengths, kind="stable")
    out, i = [], 0
    while i < len(order):
        longest = max(1, int(lengths[order[i]]))
        size = max(1, min(int(max_texts), int(max_tokens) // longest))
        out.append(order[i:i + size])
        i += size
    return out


def cross_entropy(score, is_ai) -> float:
    """The mean two-class cross-entropy of the scores d = logit(AI) - logit(Human): log(1 + exp(-d)) for an AI text,
    log(1 + exp(d)) for a Human text."""
    s = np.asarray(score, dtype=np.float64)
    sign = 2.0 * np.asarray(is_ai).astype(float) - 1.0
    return float(np.mean(np.logaddexp(0.0, -sign * s))) if len(s) else float("nan")


def accuracy_at_zero(score, is_ai) -> float:
    """The share of texts whose score is on the side of their label: AI when the score is above 0."""
    y = np.asarray(is_ai).astype(int)
    return float(np.mean((np.asarray(score) > 0).astype(int) == y)) if len(y) else float("nan")


def auroc(is_ai, score) -> float:
    """The area under the ROC curve of a score (higher = AI): the rank statistic, tied scores sharing their mean rank.
    The area is NaN without texts of both labels."""
    y = np.asarray(is_ai).astype(int)
    s = np.asarray(score, dtype=float)
    n_ai = int(np.sum(y == 1))
    n_human = int(len(y)) - n_ai
    if not n_ai or not n_human:
        return float("nan")
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[np.ravel(inverse)]
    return float((ranks[y == 1].sum() - n_ai * (n_ai + 1) / 2.0) / (n_ai * n_human))


def token_stats(full, max_tokens: int) -> dict:
    """Aggregates of the token counts of texts before the cut (special tokens included): the texts, the tokens kept,
    the texts cut at the limit and the tokens dropped, the longest text."""
    f = np.asarray(full, dtype=np.int64)
    over = np.maximum(f - int(max_tokens), 0)
    return {"texts": int(len(f)), "tokens": int(np.minimum(f, int(max_tokens)).sum()), "cut": int(np.sum(over > 0)),
            "dropped": int(over.sum()), "longest": int(f.max()) if len(f) else 0}


class EarlyStopping:
    """Early stopping on the validation loss: update returns True for a new lowest loss (strictly lower), and stop is
    True after ``patience`` evaluations in a row without one."""

    def __init__(self, patience: int):
        self.patience, self.best, self.bad, self.n = int(patience), math.inf, 0, 0

    def update(self, loss: float) -> bool:
        self.n += 1
        if loss < self.best:
            self.best, self.bad = float(loss), 0
            return True
        self.bad += 1
        return False

    @property
    def stop(self) -> bool:
        return self.bad >= self.patience

    def state(self) -> dict:
        return {"best": self.best, "bad": self.bad, "n": self.n}

    def restore(self, state: dict) -> None:
        self.best, self.bad, self.n = float(state["best"]), int(state["bad"]), int(state["n"])


# ---------------------------------------------------------------- the texts
def read_training_file(path, role_column: str = "role", share: float = RECIPE["holdout"],
                       seed: int = RECIPE["seed"]) -> dict:
    """The training file: its texts, labels (1 = AI, 0 = Human) and hold-out (role = validation), with a digest of all
    three in the order of the rows. Without the column ``role_column`` the hold-out is drawn by holdout_mask."""
    import pandas as pd

    data = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in ("text", "label") if c not in data.columns]
    if missing:
        raise ValueError(f"{path}: the column(s) {', '.join(missing)} are missing")
    if not data["label"].isin(["0", "1"]).all():
        raise ValueError(f"{path}: a label is not 1 (AI) or 0 (Human)")
    texts = data["text"].tolist()
    labels = data["label"].astype(np.int64).to_numpy()
    if role_column in data.columns:
        if not data[role_column].isin(["train", "validation"]).all():
            raise ValueError(f"{path}: the column {role_column} holds a value other than train and validation")
        held = (data[role_column] == "validation").to_numpy(dtype=bool)
        rule = f"the column {role_column} of the training file (validation = hold-out)"
    else:
        held = holdout_mask(labels, [len(t.encode("utf-8")) for t in texts], share, seed)
        rule = (f"drawn: {share:g} of every cell (label, min(n_bytes // 1000, 4)) by numpy default_rng([{seed}, label, "
                "tier]), from the rows in the order of the training file")
    h = hashlib.sha256()
    for text, label, hold in zip(texts, labels, held):
        raw = text.encode("utf-8")
        h.update(b"%d %d %d\n" % (int(label), int(hold), len(raw)))
        h.update(raw)
    return {"texts": texts, "labels": labels, "held": held, "rule": rule, "digest": h.hexdigest()[:16]}


def special_tokens(tokenizer) -> tuple:
    """(the token ids that the tokenizer puts before a text, those it puts after it), found on a probe."""
    probe = "the cat sat on the mat"
    full = list(tokenizer(probe, add_special_tokens=True)["input_ids"])
    core = list(tokenizer(probe, add_special_tokens=False)["input_ids"])
    at = next((i for i in range(len(full) - len(core) + 1) if full[i:i + len(core)] == core), None)
    if not core or at is None:
        raise ValueError("the special tokens of the tokenizer could not be placed around a text")
    return full[:at], full[at + len(core):]


# ---------------------------------------------------------------- the models
DTYPE_NAMES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}


def _torch():
    import torch

    return torch


def _dtype(name: str):
    torch = _torch()
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[name]


def _deterministic(torch) -> None:
    """Deterministic GPU kernels where PyTorch has them (a warning where it has none)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _out_of_memory(error: BaseException) -> bool:
    return "out of memory" in str(error).lower()


def _from_pretrained(cls, source: str, dtype, revision=None, **kw):
    """cls.from_pretrained with the precision argument of the installed Transformers (dtype, or torch_dtype before
    version 5)."""
    import transformers

    if revision:
        kw["revision"] = revision
    key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    return cls.from_pretrained(source, **{key: dtype}, **kw)


_LORA = {}


def lora_linear_class():
    """The LoRA layer (Hu et al., 2022), made once per process."""
    if "cls" in _LORA:
        return _LORA["cls"]
    torch = _torch()

    class LoRALinear(torch.nn.Module):
        """A frozen linear layer W (in its own precision) and two trained float32 matrices A (r x in, drawn as
        Kaiming uniform with a = sqrt(5)) and B (out x r, zero at the start):
            y = W x + (alpha / r) B A dropout(x),
        A and B never merged into W. The sum is formed in float32 and rounded once to the precision of W x."""

        def __init__(self, base, r: int, alpha: float, dropout: float):
            super().__init__()
            self.base = base
            self.in_features, self.out_features = int(base.in_features), int(base.out_features)
            self.r, self.alpha = int(r), float(alpha)
            self.scaling = self.alpha / self.r
            self.lora_A = torch.nn.Parameter(torch.empty(self.r, self.in_features, dtype=torch.float32,
                                                         device=base.weight.device))
            self.lora_B = torch.nn.Parameter(torch.zeros(self.out_features, self.r, dtype=torch.float32,
                                                         device=base.weight.device))
            torch.nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.drop = torch.nn.Dropout(p=float(dropout)) if float(dropout) > 0 else torch.nn.Identity()

        def forward(self, x):
            y = self.base(x)
            h = self.drop(x.to(self.lora_A.dtype))
            d = torch.nn.functional.linear(torch.nn.functional.linear(h, self.lora_A), self.lora_B)
            return (y.to(d.dtype) + d * self.scaling).to(y.dtype)

        def extra_repr(self) -> str:
            return f"r={self.r}, alpha={self.alpha:g}, in={self.in_features}, out={self.out_features}"

    _LORA["cls"] = LoRALinear
    return LoRALinear


def is_trainable_name(name: str) -> bool:
    """LoRA classifier: the weights that are trained and written (the head 'score' and the adapters), by name."""
    return name.split(".", 1)[0] == "score" or name.endswith((".lora_A", ".lora_B"))


def add_lora(model, lora: dict, seed: int) -> list:
    """Every weight of the model is frozen. The head 'score' is in float32, drawn again with the seed (normal with the
    model's initializer range, a bias zero). Every linear layer of the body named in lora["targets"] is wrapped by
    LoRALinear (the A matrices drawn after the head, in the order of the layers). Returns the adapted layers."""
    torch = _torch()
    LoRALinear = lora_linear_class()
    for p in model.parameters():
        p.requires_grad_(False)
    head = model.score.float()
    torch.manual_seed(int(seed))
    with torch.no_grad():
        torch.nn.init.normal_(head.weight, mean=0.0, std=float(getattr(model.config, "initializer_range", 0.02)))
        if head.bias is not None:
            head.bias.zero_()
    prefix, targets = model.base_model_prefix, set(lora["targets"])
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.startswith(prefix + ".")
             and n.rsplit(".", 1)[-1] in targets]
    if not names:
        raise ValueError("no linear layer of the model is named " + ", ".join(sorted(targets)))
    for n in names:
        parent_name, _, child = n.rpartition(".")
        parent = model.get_submodule(parent_name)
        setattr(parent, child, LoRALinear(getattr(parent, child), lora["r"], lora["alpha"], lora["dropout"]))
    for n, p in model.named_parameters():
        if is_trainable_name(n):
            p.requires_grad_(True)
    return names


def load_tokenizer(source: str, kind: str, revision=None):
    """The tokenizer of a model. A LoRA classifier pads with the end-of-text token when the tokenizer has no padding
    token (Falcon-7B): the batches are padded on the right and the head reads the last real token, so a padding
    position is never read."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(source, **({"revision": revision} if revision else {}))
    if tokenizer.pad_token_id is None and kind == "lora" and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError(f"the tokenizer of {source} has no padding token")
    return tokenizer


def load_base(cfg: dict, source: str, revision=None, seed: int = RECIPE["seed"], base_dtype=None, pad_id=None):
    """(model, facts): the plain pre-trained model of a preset with a new two-class head drawn with the seed. An
    encoder is in float32, while a LoRA classifier has every weight of its base frozen in base_dtype and the adapters
    and the head in float32. A model that holds a trained two-class head already is refused."""
    torch = _torch()
    from transformers import AutoModelForSequenceClassification

    kind = cfg["kind"]
    torch.manual_seed(int(seed))
    model, info = _from_pretrained(AutoModelForSequenceClassification, source,
                                   torch.float32 if kind == "encoder" else _dtype(base_dtype), revision,
                                   num_labels=2, output_loading_info=True)
    missing = {str(k) for k in ((info or {}).get("missing_keys") or ())}
    prefix = model.base_model_prefix
    heads = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and m.out_features == 2
             and not n.startswith(prefix + ".")]
    if not heads:
        raise ValueError(f"{source}: no two-class output layer was found in its sequence classifier")
    if any(f"{n}.weight" not in missing for n in heads):
        raise ValueError(f"{source} is not a plain pre-trained model: it holds a trained classification head "
                         f"({', '.join(heads)}), while the detectors start from the plain checkpoint")
    facts = {"commit": getattr(model.config, "_commit_hash", None), "head": heads}
    if kind == "encoder":
        model = model.float()
    else:
        if not isinstance(getattr(model, "score", None), torch.nn.Linear):
            raise ValueError(f"{source}: the sequence classifier has no head 'score' beside its body")
        if pad_id is not None:
            model.config.pad_token_id = int(pad_id)
        model.config.use_cache = False
        facts["adapted_layers"] = len(add_lora(model, cfg["lora"], seed))
    facts["parameters"] = int(sum(p.numel() for p in model.parameters()))
    facts["trainable"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return model, facts


class Detector:
    """A two-class model on a device with its tokenizer: the tokens of texts, logits, scores, and the optimizer step
    of the training. With kind 'encoder' the logits come from the model's own head, and with kind 'lora' from the head
    'score' on the hidden state of the last real token of a text."""

    def __init__(self, model, tokenizer, kind: str, max_tokens: int, device=None, amp: str = "off", base_dtype=None,
                 micro_texts: int = 4, micro_tokens: int = 4096, score_texts: int = 128, score_tokens: int = 16384):
        torch = _torch()
        _deterministic(torch)
        if kind == "lora" and amp != "off":
            raise ValueError("a LoRA classifier runs without autocast: its base has the precision of base_dtype")
        self.torch, self.kind, self.tokenizer = torch, kind, tokenizer
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.amp, self.base_dtype, self.max_tokens = amp, base_dtype, int(max_tokens)
        self.prefix, self.suffix = special_tokens(tokenizer)
        if self.max_tokens <= len(self.prefix) + len(self.suffix):
            raise ValueError("the token limit leaves no room for a text beside the special tokens")
        self.pad_id = int(tokenizer.pad_token_id)
        self.micro_texts, self.micro_tokens = int(micro_texts), int(micro_tokens)
        self.score_texts, self.score_tokens = int(score_texts), int(score_tokens)
        self.model = model.to(self.device).eval()       # no dropout outside a training step (new adapters included)
        self.opt = self.scaler = None
        self.scaler_skips = 0           # optimizer steps that the gradient scaler skipped (inf or NaN gradients)

    @property
    def precision(self) -> str:
        if self.kind == "lora":
            return (f"base frozen in {DTYPE_NAMES[self.base_dtype]}, LoRA adapters and head in float32"
                    + (", gradient scaler" if self.base_dtype == "fp16" else ""))
        return "float32" if self.amp == "off" else f"float32 weights with {DTYPE_NAMES[self.amp]} autocast"

    @classmethod
    def load(cls, folder, device=None, amp: str = "off", base=None, score_texts=None, score_tokens=None) -> "Detector":
        """A detector from the folder written by train: an encoder from its own files, and the LoRA classifier from
        the base model that its training read (or ``base``: a folder or another name) with the adapters and the head
        of the folder."""
        torch = _torch()
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        folder = Path(folder)
        info = json.loads((folder / RECORD).read_text(encoding="utf-8"))
        kind, settings = info["kind"], info["settings"]
        tokenizer = AutoTokenizer.from_pretrained(str(folder))
        sizes = {"score_texts": int(score_texts or settings["score_texts"]),
                 "score_tokens": int(score_tokens or settings["score_tokens"])}
        if kind == "encoder":
            model = _from_pretrained(AutoModelForSequenceClassification, str(folder), torch.float32).float()
            return cls(model, tokenizer, kind, info["max_tokens"], device, amp, **sizes)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        source = str(base or info["loaded_from"])
        revision = info["revision"] if source == info["base_model"] else None
        model, facts = load_base({"kind": kind, "lora": info["lora"]}, source, revision, settings["seed"],
                                 info["base_dtype"], tokenizer.pad_token_id)
        if info.get("base_commit") and facts["commit"] and facts["commit"] != info["base_commit"]:
            raise ValueError(f"the base model {source} (commit {facts['commit']}) is not the one the adapters were "
                             f"trained on (commit {info['base_commit']})")
        from safetensors.torch import load_file

        det = cls(model, tokenizer, kind, info["max_tokens"], device, amp, info["base_dtype"], **sizes)
        det.load_trainable(load_file(str(folder / ADAPTERS)))
        return det

    # -- texts to tokens and scores
    def tokens(self, texts) -> tuple:
        """Returns the token ids of every text (with the special tokens, cut at max_tokens) and the number of tokens
        of every text before the cut. A cut text keeps its first tokens and its closing special tokens."""
        room = self.max_tokens - len(self.prefix) - len(self.suffix)
        out, full = [], []
        for start in range(0, len(texts), 1000):
            part = [t if isinstance(t, str) else "" for t in texts[start:start + 1000]]
            ids = self.tokenizer(part, add_special_tokens=False, return_attention_mask=False,
                                 return_token_type_ids=False)["input_ids"]
            for one in ids:
                full.append(len(self.prefix) + len(one) + len(self.suffix))
                seq = self.prefix + list(one[:room]) + self.suffix
                if not seq:
                    raise ValueError("a text has no token (an empty text?)")
                out.append(np.asarray(seq, dtype=np.int32))
        return out, np.asarray(full, dtype=np.int64)

    def _batch(self, tokens, rows) -> tuple:
        """The token ids and the attention mask of the texts ``rows``, padded on the right to the longest of them."""
        torch = self.torch
        width = max(len(tokens[r]) for r in rows)
        ids = np.full((len(rows), width), self.pad_id, dtype=np.int64)
        mask = np.zeros((len(rows), width), dtype=np.int64)
        for k, r in enumerate(rows):
            ids[k, :len(tokens[r])] = tokens[r]
            mask[k, :len(tokens[r])] = 1
        return torch.from_numpy(ids).to(self.device), torch.from_numpy(mask).to(self.device)

    def _autocast(self):
        if self.amp == "off":
            return contextlib.nullcontext()
        return self.torch.autocast(device_type=self.device.type, dtype=_dtype(self.amp))

    def logits(self, ids, mask):
        """The two logits (Human, AI) of every text of a batch padded on the right. An encoder: its own head. A LoRA
        classifier: the head 'score' on the hidden state of the last real token of every text, whose place is the
        number of real tokens less one (read from the attention mask, never from the padding token)."""
        if self.kind == "encoder":
            return self.model(input_ids=ids, attention_mask=mask).logits
        torch = self.torch
        body = getattr(self.model, self.model.base_model_prefix)
        hidden = body(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        last = mask.sum(dim=1) - 1
        pooled = hidden[torch.arange(ids.shape[0], device=hidden.device), last]
        head = self.model.score
        return head(pooled.to(head.weight.dtype))

    def scores(self, tokens) -> np.ndarray:
        """logit(AI) - logit(Human) of every tokenized text (float32), computed in batches of similar length. Out of GPU
        memory: smaller batches from then on, the same scores."""
        torch = self.torch
        lengths = [len(t) for t in tokens]
        out = np.empty(len(tokens), dtype=np.float32)
        self.model.eval()
        while True:
            try:
                for rows in length_batches(lengths, self.score_texts, self.score_tokens):
                    ids, mask = self._batch(tokens, rows)
                    with torch.inference_mode(), self._autocast():
                        z = self.logits(ids, mask)
                    out[rows] = (z[:, 1].float() - z[:, 0].float()).cpu().numpy()
                return out
            except RuntimeError as e:
                if not _out_of_memory(e) or self.score_texts <= 1:
                    raise
            self._release_memory()
            self.score_texts = max(1, self.score_texts // 2)
            self.score_tokens = max(max(lengths), self.score_tokens // 2)
            say(f"out of GPU memory while scoring: batches of at most {self.score_texts} texts and "
                f"{self.score_tokens:,} padded tokens from now on")

    def score(self, texts) -> np.ndarray:
        """The score of every text: logit(AI) - logit(Human)."""
        return self.scores(self.tokens(texts)[0])

    # -- training
    def gradient_checkpointing(self) -> None:
        """Less GPU memory, the same numbers: the activations of a layer are computed again in the backward pass. A
        LoRA classifier uses the non-reentrant form, so that the gradient reaches the adapters of a frozen body."""
        if self.kind == "encoder":
            self.model.gradient_checkpointing_enable()
        else:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def make_optimizer(self, lr: float, weight_decay: float, betas, eps: float) -> None:
        """AdamW on the trained weights, with weight decay on the matrices (2 or more dimensions) only, and a gradient
        scaler where the arithmetic is float16 (fp16 autocast, or the float16 base of a LoRA classifier)."""
        torch = self.torch
        named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        groups = [{"params": [p for _, p in named if p.ndim >= 2], "weight_decay": float(weight_decay)},
                  {"params": [p for _, p in named if p.ndim < 2], "weight_decay": 0.0}]
        self.opt = torch.optim.AdamW(groups, lr=float(lr), betas=tuple(betas), eps=float(eps))
        fp16 = self.amp == "fp16" or (self.kind == "lora" and self.base_dtype == "fp16")
        self.scaler = torch.amp.GradScaler(self.device.type) if fp16 else None
        self.opt.zero_grad(set_to_none=True)

    def set_lr(self, lr: float) -> None:
        for group in self.opt.param_groups:
            group["lr"] = float(lr)

    def train_step(self, tokens, labels, rows, clip: float = RECIPE["clip"]) -> float:
        """One optimizer step on the texts ``rows``: the gradient of their summed cross-entropy divided by their
        number, accumulated over micro-batches (the longest texts first), its norm clipped at ``clip``. Returns the
        summed loss of the texts, or NaN when a loss is not finite (then no step is made). Out of GPU memory in a
        micro-batch: the micro-batches are halved and the step is done again from its start (nothing of it had been
        applied)."""
        torch = self.torch
        rows = np.asarray(rows, dtype=np.int64)
        for attempt in range(8):
            try:
                total, finite = self._accumulate(tokens, labels, rows)
            except RuntimeError as e:
                if not _out_of_memory(e) or self.micro_texts <= 1 or attempt == 7:
                    raise
            else:
                break
            self.opt.zero_grad(set_to_none=True)
            self._release_memory()
            self.micro_texts = max(1, self.micro_texts // 2)
            self.micro_tokens = max(max(len(tokens[r]) for r in rows), self.micro_tokens // 2)
            say(f"out of GPU memory in a micro-batch: the step is done again with micro-batches of at most "
                f"{self.micro_texts} texts and {self.micro_tokens:,} padded tokens")
        if not finite:
            self.opt.zero_grad(set_to_none=True)
            return float("nan")
        if self.scaler is None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(clip))
            self.opt.step()
        else:
            scale = float(self.scaler.get_scale())
            self.scaler.unscale_(self.opt)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(clip))
            self.scaler.step(self.opt)
            self.scaler.update()
            if float(self.scaler.get_scale()) < scale:      # inf or NaN in the gradients: the scaler skipped the step
                self.scaler_skips += 1
        self.opt.zero_grad(set_to_none=True)
        return total

    def _accumulate(self, tokens, labels, rows) -> tuple:
        """The gradients of one step, summed over its micro-batches: (the summed loss, every loss finite or not)."""
        torch = self.torch
        self.model.train()
        n, total = len(rows), 0.0
        for part in length_batches([len(tokens[r]) for r in rows], self.micro_texts, self.micro_tokens):
            sel = rows[part]
            ids, mask = self._batch(tokens, sel)
            y = torch.from_numpy(np.asarray(labels, dtype=np.int64)[sel]).to(self.device)
            with self._autocast():
                z = self.logits(ids, mask)
            loss = torch.nn.functional.cross_entropy(z.float(), y, reduction="sum") / n
            if not bool(torch.isfinite(loss)):
                return total, False
            (loss if self.scaler is None else self.scaler.scale(loss)).backward()
            total += float(loss.detach()) * n
        return total, True

    def _release_memory(self) -> None:
        gc.collect()
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()

    # -- the weights of a detector
    def trainable_state(self) -> dict:
        """The weights that a checkpoint and the output hold: every weight of an encoder, or the adapters and the head
        of a LoRA classifier."""
        if self.kind == "encoder":
            return self.model.state_dict()
        return {n: p for n, p in self.model.named_parameters() if is_trainable_name(n)}

    def load_trainable(self, state: dict) -> None:
        """The weights of trainable_state() from ``state`` (float32)."""
        torch = self.torch
        if self.kind == "encoder":
            self.model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in state.items()},
                                       strict=True)
            return
        own = self.trainable_state()
        if set(own) != set(state):
            raise ValueError(f"{len(state)} adapter and head weights given, the LoRA classifier has {len(own)} (other "
                             "LoRA settings or another base model)")
        with torch.no_grad():
            for name, p in own.items():
                if tuple(p.shape) != tuple(state[name].shape):
                    raise ValueError(f"the weight {name} has another shape than the LoRA classifier's")
                p.copy_(state[name].to(device=p.device, dtype=torch.float32))

    def save(self, folder) -> None:
        """The files of the detector in ``folder``: an encoder's configuration and weights, or the adapters and the
        head of a LoRA classifier (adapters.safetensors), in both cases with the tokenizer. Every weight in float32."""
        folder = Path(folder)
        if self.kind == "encoder":
            self.model.config.id2label, self.model.config.label2id = {0: "Human", 1: "AI"}, {"Human": 0, "AI": 1}
            self.model.save_pretrained(str(folder))
        else:
            from safetensors.torch import save_file

            save_file({k: v.detach().to("cpu", self.torch.float32).contiguous()
                       for k, v in self.trainable_state().items()}, str(folder / ADAPTERS), metadata={"format": "pt"})
        self.tokenizer.save_pretrained(str(folder))


# ---------------------------------------------------------------- the command train
def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _write_checkpoint(path: Path, det: Detector, weights: dict, meta: dict) -> None:
    """The state at the best evaluation: its weights (float32, on the CPU), the optimizer, the gradient scaler, the
    random generators and ``meta``. The state is written under a temporary name and renamed, so that a file under its
    final name is whole."""
    torch = det.torch
    payload = dict(meta, weights=weights, optimizer=det.opt.state_dict(),
                   scaler=det.scaler.state_dict() if det.scaler is not None else None,
                   rng_cpu=torch.get_rng_state(),
                   rng_cuda=torch.cuda.get_rng_state(det.device) if det.device.type == "cuda" else None)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def train_detector(name: str, train_csv, out_dir, base=None, device=None, amp: str = "off", base_dtype=None,
                   role_column: str = "role", micro_texts=None, micro_tokens=None, score_texts=None,
                   score_tokens=None, stop_after_hours=None, stop_after_steps=None, log_every: int = 100) -> dict:
    """Fine-tunes the detector ``name`` (a key of PRESETS) on the texts of train_csv and writes it into out_dir.
    Returns the record of detector.json, or {"stopped": True, ...} when the run ended before the end of the training
    (stop_after_hours, stop_after_steps): a call with the same arguments continues from the checkpoint."""
    torch = _torch()
    import transformers

    t_start = time.time()
    cfg = {**RECIPE, **PRESETS[name]}
    kind = cfg["kind"]
    if kind == "lora":
        base_dtype = base_dtype or cfg.get("base_dtype", "fp16")
        if amp != "off":
            raise ValueError("--amp is for the encoders, while the LoRA classifier has the precision of --base-dtype")
    else:
        base_dtype = None
    for key, value in (("micro_texts", micro_texts), ("micro_tokens", micro_tokens), ("score_texts", score_texts),
                       ("score_tokens", score_tokens)):
        if value:
            cfg[key] = int(value)
    source = str(base or cfg["base"])
    revision = cfg["revision"] if source == cfg["base"] else None       # a folder or another name: as it is
    out = Path(out_dir)
    data = read_training_file(train_csv, role_column, cfg["holdout"], cfg["seed"])
    settings = dict({k: cfg[k] for k in SETTING_KEYS}, amp=amp, base_dtype=base_dtype, lora=cfg.get("lora"),
                    texts=data["digest"])
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    if (out / RECORD).is_file():
        record = json.loads((out / RECORD).read_text(encoding="utf-8"))
        if record.get("settings_digest") == digest:
            say(f"{out}: trained already with these settings and texts (detector.json): nothing to do")
            return record
        raise ValueError(f"{out} holds a detector of other settings or other training texts: choose another folder")
    ckpt = None
    if (out / CHECKPOINT).is_file():
        ckpt = torch.load(str(out / CHECKPOINT), map_location="cpu", weights_only=True)
        if ckpt.get("settings_digest") != digest:
            raise ValueError(f"{out / CHECKPOINT} is of other settings or other training texts: remove it or choose "
                             "another folder")
    out.mkdir(parents=True, exist_ok=True)
    labels, held = data["labels"], data["held"]
    train_rows, val_rows = np.flatnonzero(~held), np.flatnonzero(held)
    if len(set(labels[train_rows].tolist())) < 2 or len(set(labels[val_rows].tolist())) < 2:
        raise ValueError("the training texts or the hold-out lack one of the two labels")

    tokenizer = load_tokenizer(source, kind, revision)
    model, facts = load_base(cfg, source, revision, cfg["seed"], base_dtype, tokenizer.pad_token_id)
    det = Detector(model, tokenizer, kind, cfg["max_tokens"], device, amp, base_dtype, cfg["micro_texts"],
                   cfg["micro_tokens"], cfg["score_texts"], cfg["score_tokens"])
    if cfg["grad_checkpointing"]:
        det.gradient_checkpointing()
    tokens, full = det.tokens(data["texts"])
    stats = {"train": token_stats(full[train_rows], cfg["max_tokens"]),
             "holdout": token_stats(full[val_rows], cfg["max_tokens"])}
    val_tokens, y_val = [tokens[r] for r in val_rows], labels[val_rows]
    det.make_optimizer(cfg["lr"], cfg["weight_decay"], cfg["adam_betas"], cfg["adam_eps"])
    steps = plan(len(train_rows), cfg["epochs"], cfg["batch"], cfg["evals_per_epoch"], cfg["warmup"])
    spe, total, every = steps["steps_per_epoch"], steps["total_steps"], steps["eval_every"]
    say(f"{name}: {len(train_rows):,} training and {len(val_rows):,} hold-out texts ({data['rule']}), base {source}"
        + (f" (revision {revision})" if revision else "") + f", {facts['trainable']:,} of {facts['parameters']:,} "
        f"weights trained (precision {det.precision}), device {det.device}")
    say(f"tokens of the training texts: the longest {stats['train']['longest']:,} (special tokens included), "
        f"{stats['train']['cut']:,} texts cut at {cfg['max_tokens']:,} tokens ({stats['train']['dropped']:,} tokens "
        f"dropped). Hold-out: {stats['holdout']['cut']:,} texts cut")
    stopper = EarlyStopping(cfg["patience"])
    step, history, best, best_state, skipped, seconds_before = 0, [], None, None, 0, 0.0
    if ckpt is not None:            # the state at the best evaluation of an earlier run
        det.load_trainable(ckpt["weights"])
        det.opt.load_state_dict(ckpt["optimizer"])
        if det.scaler is not None and ckpt["scaler"]:
            det.scaler.load_state_dict(ckpt["scaler"])
        torch.set_rng_state(ckpt["rng_cpu"])
        if det.device.type == "cuda" and ckpt["rng_cuda"] is not None:
            torch.cuda.set_rng_state(ckpt["rng_cuda"], det.device)
        step, history, best = int(ckpt["step"]), list(ckpt["history"]), dict(ckpt["best"])
        stopper.restore(ckpt["stopper"])
        skipped, det.scaler_skips = int(ckpt["skipped"]), int(ckpt["scaler_skips"])
        seconds_before, best_state = float(ckpt["seconds"]), ckpt["weights"]
        del ckpt
        say(f"continued from the checkpoint of step {step:,} (the best evaluation so far, validation loss "
            f"{best['val_loss']:.4f}), and the steps after it are done again")
    say(f"plan: {spe:,} optimizer steps of {cfg['batch']} texts per epoch, {cfg['epochs']} epoch(s), {total:,} steps. "
        f"Warm-up {steps['warmup_steps']:,} steps, then cosine decay from the peak learning rate {cfg['lr']:g}. An "
        f"evaluation every {every:,} steps, and early stopping after {cfg['patience']} evaluations without a lower "
        "validation loss")

    order_epoch, order = -1, None
    win_loss, win_n, steps_now, t_loop, stopped = 0.0, 0, 0, time.time(), False
    while step < total:
        if (stop_after_steps is not None and steps_now >= int(stop_after_steps)) or \
                (stop_after_hours and time.time() - t_start >= 3600.0 * float(stop_after_hours)):
            stopped = True
            break
        epoch = step // spe
        if epoch != order_epoch:
            order, order_epoch = train_rows[epoch_order(len(train_rows), cfg["seed"], epoch)], epoch
        pos = step - epoch * spe
        group = order[pos * cfg["batch"]:(pos + 1) * cfg["batch"]]
        if held[group].any():                               # (cannot happen: order holds training texts only)
            raise RuntimeError("a hold-out text was given to the optimizer")
        lr = float(cfg["lr"]) * lr_factor(step, total, steps["warmup_steps"])
        det.set_lr(lr)
        loss = det.train_step(tokens, labels, group, cfg["clip"])
        step, steps_now = step + 1, steps_now + 1
        if math.isfinite(loss):
            win_loss, win_n = win_loss + loss, win_n + len(group)
        else:
            skipped += 1
            if skipped > max(20, total // 100):
                raise RuntimeError(f"the training loss was not finite in {skipped} steps ({det.precision})")
        if log_every and step % int(log_every) == 0 and step % every:
            rate = steps_now * cfg["batch"] / max(1e-9, time.time() - t_loop)
            say(f"step {step:,} of {total:,} (epoch {step / spe:.3f}): training loss {win_loss / max(1, win_n):.4f} "
                f"since the last evaluation, learning rate {lr:.3g}, {rate:.1f} texts/s")
        if step % every and step != total:
            continue
        d = det.scores(val_tokens)                          # an evaluation: every hold-out text
        if not np.isfinite(d).all():
            raise RuntimeError(f"a hold-out score is not finite ({det.precision})")
        entry = {"step": step, "epoch": round(step / spe, 4), "lr": lr, "train_loss": win_loss / max(1, win_n),
                 "train_texts": win_n, "val_loss": cross_entropy(d, y_val), "val_accuracy": accuracy_at_zero(d, y_val),
                 "val_auroc": auroc(y_val, d)}
        entry["best"] = stopper.update(entry["val_loss"])
        history.append(entry)
        win_loss, win_n = 0.0, 0
        if entry["best"]:                                   # the kept weights so far, and the checkpoint
            best = dict(entry)
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in det.trainable_state().items()}
            _write_checkpoint(out / CHECKPOINT, det, best_state, {
                "settings_digest": digest, "step": step, "history": history, "best": best,
                "stopper": stopper.state(), "skipped": skipped, "scaler_skips": det.scaler_skips,
                "seconds": seconds_before + time.time() - t_start})
        say(f"evaluation {len(history)} at step {step:,} of {total:,} (epoch {step / spe:.3f}): training loss "
            f"{entry['train_loss']:.4f}, validation loss {entry['val_loss']:.4f}, accuracy at 0 "
            f"{100 * entry['val_accuracy']:.2f}%, AUROC {entry['val_auroc']:.4f}"
            + (" (the best so far: checkpoint written)" if entry["best"] else ""))
        if stopper.stop:
            say(f"early stop: {cfg['patience']} evaluations without a lower validation loss")
            break

    seconds = seconds_before + time.time() - t_start
    if stopped:
        say(f"stopped at step {step:,} of {total:,} after {seconds / 3600:.2f} h. "
            + (f"The checkpoint holds the evaluation at step {best['step']:,}: start the same command again to "
               "continue from it" if best is not None else "No evaluation yet, so a new run starts from the beginning"))
        return {"stopped": True, "step": step, "checkpoint_step": None if best is None else best["step"]}
    det.load_trainable(best_state)                          # the kept weights: those of the best evaluation
    det.save(out)
    record = {"name": name, "kind": kind, "base_model": cfg["base"], "revision": cfg["revision"],
              "loaded_from": source, "base_commit": facts["commit"], "max_tokens": cfg["max_tokens"],
              "score": "logit(AI) - logit(Human), with class 1 = AI and class 0 = Human", "precision": det.precision,
              "amp": amp, "base_dtype": base_dtype, "lora": cfg.get("lora"),
              "weights": "the weights of the best evaluation, float32",
              "settings": {k: cfg[k] for k in sorted(cfg)}, "settings_digest": digest, "texts_digest": data["digest"],
              "holdout_rule": data["rule"], "n_train": int(len(train_rows)), "n_holdout": int(len(val_rows)),
              "plan": steps, "steps_run": step, "stopped_early": step < total, "skipped_steps": skipped,
              "scaler_skips": det.scaler_skips, "best": best, "history": history, "tokens": stats,
              "parameters": facts["parameters"], "trainable": facts["trainable"],
              "device": torch.cuda.get_device_name(det.device) if det.device.type == "cuda" else "CPU",
              "seconds": round(seconds, 1),
              "versions": {"python": sys.version.split()[0], "torch": str(torch.__version__),
                           "transformers": str(transformers.__version__), "numpy": str(np.__version__)}}
    _write_json(out / RECORD, record)
    (out / CHECKPOINT).unlink(missing_ok=True)
    say(f"{out}: the weights of the evaluation at step {best['step']:,} of {total:,} (validation loss "
        f"{best['val_loss']:.4f}, accuracy at 0 {100 * best['val_accuracy']:.2f}%), {seconds / 3600:.2f} h")
    return record


# ---------------------------------------------------------------- the command score
def rows_done(path: Path) -> set:
    """The text_sha256 of the rows of a score file. A last line without its end (a killed run) is cut off first."""
    if not path.is_file():
        return set()
    data = path.read_bytes()
    if not data.endswith(b"\n"):
        data = data[:data.rfind(b"\n") + 1]
        path.write_bytes(data)
    lines = data.decode("utf-8").splitlines()
    if lines and lines[0] != "text_sha256,score":
        raise ValueError(f"{path} is not a score file of this module (its first line is not text_sha256,score)")
    return {line.split(",", 1)[0] for line in lines[1:]}


def score_file(detector_dir, texts_csv, out_csv, device=None, amp: str = "off", base=None, chunk: int = SCORE_CHUNK,
               score_texts=None, score_tokens=None, role=None, role_column: str = "role") -> tuple:
    """Scores the texts of texts_csv that out_csv does not hold yet and appends their rows (text_sha256, score). With
    ``role``, only the rows whose column ``role_column`` has that value are scored (validation: the hold-out of the
    training file). Returns (the texts scored now, the rows that were there)."""
    import pandas as pd

    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = rows_done(out)
    before, det, n, t0 = len(done), None, 0, time.time()
    columns = ["text_sha256", "text"] + ([role_column] if role is not None else [])
    with open(out, "a", encoding="utf-8", newline="") as fh:
        if out.stat().st_size == 0:
            fh.write("text_sha256,score\n")
        for part in pd.read_csv(texts_csv, usecols=columns, dtype=str, keep_default_na=False, encoding="utf-8",
                                chunksize=int(chunk)):
            if role is not None:
                part = part[part[role_column] == role]
            part = part[~part["text_sha256"].isin(done)].drop_duplicates("text_sha256")
            if not len(part):
                continue
            if det is None:
                det = Detector.load(detector_dir, device, amp, base, score_texts, score_tokens)
                say(f"{detector_dir}: {det.kind}, precision {det.precision}, device {det.device}, with {before:,} "
                    f"rows in {out} already")
            d = det.score(part["text"].tolist())
            if not np.isfinite(d).all():
                raise RuntimeError(f"a score is not finite ({det.precision})")
            fh.write("".join(f"{sha},{float(x)!r}\n" for sha, x in zip(part["text_sha256"], d)))
            fh.flush()
            os.fsync(fh.fileno())
            done.update(part["text_sha256"])
            n += len(part)
            say(f"{n:,} texts scored in {time.time() - t0:.0f} s ({before + n:,} rows in {out})")
    return n, before


# ---------------------------------------------------------------- the command line
def method_main(preset: str, argv=None, prog: str | None = None) -> int:
    """The command line of the file of one method: train fine-tunes ``preset``, and score reads the preset from the
    folder of the detector."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--model" in argv:
        raise SystemExit("the file of a method sets its preset: leave out --model")
    return main(argv, prog, preset)


def main(argv=None, prog: str | None = None, preset: str | None = None) -> int:
    ap = argparse.ArgumentParser(prog=prog, description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train", help="fine-tune one detector and write it into a folder")
    if preset is None:
        tr.add_argument("--model", required=True, choices=sorted(PRESETS), help="the preset")
    tr.add_argument("--train", required=True, help="a CSV with text, label (1 = AI, 0 = Human) and role")
    tr.add_argument("--out", required=True, help="the folder of the detector")
    tr.add_argument("--base", default=None, help="the plain pre-trained model from a folder or under another name")
    tr.add_argument("--role-column", default="role", help="the column of train and validation (default role)")
    tr.add_argument("--base-dtype", default=None, choices=("fp16", "bf16", "fp32"),
                    help="the LoRA classifier: the precision of its frozen base (default fp16)")
    tr.add_argument("--micro-texts", type=int, default=None, help="at most this many texts in a micro-batch")
    tr.add_argument("--micro-tokens", type=int, default=None, help="at most this many padded tokens in a micro-batch")
    tr.add_argument("--stop-after-hours", type=float, default=None,
                    help="end the run cleanly after this many hours (exit code 3), and a run started again continues")
    tr.add_argument("--stop-after-steps", type=int, default=None,
                    help="end the run after this many optimizer steps (exit code 3), and a run started again continues")
    sc = sub.add_parser("score", help="score texts with a trained detector")
    sc.add_argument("--detector", required=True, help="the folder written by train")
    sc.add_argument("--texts", required=True, help="a CSV with the columns text_sha256 and text")
    sc.add_argument("--out", required=True, help="the CSV of the scores: text_sha256, score")
    sc.add_argument("--base", default=None, help="the LoRA classifier: its base model from a folder or another name")
    sc.add_argument("--role", default=None, help="only the rows whose column role has this value (for example "
                                                 "validation: the hold-out of the training file)")
    sc.add_argument("--chunk", type=int, default=SCORE_CHUNK, help="texts read, scored and written together")
    for p in (tr, sc):
        p.add_argument("--device", default=None, help="cuda, cuda:1, cpu, ... (default: cuda when there is one)")
        p.add_argument("--amp", default="off", choices=("off", "fp16", "bf16"),
                       help="the encoders: autocast (default off, float32 as in the paper)")
        p.add_argument("--score-texts", type=int, default=None, help="at most this many texts in a batch of scores")
        p.add_argument("--score-tokens", type=int, default=None,
                       help="at most this many padded tokens in a batch of scores")
    args = ap.parse_args(argv)
    if args.command == "train":
        r = train_detector(preset or args.model, args.train, args.out, args.base, args.device, args.amp, args.base_dtype,
                           args.role_column, args.micro_texts, args.micro_tokens, args.score_texts, args.score_tokens,
                           args.stop_after_hours, args.stop_after_steps)
        return EXIT_STOPPED if r.get("stopped") else 0
    n, before = score_file(args.detector, args.texts, args.out, args.device, args.amp, args.base, args.chunk,
                           args.score_texts, args.score_tokens, args.role)
    say(f"{n:,} texts scored, and {before:,} rows were there already")
    return 0


if __name__ == "__main__":
    sys.exit(main())

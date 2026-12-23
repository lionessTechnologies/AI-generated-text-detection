"""Checks of methods/finetuning.py and of the files of the three fine-tuned classifiers on the CPU, with tiny random models built here (nothing is downloaded).

    python train_and_test/tests/test_finetuning.py          (from any folder, about a minute on a CPU)

The tiny models have the classes of the three base models: a ModernBERT encoder (the architecture of the Ettin
encoders, here with dropout), a DeBERTa-v2 encoder (that of DeBERTa-v3-large) and a Falcon causal language model (that
of Falcon-7B, saved in bfloat16 as Falcon-7B is published), each with a word-level tokenizer. The texts are synthetic
sentences whose label is told by one word.

  1. The recipe without a model: the hold-out rule on the cell sizes of the paper's balanced MAGE texts and the plan
     of its runs, the order of their first epoch (the digest that their records give), the learning rates that their
     records give at the kept evaluations, the micro-batches, the measures and early stopping.
  2. The LoRA layer against a computation written apart.
  3. One optimizer step: an encoder is float32 throughout, and the loss on the batch falls. The LoRA classifier
     changes its adapters and its head only, and its float16 base stays bit for bit. The other precisions (fp16
     autocast of an encoder, a bfloat16 base of the LoRA classifier) run.
  4. train for the three kinds: the files and their float32 weights, no hold-out text given to the optimizer and every
     training text once per epoch, the kept weights are those of the best evaluation (the hold-out scored by score,
     with --role validation where the training file has the column role), a base with a trained head is refused.
  5. score: logit(AI) - logit(Human) computed by hand, one text at a time. A run started again after a killed one
     writes every text once.
  6. A training stopped and started again gives the evaluations and the weights of one uninterrupted run.
"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "methods"))
import finetuning as FD  # noqa: E402

WORDS = ("the of and to in is it that was for on with as this at by from we they have not are but his her one all "
         "would there their what so up out if about who get which go me").split()
MARK = ("yeah", "delve")            # a Human text holds the first word, an AI text the second
TINY = ("tiny-ettin", "tiny-deberta", "tiny-lora")
OK = []


def check(name, ok, detail=""):
    OK.append(bool(ok))
    print(f"CHECK {'OK' if ok else 'FAILED'}: {name}: {detail}", flush=True)


def quiet(fn, *args, **kw):
    """The result of a call, its printed lines held back (shown when it fails)."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            return fn(*args, **kw)
    except BaseException:
        if buf.getvalue():
            print(buf.getvalue(), end="", flush=True)
        raise


# ---------------------------------------------------------------- 1. the recipe without a model
def check_method_files() -> None:
    """The files of the three methods: train gets the preset of the method, score is passed as it is, and --model is
    refused (the preset is the file's)."""
    import importlib

    seen = {}
    for name, preset in (("gpttrace", "gpttrace-1b"), ("deberta", "deberta-v3-large"), ("lora_classifier", "lora-falcon-7b")):
        mod = importlib.import_module(name)
        calls = []
        real = FD.main
        FD.main = lambda argv, prog=None, preset=None: calls.append((list(argv), preset)) or 0
        try:
            mod.main(["train", "--train", "t.csv", "--out", "d"])
            mod.main(["score", "--detector", "d", "--texts", "x.csv", "--out", "s.csv"])
            try:
                mod.main(["train", "--model", "deberta-v3-large", "--train", "t.csv", "--out", "d"])
                refused = False
            except SystemExit:
                refused = True
        finally:
            FD.main = real
        seen[name] = (calls, refused)
        ok = (calls[0] == (["train", "--train", "t.csv", "--out", "d"], preset) and calls[1][0][0] == "score"
              and "--model" not in calls[1][0] and refused and preset in FD.PRESETS)
        check(f"method file {name}.py: train fine-tunes the preset {preset}, score passes through, --model refused", ok)
    g = importlib.import_module("gpttrace")
    calls = []
    real = FD.main
    FD.main = lambda argv, prog=None, preset=None: calls.append((list(argv), preset)) or 0
    try:
        g.main(["train", "--size", "150m", "--train", "t.csv", "--out", "d"])
    finally:
        FD.main = real
    check("gpttrace.py --size 150m: the preset gpttrace-150m", calls and calls[0][1] == "gpttrace-150m")


def check_recipe() -> None:
    # the balanced MAGE texts per 1,000-byte tier (half of them AI) before the last check of the data, which removed
    # 272 pairs of texts of the first tier, 38 of them held out: the paper's 293,274 texts and 14,654 hold-out texts
    sizes = (194114, 63880, 20516, 9806, 5502)
    labels = np.concatenate([np.repeat([0, 1], k // 2) for k in sizes])
    n_bytes = np.concatenate([np.full(k, 1000 * tier + 500) for tier, k in enumerate(sizes)])
    held = FD.holdout_mask(labels, n_bytes)
    per_tier = [int(held[n_bytes // 1000 == tier].sum()) for tier in range(5)]
    steps = FD.plan(293274 - 14654, 3)
    check("1. the hold-out rule on the cell sizes of the 293,818 balanced MAGE texts gives its 14,692 hold-out texts "
          "(14,654 after the last check), and the plan of the paper's runs on the 278,620 others", int(held.sum()) == 14692
          and per_tier == [9706, 3194, 1026, 490, 276]
          and steps == {"steps_per_epoch": 4354, "total_steps": 13062, "warmup_steps": 653, "eval_every": 545},
          f"hold-out per tier {per_tier}, plan {steps}")
    digest = hashlib.sha256(FD.epoch_order(278620, 20261120, 0).astype("<i8").tobytes()).hexdigest()[:16]
    check("1. the order of the first epoch of 278,620 training texts is that of the paper's runs", digest ==
          "221c079468aa227b", f"digest {digest} (numpy {np.__version__})")
    # (peak, epochs, kept evaluation, learning rate recorded there): the records of the paper's four runs. The rate of
    # an evaluation is that of the optimizer step just before it.
    recorded = {"gpttrace-150m": (5e-5, 1, 4354, 7.211883082391957e-12),
                "gpttrace-1b": (5e-5, 3, 4905, 3.6866298812554706e-05),
                "deberta-v3-large": (1e-5, 3, 1635, 9.846583992832e-06),
                "lora-falcon-7b": (5e-5, 3, 5995, 3.0421889289957078e-05)}
    gaps = {}
    for name, (peak, epochs, kept, lr) in recorded.items():
        p = FD.plan(278620, epochs)
        gaps[name] = abs(peak * FD.lr_factor(kept - 1, p["total_steps"], p["warmup_steps"]) - lr) / lr
        assert FD.PRESETS[name]["lr"] == peak and FD.PRESETS[name]["epochs"] == epochs
    check("1. the schedule gives the learning rates that the records of the paper's runs give at their kept "
          "evaluations", max(gaps.values()) < 1e-9, ", ".join(f"{k} {v:.1e}" for k, v in gaps.items()))
    lengths = np.random.default_rng(3).integers(1, 3000, 500)
    batches = FD.length_batches(lengths, 16, 4096)
    flat = np.concatenate(batches)
    check("1. micro-batches: every text once, the longest first, at most 16 texts and 4,096 padded tokens (a longer "
          "text alone)", sorted(flat.tolist()) == list(range(500)) and bool(np.all(np.diff(lengths[flat]) <= 0))
          and all(len(b) <= 16 and (len(b) == 1 or len(b) * int(lengths[b].max()) <= 4096) for b in batches)
          and all(len(b) == 1 for b in batches if lengths[b].max() > 2048), f"{len(batches)} batches")
    stopper = FD.EarlyStopping(3)
    best = [stopper.update(x) for x in (0.5, 0.4, 0.45, 0.4, 0.39, 0.41, 0.39, 0.5)]
    y, s = np.array([1, 1, 0, 0]), np.array([2.0, 0.0, 0.0, -1.0])
    check("1. early stopping (a strictly lower loss is a new best, and 3 in a row without one stop) and the measures",
          best == [True, True, False, False, True, False, False, False] and stopper.stop
          and abs(FD.cross_entropy([0.0], [1]) - np.log(2)) < 1e-15 and FD.auroc(y, s) == 0.875
          and FD.accuracy_at_zero(s, y) == 0.75, f"best {best}, AUROC {FD.auroc(y, s)}")


# ---------------------------------------------------------------- 2. the LoRA layer
def check_lora_layer() -> None:
    import torch

    torch.manual_seed(0)
    base = torch.nn.Linear(12, 7).to(torch.float16)
    layer = FD.lora_linear_class()(base, 4, 8.0, 0.0)
    x = torch.randn(3, 5, 12).to(torch.float16)
    with torch.no_grad():
        start = torch.equal(layer(x), base(x))          # B starts at zero: the plain layer
        layer.lora_B.normal_()
        y = layer(x)
        by_hand = base(x).float() + (8.0 / 4) * ((x.float() @ layer.lora_A.T) @ layer.lora_B.T)
    gap = float((y.float() - by_hand).abs().max())
    check("2. the LoRA layer: y = W x + (alpha / r) B A x in float32, rounded once to the float16 of W x, with B "
          "zero at the start and A float32 within the Kaiming bound 1 / sqrt(in)",
          start and y.dtype == torch.float16 and gap <= 2.0 ** -10 * float(by_hand.abs().max()) + 1e-3
          and layer.lora_A.dtype == torch.float32 and float(layer.lora_A.detach().abs().max()) <= 12 ** -0.5,
          f"largest difference {gap:.1e}")


# ---------------------------------------------------------------- the tiny models and texts
def build_models(root: Path) -> dict:
    """A tiny random model of each class and its word-level tokenizer, saved as a plain pre-trained checkpoint."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import (DebertaV2Config, DebertaV2ForMaskedLM, FalconConfig, FalconForCausalLM,
                              ModernBertConfig, ModernBertForMaskedLM, PreTrainedTokenizerFast)

    folders = {}
    for kind in ("modernbert", "deberta", "falcon"):
        folder = root / f"tiny_{kind}"
        specials = ["<|endoftext|>", "[UNK]"] if kind == "falcon" else ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
        vocab = {w: i for i, w in enumerate(specials + WORDS + list(MARK))}
        tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
        tk.pre_tokenizer = pre_tokenizers.Whitespace()
        if kind == "falcon":        # as Falcon-7B: no special token around a text and no padding token
            tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", eos_token="<|endoftext|>")
        else:                       # [CLS] text [SEP], as the tokenizers of the Ettin encoders and DeBERTa-v3
            tk.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]",
                                                              special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
            tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]",
                                          cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
        tok.save_pretrained(str(folder))
        torch.manual_seed(7)
        shape = {"vocab_size": len(vocab), "hidden_size": 32, "num_hidden_layers": 2}
        if kind == "modernbert":
            ModernBertForMaskedLM(ModernBertConfig(
                **shape, intermediate_size=48, num_attention_heads=2, pad_token_id=0, max_position_embeddings=512,
                local_attention=16, cls_token_id=2, sep_token_id=3, bos_token_id=2, eos_token_id=3,
                attention_dropout=0.1, mlp_dropout=0.1, embedding_dropout=0.1)).save_pretrained(str(folder))
        elif kind == "deberta":
            DebertaV2ForMaskedLM(DebertaV2Config(
                **shape, intermediate_size=48, num_attention_heads=2, pad_token_id=0, max_position_embeddings=512,
                relative_attention=True, position_buckets=16, norm_rel_ebd="layer_norm", share_att_key=True,
                pos_att_type=["p2c", "c2p"], position_biased_input=False, type_vocab_size=0)
            ).save_pretrained(str(folder))
        else:
            FalconForCausalLM(FalconConfig(
                **shape, num_attention_heads=4, multi_query=True, parallel_attn=True, bias=False,
                new_decoder_architecture=False, alibi=False, bos_token_id=0, eos_token_id=0)
            ).to(torch.bfloat16).save_pretrained(str(folder))
        folders[kind] = folder
    return folders


def make_table(n: int, seed: int) -> pd.DataFrame:
    """n distinct synthetic texts of 3 to 30 words, the word of the label among them, every second one AI. Two texts
    are hard for a CSV reader (the string NA, and a text with a comma, quotes and a line break)."""
    rng = np.random.default_rng(seed)
    texts = ["NA", 'the, "of" and\nto ' + MARK[1]]
    while len(texts) < n:
        words = [WORDS[i] for i in rng.integers(0, len(WORDS), int(rng.integers(3, 31)))]
        words.insert(int(rng.integers(0, len(words) + 1)), MARK[len(texts) % 2])
        if " ".join(words) not in texts:
            texts.append(" ".join(words))
    return pd.DataFrame({"text_sha256": [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts],
                         "text": texts, "label": [1 if MARK[1] in t.split() else 0 for t in texts]})


def add_presets(folders: dict) -> None:
    """Tiny presets: the recipe of the paper's presets with a small batch, 2 evaluations per epoch, no early stopping,
    a 20% hold-out drawn by the rule, and a token limit of 24 that cuts the longer texts."""
    common = {"max_tokens": 24, "epochs": 3, "batch": 16, "evals_per_epoch": 2, "patience": 99, "holdout": 0.2,
              "micro_texts": 5, "micro_tokens": 80, "score_texts": 16, "score_tokens": 256, "revision": None}
    FD.PRESETS["tiny-ettin"] = dict(FD.PRESETS["gpttrace-1b"], **dict(common, base=str(folders["modernbert"]),
                                                                       lr=3e-3, grad_checkpointing=False))
    FD.PRESETS["tiny-deberta"] = dict(FD.PRESETS["deberta-v3-large"], **dict(common, base=str(folders["deberta"]),
                                                                             lr=3e-3, grad_checkpointing=True))
    FD.PRESETS["tiny-lora"] = dict(FD.PRESETS["lora-falcon-7b"], **dict(common, base=str(folders["falcon"]), lr=1e-2,
                                                                         lora=dict(FD.LORA, r=4, alpha=8.0)))


def new_detector(preset: str):
    cfg = {**FD.RECIPE, **FD.PRESETS[preset]}
    tok = FD.load_tokenizer(cfg["base"], cfg["kind"])
    model, _ = FD.load_base(cfg, cfg["base"], None, cfg["seed"], cfg.get("base_dtype"), tok.pad_token_id)
    return FD.Detector(model, tok, cfg["kind"], cfg["max_tokens"], "cpu", "off", cfg.get("base_dtype"),
                       cfg["micro_texts"], cfg["micro_tokens"], cfg["score_texts"], cfg["score_tokens"]), cfg


def batch_loss(det, tokens, labels, rows) -> float:
    """The mean cross-entropy of the texts ``rows`` without dropout."""
    import torch

    det.model.eval()
    with torch.no_grad():
        ids, mask = det._batch(tokens, rows)
        z = det.logits(ids, mask).float()
        return float(torch.nn.functional.cross_entropy(z, torch.from_numpy(labels[rows])))


# ---------------------------------------------------------------- 3. one optimizer step
def check_one_step(table: pd.DataFrame) -> None:
    import torch

    labels, rows = table["label"].to_numpy(np.int64), np.arange(16)
    for preset in TINY:
        det, cfg = new_detector(preset)
        det.make_optimizer(1e-4, 0.01, (0.9, 0.999), 1e-8)      # a fixed rate: the warm-up of the recipe starts at 0
        tokens, _ = det.tokens(table["text"].tolist())
        before = {n: p.detach().clone() for n, p in det.model.named_parameters()}
        loss0 = batch_loss(det, tokens, labels, rows)
        det.train_step(tokens, labels, rows)
        loss1 = batch_loss(det, tokens, labels, rows)
        changed = {n for n, p in det.model.named_parameters() if not torch.equal(p.detach(), before[n])}
        dtypes = {str(p.dtype).replace("torch.", "") for p in det.model.parameters()}
        if cfg["kind"] == "encoder":
            check(f"3. {preset}: every weight float32 and trained, no autocast, no gradient scaler. One step lowers "
                  "the loss of its batch", dtypes == {"float32"} and det.scaler is None and det.precision == "float32"
                  and all(p.requires_grad for p in det.model.parameters()) and len(changed) > 0 and loss1 < loss0,
                  f"loss {loss0:.6f} -> {loss1:.6f}, {len(changed)} of {len(before)} weight tensors changed")
            continue
        trained = {n for n, p in det.model.named_parameters() if p.requires_grad}
        frozen = [p for n, p in det.model.named_parameters() if n not in trained]
        check(f"3. {preset}: one step changes the adapters and the head only, the base (frozen in float16) stays bit "
              "for bit, the adapters and the head are float32, and there is a gradient scaler",
              changed <= trained and "score.weight" in changed and any(n.endswith("lora_B") for n in changed)
              and trained == {n for n in before if FD.is_trainable_name(n)}
              and all(p.dtype == torch.float16 for p in frozen)
              and all(p.dtype == torch.float32 for n, p in det.model.named_parameters() if n in trained)
              and det.scaler is not None and len(trained) == 2 * 4 * 2 + 1,
              f"{len(changed)} of {len(trained)} trained tensors changed, {len(frozen)} frozen tensors unchanged, "
              f"loss {loss0:.4f} -> {loss1:.4f}")
    # the options that are not the paper's setting: fp16 autocast for an encoder, a bfloat16 base for LoRA
    det, _ = new_detector("tiny-ettin")
    tokens, _ = det.tokens(table["text"].tolist())
    s32 = det.scores(tokens)
    det.amp = "fp16"
    det.make_optimizer(1e-4, 0.01, (0.9, 0.999), 1e-8)
    gap = float(np.abs(det.scores(tokens) - s32).max())
    step = det.train_step(tokens, labels, rows)
    FD.PRESETS["tiny-lora-bf16"] = dict(FD.PRESETS["tiny-lora"], base_dtype="bf16")
    lora, _ = new_detector("tiny-lora-bf16")
    lora.make_optimizer(1e-4, 0.01, (0.9, 0.999), 1e-8)
    before = {n: p.detach().clone() for n, p in lora.model.named_parameters()}
    lora.train_step(lora.tokens(table["text"].tolist())[0], labels, rows)
    changed = {n for n, p in lora.model.named_parameters() if not torch.equal(p.detach(), before[n])}
    base_dtypes = {p.dtype for n, p in lora.model.named_parameters() if not FD.is_trainable_name(n)}
    check("3. the other precisions: fp16 autocast of an encoder (a gradient scaler, scores near float32) and a "
          "bfloat16 base of the LoRA classifier (no gradient scaler, the base unchanged)",
          det.scaler is not None and np.isfinite(step) and gap < 1e-2 and lora.scaler is None
          and base_dtypes == {torch.bfloat16} and changed and all(FD.is_trainable_name(n) for n in changed),
          f"fp16 autocast: largest score difference {gap:.1e}. LoRA classifier with {lora.precision}")


# ---------------------------------------------------------------- 4. train
def safetensors_dtypes(path: Path) -> tuple:
    from safetensors import safe_open

    with safe_open(str(path), "pt") as f:
        keys = list(f.keys())
        return keys, {str(f.get_tensor(k).dtype).replace("torch.", "") for k in keys}


def check_train(root: Path, table: pd.DataFrame) -> dict:
    """The three tiny trainings (the encoders by the command line). Returns their folders."""
    with_role = table.copy()
    held = FD.holdout_mask(table["label"], [len(t.encode("utf-8")) for t in table["text"]], 0.2)
    with_role["role"] = np.where(held, "validation", "train")
    with_role.to_csv(root / "train_role.csv", index=False)
    table.to_csv(root / "train_no_role.csv", index=False)       # the hold-out is drawn by the rule
    given, real = [], FD.Detector.train_step

    def spy(self, tokens, labels, rows, clip=FD.RECIPE["clip"]):
        given.append(np.asarray(rows).copy())
        return real(self, tokens, labels, rows, clip)

    folders = {}
    FD.Detector.train_step = spy
    try:
        for preset, csv in (("tiny-ettin", "train_role.csv"), ("tiny-deberta", "train_no_role.csv"),
                            ("tiny-lora", "train_role.csv")):
            given.clear()
            out = folders[preset] = root / preset
            t0 = time.time()
            if preset == "tiny-lora":
                quiet(FD.train_detector, preset, root / csv, out, device="cpu")
                code = 0
            else:
                code = quiet(FD.main, ["train", "--model", preset, "--train", str(root / csv), "--out", str(out),
                                       "--device", "cpu"])
            rec = json.loads((out / FD.RECORD).read_text(encoding="utf-8"))
            files = sorted(p.name for p in out.iterdir())
            kind = rec["kind"]
            weights = out / ("model.safetensors" if kind == "encoder" else FD.ADAPTERS)
            keys, dtypes = safetensors_dtypes(weights)
            want = ({"config.json", "model.safetensors", "detector.json"} if kind == "encoder"
                    else {FD.ADAPTERS, "detector.json"})
            check(f"4. {preset}: train writes the model files and detector.json, every weight in float32"
                  + ("" if kind == "encoder" else " (the adapters and the head only)") + ", and no checkpoint is left",
                  code == 0 and want <= set(files) and "tokenizer.json" in files and FD.CHECKPOINT not in files
                  and dtypes == {"float32"} and (kind == "encoder" or all(FD.is_trainable_name(k) for k in keys))
                  and rec["precision"] == ("float32" if kind == "encoder" else "base frozen in float16, LoRA "
                                           "adapters and head in float32, gradient scaler"),
                  f"{len(keys)} tensors, {time.time() - t0:.1f} s, precision: {rec['precision']}")
            mask = FD.read_training_file(root / csv, share=0.2)["held"]
            spe = rec["plan"]["steps_per_epoch"]
            epochs = [np.concatenate(given[e * spe:(e + 1) * spe]) for e in range(len(given) // spe)]
            train_rows = set(np.flatnonzero(~mask).tolist())
            check(f"4. {preset}: no hold-out text is given to the optimizer, and every training text exactly once per "
                  f"epoch ({rec['holdout_rule'].split(':')[0].split(' (')[0]})",
                  len(given) == rec["steps_run"] == 3 * spe and not any(mask[g].any() for g in given)
                  and all(sorted(e.tolist()) == sorted(train_rows) for e in epochs) and rec["n_holdout"] == mask.sum(),
                  f"{len(given)} steps, {rec['n_train']} training and {rec['n_holdout']} hold-out texts")
            hold, scores = table[mask], root / f"{preset}_holdout_scores.csv"
            if csv == "train_role.csv":         # the hold-out rows of the training file, by the option --role
                quiet(FD.main, ["score", "--detector", str(out), "--texts", str(root / csv), "--out", str(scores),
                                "--device", "cpu", "--role", "validation"])
            else:
                hold[["text_sha256", "text"]].to_csv(root / f"{preset}_holdout.csv", index=False)
                quiet(FD.score_file, out, root / f"{preset}_holdout.csv", scores, "cpu")
            got = pd.read_csv(scores).merge(hold, on="text_sha256")
            loss = FD.cross_entropy(got["score"], got["label"])
            curve = [round(h["val_loss"], 3) for h in rec["history"]]
            check(f"4. {preset}: the kept weights are those of the best evaluation (score on the hold-out texts gives "
                  "its validation loss and accuracy)", abs(loss - rec["best"]["val_loss"]) < 1e-5
                  and len(got) == len(hold) == len(pd.read_csv(scores))
                  and FD.accuracy_at_zero(got["score"], got["label"]) == rec["best"]["val_accuracy"]
                  and rec["best"]["val_loss"] == min(h["val_loss"] for h in rec["history"])
                  and rec["best"]["val_loss"] < curve[0],
                  f"validation loss {loss:.6f} against {rec['best']['val_loss']:.6f} at step {rec['best']['step']}, "
                  f"curve {curve}, accuracy at 0 {100 * rec['best']['val_accuracy']:.1f}%")
    finally:
        FD.Detector.train_step = real
    cfg = {**FD.RECIPE, **FD.PRESETS["tiny-ettin"]}
    try:
        FD.load_base(cfg, str(folders["tiny-ettin"]))
        refused = False
    except ValueError:
        refused = True
    check("4. a base model that holds a trained classification head is refused", refused, "")
    return folders


# ---------------------------------------------------------------- 5. score
def check_score(root: Path, table: pd.DataFrame, folders: dict) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    texts = table[["text_sha256", "text"]]
    texts.to_csv(root / "texts.csv", index=False)
    pick = [1, 2, 3] + [i for i, t in enumerate(table["text"]) if len(t.split()) > 23][:3]    # cut texts too
    for preset, out in folders.items():
        quiet(FD.score_file, out, root / "texts.csv", root / f"{preset}_scores.csv", "cpu")
        stored = pd.read_csv(root / f"{preset}_scores.csv").set_index("text_sha256")["score"]
        gaps = []
        if preset != "tiny-lora":
            model = AutoModelForSequenceClassification.from_pretrained(str(out)).eval()
            tok = AutoTokenizer.from_pretrained(str(out))
            for i in pick:
                ids = tok(table["text"][i], truncation=True, max_length=24)["input_ids"]
                with torch.no_grad():
                    z = model(input_ids=torch.tensor([ids])).logits[0]
                gaps.append(abs(float(z[1] - z[0]) - stored[table["text_sha256"][i]]))
        else:
            det = quiet(FD.Detector.load, out, "cpu")
            det.model.eval()
            for i in pick:
                ids = det.tokenizer(table["text"][i])["input_ids"][:24]
                with torch.no_grad():
                    h = det.model.transformer(input_ids=torch.tensor([ids])).last_hidden_state[0, -1].float()
                    z = det.model.score.weight.float() @ h
                gaps.append(abs(float(z[1] - z[0]) - stored[table["text_sha256"][i]]))
        lora = preset == "tiny-lora"
        check(f"5. {preset}: the score is logit(AI) - logit(Human) of the model, computed by hand one text at a time "
              "without padding" + (" (the hidden state of the last token through the head, within 1e-3 since the base "
                                   "computes in float16)" if lora else " (float32, within 1e-5)"),
              max(gaps) < (1e-3 if lora else 1e-5) and len(stored) == len(table),
              f"largest difference {max(gaps):.1e} on {len(gaps)} texts, {len(stored)} rows")
    out, once, twice = folders["tiny-ettin"], root / "scores_once.csv", root / "scores_twice.csv"
    quiet(FD.score_file, out, root / "texts.csv", once, "cpu")
    texts.iloc[:90].to_csv(root / "texts_first.csv", index=False)
    quiet(FD.score_file, out, root / "texts_first.csv", twice, "cpu", chunk=7)
    with open(twice, "ab") as fh:
        fh.write(b"0123abcd,0.12")                                  # the last line of a killed run
    pd.concat([texts, texts.iloc[:5]]).to_csv(root / "texts_dup.csv", index=False)      # 5 texts twice
    n, before = quiet(FD.score_file, out, root / "texts_dup.csv", twice, "cpu", chunk=7)
    again = quiet(FD.score_file, out, root / "texts_dup.csv", twice, "cpu")
    a, b = pd.read_csv(once), pd.read_csv(twice)
    m = a.merge(b, on="text_sha256")
    gap = float((m["score_x"] - m["score_y"]).abs().max())
    check("5. score started again after a killed run: the cut last line is removed, the texts written are skipped, "
          "every text has one row, in the order of the input, and a third run adds nothing",
          before == 90 and n == len(table) - 90 and again[0] == 0 and len(b) == len(table) == b["text_sha256"].nunique()
          and list(b["text_sha256"]) == list(table["text_sha256"]) and len(m) == len(table) and gap < 1e-5,
          f"{before} rows, then {n} added, largest difference from one run {gap:.1e}")


# ---------------------------------------------------------------- 6. a training stopped and started again
def check_resume(root: Path, folders: dict) -> None:
    """The runs of section 4 (on train_role.csv) against the same trainings stopped after 13 steps and started again."""
    from safetensors.torch import load_file

    keys = ("step", "lr", "train_loss", "train_texts", "val_loss", "val_accuracy", "val_auroc", "best")
    csv = root / "train_role.csv"
    for preset in ("tiny-ettin", "tiny-lora"):
        once, twice = folders[preset], root / f"{preset}_resumed"
        a = json.loads((once / FD.RECORD).read_text(encoding="utf-8"))
        if preset == "tiny-ettin":
            code = quiet(FD.main, ["train", "--model", preset, "--train", str(csv), "--out", str(twice), "--device",
                                   "cpu", "--stop-after-steps", "13"])
        else:
            code = FD.EXIT_STOPPED if quiet(FD.train_detector, preset, csv, twice, device="cpu",
                                            stop_after_steps=13).get("stopped") else 0
        ckpt = FD._torch().load(str(twice / FD.CHECKPOINT), map_location="cpu", weights_only=True)
        stopped = code == FD.EXIT_STOPPED and not (twice / FD.RECORD).is_file() and ckpt["step"] in (5, 10)
        b = quiet(FD.train_detector, preset, csv, twice, device="cpu")
        c = quiet(FD.train_detector, preset, csv, twice, device="cpu")
        other = True
        if preset == "tiny-ettin":
            try:
                quiet(FD.train_detector, "tiny-deberta", csv, twice, device="cpu")
                other = False
            except ValueError:
                pass
        same = [tuple(h[k] for k in keys) for h in a["history"]] == [tuple(h[k] for k in keys) for h in b["history"]]
        name = "model.safetensors" if b["kind"] == "encoder" else FD.ADAPTERS
        wa, wb = load_file(str(once / name)), load_file(str(twice / name))
        equal = set(wa) == set(wb) and all(bool((wa[k] == wb[k]).all()) for k in wa)
        scaler = ", with the state of the gradient scaler" if b["kind"] == "lora" else ""
        check(f"6. {preset}: train stopped after 13 steps (exit code 3, the checkpoint of the best evaluation so far "
              f"kept{scaler}) and started again gives the evaluations and the weights of one uninterrupted run, bit "
              "for bit. A third start finds the training done" + (", and another preset into its folder is refused"
                                                                  if preset == "tiny-ettin" else ""),
              stopped and same and equal and c["settings_digest"] == b["settings_digest"] and other
              and not (twice / FD.CHECKPOINT).is_file() and (b["kind"] == "encoder" or ckpt["scaler"] is not None),
              f"checkpoint at step {ckpt['step']}, {len(b['history'])} evaluations, kept step {b['best']['step']}, "
              f"{len(wa)} weight tensors equal")


def main() -> int:
    t0 = time.time()
    root = Path(tempfile.mkdtemp(prefix="test_finetuned_"))
    try:
        check_recipe()
        check_method_files()
        import torch
        import transformers

        transformers.logging.set_verbosity_error()
        transformers.utils.logging.disable_progress_bar()
        print(f"(torch {torch.__version__}, transformers {transformers.__version__}, imported after "
              f"{time.time() - t0:.0f} s)", flush=True)
        check_lora_layer()
        folders = quiet(build_models, root)
        add_presets(folders)
        table = make_table(200, 11)
        check_one_step(table)
        trained = check_train(root, table)
        check_score(root, table, trained)
        check_resume(root, trained)
    except Exception:
        traceback.print_exc()
        OK.append(False)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"checks passed: {sum(OK)} of {len(OK)} ({time.time() - t0:.0f} s)", flush=True)
    return 0 if OK and all(OK) else 1


if __name__ == "__main__":
    sys.exit(main())

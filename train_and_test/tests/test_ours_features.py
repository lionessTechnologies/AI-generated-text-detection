"""Checks of methods/ours_features.py against methods/ours_features_reference.py, on the processor, without a
download: two tiny causal models with random weights are built from the tokenizer given on the command line, one with
the arrangement of Qwen and most causal models (LlamaForCausalLM: the output embeddings on the last hidden states) and
one with that of the Ettin decoders (ModernBertDecoderForCausalLM: lm_head first). With --model, a real model (for
example the Ettin-150M of the paper, from the local cache) is checked as well.

    python tests/test_ours_features.py TOKENIZER [--model MODEL]

TOKENIZER: the folder or the Hub name of a tokenizer that has an end-of-sequence token (for example
jhu-clsp/ettin-decoder-150m, read from the local cache). Checked, on a few made-up sentences:
  1. The head that the fast class finds: the output embeddings for the Llama model, the output embeddings after
     lm_head for the Ettin model.
  2. Mode "exact" gives the values of the reference bit for bit (every column, every sentence), and the reference on
     the Ettin model needs the head of the fast class (its own arrangement does not give the logits).
  3. The values obey their definitions: a* on the grid of penalties, T* in [0.5, 2], H(a*) <= H(1), H_adj <= H(a*).
  4. The string of a special token inside a text is plain text, and a text without tokens has no values.
  5. The command line: --self-check passes, the values written are those of the class, and a second run adds nothing.
"""
import argparse
import csv
import math
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # never download
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "methods"))

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import ours_features as F  # noqa: E402
import ours_features_reference as R  # noqa: E402

SENTENCES = ["The river rose after three days of rain, and the bridge was closed again.",
             "A model that predicts the next word well gives a text a short code. A repeated phrase, a repeated "
             "phrase.",
             "Numbers such as 3.14159 and 2,718 appear in tables, in footnotes and in the text itself.",
             "Short."]
FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def tiny_models(tok):
    from transformers import LlamaConfig, LlamaForCausalLM, ModernBertDecoderConfig, ModernBertDecoderForCausalLM

    vocab = len(tok)
    torch.manual_seed(0)
    llama = LlamaForCausalLM(LlamaConfig(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512,
                                         tie_word_embeddings=False)).float().eval()
    torch.manual_seed(1)
    ettin = ModernBertDecoderForCausalLM(ModernBertDecoderConfig(
        vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=512, pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id)).float().eval()
    return {"Llama (tiny, random)": (llama, "output embeddings"),
            "ModernBertDecoder (tiny, random)": (ettin, "output embeddings after lm_head")}


def check_model(label, tok, model, want_head=None):
    feat = F.OursFeatures.from_loaded(tok, model, mode="exact")
    if want_head is not None:
        check(f"{label}: the head found is '{want_head}'", feat.head_name == want_head, feat.head_name)
    s = R.compare(feat, SENTENCES, "exact")
    n_diff = sum(s["not_bit_identical"].values())
    check(f"{label}: mode exact = the reference bit for bit ({len(SENTENCES)} sentences)",
          s["passed"] and n_diff == 0 and s["texts_without_values"] == 0,
          f"values not bit-identical {n_diff}, reference adapted {s['reference_adapted']}, {s['reasons'] or 'passed'}")
    ok = True
    for text in SENTENCES:
        v = feat.features(text)
        ok &= (round(v["alpha_best"], 2) in F.ALPHAS and 0.5 <= v["temperature_star"] <= 2.0
               and v["entropy_bits"] <= v["entropy_bits_alpha1"] + 1e-9 and v["h_adj_bits"] <= v["entropy_bits"] + 1e-9
               and v["n_bytes"] == len(text.encode("utf-8")) and v["n_tokens"] > 0)
    check(f"{label}: the values obey their definitions", ok)
    return feat, s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tokenizer")
    ap.add_argument("--model", default="", help="also check this model (a folder or a cached Hub name)")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    if tok.eos_token_id is None:
        print("the tokenizer has no end-of-sequence token")
        return 2

    for label, (model, head) in tiny_models(tok).items():
        feat, s = check_model(label, tok, model, head)
        if label.startswith("ModernBert"):
            check("ModernBertDecoder: the reference needs the head of the fast class", s["reference_adapted"])
            own = R.ReferenceFeatures.from_loaded(tok, model)
            try:
                own.features(SENTENCES[0])
                worked = True
            except Exception:  # noqa: BLE001
                worked = False
            check("ModernBertDecoder: the reference's own arrangement does not run (get_decoder() is the output layer)",
                  not worked)
            # 4. the string of a special token inside a text is plain text, and a text whose tokens would hold the
            #    end-of-sequence id has no values
            plain = "text" + tok.eos_token + "more"
            ids = feat.token_ids(plain)
            check("the string of the end-of-sequence token inside a text is plain text",
                  ids is not None and feat.eos not in ids and math.isfinite(feat.features(plain)["h_adj_bits"]))
            real_token_ids = feat.token_ids
            feat.token_ids = lambda text: None if tok.eos_token in text else real_token_ids(text)
            bad = feat.features(plain)
            feat.token_ids = real_token_ids
            check("a text without tokens that give it back has no values (n_tokens 0, nan)",
                  bad["n_tokens"] == 0 and math.isnan(bad["h_adj_bits"]) and bad["n_bytes"] == len(plain.encode()))
            # 5. the command line, on this model saved to a temporary folder
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                model.save_pretrained(tmp / "model")
                tok.save_pretrained(tmp / "model")
                with open(tmp / "texts.csv", "w", encoding="utf-8", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["text_sha256", "text"])
                    for i, t in enumerate(SENTENCES):
                        w.writerow([f"{i:064x}", t])
                out = tmp / "values.csv"
                code = F.main(["--texts", str(tmp / "texts.csv"), "--out", str(out), "--model", str(tmp / "model"),
                               "--device", "cpu", "--self-check", "3"])
                rows = list(csv.DictReader(open(out, encoding="utf-8")))
                same = all(float(r["h_adj_bits"]) == feat.features(t)["h_adj_bits"]
                           and float(r["temperature_star"]) == feat.features(t)["temperature_star"]
                           for r, t in zip(rows, SENTENCES))
                check("command line: --self-check passes and the rows are the values of the class",
                      code == 0 and len(rows) == len(SENTENCES) and same, f"exit {code}, {len(rows)} rows")
                code2 = F.main(["--texts", str(tmp / "texts.csv"), "--out", str(out), "--model", str(tmp / "model"),
                                "--device", "cpu"])
                check("command line: a second run adds no row", code2 == 0
                      and len(list(csv.DictReader(open(out, encoding="utf-8")))) == len(SENTENCES))
    if args.model:
        from transformers import AutoModelForCausalLM

        real = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
        real_tok = AutoTokenizer.from_pretrained(args.model)
        feat, s = check_model(f"{args.model}", real_tok, real)
        print(f"     head: {feat.head_name}, reference adapted: {s['reference_adapted']}")
    print("all checks passed" if not FAILED else f"FAILED: {FAILED}")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())

"""Checks of methods/binoculars_released.py on a small language model (the same model as observer and performer, on
the CPU in float32; public sentences written here):
  1. the score of a text does not depend on the batch it is scored in (padding to the longest text of the batch);
  2. the score equals a plain per-text computation written apart from the batch code (ppl over L - 1 positions,
     x_ppl over all L positions);
  3. a text longer than the limit is cut to its first max_tokens tokens;
  4. the command line writes one row per text and a second run goes on after the rows already written.

    python tests/test_binoculars_released.py <folder of a small causal language model>
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "methods"))
import binoculars_released as B  # noqa: E402

MODEL = sys.argv[1]
OK = []


def check(name, ok, detail):
    OK.append(bool(ok))
    print(f"CHECK {'OK' if ok else 'FAILED'}: {name}: {detail}", flush=True)


TEXTS = ["The quick brown fox jumps over the lazy dog.",
         "In 1905 a patent clerk published four papers that changed physics: on the photoelectric effect, on Brownian "
         "motion, on special relativity and on the equivalence of mass and energy.",
         "Rain.",
         "To be, or not to be, that is the question: whether 'tis nobler in the mind to suffer the slings and arrows of "
         "outrageous fortune, or to take arms against a sea of troubles and by opposing end them.",
         "A list: one, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve."]
det = B.BinocularsReleased(MODEL, MODEL, "fp32", max_tokens=64)
s_batch, p_batch, x_batch, n_batch = det.score(TEXTS)
alone = [det.score([t]) for t in TEXTS]
gap = max(abs(float(a[0][0]) - float(s)) for a, s in zip(alone, s_batch))
check("the score of a text is the same alone and inside a padded batch",
      gap < 2e-4 and all(int(a[3][0]) == int(n) for a, n in zip(alone, n_batch)),
      f"largest difference {gap:.2e}; tokens {list(map(int, n_batch))}")

worst = worst_x = 0.0
for t, s, p, x in zip(TEXTS, s_batch, p_batch, x_batch):
    ids = det.tokenizer(t, return_tensors="pt", truncation=True, max_length=64, return_token_type_ids=False)["input_ids"]
    with torch.inference_mode():
        logits = det.observer(input_ids=ids).logits[0]
    logq = torch.log_softmax(logits, dim=-1)
    ppl = float(-logq[:-1].gather(1, ids[0, 1:, None]).mean())                # L - 1 positions
    x_ppl = float(-(torch.softmax(logits, dim=-1) * logq).sum(-1).mean())      # all L positions
    worst = max(worst, abs(ppl - float(p)), abs(ppl / x_ppl - float(s)))
    worst_x = max(worst_x, abs(x_ppl - float(x)))
# (x_ppl is equal to the last digits; ppl differs by the float32 rounding of a sum over the vocabulary taken in another
# order, far below the steps of the bfloat16 numbers that the released setting computes with)
check("the batch code equals a plain per-text computation", worst < 1e-3 and worst_x < 1e-5,
      f"largest difference of ppl and of the score {worst:.2e}, of x_ppl {worst_x:.2e}")

long_text = " ".join(["The committee met on Tuesday and decided nothing of note."] * 40)
ids = det.tokenizer(long_text, return_token_type_ids=False)["input_ids"]
head = det.tokenizer.decode(ids[:64])
s_long, _, _, n_long = det.score([long_text])
s_head, _, _, n_head = det.score([head])
check("a long text is scored on its first max_tokens tokens",
      len(ids) > 64 and int(n_long[0]) == 64 and int(n_head[0]) == 64 and abs(float(s_long[0]) - float(s_head[0])) < 1e-5,
      f"{len(ids)} tokens in the text, {int(n_long[0])} scored; difference from the score of its head "
      f"{abs(float(s_long[0]) - float(s_head[0])):.1e}")
del det

with tempfile.TemporaryDirectory() as tmp:
    texts_csv, out_csv = Path(tmp) / "texts.csv", Path(tmp) / "scores.csv"
    pd.DataFrame({"text_sha256": [f"{i:064x}" for i in range(len(TEXTS))], "text": TEXTS}).to_csv(texts_csv, index=False)
    cmd = [sys.executable, "-B", str(HERE.parent / "methods" / "binoculars_released.py"), "--texts", str(texts_csv),
           "--out", str(out_csv), "--observer", MODEL, "--performer", MODEL, "--dtype", "fp32", "--max-tokens", "64",
           "--batch", "2"]
    r1 = subprocess.run(cmd + ["--limit", "3"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    first = pd.read_csv(out_csv) if out_csv.is_file() else pd.DataFrame()
    r2 = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    table = pd.read_csv(out_csv, dtype={"text_sha256": str}) if out_csv.is_file() else pd.DataFrame()
    ok = r1.returncode == 0 and r2.returncode == 0 and len(first) == 3 and len(table) == len(TEXTS)
    gap = float("nan")
    if ok:
        table = table.set_index("text_sha256").loc[[f"{i:064x}" for i in range(len(TEXTS))]]
        gap = float(np.max(np.abs(table["score"].to_numpy() - np.asarray(s_batch, dtype=float))))
        ok = table.index.is_unique and gap < 2e-4 and list(table.columns) == B.COLUMNS[1:]
    check("the command line: one row per text, a second run adds only the missing rows", ok,
          f"{len(first)} rows after the first run with --limit 3, {len(table)} after the second; largest difference "
          f"from the scores above {gap:.1e}; {(r1.stderr or r2.stderr)[-200:] if not ok else ''}")

print(f"checks passed: {sum(OK)} of {len(OK)}")
sys.exit(0 if all(OK) else 1)

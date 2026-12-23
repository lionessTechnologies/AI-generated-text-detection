"""Checks of prepare_data.py on synthetic texts (made-up words, no download, seconds on a CPU):
  1. The canonical form and the digest.
  2. Loading: the six loaders on small raw files in the formats of the six datasets.
  3. Step 2: the cut of a continuation text (cut_text, cut_opening), the ten-word check, the last check
     (short_pieces) and the Human texts that leave with its AI texts (pair_partners).
  4. The length filter, the deduplication, the random draw, the balancing and the matching by length, the hold-out.
  5. A whole run of the command line: the three files, the texts and their digests, balanced windows, the training set
     and test set (a) matched by length, the dropped texts absent, the cut texts written cut, --order with roles.

    python tests/test_prepare_data.py
"""
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import prepare_data as P  # noqa: E402

OK = []
R = random.Random(20261220)
E_ACUTE, COMBINING_ACUTE = chr(0xE9), chr(0x301)


def check(name, ok, detail=""):
    OK.append(bool(ok))
    print(f"CHECK {'OK' if ok else 'FAILED'}: {name}: {detail}", flush=True)


def word():
    return "".join(R.choice("bcdfghjklmnpqrstvwxz") + R.choice("aeiou") for _ in range(R.randint(2, 4)))


def words(n):
    return " ".join(word() for _ in range(n))


def prose(n_bytes):
    """Made-up sentences of about n_bytes bytes (at least one sentence)."""
    s = words(R.randint(4, 12)) + "."
    while len(s) < n_bytes - 40:
        s += " " + words(R.randint(4, 12)).capitalize() + R.choice([".", "!", "?"])
    return s


# ------------------------------------------------------------------------------------- 1. canonical form, digest
a = "Caf" + E_ACUTE + "  au\tlait\n\n bien "
b = " Cafe" + COMBINING_ACUTE + " au lait bien"
check("canonical form (NFC, runs of white space, both ends) and digest (SHA-256 of the canonical form)",
      P.canonical(a) == P.canonical(b) == "Caf" + E_ACUTE + " au lait bien"
      and P.digest(a) == hashlib.sha256(P.canonical(a).encode("utf-8")).hexdigest() != P.digest("Cafe au lait"))

# ------------------------------------------------------------------------------------- 3. step 2, piece by piece
s = "aa bb cc. dd ee! ff \u201cgg.\u201d hh\nii jj kk"
check("cut_text: the cut after the sentence that holds the last word of the opening (. ! ? and closing quotes, or a "
      "line break), or None when nothing follows",
      s[P.cut_text(s, 1):].startswith("dd") and s[P.cut_text(s, 3):].startswith("dd")
      and s[P.cut_text(s, 4):].startswith("ff") and s[P.cut_text(s, 6):].startswith("hh")
      and s[P.cut_text(s, 8):].startswith("ii") and P.cut_text(s, 9) is None and P.cut_text(s, 11) is None)

human = [words(40) + " end. " + prose(300) for _ in range(6)]
humans = {}
for h in human:
    humans.setdefault(P.opening_key(h), []).append(P.canonical(h))
hw = human[0].split()
cont = " ".join(hw[:30]) + " " + words(3) + ". Model goes on. And on."
short = " ".join(hw[:30]) + " " + words(3) + "."
longer = " ".join(hw[:36]) + " " + words(2) + ". Model goes on."
again = " ".join(hw[:30]) + " zz. " + " ".join(hw[:20]) + " yy. Model rest one. Model rest two."
# a word of the opening split in two, and a sentence end after its 29th word: only the alignment with the source
# moves the opening past its 30th word
split_word = (" ".join(hw[:20] + [hw[20][:2], hw[20][2:]] + hw[21:28] + [hw[28] + "."] + [hw[29]]) + " " + words(2)
              + ". Model goes on.")
cut = lambda t: None if P.cut_opening(t, humans) is None else t[P.cut_opening(t, humans):]  # noqa: E731
check("cut_opening: the first 30 words and the rest of their sentence cut, a longer shared prefix cut whole, a "
      "repeated opening cut again, a word of the opening split in two (aligned), and None when nothing is left",
      cut(cont) == "Model goes on. And on." and cut(short) is None and cut(longer) == "Model goes on."
      and cut(again) == "Model rest one. Model rest two." and cut(split_word) == "Model goes on.",
      f"{cut(cont)!r} {cut(longer)!r} {cut(again)!r}")

h_runs = np.unique(P.run_hashes([P.word_hashes(P.word_tokens(h)) for h in human], [P.domain_salt("cmv")] * 6)[0])
probe = [words(5) + " " + " ".join(hw[40:51]) + " " + words(5), words(5) + " " + " ".join(hw[41:50]) + " " + words(5),
         words(5) + " " + " ".join(hw[40:51]) + " " + words(5)]
hits = P.ten_word_hits([P.word_hashes(P.word_tokens(t)) for t in probe],
                       [P.domain_salt(d) for d in ("cmv", "cmv", "eli5")], h_runs)
check("ten-word check: a run of ten words of a Human text of the same domain is found, but nine words, or another "
      "domain, are not", hits.tolist() == [0], str(hits.tolist()))

h_toks = [P.word_tokens(h) for h in human]
cands = [(0, "cmv", h_toks[1][7:13]), (1, "eli5", h_toks[1][7:13]), (2, "eli5", h_toks[2][:7]),
         (3, "cmv", h_toks[3][3:7]), (4, "cmv", h_toks[3][:10]), (5, "cmv", h_toks[4][2:12]),
         (6, "cmv", h_toks[5][:11]), (7, "cmv", P.word_tokens(words(6)))]
found = P.short_pieces(cands, [P.canonical(h) for h in human], ["cmv"] * 6)
check("last check: 5 to 9 words found in a Human text of the same domain, or 5 to 11 words opening a Human text of "
      "any domain, but not 4 words, not a run of 10 words inside a text and not other words", found == {0, 2, 4, 6},
      str(sorted(found)))

pp = pd.DataFrame({"label": [1, 1, 1, 0, 0, 0, 0, 0, 0], "n_bytes": [500, 500, 1500, 500, 500, 520, 1100, 1900, 1200],
                   "in_training_set": [1, 1, 0, 1, 1, 0, 0, 0, 1],
                   "role": ["train", "validation", "train", "validation", "train", "train", "validation", "train",
                            "train"],
                   "text_sha256": ["a1", "a2", "a3", "f1", "e1", "ff", "f9", "f2", "fa"]})
left = P.pair_partners(pp, pp["label"] == 1)
check("pair_partners: in the training set a Human text of the same length, outside it one of the same window, in "
      "both cases the same role first, then the largest digest", np.flatnonzero(left).tolist() == [3, 4, 7],
      str(np.flatnonzero(left)))

# ---------------------------------------------------------------------- 4. filter, dedup, draw, balance, match
f = pd.DataFrame({"n_bytes": [P.n_bytes("a" * 4999), P.n_bytes("a" * 5000), P.n_bytes(E_ACUTE * 2500)]})
check("length filter: 4,999 bytes kept, 5,000 removed (UTF-8 bytes)",
      P.length_filter(f).tolist() == [True, False, False])
d = pd.DataFrame({"dataset": ["mage", "hc3", "gpt_wiki_intro", "raid", "m4gt", "raid", "raid"],
                  "row": [0, 0, 0, 0, 0, 1, 2],
                  "label": [0, 0, 1, 1, 0, 1, 1], "text_sha256": ["x", "x", "y", "z", "z", "w", "w"]})
check("dedup: the copy of the dataset first in DEDUP_ORDER stays, a text with both labels goes, and within a dataset "
      "the first copy stays", P.deduplicate(d).tolist() == [False, True, True, False, False, True, False])
fr = pd.DataFrame({"dataset": [R.choice(["m4gt", "hc3", "mage"]) for _ in range(900)], "row": range(900),
                   "label": [R.randint(0, 1) for _ in range(900)], "n_bytes": [R.randint(0, 4999) for _ in range(900)],
                   "text_sha256": [hashlib.sha256(str(i).encode()).hexdigest() for i in range(900)]})
kept, _ = P.random_draw(fr, 7)


def plain_draw(frame, seed, datasets):
    keep, pos = np.zeros(len(frame), dtype=bool), []
    for ds in datasets:
        pos += frame.index[frame["dataset"] == ds].tolist()
    u = dict(zip(pos, np.random.default_rng(seed).random(len(pos))))
    for _, cell in frame.loc[pos].assign(w=frame["n_bytes"] // 1000).groupby(["dataset", "w"]):
        n = min(int((cell["label"] == 0).sum()), int((cell["label"] == 1).sum()))
        for y in (0, 1):
            keep[sorted(cell.index[cell["label"] == y], key=lambda i: u[i])[:n]] = True
    return keep


check("random draw: the numbers of default_rng in the order of every part's rows, the smallest stay (a plain "
      "implementation, part 1 with the seed and part 2 with the seed + 1)",
      (kept == (plain_draw(fr, 7, ("m4gt",)) | plain_draw(fr, 8, P.DRAW_PARTS[1]))).all())
m = P.match_by_length(fr.assign(n_bytes=fr["n_bytes"] % 40))
cells = fr[m].assign(n=fr["n_bytes"] % 40).groupby(["dataset", "n", "label"]).size().unstack(fill_value=0)
check("matching by length: every length of every dataset holds as many Human as AI texts",
      bool((cells[0] == cells[1]).all()) and int(m.sum()) > 0, f"{int(m.sum())} texts")
labels = np.array([R.randint(0, 1) for _ in range(3000)])
sizes = np.array([R.randint(0, 4999) for _ in range(3000)])
held = P.holdout_mask(labels, sizes)
per = pd.DataFrame({"y": labels, "t": np.minimum(sizes // 1000, 4), "h": held}).groupby(["y", "t"])["h"].agg(["sum",
                                                                                                           "size"])
check("hold-out: round(5% of every cell (label, tier)) texts, the same on a second call",
      bool((per["sum"] == (0.05 * per["size"]).round().astype(int)).all()) and (held == P.holdout_mask(labels,
                                                                                                        sizes)).all())

# ------------------------------------------------------------------------------- 2. the synthetic raw files
tmp = tempfile.TemporaryDirectory()
raw = Path(tmp.name) / "raw"
for key in P.SOURCES:
    (raw / key).mkdir(parents=True)

SHARED = prose(700)                                    # Human in HC3 and in MAGE: HC3 is first in the order
# MAGE: more Human texts (label 1 in MAGE's own files) than AI texts in every window, so that the draw keeps every
# AI text. The first 40 words of a Human text end no sentence.
mage_h = ([words(40) + " " + prose(R.randint(800, 4400)) for _ in range(300)]
          + [words(40) + " " + prose(R.randint(150, 650)) for _ in range(300)])
rows = [(t, "1", R.choice(["cmv", "eli5"]) + "_human") for t in mage_h]
rests = [prose(R.randint(100, 400)) for _ in range(80)]
continuation = [" ".join(t.split()[:30]) + " " + words(3) + ". " + r for t, r in zip(mage_h[:80], rests)]
nothing_left = [" ".join(t.split()[:30]) + " " + words(3) + "." for t in mage_h[80:90]]
rows += [(t, "0", f"{src[:-6]}_machine_continuation_gpt-j") for t, (_, _, src) in
         zip(continuation + nothing_left, rows[:90])]
ten_words = [prose(200) + " " + " ".join(mage_h[i].split()[50:62]) + " " + prose(200) for i in range(90, 95)]
rows += [(t, "0", f"{rows[i][2][:-6]}_machine_topical_opt") for t, i in zip(ten_words, range(90, 95))]
other_domain = prose(200) + " " + " ".join(mage_h[95].split()[50:62]) + " " + prose(200)
rows += [(other_domain, "0", ("eli5" if rows[95][2].startswith("cmv") else "cmv") + "_machine_topical_opt")]
pieces = [" ".join(P.word_tokens(mage_h[96])[:7]), "!!! ??? ...", " ".join(mage_h[97].split()[60:66])]
rows += [(pieces[0], "0", "xsum_machine_specified_opt"), (pieces[1], "0", "cmv_machine_topical_opt"),
         (pieces[2], "0", rows[97][2][:-6] + "_machine_topical_opt")]
rows += [(prose(R.randint(150, 4800)), "0", R.choice(["cmv", "eli5"]) + "_machine_topical_gpt-4") for _ in range(100)]
rows += [(SHARED, "1", "cmv_human"), ("  ", "1", "cmv_human"), (prose(300), "x", "skipped")]
R.shuffle(rows)
for split, idx in zip(("train", "valid", "test"), np.array_split(np.arange(len(rows)), 3)):
    pd.DataFrame([rows[i] for i in idx], columns=["text", "label", "src"]).to_csv(raw / "mage" / f"{split}.csv",
                                                                                   index=False, encoding="utf-8-sig")
gwi = pd.DataFrame({"wiki_intro": [prose(R.randint(200, 2600)) for _ in range(120)],
                    "generated_intro": [prose(R.randint(200, 2600)) for _ in range(120)]})
with zipfile.ZipFile(raw / "gpt_wiki_intro" / "GPT-wiki-intro.csv.zip", "w") as zf:
    zf.writestr("GPT-wiki-intro.csv", gwi.to_csv(index=False))
PTB, PTB_CLEAN = "I do n't know ( really ) , it 's well - known .", "I don't know (really), it's well-known."
for d_i, domain in enumerate(P.HC3_DOMAINS):
    with open(raw / "hc3" / f"{domain}.jsonl", "w", encoding="utf-8") as fh:
        for q in range(30):
            rec = {"human_answers": [prose(R.randint(60, 3000))], "chatgpt_answers": [prose(R.randint(60, 3000))]}
            if d_i == 0 and q == 0:
                rec["human_answers"] = [PTB, SHARED]
            fh.write(json.dumps(rec) + "\n")


def papers(n, label=None, src=None):
    df = pd.DataFrame({"abstract": [prose(R.randint(100, 1500)) for _ in range(n)],
                       "introduction": [prose(R.randint(300, 4800)) for _ in range(n)],
                       "conclusion": [prose(R.randint(100, 2500)) for _ in range(n)]})
    if label is not None:
        df["src"], df["label"] = src, label
    return df


with zipfile.ZipFile(raw / "idmgsp" / "classifier_input.zip", "w") as zf:
    zf.writestr("classifier_input/train.csv", pd.concat([papers(30, 0, "real"), papers(10, 1, "chatgpt"),
                                                         papers(10, 1, "scigen")]).to_csv(index=False))
    zf.writestr("classifier_input/test.csv", pd.concat([papers(10, 0, "real"),
                                                        papers(5, 1, "gpt32022nlp")]).to_csv(index=False))
with zipfile.ZipFile(raw / "idmgsp" / "ood_gpt3.zip", "w") as zf:
    zf.writestr("train.csv", papers(8).to_csv(index=False))
    zf.writestr("test.csv", papers(4).to_csv(index=False))
with zipfile.ZipFile(raw / "idmgsp" / "ood_real.zip", "w") as zf:
    zf.writestr("test.csv", papers(15).to_csv(index=False))
with open(raw / "m4gt" / "SubtaskA.jsonl", "w", encoding="utf-8") as fh:
    for i in range(260):
        fh.write(json.dumps({"text": prose(R.randint(60, 3000)), "label": i % 2, "model": "davinci"}) + "\n")
    fh.write(json.dumps({"text": prose(300), "label": 2, "model": "x"}) + "\n")
raid = pd.DataFrame({"model": ["human" if i % 3 == 0 else "gpt2" for i in range(300)],
                     "attack": ["homoglyph" if i % 10 == 9 else "none" for i in range(300)],
                     "generation": [prose(R.randint(60, 4900)) for _ in range(300)]})
raid.to_csv(raw / "raid" / "train_none.csv", index=False)

meta = P.scan(raw, [k for k in P.DEDUP_ORDER if k != "mage"], log=lambda m: None)
mage_meta, hybrid = P.hybrid_step(raw, log=lambda m: None)
by = {k: meta[meta["dataset"] == k] for k in P.TEST_KEYS}
check("loading: rows and labels of the five test datasets (GPT-wiki-intro both introductions, HC3 detokenized, "
      "IDMGSP three sections and no gpt32022nlp, M4GT-Bench labels 0 and 1, RAID without attacks)",
      len(by["gpt_wiki_intro"]) == 240 and len(by["hc3"]) == 5 * 30 * 2 + 1
      and by["hc3"]["text_sha256"].iloc[0] == P.digest(PTB_CLEAN) and len(by["idmgsp"]) == 3 * 92
      and "gpt32022nlp" not in set(by["idmgsp"]["model"]) and len(by["m4gt"]) == 260 and len(by["raid"]) == 270,
      ", ".join(f"{k} {len(v)}" for k, v in by.items()))
n_mage = sum(1 for t, lab, _ in rows if lab in ("0", "1") and t.strip())
check("loading MAGE: label 1 of MAGE is Human, other labels and empty texts skipped, the model is the src",
      len(mage_meta) == n_mage and int((mage_meta["label"] == 0).sum()) == len(mage_h) + 1
      and set(mage_meta.loc[mage_meta["label"] == 0, "model"]) <= {"cmv_human", "eli5_human"},
      f"{len(mage_meta)} texts")
status = dict(zip(mage_meta["text_sha256"], hybrid["status"]))
cut_sha = dict(zip(mage_meta["text_sha256"], hybrid["text_sha256"]))
want_cut = [P.digest(r) for r in rests]
check("step 2 on the raw files: continuation texts cut, those with nothing left dropped, the ten-word texts of the "
      "same domain dropped, another domain kept, short pieces and texts without words flagged for the last check",
      [status[P.digest(t)] for t in continuation] == ["cut"] * 80
      and [cut_sha[P.digest(t)] for t in continuation] == want_cut
      and [status[P.digest(t)] for t in nothing_left] == ["nothing_left"] * 10
      and [status[P.digest(t)] for t in ten_words] == ["ten_words"] * 5 and status[P.digest(other_domain)] == "kept"
      and sorted(hybrid.loc[hybrid["last"] != "", "last"]) == ["no_word", "short_piece", "short_piece"],
      str(hybrid["status"].value_counts().to_dict()))

# ---------------------------------------------------------------------------------- 5. the command line
out = Path(tmp.name) / "out"
run = subprocess.run([sys.executable, "-B", str(HERE.parent / "prepare_data.py"), "--raw", str(raw), "--out", str(out),
                      "--no-check"], capture_output=True, text=True)
lines = (run.stdout + run.stderr).strip().splitlines()
check("a whole run of the command line", run.returncode == 0, lines[-1][:160] if lines else "no output")
mage = pd.read_csv(out / "mage.csv", keep_default_na=False)
test = pd.read_csv(out / "test.csv", keep_default_na=False)
cnt = pd.read_csv(out / "counts.csv")
check("the columns of mage.csv and test.csv",
      list(mage.columns) == ["text_sha256", "label", "n_bytes", "in_training_set", "role", "text"]
      and list(test.columns) == ["text_sha256", "dataset", "label", "n_bytes", "in_a", "text"],
      f"{len(mage)} MAGE and {len(test)} test texts")
both = pd.concat([mage[["text_sha256", "n_bytes", "text"]], test[["text_sha256", "n_bytes", "text"]]])
check("every text written with its digest and its size, every digest once, no text in both files, at most 4,999 bytes",
      bool((both["text"].map(P.digest) == both["text_sha256"]).all())
      and bool((both["text"].map(P.n_bytes) == both["n_bytes"]).all()) and both["text_sha256"].is_unique
      and int(both["n_bytes"].max()) <= 4999)
w = mage.assign(w=mage["n_bytes"] // 1000).groupby(["w", "label"]).size().unstack(fill_value=0)
tr = mage[mage["in_training_set"] == 1].groupby(["n_bytes", "label"]).size().unstack(fill_value=0)
ta = test[test["in_a"] == 1].groupby(["dataset", "n_bytes", "label"]).size().unstack(fill_value=0)
check("mage.csv balanced in every window, and the training set and test set (a) matched by length",
      bool((w[0] == w[1]).all()) and len(tr) > 0 and bool((tr[0] == tr[1]).all()) and bool((ta[0] == ta[1]).all()))
gone = {P.digest(t) for t in nothing_left + ten_words + continuation} | {P.digest(p) for p in pieces}
check("mage.csv: the cut texts written cut, and the dropped texts and the texts of the last check absent",
      set(want_cut) <= set(mage["text_sha256"]) and not gone & set(mage["text_sha256"])
      and not (mage["text"].map(P.word_tokens).str.len() == 0).any())
n_test = int((meta["dataset"].isin(P.TEST_KEYS)).sum())
check("test.csv: the test texts left by the deduplication and the leave-out rule (no SCIgen text), and HC3 keeps the "
      "text shared with MAGE", len(test) < n_test and P.digest(SHARED) in set(test["text_sha256"])
      and P.digest(SHARED) not in set(mage["text_sha256"]) and not test["text_sha256"].isin(
          set(meta.loc[P.is_scigen(meta), "text_sha256"])).any(), f"{len(test)} of {n_test}")
stage = cnt.set_index(["dataset", "stage"])
check("counts.csv: the stages of step 2 and of the last check",
      int(stage.loc[("MAGE", "continuation"), "ai"]) == 90 and int(stage.loc[("MAGE", "nothing_left"), "ai"]) == 10
      and int(stage.loc[("MAGE", "ten_words"), "ai"]) == 5 and int(stage.loc[("MAGE", "last_check"), "ai"]) == 3
      and int(stage.loc[("MAGE", "last_check"), "human"]) == 3
      and int(stage.loc[("MAGE", "pool"), "total"]) == len(mage)
      and int(stage.loc[("MAGE", "matched"), "total"]) == int(mage["in_training_set"].sum()),
      f"{len(cnt)} rows")
order = mage.sample(frac=1, random_state=3)[["text_sha256"]].assign(role="train")
order.loc[order.index[:7], "role"] = "validation"
order.to_csv(Path(tmp.name) / "order.csv", index=False)
run = subprocess.run([sys.executable, "-B", str(HERE.parent / "prepare_data.py"), "--raw", str(raw), "--out",
                      str(Path(tmp.name) / "out2"), "--no-check", "--order", str(Path(tmp.name) / "order.csv")],
                     capture_output=True, text=True)
mage2 = pd.read_csv(Path(tmp.name) / "out2" / "mage.csv", keep_default_na=False)
listed = mage2[mage2["text_sha256"].isin(set(order["text_sha256"]))]
want = order[order["text_sha256"].isin(set(mage2["text_sha256"]))]
check("--order: the texts of the list first, in its order, with the roles of its role column",
      run.returncode == 0 and listed.index.tolist() == list(range(len(listed)))
      and listed["text_sha256"].tolist() == want["text_sha256"].tolist()
      and listed["role"].tolist() == want["role"].tolist() and len(listed) >= len(order) - 3, f"{len(listed)} listed")
check("the raw files are compared with those of the paper", len(P.check_raw(raw, log=lambda m: None)) == 14)

tmp.cleanup()
print(f"{sum(OK)} of {len(OK)} checks passed")
sys.exit(0 if all(OK) else 1)

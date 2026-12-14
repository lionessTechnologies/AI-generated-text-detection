"""Checks of prepare_data.py on synthetic texts (no download; seconds on a CPU):
  1. the canonical form and the digest (Unicode NFC, runs of white space, the two ends; SHA-256 of the canonical form);
  2. loading: the six loaders on small raw files written in the formats of the six datasets (labels, skipped rows,
     the order of the rows, the HC3 detokenization, the IDMGSP sections), white space at both ends removed and empty
     texts dropped;
  3. the length filter at 4,999 / 5,000 bytes (UTF-8 bytes, not characters);
  4. the deduplication within and across datasets: the copy of the dataset first in the order stays (MAGE first when
     the order puts it first), every copy of a text found with both labels is removed;
  5. the balancing in 1,000-byte windows: priority texts first, then the smallest digests (against a plain
     implementation); the random draw and its tier-equal subsample against plain implementations of their rules;
  6. the leave-out rule: the share of a human-written opening; SCIgen and MAGE texts out, the windows balanced again
     with the Human texts of the smallest digests staying;
  7. the matching by length: every length of every dataset holds as many Human as AI texts; equal to a two-pointer
     matching of the two classes sorted by length and digest;
  8. protocols (a) and (b) built separately from the same texts ((b) is not drawn from (a)); the hold-out rule;
  9. a whole run of the command line on the synthetic raw files: the files and their columns, the digests and sizes
     of the texts written, balanced windows and lengths, no text in both files, no MAGE AI text with a human-written
     opening of at least 25% left; the two scopes of the opening measurement; mage.csv in the order of --order.

    python tests/test_prepare_data.py
"""
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import prepare_data as P  # noqa: E402

OK = []
R = random.Random(20261214)
LETTERS = "abcdefghijklmnopqrstuvwxyz"
E_ACUTE, COMBINING_ACUTE, NBSP, EM_SPACE = chr(0xE9), chr(0x301), chr(0xA0), chr(0x2003)


def check(name, ok, detail):
    OK.append(bool(ok))
    print(f"CHECK {'OK' if ok else 'FAILED'}: {name}: {detail}", flush=True)


def words(n_bytes, start=""):
    """An ASCII text of exactly n_bytes bytes made of random words (after ``start``), without white space at its
    ends."""
    s = start
    while len(s) < n_bytes + 12:
        s += (" " if s else "") + "".join(R.choice(LETTERS) for _ in range(R.randint(2, 9)))
    s = s[:n_bytes]
    return s[:-1] + "x" if s[-1] == " " else s


def frame(rows):
    """A frame of texts as scan gives it, from (dataset, label, n_bytes[, digest]) tuples."""
    out = []
    for i, r in enumerate(rows):
        sha = r[3] if len(r) > 3 else hashlib.sha256(f"{i}-{R.random()}".encode()).hexdigest()
        out.append({"dataset": r[0], "row": i, "label": r[1], "n_bytes": r[2], "text_sha256": sha, "model": "m"})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------- 1. canonical form, digest
a = "Caf" + E_ACUTE + "  au\tlait\n\n bien "
b = " Cafe" + COMBINING_ACUTE + " au lait bien"
check("the canonical form: NFC, one space for every run of white space, no white space at the ends",
      P.canonical(a) == P.canonical(b) == "Caf" + E_ACUTE + " au lait bien"
      and P.canonical("x" + NBSP + EM_SPACE + "y") == "x y",
      ascii(P.canonical(a)))
check("the digest is the SHA-256 of the UTF-8 bytes of the canonical form; other texts, other digests",
      P.digest(a) == P.digest(b) == hashlib.sha256(("Caf" + E_ACUTE + " au lait bien").encode("utf-8")).hexdigest()
      and P.digest("Cafe au lait bien") != P.digest(a), P.digest(a)[:16] + "...")

# --------------------------------------------------------------------------------- the synthetic raw files
tmp = tempfile.TemporaryDirectory()
raw = Path(tmp.name) / "raw"
for key in P.SOURCES:
    (raw / key).mkdir(parents=True)

SHARED_HUMAN = words(700)                              # in HC3 and in MAGE (Human): HC3 is first in the order
SHARED_AI = words(1300)                                # in MAGE and in GPT-wiki-intro (AI): MAGE is first
CONFLICT = words(900)                                  # Human in M4GT-Bench, AI in RAID: both removed
NFC_PAIR = ("Caf" + E_ACUTE + " " + words(400), None)   # composed in M4GT-Bench, decomposed in RAID (both Human)
NFC_PAIR = (NFC_PAIR[0], unicodedata.normalize("NFD", NFC_PAIR[0]).replace(" ", "  ", 3))
TWICE = words(2100)                                    # twice in RAID (AI): the first copy stays


POOL = sorted(R.sample(range(40, 5200), 170))         # few lengths, so that many texts share a length


def lengths(n, lo=40, hi=4990):
    return [R.choice([x for x in POOL if lo <= x <= hi]) for _ in range(n)]


# MAGE: label 1 = human in MAGE's own files; Human texts with openings that some AI texts continue
mage_rows = []
human_texts = [words(n) for n in lengths(160)]
mage_rows += [(t, "1", "cmv_human") for t in human_texts]
mage_rows += [(words(n), "0", "cmv_machine_specified_gpt-4") for n in lengths(170)]
continued = []
for t in human_texts[:40]:
    opening = t[: max(60, len(t) // 2)].rstrip()                            # half of a Human text, at least 60 bytes
    continued.append(words(min(4990, len(opening) + R.randint(40, 2 * len(opening))), start=opening + " Q"))
mage_rows += [(t, "0", "cmv_machine_continuation_gpt-j") for t in continued]
mage_rows += [(SHARED_HUMAN, "1", "eli5_human"), (SHARED_AI, "0", "wp_machine_topical_gpt-3.5"),
              ("  ", "1", "cmv_human"), (words(300), "x", "skipped"), (words(5000), "0", "too_long")]
R.shuffle(mage_rows)
thirds = np.array_split(np.arange(len(mage_rows)), 3)
for split, idx in zip(("train", "valid", "test"), thirds):
    pd.DataFrame([mage_rows[i] for i in idx], columns=["text", "label", "src"]).to_csv(
        raw / "mage" / f"{split}.csv", index=False, encoding="utf-8-sig")

# GPT-wiki-intro: one row per topic, the Human and the AI introduction
gwi = pd.DataFrame({"id": range(120), "title": "t", "wiki_intro": [words(n) for n in lengths(120, 200, 2600)],
                    "generated_intro": [words(n) for n in lengths(120, 200, 2600)]})
gwi.loc[5, "generated_intro"] = SHARED_AI
with zipfile.ZipFile(raw / "gpt_wiki_intro" / "GPT-wiki-intro.csv.zip", "w") as zf:
    zf.writestr("GPT-wiki-intro.csv", gwi.to_csv(index=False))

# HC3: human and ChatGPT answers; some human answers in the Penn Treebank tokenization
PTB = "I do n't know ( really ) , it 's a well - known fact ."
PTB_CLEAN = "I don't know (really), it's a well-known fact."
for d_i, domain in enumerate(P.HC3_DOMAINS):
    with open(raw / "hc3" / f"{domain}.jsonl", "w", encoding="utf-8") as fh:
        for q in range(30):
            rec = {"question": "q", "human_answers": [words(n) for n in lengths(R.randint(1, 2), 60, 3000)],
                   "chatgpt_answers": [words(n) for n in lengths(1, 60, 3000)]}
            if d_i == 0 and q == 0:
                rec["human_answers"] = [PTB + " " + words(200), " \n", SHARED_HUMAN.replace(" ", " \n ", 4)]
            if d_i == 1 and q == 0:
                rec["chatgpt_answers"] = []
            fh.write(json.dumps(rec) + "\n")
        fh.write("\n")

# IDMGSP: classifier_input (label and src), ood_gpt3 (AI), ood_real (Human); three sections per paper
def papers(n, label=None, src=None):
    df = pd.DataFrame({"id": [f"p{R.random()}" for _ in range(n)], "title": "t",
                       "abstract": [words(x) for x in lengths(n, 100, 1500)],
                       "introduction": [words(x) for x in lengths(n, 300, 5200)],
                       "conclusion": [words(x) for x in lengths(n, 100, 2500)]})
    if label is not None:
        df["src"], df["label"] = src, label
    return df


ci_train = pd.concat([papers(30, 0, "real"), papers(10, 1, "chatgpt"), papers(10, 1, "scigen"),
                      papers(10, 1, "gpt32022nlp")], ignore_index=True)
ci_test = pd.concat([papers(10, 0, "real"), papers(5, 1, "galactica"), papers(5, 1, "scigen")], ignore_index=True)
with zipfile.ZipFile(raw / "idmgsp" / "classifier_input.zip", "w") as zf:
    zf.writestr("classifier_input/train.csv", ci_train.to_csv(index=False))
    zf.writestr("classifier_input/test.csv", ci_test.to_csv(index=False))
    zf.writestr("__MACOSX/classifier_input/._train.csv", "x")
with zipfile.ZipFile(raw / "idmgsp" / "ood_gpt3.zip", "w") as zf:
    zf.writestr("train.csv", papers(8).to_csv(index=False))
    zf.writestr("test.csv", papers(4).to_csv(index=False))
with zipfile.ZipFile(raw / "idmgsp" / "ood_real.zip", "w") as zf:
    zf.writestr("test.csv", papers(15).to_csv(index=False))

# M4GT-Bench: label 0 / 1 (another label skipped)
with open(raw / "m4gt" / "SubtaskA.jsonl", "w", encoding="utf-8") as fh:
    for i, n in enumerate(lengths(260)):
        label = 0 if i % 2 else 1
        fh.write(json.dumps({"source": "wikihow", "model": "human" if label == 0 else "davinci", "text": words(n),
                             "label": label}) + "\n")
    for rec in ({"text": CONFLICT, "label": 0, "model": "human"}, {"text": NFC_PAIR[0], "label": 0, "model": "human"},
                {"text": words(500), "label": 2, "model": "x"}, {"text": "   ", "label": 1, "model": "x"}):
        fh.write(json.dumps(rec) + "\n")

# RAID: the rows without an attack; model "human" marks a Human text
raid = pd.DataFrame({"id": range(300), "adv_source_id": "", "source_id": "", "domain": "news", "title": "t",
                     "model": ["human" if i % 3 == 0 else "gpt2" for i in range(300)], "decoding": "greedy",
                     "repetition_penalty": "no", "attack": ["homoglyph" if i % 10 == 9 else "none" for i in range(300)],
                     "prompt": "", "generation": [words(n) for n in lengths(300)]})
extra = pd.DataFrame({"id": [900, 901, 902, 903], "model": ["gpt2", "human", "gpt2", "gpt2"], "attack": "none",
                      "generation": [CONFLICT, NFC_PAIR[1], TWICE, TWICE]})
pd.concat([raid, extra], ignore_index=True).fillna("").to_csv(raw / "raid" / "train_none.csv", index=False)

# --------------------------------------------------------------------------------------------- 2. loading
meta = P.scan(raw, P.DEDUP_ORDER, log=lambda m: None)
by = {k: meta[meta["dataset"] == k] for k in P.DEDUP_ORDER}
n_mage = sum(1 for t, lab, _ in mage_rows if lab in ("0", "1") and t.strip())
check("MAGE: label 1 of MAGE is Human (0 here), other labels and empty texts skipped",
      len(by["mage"]) == n_mage and int((by["mage"]["label"] == 0).sum()) == 161,
      f"{len(by['mage'])} texts, {int((by['mage']['label'] == 0).sum())} Human")
g = by["gpt_wiki_intro"]
check("GPT-wiki-intro: the Human introductions, then the AI ones, in the order of the topics",
      len(g) == 240 and (g["label"].to_numpy() == np.r_[np.zeros(120), np.ones(120)]).all()
      and g["text_sha256"].iloc[0] == P.digest(gwi["wiki_intro"][0])
      and g["text_sha256"].iloc[120] == P.digest(gwi["generated_intro"][0]), f"{len(g)} texts")
h = by["hc3"]
check("HC3: the spacing of the Penn Treebank tokenization undone", P.detokenize_ptb(PTB) == PTB_CLEAN
      and P.detokenize_ptb(None) is None, repr(P.detokenize_ptb(PTB)))
first_answer = json.loads((raw / "hc3" / "reddit_eli5.jsonl").read_text(encoding="utf-8").splitlines()[0])
check("HC3: the first text is the detokenized first human answer; whitespace-only answers dropped",
      h["text_sha256"].iloc[0] == P.digest(P.detokenize_ptb(first_answer["human_answers"][0]))
      and h["text_sha256"].iloc[1] == P.digest(SHARED_HUMAN), f"{len(h)} texts")
d = by["idmgsp"]
n_papers = len(ci_train) + len(ci_test) + 8 + 4 + 15
scigen = d["model"] == "scigen"
check("IDMGSP: every section of a paper one text; labels and generators from the configurations; gpt32022nlp is gpt3",
      len(d) == 3 * n_papers and int(scigen.sum()) == 3 * 15 and bool((d.loc[scigen, "label"] == 1).all())
      and int((d["label"] == 1).sum()) == 3 * (40 + 12) and "gpt32022nlp" not in set(d["model"])
      and d["text_sha256"].iloc[0] == P.digest(ci_train["abstract"][0])
      and d["text_sha256"].iloc[len(ci_train)] == P.digest(ci_train["introduction"][0]), f"{len(d)} texts")
m = by["m4gt"]
check("M4GT-Bench: labels 0 and 1 only, empty texts dropped", len(m) == 262 and int((m["label"] == 1).sum()) == 130,
      f"{len(m)} texts")
r = by["raid"]
check("RAID: the rows with an attack skipped; model human is Human", len(r) == 270 + 4
      and int((r["label"] == 0).sum()) == sum(1 for i in range(300) if i % 3 == 0 and i % 10 != 9) + 1,
      f"{len(r)} texts")
check("loading: rows numbered in the order of the raw files; sizes in UTF-8 bytes of the stripped texts",
      all((by[k]["row"].to_numpy() == np.arange(len(by[k]))).all() for k in by)
      and int(by["raid"].loc[by["raid"]["text_sha256"] == P.digest(NFC_PAIR[1]), "n_bytes"].iloc[0])
      == len(NFC_PAIR[1].encode("utf-8")), "rows 0, 1, 2, ... in every dataset")
cleaned = P.clean(pd.DataFrame({"text": ["  a b ", "", " \n\t", None, "x"], "label": [1, 0, 1, 0, 1], "model": "m"}))
check("clean: white space at both ends removed, empty texts dropped", cleaned["text"].tolist() == ["a b", "x"]
      and cleaned["label"].tolist() == [1, 1], str(cleaned["text"].tolist()))

# ----------------------------------------------------------------------------------------- 3. length filter
f = pd.DataFrame({"n_bytes": [P.n_bytes("a" * 4999), P.n_bytes("a" * 5000), P.n_bytes(E_ACUTE * 2499),
                              P.n_bytes(E_ACUTE * 2500)]})
check("length filter: 4,999 bytes kept, 5,000 removed; bytes of UTF-8, not characters",
      P.length_filter(f).tolist() == [True, False, True, False], str(f["n_bytes"].tolist()))

# ----------------------------------------------------------------------------------------- 4. deduplication
lf = meta[P.length_filter(meta)].reset_index(drop=True)
keep = P.deduplicate(lf)
kept = lf[keep]
where = lambda t: sorted(kept.loc[kept["text_sha256"] == P.digest(t), "dataset"].tolist())  # noqa: E731
check("dedup across datasets: the copy of the dataset first in the order stays (HC3 before MAGE, MAGE before "
      "GPT-wiki-intro); white space and composition do not hide a copy",
      where(SHARED_HUMAN) == ["hc3"] and where(SHARED_AI) == ["mage"] and where(NFC_PAIR[0]) == ["m4gt"],
      f"{where(SHARED_HUMAN)}, {where(SHARED_AI)}, {where(NFC_PAIR[0])}")
check("dedup: every copy of a text found with both labels is removed; within a dataset the first copy stays",
      where(CONFLICT) == [] and where(TWICE) == ["raid"]
      and int(kept.loc[kept["text_sha256"] == P.digest(TWICE), "row"].iloc[0])
      == int(lf.loc[lf["text_sha256"] == P.digest(TWICE), "row"].min()), "conflict removed, first copy kept")
order = ("mage",) + tuple(k for k in P.DEDUP_ORDER if k != "mage")
k2 = lf[P.deduplicate(lf, order)]
check("dedup with MAGE first in the order: a text shared with a test dataset stays in MAGE",
      sorted(k2.loc[k2["text_sha256"] == P.digest(SHARED_HUMAN), "dataset"]) == ["mage"]
      and kept["text_sha256"].is_unique and k2["text_sha256"].is_unique, "unique digests in both orders")

# ------------------------------------------------------------------------------------------- 5. balancing
rows = [(ds, R.random() < 0.4, R.randint(0, 4999)) for ds in ("d1", "d2") for _ in range(400)]
fr = frame([(ds, int(y), n) for ds, y, n in rows])
prio = np.array([R.random() < 0.3 for _ in range(len(fr))])


def plain_balance(fr, key, prio):
    keep = np.zeros(len(fr), dtype=bool)
    for (ds, k), cell in fr.assign(k=key).groupby(["dataset", "k"]):
        n = min(int((cell["label"] == 0).sum()), int((cell["label"] == 1).sum()))
        for y in (0, 1):
            c = cell[cell["label"] == y]
            order = sorted(c.index, key=lambda i: (not prio[i], fr.at[i, "text_sha256"]))
            keep[order[:n]] = True
    return keep


got = P.balance_windows(fr, prio)
cells = fr[got].assign(w=fr["n_bytes"] // 1000).groupby(["dataset", "w", "label"]).size().unstack(fill_value=0)
check("balancing: as many Human as AI texts in every (dataset, window); priority texts first, then the smallest "
      "digests (a plain implementation)", (got == plain_balance(fr, fr["n_bytes"] // 1000, prio)).all()
      and bool((cells[0] == cells[1]).all()), f"{int(got.sum())} of {len(fr)} texts kept")
fr["dataset"] = np.where(np.arange(len(fr)) % 3 == 0, "m4gt", np.where(np.arange(len(fr)) % 3 == 1, "mage", "hc3"))
kept_r, rank = P.random_draw(fr, 7)


def plain_draw(fr, seed, datasets):
    keep, pos = np.zeros(len(fr), dtype=bool), []
    for ds in datasets:
        pos += fr.index[fr["dataset"] == ds].tolist()
    u = dict(zip(pos, np.random.default_rng(seed).random(len(pos))))
    for (ds, w), cell in fr.loc[pos].assign(w=fr["n_bytes"] // 1000).groupby(["dataset", "w"]):
        n = min(int((cell["label"] == 0).sum()), int((cell["label"] == 1).sum()))
        for y in (0, 1):
            keep[sorted(cell.index[cell["label"] == y], key=lambda i: u[i])[:n]] = True
    return keep


want = plain_draw(fr, 7, ("m4gt",)) | plain_draw(fr, 8, ("hc3", "idmgsp", "raid", "mage", "gpt_wiki_intro"))
check("random draw: numbers of default_rng in the order of every part's rows, the smallest numbers stay (a plain "
      "implementation); part 1 with the seed, part 2 with the seed + 1", (kept_r == want).all()
      and not (kept_r == plain_draw(fr, 8, ("m4gt",)) | plain_draw(fr, 7, P.DRAW_PARTS[1])).all(),
      f"{int(kept_r.sum())} texts drawn")
eq = P.equalize_tiers(fr, kept_r, rank)
pairs = fr[eq & (fr["label"] == 0)].assign(w=fr["n_bytes"] // 1000).groupby("w").size()
cells = fr[eq].assign(w=fr["n_bytes"] // 1000).groupby(["dataset", "w", "label"]).size().unstack(fill_value=0)
in_part = fr["dataset"].isin(P.DRAW_PARTS[1]).to_numpy()
eq_cells = fr[eq].assign(w=fr["n_bytes"] // 1000).groupby(["dataset", "w", "label"]).size()
low_rank = all((rank[eq & in_part & (fr["dataset"] == ds).to_numpy() & (fr["n_bytes"] // 1000 == w).to_numpy()
                     & (fr["label"] == y).to_numpy()] < c).all() for (ds, w, y), c in eq_cells.items())
check("tier-equal subsample: a subset of part 2 of the draw, the same number of pairs in each of the five windows, "
      "balanced cells, the smallest ranks", bool((eq <= (kept_r & in_part)).all()) and len(pairs) == 5
      and pairs.nunique() == 1 and pairs.iloc[0] == min(fr[kept_r & in_part & (fr["label"] == 0).to_numpy()]
                                                       .groupby(fr["n_bytes"] // 1000).size())
      and bool((cells[0] == cells[1]).all()) and low_rank, f"{int(pairs.iloc[0])} pairs per window")

# ------------------------------------------------------------------------------------------- 6. leave-out
opening = words(400)
ai_text = opening + " ZZ " + words(800)
humans = [P.canonical(opening + " yy " + words(300)), P.canonical(words(500))]
share = P.opening_share(ai_text, humans)
check("the share of an opening: bytes of the longest common prefix of the canonical forms over the bytes of the "
      "canonical AI text", abs(share - (len(opening) + 1) / len(P.canonical(ai_text).encode())) < 1e-12
      and P.opening_share(ai_text, []) == 0.0, f"{share:.4f}")
check("the opening key: the first twelve words, in lower case, without punctuation; None below twelve words",
      P.opening_key("One, two; THREE four five six seven eight nine ten eleven twelve thirteen")
      == P.opening_key("one two three four five six seven eight nine ten eleven twelve fourteen")
      and P.opening_key("one two three") is None, "keys equal")
lo = frame([("mage", y, R.randint(0, 4999)) for y in [0] * 300 + [1] * 300])
lo = lo[P.balance_windows(lo)].reset_index(drop=True)
drop = (lo["label"] == 1).to_numpy() & (np.arange(len(lo)) % 7 == 0)
k = P.leave_out(lo, drop)
ok = True
for w, cell in lo.assign(w=lo["n_bytes"] // 1000).groupby("w"):
    n_ai = int(((cell["label"] == 1) & ~drop[cell.index]).sum())
    hum = cell[cell["label"] == 0].sort_values("text_sha256")
    is_ai = (cell["label"] == 1).to_numpy()
    ok &= set(cell.index[k[cell.index] & is_ai]) == set(cell.index[is_ai & ~drop[cell.index]])
    ok &= set(cell.index[k[cell.index] & (cell["label"] == 0).to_numpy()]) == set(hum.index[:n_ai])
check("leave-out: the AI texts removed, the windows balanced again, the Human texts of the smallest digests stay",
      ok and int(k.sum()) == 2 * int(((lo["label"] == 1).to_numpy() & ~drop).sum()), f"{int(drop.sum())} AI texts out")
sg = frame([("idmgsp", 1, 100), ("idmgsp", 1, 200), ("raid", 1, 300)])
sg["model"] = ["scigen", "chatgpt", "scigen"]
check("SCIgen: the IDMGSP AI texts of the generator scigen", P.is_scigen(sg).tolist() == [True, False, False],
      str(P.is_scigen(sg).tolist()))

# --------------------------------------------------------------------------------- 7. matching by length
mt = frame([(ds, R.random() < 0.5, R.choice(range(50, 400, 7))) for ds in ("d1", "d2") for _ in range(500)])
mt["label"] = mt["label"].astype(int)
got = P.match_by_length(mt)


def two_pointer(g):
    """The matching of the two classes, each sorted by length and then digest, at a difference of 0 bytes."""
    h = g[g["label"] == 0].sort_values(["n_bytes", "text_sha256"])
    a = g[g["label"] == 1].sort_values(["n_bytes", "text_sha256"])
    keep, i, j = set(), 0, 0
    while i < len(a) and j < len(h):
        x, y = a["n_bytes"].iloc[i], h["n_bytes"].iloc[j]
        if x == y:
            keep |= {a.index[i], h.index[j]}
            i, j = i + 1, j + 1
        elif x < y:
            i += 1
        else:
            j += 1
    return keep


want = set().union(*(two_pointer(g) for _, g in mt.groupby("dataset")))
cells = mt[got].groupby(["dataset", "n_bytes", "label"]).size().unstack(fill_value=0)
check("matching by length: every length of every dataset holds as many Human as AI texts; equal to the two-pointer "
      "matching", set(np.flatnonzero(got)) == want and bool((cells[0] == cells[1]).all()), f"{int(got.sum())} texts")
prio = np.array([R.random() < 0.3 for _ in range(len(mt))])
check("matching by length with priority texts first (a plain implementation)",
      (P.match_by_length(mt, prio) == plain_balance(mt, mt["n_bytes"], prio)).all(), "equal")

# -------------------------------------------------------------------------------------- 8. protocols, hold-out
h0 = "0" * 64
pt = frame([("raid", 1, 100, "1" + h0[1:]), ("raid", 1, 200, "2" + h0[1:]), ("raid", 1, 300, "9" + h0[1:]),
            ("raid", 0, 300, "3" + h0[1:]), ("raid", 0, 500, "4" + h0[1:])])
in_a, in_b = P.build_protocols(pt)
check("protocols (a) and (b) from the same texts: the AI text of 300 bytes is in (b) (a Human text of the same length) "
      "but not in (a) (two AI texts with smaller digests in its window), so (b) is not drawn from (a)",
      in_a.tolist() == [True, True, False, True, True] and in_b.tolist() == [False, False, True, True, False]
      and not P.match_by_length(pt[in_a]).any(), f"(a) {in_a.tolist()}, (b) {in_b.tolist()}")
labels = np.array([R.random() < 0.5 for _ in range(3000)], dtype=int)
sizes = np.array([R.randint(0, 4999) for _ in range(3000)])
held = P.holdout_mask(labels, sizes)
per = (pd.DataFrame({"y": labels, "t": np.minimum(sizes // 1000, 4), "h": held}).groupby(["y", "t"])["h"]
       .agg(["sum", "size"]))
check("hold-out: round(5% of every cell (label, tier)) texts, the same on a second call",
      bool((per["sum"] == (0.05 * per["size"]).round().astype(int)).all())
      and (held == P.holdout_mask(labels, sizes)).all(), f"{int(held.sum())} of {len(held)}")
lst = Path(tmp.name) / "list.txt"
lst.write_text("AB\ncd \n\n", encoding="utf-8")
csv = Path(tmp.name) / "list.csv"
pd.DataFrame({"text_sha256": ["ab", "cd", "ef"], "role": ["validation", "train", "validation"]}).to_csv(
    csv, index=False)
check("lists of digests: a text file, or a CSV file with text_sha256 (and role)",
      P.read_digests(lst) == {"ab", "cd"} and P.read_digests(csv, "validation") == {"ab", "ef"}
      and P.read_digests(csv) == {"ab", "cd", "ef"}, "read")
check("the raw files are compared with those of the paper", len(P.check_raw(raw, log=lambda m: None)) == 14,
      "14 synthetic files reported as different")

# ---------------------------------------------------------------------------------- 9. the command line
out = Path(tmp.name) / "out"
run = subprocess.run([sys.executable, "-B", str(HERE.parent / "prepare_data.py"), "--raw", str(raw), "--out", str(out),
                      "--no-check", "--opening-scope", "all"], capture_output=True, text=True)
last = (run.stdout + run.stderr).strip().splitlines()
check("a whole run of the command line", run.returncode == 0, last[-1].split(" in ")[0][:160] if last else "no output")
mage = pd.read_csv(out / "mage.csv", keep_default_na=False)
test = pd.read_csv(out / "test.csv", keep_default_na=False)
cnt = pd.read_csv(out / "counts.csv")
check("the columns of mage.csv and test.csv",
      list(mage.columns) == ["text_sha256", "label", "n_bytes", "in_training_set", "role", "text"]
      and list(test.columns) == ["text_sha256", "dataset", "label", "n_bytes", "in_a", "in_b", "text"],
      f"{len(mage)} MAGE and {len(test)} test texts")
both = pd.concat([mage[["text_sha256", "n_bytes", "text"]], test[["text_sha256", "n_bytes", "text"]]])
check("every text written: its digest and its size in bytes; every digest once; no text in both files",
      bool((both["text"].map(P.digest) == both["text_sha256"]).all())
      and bool((both["text"].map(P.n_bytes) == both["n_bytes"]).all()) and both["text_sha256"].is_unique
      and int(both["n_bytes"].max()) <= 4999, f"{len(both)} texts, at most {int(both['n_bytes'].max())} bytes")
w = mage.assign(w=mage["n_bytes"] // 1000).groupby(["w", "label"]).size().unstack(fill_value=0)
tr = mage[mage["in_training_set"] == 1].groupby(["n_bytes", "label"]).size().unstack(fill_value=0)
hold = mage.assign(t=np.minimum(mage["n_bytes"] // 1000, 4)).groupby(["label", "t"])["role"].agg(
    lambda s: (s == "validation").sum())
size = mage.assign(t=np.minimum(mage["n_bytes"] // 1000, 4)).groupby(["label", "t"]).size()
check("mage.csv: balanced windows, the training set matched by length, the hold-out 5% of every cell",
      bool((w[0] == w[1]).all()) and bool((tr[0] == tr[1]).all()) and len(tr) > 0
      and bool((hold == (0.05 * size).round().astype(int)).all()), f"{len(mage)} texts, {int(tr.to_numpy().sum())} "
      f"in the training set, {int((mage['role'] == 'validation').sum())} in the hold-out")
a_cells = (test[test["in_a"] == 1].assign(w=test["n_bytes"] // 1000).groupby(["dataset", "w", "label"]).size()
           .unstack(fill_value=0))
b_cells = test[test["in_b"] == 1].groupby(["dataset", "n_bytes", "label"]).size().unstack(fill_value=0)
check("test.csv: protocol (a) balanced in every window of every dataset, protocol (b) at every length; every row in "
      "one of them; dataset names", bool((a_cells[0] == a_cells[1]).all()) and bool((b_cells[0] == b_cells[1]).all())
      and bool(((test["in_a"] == 1) | (test["in_b"] == 1)).all())
      and set(test["dataset"]) <= set(P.NAMES.values()) - {"MAGE"},
      f"(a) {int(test['in_a'].sum())}, (b) {int(test['in_b'].sum())} texts")
scigen_sha = set(d.loc[d["model"] == "scigen", "text_sha256"])
mage_humans = [P.canonical(t) for t, lab, _ in mage_rows if lab == "1" and t.strip()]
by_key = {}
for t in mage_humans:
    by_key.setdefault(P.opening_key(t), []).append(t)
left = [P.opening_share(t, by_key.get(P.opening_key(t), [])) for t in mage.loc[mage["label"] == 1, "text"]]
check("leave-out in the run: no SCIgen text; no MAGE AI text with a human-written opening of at least 25%",
      not scigen_sha & set(test["text_sha256"]) and max(left) < P.OPENING_SHARE,
      f"largest share left {max(left):.3f}; {len(continued)} continued AI texts written into MAGE")
check("counts.csv: every stage of every dataset", {"loaded", "length_filter", "dedup", "random_draw", "leave_out",
                                                  "earlier_draw", "balanced", "matched"} == set(cnt["stage"])
      and int(cnt.loc[(cnt["dataset"] == "MAGE") & (cnt["stage"] == "balanced"), "total"].iloc[0]) == len(mage),
      f"{len(cnt)} rows")
# the openings measured on the tier-equal subsample only (the paper's data) leave out only texts of that subsample
quiet = lambda m: None  # noqa: E731
S_all = P.select(meta, raw, opening_scope="all", log=quiet)
S_sub = P.select(meta, raw, opening_scope="subsample", log=quiet)
fr = meta[P.length_filter(meta)].reset_index(drop=True)
fr = fr[P.deduplicate(fr)].reset_index(drop=True)
kept_r, rank = P.random_draw(fr)
drawn_ai = set(fr.loc[kept_r & (fr["dataset"] == "mage").to_numpy() & (fr["label"] == 1).to_numpy(), "text_sha256"])
sub_ai = set(fr.loc[P.equalize_tiers(fr, kept_r, rank) & (fr["label"] == 1).to_numpy(), "text_sha256"])
gone_sub = drawn_ai - set(S_sub["mage"]["text_sha256"])
gone_all = drawn_ai - set(S_all["mage"]["text_sha256"])
check("opening scope: 'subsample' leaves out only MAGE AI texts of the tier-equal subsample, 'all' more; the run of "
      "the command line wrote the texts of 'all'",
      bool(gone_sub) and gone_sub <= sub_ai and gone_sub <= gone_all and len(gone_all) > len(gone_sub)
      and S_all["mage"]["text_sha256"].tolist() == mage["text_sha256"].tolist(),
      f"left out: {len(gone_sub)} (subsample) and {len(gone_all)} (all)")
# --order: mage.csv in the order of a list; the hold-out drawn over that order, or the rows of its column role
order = list(reversed(mage["text_sha256"].tolist()))
m_ord = P.select(meta, raw, opening_scope="all", order=order, log=quiet)["mage"]
check("--order: the balanced MAGE texts in the order of the list, the hold-out drawn over that order",
      m_ord["text_sha256"].tolist() == order
      and (m_ord["role"] == "validation").tolist() == P.holdout_mask(m_ord["label"], m_ord["n_bytes"]).tolist(),
      f"{len(order)} texts, {int((m_ord['role'] == 'validation').sum())} in the hold-out")
listed = pd.DataFrame({"text_sha256": order,
                       "role": ["validation" if i % 10 == 0 else "train" for i in range(len(order))]})
listed.to_csv(Path(tmp.name) / "order.csv", index=False)
out2 = Path(tmp.name) / "out2"
run2 = subprocess.run([sys.executable, "-B", str(HERE.parent / "prepare_data.py"), "--raw", str(raw),
                       "--out", str(out2), "--no-check", "--opening-scope", "all",
                       "--order", str(Path(tmp.name) / "order.csv")], capture_output=True, text=True)
mage2 = pd.read_csv(out2 / "mage.csv", keep_default_na=False) if run2.returncode == 0 else pd.DataFrame()
check("--order from the command line: mage.csv in the order of the file, its hold-out the rows with role = "
      "validation, every digest and size right; test.csv unchanged",
      run2.returncode == 0 and mage2["text_sha256"].tolist() == order
      and mage2["role"].tolist() == listed["role"].tolist()
      and bool((mage2["text"].map(P.digest) == mage2["text_sha256"]).all())
      and bool((mage2["text"].map(P.n_bytes) == mage2["n_bytes"]).all())
      and pd.read_csv(out2 / "test.csv", keep_default_na=False).equals(test), f"{len(mage2)} texts")
tmp.cleanup()
print(f"checks passed: {sum(OK)} of {len(OK)}")
sys.exit(0 if all(OK) else 1)

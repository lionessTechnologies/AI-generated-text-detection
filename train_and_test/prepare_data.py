"""Data preparation (Section III-A of the paper): from the raw files of the six datasets to the CSV files of the
training and test texts that the other modules of this folder read. Needs numpy and pandas only.

    python prepare_data.py --download --raw RAW                fetch the raw files from their sources (14 files, 2.2 GB)
    python prepare_data.py --raw RAW --out data                prepare the texts (about 10 minutes, 2 GB of memory)
    python prepare_data.py --download --raw RAW --out data     both
    options: --order LIST, --holdout LIST, --priority LIST, --seed 42, --opening-scope subsample|all, --all-test,
             --no-check (see below and python prepare_data.py --help)

Raw files: RAW/<key>/<file>. SOURCES gives the source, size and SHA-256 digest of every file used in the paper; a
file that differs is reported, since another version of a dataset gives other texts.

    key             dataset          files                                                           role
    mage            MAGE             train.csv, valid.csv, test.csv                                  training
    gpt_wiki_intro  GPT-wiki-intro   GPT-wiki-intro.csv.zip                                          test
    hc3             HC3              reddit_eli5, open_qa, wiki_csai, medicine, finance (.jsonl)     test
    idmgsp          IDMGSP           classifier_input.zip, ood_gpt3.zip, ood_real.zip                test
    m4gt            M4GT-Bench       SubtaskA.jsonl (subtask A, English)                             test
    raid            RAID             train_none.csv (training split, no adversarial attack)          test

The steps of Section III-A (the numbers are those of the paper's data):

 1. Loading (load_<key>, clean). One row per text; white space at both ends is removed and empty texts are dropped;
    label 1 = AI, 0 = Human. MAGE: its train, valid and test splits as one dataset (MAGE itself marks a human text
    with 1). GPT-wiki-intro: the Wikipedia introduction (Human) and the GPT-3 Curie introduction (AI) of every topic.
    HC3: the human and ChatGPT answers of its five domains; the spacing of the Penn Treebank tokenization found in
    its answers ("do n't", "books .") is undone by fixed rules (detokenize_ptb) applied to every HC3 text. IDMGSP: the
    configurations classifier_input, ood_gpt3 and ood_real; every section (abstract, introduction, conclusion) of a
    paper is one text. M4GT-Bench: the rows with label 0 or 1. RAID: the rows without an attack. The rows keep the
    order of the raw files, on which the random draw of step 4 depends.
 2. Length filter (length_filter). Texts longer than MAX_BYTES = 4,999 bytes (UTF-8) are removed; the others stay
    whole.
 3. Deduplication (deduplicate). A text is identified by the SHA-256 digest of its canonical form (canonical, digest:
    Unicode NFC, every run of white space one space, no white space at either end). Of the copies of a text the first
    stays, in the dataset order DEDUP_ORDER and then in the order of the rows; every copy of a text found with both
    labels is removed. No text is therefore in both the training and the test data: 1,491,364 texts.
 4. Balancing in 1,000-byte windows (window = n_bytes // 1000). In every dataset and window, the larger class is
    reduced to the size of the smaller one.
      MAGE: at random (random_draw). The paper's data come from one draw in two parts: numpy's default_rng gives
      every text of a part a uniform number, in the order of the part's rows (datasets in the listed order, then
      rows), and in every (dataset, window, label) the texts with the smallest numbers stay. Part 1 is M4GT-Bench
      (seed SEED), part 2 is HC3, IDMGSP, RAID, MAGE and GPT-wiki-intro (seed SEED + 1); SEED = 42.
      Test datasets (protocol (a), balance_windows): the larger class keeps first the texts of the earlier draw, then
      those with the smallest digests. The earlier draw is the random draw above for the five test datasets, with the
      leave-out rule after it (378,806 texts); it is computed again from the raw files, or read from a list of
      digests (--priority).
 5. Leave-out rule (leave_out). AI texts that are not plain language-model output are removed: the SCIgen texts of
    IDMGSP (generator "scigen") and the MAGE AI texts whose human-written opening is at least OPENING_SHARE = 25% of
    the text. The opening of a MAGE AI text (opening_shares) is the longest common prefix of its canonical form with
    the canonical form of a MAGE Human text (any of the loaded MAGE Human texts) that begins with the same twelve
    words; its share is the size in bytes of that prefix over the size of the canonical AI text.
      In MAGE the rule follows the balancing, and the windows are balanced again, the Human texts with the smallest
      digests staying: 291,630 texts. In the paper's data the openings were measured for the 9,477 MAGE AI texts of a
      subsample of the random draw (equalize_tiers: the same number of Human / AI pairs in each of the five
      1,000-byte windows of part 2 of the draw), and 1,097 of them were left out (--opening-scope subsample, the
      default). --opening-scope all measures every one of the 146,912 MAGE AI texts of the balanced set instead:
      66,797 of them are left out, which leaves 160,230 balanced MAGE texts and a training set of 128,564.
      In the test datasets the rule follows the deduplication and removes the 9,000 SCIgen texts: 1,062,979 texts.
 6. Matching by length (match_by_length). In every dataset and at every length in bytes, the two classes are reduced
    to the same number of texts: the larger class keeps the texts with the smallest digests (in the test datasets,
    those of the earlier draw first). MAGE: from its 291,630 balanced texts, the training set of 240,082 texts. Test
    datasets: from the 1,062,979 texts of step 5, not from protocol (a): protocol (b), 325,766 texts. Protocol (a) is
    the balancing of step 4 applied to the same 1,062,979 texts: 386,586 texts.

The rows of mage.csv are in the order of the raw files, or in the order of a list given with --order (the paper's runs
read the MAGE texts in another order, and some draws of the methods are by position). The hold-out of the fine-tuned
detectors (holdout_mask) is 5% of the MAGE texts of every cell (label, min(n_bytes // 1000, 4)), drawn by numpy's
default_rng([20261120, label, tier]) over the rows in the order of mage.csv; in the order of the paper's runs it is
the published hold-out of 14,582 texts. --holdout marks a given hold-out instead (a list, or a CSV file whose rows
with role = validation are taken), and so does the column role of the --order file when it has one.

Outputs (in OUT):
  mage.csv    the 291,630 balanced MAGE texts: text_sha256, label, n_bytes, in_training_set (1 for the 240,082 texts
              matched by length, the training set), role (train, or validation for the hold-out), text
  test.csv    the test texts of the two protocols: text_sha256, dataset, label, n_bytes, in_a, in_b, text (386,586
              texts in protocol (a), 325,766 in protocol (b), 425,160 in all; with --all-test, every one of the
              1,062,979 test texts), datasets in the order of TEST_KEYS, rows in the order of the raw files
  counts.csv  AI and Human texts of every dataset at every stage (dataset, stage, ai, human, total)
Read the files with pandas.read_csv(path, keep_default_na=False), so that a text such as "NA" stays a text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

MAX_BYTES = 4999            # step 2: the longest text kept, in bytes (UTF-8)
WINDOW = 1000               # step 4: the width of a balancing window, in bytes
N_WINDOWS = 5               # windows 0 to 4 (0-999, ..., 4,000-4,999 bytes)
SEED = 42                   # step 4: the seed of part 1 of the random draw (part 2: SEED + 1)
OPENING_WORDS = 12          # step 5: the words that a MAGE AI text and a Human text must share to be compared
OPENING_SHARE = 0.25        # step 5: the smallest share of a human-written opening that leaves a MAGE AI text out
HOLDOUT_SHARE, HOLDOUT_SEED = 0.05, 20261120   # the hold-out of the fine-tuned detectors

NAMES = {"mage": "MAGE", "gpt_wiki_intro": "GPT-wiki-intro", "hc3": "HC3", "idmgsp": "IDMGSP", "m4gt": "M4GT-Bench",
         "raid": "RAID"}
TRAIN_KEY = "mage"
TEST_KEYS = ("gpt_wiki_intro", "hc3", "idmgsp", "m4gt", "raid")
# The order of the datasets in the deduplication (the first copy of a text stays) and in the random draw of the paper's
# data: part 1 of the draw holds the first dataset, part 2 the others.
DEDUP_ORDER = ("m4gt", "hc3", "idmgsp", "raid", "mage", "gpt_wiki_intro")
DRAW_PARTS = (("m4gt",), ("hc3", "idmgsp", "raid", "mage", "gpt_wiki_intro"))


# ------------------------------------------------------------------------------------------------ the raw files
def _hf(repo: str, name: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{name}"


# key -> (homepage, ((file, url, size in bytes, SHA-256 of the file used in the paper), ...))
SOURCES = {
    "mage": ("https://huggingface.co/datasets/yaful/MAGE", (
        ("train.csv", _hf("yaful/MAGE", "train.csv"), 403_744_528,
         "07b95008964d6be412aa764aa1e515d652c345305cebc522a7612c6015ba373a"),
        ("valid.csv", _hf("yaful/MAGE", "valid.csv"), 72_276_577,
         "005e200957a4da551c8ac37079f43811db9c32f5141e3bdabb1caa257588691f"),
        ("test.csv", _hf("yaful/MAGE", "test.csv"), 71_739_623,
         "dcb8a8a8de1459d382ac2da5e0f1c39452e8bc47d186d7393f3ed4308f762ac7"))),
    "gpt_wiki_intro": ("https://huggingface.co/datasets/aadityaubhat/GPT-wiki-intro", (
        ("GPT-wiki-intro.csv.zip", _hf("aadityaubhat/GPT-wiki-intro", "GPT-wiki-intro.csv.zip"), 127_274_450,
         "ad1fe3a40c5d52cf80f6545ed8f14ae6d2c0d3dda172e9744aeb101c45dc1a1e"),)),
    "hc3": ("https://huggingface.co/datasets/Hello-SimpleAI/HC3", (
        ("reddit_eli5.jsonl", _hf("Hello-SimpleAI/HC3", "reddit_eli5.jsonl"), 55_448_695,
         "448cebaf7fdf27560daf6cc87cc1464be4988cf8110c0ec40c40b21c2c0193db"),
        ("open_qa.jsonl", _hf("Hello-SimpleAI/HC3", "open_qa.jsonl"), 2_910_828,
         "4d968e1e1473cbdf5978024872768f0c6f27dacf681f35166dc191733dccd664"),
        ("wiki_csai.jsonl", _hf("Hello-SimpleAI/HC3", "wiki_csai.jsonl"), 2_198_039,
         "4f78105c72e7edd3b619b3b44abac1e6f8bdb42211f22e43191d4dae889e1968"),
        ("medicine.jsonl", _hf("Hello-SimpleAI/HC3", "medicine.jsonl"), 2_683_640,
         "7141b0f5b3477543e95e24a2b268f46c375b08703a390e9a04ff69f5193caa28"),
        ("finance.jsonl", _hf("Hello-SimpleAI/HC3", "finance.jsonl"), 9_889_186,
         "72e3a439714c4693e115f8ad0b917988688abc07acba8de812198cb13cd5d72e"))),
    "idmgsp": ("https://huggingface.co/datasets/tum-nlp/IDMGSP", (
        ("classifier_input.zip", _hf("tum-nlp/IDMGSP", "classifier_input.zip"), 104_181_001,
         "0e213d9ad6d7a05e919e99ae8180882bed8b8cbc92812ac1f171296a1d8bf3ff"),
        ("ood_gpt3.zip", _hf("tum-nlp/IDMGSP", "ood_gpt3.zip"), 6_279_615,
         "074735a016924acdbce741c0b6b027bcd92716fdd92536ede8d881ffe29d1776"),
        ("ood_real.zip", _hf("tum-nlp/IDMGSP", "ood_real.zip"), 15_825_855,
         "b8b9baedda214ae59aea5f672578f0c43847a852ed445db3ba450df8aac127ef"))),
    "m4gt": ("https://github.com/mbzuai-nlp/M4GT-Bench", (
        ("SubtaskA.jsonl", "https://drive.usercontent.google.com/download?id=1WS2tNQ50sjXucWSSLmrah87be39huRKw"
                           "&export=download&confirm=t", 503_815_389,
         "fbc0dbbb4045d8cde332bc4d9bed183f36704bca859d40bf750c5e3ea8d4b7f9"),)),
    "raid": ("https://raid-bench.xyz", (
        ("train_none.csv", "https://dataset.raid-bench.xyz/train_none.csv", 801_662_741,
         "c5467bca6fc7f5c728c676450c7f84ce401df6c6ccc6d82c47e3b5f3c6d6fce4"),)),
}


def download(raw, keys=tuple(SOURCES), log=print) -> None:
    """Fetches the raw files of the datasets ``keys`` from their sources into raw/<key>/. A file that is already
    there is kept; a file is written as <name>.part and renamed when it is complete."""
    import urllib.request

    for key in keys:
        folder = Path(raw) / key
        folder.mkdir(parents=True, exist_ok=True)
        for name, url, size, _ in SOURCES[key][1]:
            dest = folder / name
            if dest.is_file():
                continue
            log(f"{NAMES[key]}: downloading {name} ({size / 1e6:,.0f} MB) from {url}")
            part = dest.with_name(name + ".part")
            request = urllib.request.Request(url, headers={"User-Agent": "prepare-data"})
            with urllib.request.urlopen(request, timeout=120) as response, open(part, "wb") as fh:
                if "text/html" in (response.headers.get("Content-Type") or ""):
                    raise RuntimeError(f"{url} gave a web page instead of the data file")
                shutil.copyfileobj(response, fh, 1 << 20)
            part.replace(dest)


def check_raw(raw, keys=tuple(SOURCES), log=print) -> list:
    """Compares the size and SHA-256 digest of every raw file with those of the file used in the paper. Returns the
    files that are missing or differ (a file that differs is reported, not refused)."""
    differ = []
    for key in keys:
        for name, _, size, sha in SOURCES[key][1]:
            path = Path(raw) / key / name
            if not path.is_file():
                differ.append(f"{key}/{name}: missing")
                continue
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 22), b""):
                    h.update(block)
            if path.stat().st_size != size or h.hexdigest() != sha:
                differ.append(f"{key}/{name}: differs from the file used in the paper")
    for line in differ:
        log(f"raw file {line}")
    return differ


# --------------------------------------------------------------------------- canonical form, digest, opening key
_WHITESPACE = re.compile(r"\s+")
_WORD = re.compile(r"\w+")


def canonical(text: str) -> str:
    """The canonical form of a text: Unicode NFC, every run of white space one space, no white space at either end.
    Two texts that differ only in spacing, line breaks or Unicode composition have the same canonical form."""
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFC", text)).strip()


def digest(text: str) -> str:
    """The identity of a text: the SHA-256 digest (hexadecimal) of the UTF-8 bytes of its canonical form."""
    return hashlib.sha256(canonical(text).encode("utf-8")).hexdigest()


def n_bytes(text: str) -> int:
    """The size of a text in bytes (UTF-8)."""
    return len(text.encode("utf-8"))


def opening_key(text: str):
    """The first OPENING_WORDS words of a text (runs of word characters, in lower case) as an 8-byte key; None for a
    text with fewer words. Texts are compared for a shared opening only when their keys are equal."""
    words = _WORD.findall(text.lower())
    if len(words) < OPENING_WORDS:
        return None
    return hashlib.blake2b(" ".join(words[:OPENING_WORDS]).encode("utf-8"), digest_size=8).digest()


def _common_prefix(a: str, b: str) -> int:
    """The length (in characters) of the longest common prefix of two strings."""
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def opening_share(ai_text: str, human_canonicals) -> float:
    """The share of the human-written opening of an AI text: the size in bytes of the longest common prefix of its
    canonical form with any of ``human_canonicals`` (canonical forms of Human texts), over the size in bytes of its
    canonical form."""
    ca = canonical(ai_text)
    best = max((_common_prefix(ca, ch) for ch in human_canonicals), default=0)
    return n_bytes(ca[:best]) / max(1, n_bytes(ca))


# --------------------------------------------------------------------------------------------- step 1: loading
_DETOKENIZE = [
    (re.compile(r'"\s+([^"]*?)\s+"'), r'"\1"'),                               # " quoted " -> "quoted"
    (re.compile(r"([(\[{])\s+"), r"\1"),                                      # ( x -> (x
    (re.compile(r"\s+([)\]}])"), r"\1"),                                      # x ) -> x)
    (re.compile(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", re.IGNORECASE), r"\1"),   # do n't -> don't
    (re.compile(r"\s+([.,!?;:%])"), r"\1"),                                   # word . -> word.
    (re.compile(r"(\w)\s+-\s+(\w)"), r"\1-\2"),                               # well - known -> well-known
    (re.compile(r"([#$])\s+(\d)"), r"\1\2"),                                  # # 1 -> #1, $ 5 -> $5
]


def detokenize_ptb(text):
    """Undoes the spacing of the Penn Treebank tokenization (HC3): the rules of _DETOKENIZE, in order. A value that is
    not a string is returned unchanged."""
    if not isinstance(text, str):
        return text
    for pattern, replacement in _DETOKENIZE:
        text = pattern.sub(replacement, text)
    return text


def _frame(text, label, model) -> pd.DataFrame:
    return pd.DataFrame({"text": np.asarray(text, dtype=object), "label": np.asarray(label, dtype=np.int8),
                         "model": np.asarray(model, dtype=object)})


def _csv_member(zf: zipfile.ZipFile, basename: str | None = None) -> str:
    members = [n for n in zf.namelist() if n.lower().endswith(".csv") and not n.startswith("__MACOSX")]
    if basename is None:
        if not members:
            raise FileNotFoundError(f"no CSV file in {zf.filename}")
        return members[0]
    for name in members:
        if Path(name).name.lower() == basename.lower():
            return name
    raise FileNotFoundError(f"{basename} is not in {zf.filename}")


def _jsonl(path: Path, batch: int = 10_000):
    """The records of a JSON Lines file in blocks of ``batch`` (empty lines skipped); the size of a block changes the
    memory needed, not the order of the rows."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
                if len(rows) >= batch:
                    yield rows
                    rows = []
    if rows:
        yield rows


def load_mage(folder: Path):
    """MAGE: train.csv, valid.csv and test.csv, in this order; the rows with label 0 (machine) or 1 (human)."""
    for split in ("train", "valid", "test"):
        for chunk in pd.read_csv(Path(folder) / f"{split}.csv", usecols=["text", "label", "src"], dtype=str,
                                 keep_default_na=False, chunksize=100_000, encoding="utf-8-sig"):
            lab = chunk["label"].str.strip()
            ok = lab.isin(["0", "1"]).to_numpy()
            human = (lab == "1").to_numpy()[ok]
            yield _frame(chunk["text"].to_numpy(dtype=object)[ok], ~human,
                         np.where(human, "human", chunk["src"].to_numpy(dtype=object)[ok]))


def load_gpt_wiki_intro(folder: Path):
    """GPT-wiki-intro: in every block of 50,000 topics, first their Wikipedia introductions, then their generated
    ones."""
    with zipfile.ZipFile(Path(folder) / "GPT-wiki-intro.csv.zip") as zf, zf.open(_csv_member(zf)) as fh:
        for chunk in pd.read_csv(fh, usecols=["wiki_intro", "generated_intro"], dtype=str, keep_default_na=False,
                                 chunksize=50_000, encoding="utf-8"):
            n = len(chunk)
            yield _frame(np.concatenate([chunk["wiki_intro"].to_numpy(dtype=object),
                                         chunk["generated_intro"].to_numpy(dtype=object)]),
                         np.r_[np.zeros(n, dtype=np.int8), np.ones(n, dtype=np.int8)],
                         ["human"] * n + ["gpt3-curie"] * n)


HC3_DOMAINS = ("reddit_eli5", "open_qa", "wiki_csai", "medicine", "finance")


def load_hc3(folder: Path):
    """HC3: the five domains in this order; of every question, its human answers, then its ChatGPT answers; every
    answer detokenized (detokenize_ptb)."""
    for domain in HC3_DOMAINS:
        text, label = [], []
        with open(Path(folder) / f"{domain}.jsonl", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                for answer in record.get("human_answers") or []:
                    text.append(answer)
                    label.append(0)
                for answer in record.get("chatgpt_answers") or []:
                    text.append(answer)
                    label.append(1)
        label = np.asarray(label, dtype=np.int8)
        yield _frame([detokenize_ptb(t) for t in text], label, np.where(label == 1, "chatgpt", "human"))


IDMGSP_PARTS = (("classifier_input", ("train", "test")), ("ood_gpt3", ("train", "test")), ("ood_real", ("test",)))
IDMGSP_SECTIONS = ("abstract", "introduction", "conclusion")


def load_idmgsp(folder: Path):
    """IDMGSP: classifier_input (train, test), ood_gpt3 (train, test) and ood_real (test); of every file, the
    abstracts, then the introductions, then the conclusions. ood_gpt3 holds AI papers, ood_real Human papers;
    classifier_input gives the label and the generator (src) of every paper."""
    for config, splits in IDMGSP_PARTS:
        with zipfile.ZipFile(Path(folder) / f"{config}.zip") as zf:
            for split in splits:
                with zf.open(_csv_member(zf, f"{split}.csv")) as fh:
                    df = pd.read_csv(fh, dtype=str, keep_default_na=False, encoding="utf-8")
                if config == "ood_real":
                    is_ai, src = np.zeros(len(df), dtype=bool), np.full(len(df), "real", dtype=object)
                elif config == "ood_gpt3":
                    is_ai, src = np.ones(len(df), dtype=bool), np.full(len(df), "gpt3", dtype=object)
                else:
                    is_ai = df["label"].astype(int).to_numpy() == 1
                    src = df["src"].replace({"gpt32022nlp": "gpt3"}).to_numpy(dtype=object)
                model = np.where(is_ai, src, "human")
                for section in IDMGSP_SECTIONS:
                    if section in df.columns:
                        yield _frame(df[section].to_numpy(dtype=object), is_ai, model)


def load_m4gt(folder: Path):
    """M4GT-Bench subtask A (English): the rows of SubtaskA.jsonl with label 0 (human) or 1 (machine)."""
    for records in _jsonl(Path(folder) / "SubtaskA.jsonl"):
        df = pd.DataFrame.from_records(records)
        label = (pd.to_numeric(df["label"], errors="coerce") if "label" in df
                 else pd.Series(np.nan, index=df.index)).to_numpy()
        ok = np.isin(label, [0, 1])
        model = (df["model"].fillna("").astype(str).to_numpy(dtype=object) if "model" in df
                 else np.full(len(df), "", dtype=object))
        text = df["text"].to_numpy(dtype=object) if "text" in df else np.full(len(df), None, dtype=object)
        yield _frame(text[ok], label[ok] == 1, np.where(label[ok] == 1, model[ok], "human"))


def load_raid(folder: Path):
    """RAID: the rows of train_none.csv without an attack (attack "none"); model "human" marks a Human text."""
    for chunk in pd.read_csv(Path(folder) / "train_none.csv", usecols=["model", "attack", "generation"], dtype=str,
                             keep_default_na=False, chunksize=100_000):
        chunk = chunk[chunk["attack"].isin(["none", ""])]
        model = chunk["model"].to_numpy(dtype=object)
        yield _frame(chunk["generation"].to_numpy(dtype=object), model != "human", model)


LOADERS = {"mage": load_mage, "gpt_wiki_intro": load_gpt_wiki_intro, "hc3": load_hc3, "idmgsp": load_idmgsp,
           "m4gt": load_m4gt, "raid": load_raid}


def clean(chunk: pd.DataFrame) -> pd.DataFrame:
    """Step 1 on a block of loaded rows: white space at both ends removed, empty texts dropped."""
    text = chunk["text"].fillna("").astype(str).str.strip()
    keep = np.flatnonzero((text.str.len() > 0).to_numpy())
    out = chunk.iloc[keep].reset_index(drop=True)
    out["text"] = text.iloc[keep].to_numpy(dtype=object)
    return out


def iter_texts(raw, key):
    """(row, block of cleaned rows) for dataset ``key``; row is the position of the block's first text among the
    loaded texts of the dataset."""
    row = 0
    for chunk in LOADERS[key](Path(raw) / key):
        chunk = clean(chunk)
        yield row, chunk
        row += len(chunk)


def scan(raw, keys=DEDUP_ORDER, log=print) -> pd.DataFrame:
    """Step 1 for the datasets ``keys``: one row per loaded text with dataset, row (its position in the dataset),
    label, n_bytes, text_sha256, model and, for MAGE, opening_key. No text is kept."""
    frames = []
    for key in keys:
        parts = []
        for row, chunk in iter_texts(raw, key):
            texts = chunk["text"].tolist()
            part = pd.DataFrame({"dataset": key, "row": np.arange(row, row + len(texts), dtype=np.int64),
                                 "label": chunk["label"].to_numpy(dtype=np.int8),
                                 "n_bytes": np.fromiter(map(n_bytes, texts), dtype=np.int64, count=len(texts)),
                                 "text_sha256": [digest(t) for t in texts], "model": chunk["model"].astype(str)})
            if key == TRAIN_KEY:
                part["opening_key"] = pd.Series([opening_key(t) for t in texts], dtype=object)
            parts.append(part)
        frame = pd.concat(parts, ignore_index=True)
        frames.append(frame)
        log(f"{NAMES[key]}: {len(frame):,} texts loaded (AI {int(frame['label'].sum()):,})")
    return pd.concat(frames, ignore_index=True)


def read_texts(raw, key, rows) -> dict:
    """{row: cleaned text} of the given rows of dataset ``key`` (positions among its loaded texts)."""
    rows = np.unique(np.asarray(list(rows), dtype=np.int64))
    out = {}
    for start, chunk in iter_texts(raw, key):
        lo, hi = np.searchsorted(rows, [start, start + len(chunk)])
        if hi > lo:
            texts = chunk["text"].to_numpy(dtype=object)
            out.update((int(r), texts[r - start]) for r in rows[lo:hi])
    return out


# ------------------------------------------------------------------------------------------ steps 2 and 3
def length_filter(frame: pd.DataFrame, max_bytes: int = MAX_BYTES) -> np.ndarray:
    """Step 2: True for the texts of at most ``max_bytes`` bytes."""
    return frame["n_bytes"].to_numpy() <= max_bytes


def _codes(datasets, order) -> np.ndarray:
    """The position of every dataset key in ``order`` (-1 for a key that is not in it)."""
    pos = {k: i for i, k in enumerate(order)}
    return np.fromiter((pos.get(d, -1) for d in datasets), dtype=np.int64, count=len(datasets))


def deduplicate(frame: pd.DataFrame, order=DEDUP_ORDER) -> np.ndarray:
    """Step 3: True for the texts that stay. Of the texts with the same digest the first stays (datasets in
    ``order``, then rows); every copy of a digest that occurs with both labels is removed."""
    code = _codes(frame["dataset"].to_numpy(dtype=object), order)
    if (code < 0).any():
        raise ValueError("a dataset is missing from the order of the deduplication")
    pos = np.lexsort((frame["row"].to_numpy(), code))
    sha = pd.Series(frame["text_sha256"].to_numpy(dtype=object)[pos])
    label = pd.Series(frame["label"].to_numpy()[pos])
    first = ~sha.duplicated(keep="first").to_numpy()
    one_label = (label.groupby(sha.to_numpy()).transform("nunique") == 1).to_numpy()
    keep = np.zeros(len(frame), dtype=bool)
    keep[pos] = first & one_label
    return keep


# ------------------------------------------------------------------------------- balancing and matching
def _balance(frame: pd.DataFrame, key, priority=None) -> np.ndarray:
    """True for the texts that stay when, in every (dataset, key) cell, both classes are cut to the size of the
    smaller one; the texts of the larger class stay in this order: those of ``priority`` (a boolean array) first,
    then the smallest digests."""
    n = len(frame)
    first = np.zeros(n, dtype=bool) if priority is None else np.asarray(priority, dtype=bool)
    df = pd.DataFrame({"d": frame["dataset"].to_numpy(dtype=object), "k": np.asarray(key, dtype=np.int64),
                       "y": frame["label"].to_numpy(dtype=np.int64), "o": (~first).astype(np.int8),
                       "h": frame["text_sha256"].to_numpy(dtype=object), "i": np.arange(n)})
    df = df.sort_values(["d", "k", "y", "o", "h"], kind="mergesort")
    rank = df.groupby(["d", "k", "y"], sort=False).cumcount().to_numpy()
    count = df.groupby(["d", "k", "y"]).size().unstack("y", fill_value=0).reindex(columns=[0, 1], fill_value=0)
    cap = count.min(axis=1).reindex(pd.MultiIndex.from_arrays([df["d"], df["k"]])).to_numpy()
    keep = np.zeros(n, dtype=bool)
    keep[df["i"].to_numpy()[rank < cap]] = True
    return keep


def balance_windows(frame: pd.DataFrame, priority=None, width: int = WINDOW) -> np.ndarray:
    """Step 4 without chance: as many Human as AI texts in every (dataset, window = n_bytes // width); the larger
    class keeps the texts of ``priority`` first, then those with the smallest digests."""
    return _balance(frame, frame["n_bytes"].to_numpy() // width, priority)


def match_by_length(frame: pd.DataFrame, priority=None) -> np.ndarray:
    """Step 6: as many Human as AI texts at every length in bytes of every dataset; the larger class keeps the texts
    of ``priority`` first, then those with the smallest digests."""
    return _balance(frame, frame["n_bytes"].to_numpy(), priority)


def random_balance(frame: pd.DataFrame, seed: int, datasets, width: int = WINDOW):
    """One part of the random draw of step 4, over the texts of ``datasets``: numpy's default_rng(seed) gives every
    text a uniform number in the order of the part's rows (datasets in the order of ``datasets``, then rows); in every
    (dataset, window, label) the texts are ranked by their numbers and, in every (dataset, window), both classes keep
    the first texts, as many as the smaller class has. Returns (kept, rank), rank -1 outside the part."""
    code = _codes(frame["dataset"].to_numpy(dtype=object), datasets)
    sel = np.flatnonzero(code >= 0)
    sel = sel[np.lexsort((frame["row"].to_numpy()[sel], code[sel]))]
    df = pd.DataFrame({"d": code[sel], "w": frame["n_bytes"].to_numpy()[sel] // width,
                       "y": frame["label"].to_numpy(dtype=np.int64)[sel],
                       "r": np.random.default_rng(seed).random(len(sel)), "i": sel})
    df = df.sort_values(["d", "w", "y", "r"], kind="stable")
    df["rank"] = df.groupby(["d", "w", "y"], sort=False).cumcount()
    count = df.groupby(["d", "w", "y"]).size().unstack("y", fill_value=0).reindex(columns=[0, 1], fill_value=0)
    cap = count.min(axis=1).reindex(pd.MultiIndex.from_arrays([df["d"], df["w"]])).to_numpy()
    kept, rank = np.zeros(len(frame), dtype=bool), np.full(len(frame), -1, dtype=np.int64)
    kept[df["i"].to_numpy()] = df["rank"].to_numpy() < cap
    rank[df["i"].to_numpy()] = df["rank"].to_numpy()
    return kept, rank


def random_draw(frame: pd.DataFrame, seed: int = SEED, parts=DRAW_PARTS, width: int = WINDOW):
    """Step 4 at random: the parts of DRAW_PARTS drawn by random_balance with seeds seed, seed + 1, ... Returns
    (kept, rank) over ``frame``."""
    kept, rank = np.zeros(len(frame), dtype=bool), np.full(len(frame), -1, dtype=np.int64)
    for i, datasets in enumerate(parts):
        k, r = random_balance(frame, seed + i, datasets, width)
        inside = r >= 0
        kept[inside], rank[inside] = k[inside], r[inside]
    return kept, rank


def _largest_remainder(total: int, weights) -> np.ndarray:
    """Integers proportional to ``weights`` that sum to ``total``, never above the weights; the remainders go to the
    largest fractions, ties to the first."""
    weights = np.asarray(weights, dtype=np.int64)
    s = int(weights.sum())
    if total <= 0 or s == 0:
        return np.zeros(len(weights), dtype=np.int64)
    exact = weights * (total / s)
    base = np.floor(exact).astype(np.int64)
    rest = int(total - base.sum())
    if rest > 0:
        base[np.argsort(-(exact - base), kind="stable")[:rest]] += 1
    return np.minimum(base, weights)


def equalize_tiers(frame: pd.DataFrame, kept, rank, datasets=DRAW_PARTS[1], n_windows: int = N_WINDOWS,
                   width: int = WINDOW) -> np.ndarray:
    """The subsample of one part of the random draw (``kept``, ``rank`` of random_balance) in which each of the
    ``n_windows`` windows holds the same number of Human / AI pairs: every window keeps the pairs of the smallest
    window, shared among ``datasets`` in proportion to their pairs in it (largest remainder, ties to the dataset
    listed first), and in every (dataset, window, label) the texts of the smallest ranks stay. In the paper's data
    the openings of step 5 were measured for the MAGE AI texts of this subsample of part 2."""
    code = _codes(frame["dataset"].to_numpy(dtype=object), datasets)
    window = frame["n_bytes"].to_numpy() // width
    inside = np.asarray(kept, dtype=bool) & (code >= 0)
    human = inside & (frame["label"].to_numpy() == 0)
    pairs = (pd.DataFrame({"d": code[human], "w": window[human]}).groupby(["d", "w"]).size()
             .rename("n").reset_index())
    per_window = pairs.groupby("w")["n"].sum().reindex(range(n_windows), fill_value=0)
    target = int(per_window.min())
    alloc = np.zeros(len(pairs), dtype=np.int64)
    for _, idx in pairs.groupby("w").indices.items():
        alloc[idx] = _largest_remainder(target, pairs["n"].to_numpy()[idx])
    limit = pd.Series(alloc, index=pd.MultiIndex.from_arrays([pairs["d"], pairs["w"]]))
    lim = limit.reindex(pd.MultiIndex.from_arrays([code, window])).fillna(0).to_numpy(dtype=np.int64)
    return inside & (np.asarray(rank) < lim)


# ---------------------------------------------------------------------------------------- step 5: leave-out
def leave_out(frame: pd.DataFrame, drop, rebalance: bool = True, width: int = WINDOW) -> np.ndarray:
    """Step 5: True for the texts that stay when the texts of ``drop`` are removed; with ``rebalance`` the windows
    are balanced again (balance_windows: the texts with the smallest digests stay)."""
    keep = ~np.asarray(drop, dtype=bool)
    if rebalance:
        idx = np.flatnonzero(keep)
        keep = np.zeros(len(frame), dtype=bool)
        keep[idx[balance_windows(frame.iloc[idx], width=width)]] = True
    return keep


def is_scigen(frame: pd.DataFrame) -> np.ndarray:
    """The SCIgen texts of IDMGSP (generated from a grammar, not by a language model)."""
    return ((frame["dataset"] == "idmgsp") & (frame["label"] == 1) & (frame["model"] == "scigen")).to_numpy()


def opening_shares(raw, mage: pd.DataFrame, rows) -> pd.Series:
    """The share of the human-written opening (opening_share) of the MAGE AI texts at ``rows``, indexed by row.
    ``mage`` is the output of scan for MAGE, before steps 2 and 3: every loaded MAGE Human text that begins with the
    same OPENING_WORDS words is a candidate opening. A text without such a Human text has the share 0."""
    key_of = dict(zip(mage["row"].tolist(), mage["opening_key"].tolist()))
    rows = sorted({int(r) for r in rows})
    keyed = [r for r in rows if isinstance(key_of.get(r), bytes)]
    need = {key_of[r] for r in keyed}
    human_rows = [r for r, k, y in zip(mage["row"].tolist(), mage["opening_key"].tolist(), mage["label"].tolist())
                  if y == 0 and isinstance(k, bytes) and k in need]
    texts = read_texts(raw, TRAIN_KEY, keyed + human_rows)
    by_key = defaultdict(list)
    for r in human_rows:
        by_key[key_of[r]].append(canonical(texts[r]))
    share = dict.fromkeys(rows, 0.0)
    for r in keyed:
        if key_of[r] in by_key:
            share[r] = opening_share(texts[r], by_key[key_of[r]])
    return pd.Series([share[r] for r in rows], index=np.asarray(rows, dtype=np.int64), dtype=float)


# ----------------------------------------------------------------------------------------------- the hold-out
def holdout_mask(labels, sizes, share: float = HOLDOUT_SHARE, seed: int = HOLDOUT_SEED) -> np.ndarray:
    """The hold-out of the fine-tuned detectors: True for the validation texts. In every cell (label, tier =
    min(n_bytes // 1000, 4)), round(share x cell size) texts (ties to even) are drawn without replacement by
    numpy's default_rng([seed, label, tier]); positions are those of the arrays."""
    labels = np.asarray(labels).astype(np.int64)
    tiers = np.minimum(np.asarray(sizes).astype(np.int64) // 1000, 4)
    out = np.zeros(len(labels), dtype=bool)
    for label in np.unique(labels):
        for tier in np.unique(tiers):
            cell = np.flatnonzero((labels == label) & (tiers == tier))
            k = int(round(float(share) * len(cell)))
            if k:
                rng = np.random.default_rng([int(seed), int(label), int(tier)])
                out[rng.choice(cell, size=k, replace=False)] = True
    return out


def read_list(path) -> pd.DataFrame:
    """A list of texts, in the order of the file: a text file with one digest per line, or a CSV file (also .csv.gz)
    with a column text_sha256 and possibly a column role. Returns text_sha256 (and role)."""
    path = Path(path)
    if path.name.lower().endswith((".csv", ".csv.gz")):
        df = pd.read_csv(path, usecols=lambda c: c in ("text_sha256", "role"), dtype=str, keep_default_na=False)
    else:
        df = pd.DataFrame({"text_sha256": path.read_text(encoding="utf-8").split()})
    df["text_sha256"] = df["text_sha256"].str.strip().str.lower()
    return df[df["text_sha256"] != ""].reset_index(drop=True)


def read_digests(path, role: str | None = None) -> set:
    """The digests of a list (read_list); with ``role``, only those of its rows whose column role has that value."""
    df = read_list(path)
    if role is not None and "role" in df:
        df = df[df["role"] == role]
    return set(df["text_sha256"])


# ----------------------------------------------------------------------------------------------- protocols
def build_protocols(test: pd.DataFrame, priority=None):
    """Protocols (a) and (b), each built from the same test texts (those left by step 5): (a) balanced in 1,000-byte
    windows, (b) matched by length; in both the larger class keeps the texts of ``priority`` first, then the smallest
    digests. Returns (in_a, in_b)."""
    return balance_windows(test, priority), match_by_length(test, priority)


def counts(frame: pd.DataFrame, stage: str, keys) -> list:
    """Rows of counts.csv: the AI and Human texts of every dataset of ``keys`` in ``frame`` at ``stage``."""
    rows = []
    for key in keys:
        lab = frame.loc[frame["dataset"] == key, "label"].to_numpy()
        rows.append({"dataset": NAMES.get(key, key), "stage": stage, "ai": int((lab == 1).sum()),
                     "human": int((lab == 0).sum()), "total": int(len(lab))})
    return rows


# ------------------------------------------------------------------------------------------------ the whole run
def select(meta: pd.DataFrame, raw=None, seed: int = SEED, priority: set | None = None, holdout: set | None = None,
           opening_scope: str = "subsample", flagged: set | None = None, order=None, log=print) -> dict:
    """Steps 2 to 6 on the output of scan. The openings of step 5 are measured on the raw files, unless ``flagged``
    gives the digests of the MAGE AI texts to leave out. ``order`` (digests) puts the balanced MAGE texts in its
    order (the others after them, in the order of the raw files) before the hold-out is drawn. Returns {"mage": the
    balanced MAGE texts with in_training_set and role, "test": the test texts left by step 5 with in_a, in_b and
    in_earlier_draw, "counts": the stage counts, "earlier_draw": its digests}."""
    if opening_scope not in ("subsample", "all"):
        raise ValueError("opening_scope is 'subsample' or 'all'")
    stages = counts(meta, "loaded", (TRAIN_KEY,) + TEST_KEYS)
    frame = meta[length_filter(meta)].reset_index(drop=True)                                 # step 2
    stages += counts(frame, "length_filter", (TRAIN_KEY,) + TEST_KEYS)
    frame = frame[deduplicate(frame)].reset_index(drop=True)                                 # step 3
    stages += counts(frame, "dedup", (TRAIN_KEY,) + TEST_KEYS)
    kept, rank = random_draw(frame, seed)                                                    # step 4 at random
    stages += counts(frame[kept], "random_draw", (TRAIN_KEY,) + TEST_KEYS)

    # MAGE: the random draw, the leave-out rule with the windows balanced again, the matching by length
    is_mage = (frame["dataset"] == TRAIN_KEY).to_numpy()
    drawn = frame[kept & is_mage].reset_index(drop=True)
    if flagged is None:
        if opening_scope == "subsample":
            measured = equalize_tiers(frame, kept, rank) & is_mage & (frame["label"].to_numpy() == 1)
        else:
            measured = kept & is_mage & (frame["label"].to_numpy() == 1)
        rows = frame.loc[measured, "row"].to_numpy()
        shares = opening_shares(raw, meta[meta["dataset"] == TRAIN_KEY], rows)
        flagged = set(frame.loc[measured, "text_sha256"].to_numpy()[(shares.reindex(rows).to_numpy()
                                                                      >= OPENING_SHARE)])
        log(f"MAGE openings measured for {len(rows):,} AI texts ({opening_scope}): {len(flagged):,} of at least "
            f"{OPENING_SHARE:.0%} of the text")
    drop = drawn["text_sha256"].isin(flagged).to_numpy() & (drawn["label"].to_numpy() == 1)
    mage = drawn[leave_out(drawn, drop)].reset_index(drop=True)                              # step 5
    mage["in_training_set"] = match_by_length(mage).astype(np.int8)                          # step 6
    if order is not None:
        position = {h: i for i, h in enumerate(order)}
        at = mage["text_sha256"].map(position).to_numpy(dtype=float)
        missing = np.isnan(at)
        at[missing] = len(position) + np.arange(int(missing.sum()))
        mage = mage.iloc[np.argsort(at, kind="stable")].reset_index(drop=True)
        log(f"MAGE: {len(mage) - int(missing.sum()):,} texts in the given order, {int(missing.sum()):,} not in it "
            f"(after them); {len(position) - (len(mage) - int(missing.sum())):,} digests of the order not among them")
    if holdout is None:
        held = holdout_mask(mage["label"], mage["n_bytes"])
    else:
        held = mage["text_sha256"].isin(holdout).to_numpy()
    mage["role"] = np.where(held, "validation", "train")
    log(f"MAGE: {int(drop.sum()):,} AI texts left out by the openings, {len(mage):,} balanced texts, "
        f"{int(mage['in_training_set'].sum()):,} matched by length, {int(held.sum()):,} in the hold-out")

    # test datasets: the leave-out rule, the earlier draw, protocols (a) and (b)
    is_test = frame["dataset"].isin(TEST_KEYS).to_numpy()
    scigen = is_scigen(frame)
    test = frame[is_test & ~scigen].reset_index(drop=True)                                   # step 5
    stages += counts(test, "leave_out", TEST_KEYS)
    earlier = frame[kept & is_test].reset_index(drop=True)
    earlier = earlier[leave_out(earlier, is_scigen(earlier))]
    stages += counts(earlier, "earlier_draw", TEST_KEYS)
    earlier_sha = set(earlier["text_sha256"])
    if priority is not None:
        log(f"earlier draw: {len(earlier_sha & priority):,} of its {len(earlier_sha):,} texts are in the given list "
            f"of {len(priority):,} digests, which is used")
        earlier_sha = priority
    first = test["text_sha256"].isin(earlier_sha).to_numpy()
    in_a, in_b = build_protocols(test, first)                                                # steps 4 and 6
    test["in_a"], test["in_b"] = in_a.astype(np.int8), in_b.astype(np.int8)
    test["in_earlier_draw"] = first.astype(np.int8)
    stages += counts(mage, "balanced", (TRAIN_KEY,)) + counts(test[in_a], "balanced", TEST_KEYS)
    stages += counts(mage[mage["in_training_set"] == 1], "matched", (TRAIN_KEY,))
    stages += counts(test[in_b], "matched", TEST_KEYS)
    log(f"test: {len(test):,} texts after the leave-out rule; protocol (a) {int(in_a.sum()):,}, protocol (b) "
        f"{int(in_b.sum()):,}, both {int((in_a & in_b).sum()):,}")
    return {"mage": mage, "test": test, "counts": pd.DataFrame(stages), "earlier_draw": set(earlier["text_sha256"])}


def write_texts(raw, path, selection: pd.DataFrame, columns, keys, keep_order: bool = False) -> int:
    """Writes the rows of ``selection`` (with the columns dataset and row) with their texts to the CSV file ``path``:
    ``columns`` then text; datasets in the order of ``keys`` (a column dataset is written with the dataset's name),
    rows in the order of the raw files, or with ``keep_order`` in the order of ``selection`` (its texts are then held
    in memory). The digest of every text is checked against its text_sha256. Returns the number of rows written."""
    written = 0
    with open(path, "w", encoding="utf-8", newline="") as fh:
        if keep_order:
            part = selection[selection["dataset"].isin(keys)].copy()
            texts = {key: read_texts(raw, key, part.loc[part["dataset"] == key, "row"]) for key in keys}
            part["text"] = [texts[d][r] for d, r in zip(part["dataset"].tolist(), part["row"].tolist())]
            if [digest(t) for t in part["text"]] != part["text_sha256"].tolist():
                raise RuntimeError("a text differs from the one scanned; were the raw files changed?")
            part["dataset"] = part["dataset"].map(NAMES)
            part[list(columns) + ["text"]].to_csv(fh, index=False, lineterminator="\n")
            return len(part)
        for key in keys:
            sel = selection[selection["dataset"] == key].sort_values("row")
            if sel.empty:
                continue
            rows = sel["row"].to_numpy()
            for start, chunk in iter_texts(raw, key):
                lo, hi = np.searchsorted(rows, [start, start + len(chunk)])
                if hi == lo:
                    continue
                part = sel.iloc[lo:hi].copy()
                part["text"] = chunk["text"].to_numpy(dtype=object)[rows[lo:hi] - start]
                if [digest(t) for t in part["text"]] != part["text_sha256"].tolist():
                    raise RuntimeError(f"{key}: a text differs from the one scanned; were the raw files changed?")
                part["dataset"] = NAMES[key]
                part[list(columns) + ["text"]].to_csv(fh, index=False, header=written == 0, lineterminator="\n")
                written += len(part)
    return written


def prepare(raw, out, seed: int = SEED, priority_file=None, holdout_file=None, opening_scope: str = "subsample",
            all_test: bool = False, check: bool = True, order_file=None, log=print) -> dict:
    """Steps 1 to 6 from the raw files in ``raw``; writes mage.csv, test.csv and counts.csv into ``out``. With
    ``order_file`` (read_list), mage.csv follows its order, and its rows with role = validation, if it has a column
    role, are the hold-out unless ``holdout_file`` is given. Returns the output of select."""
    raw, out = Path(raw), Path(out)
    if check:
        check_raw(raw, log=log)
    order = read_list(order_file) if order_file else None
    holdout = read_digests(holdout_file, "validation") if holdout_file else None
    if holdout is None and order is not None and "role" in order:
        holdout = set(order.loc[order["role"] == "validation", "text_sha256"])
    meta = scan(raw, DEDUP_ORDER, log)
    sets = select(meta, raw, seed, read_digests(priority_file) if priority_file else None, holdout, opening_scope,
                  order=None if order is None else order["text_sha256"].tolist(), log=log)
    out.mkdir(parents=True, exist_ok=True)
    mage, test = sets["mage"], sets["test"]
    n_mage = write_texts(raw, out / "mage.csv", mage, ["text_sha256", "label", "n_bytes", "in_training_set", "role"],
                         (TRAIN_KEY,), keep_order=order is not None)
    if not all_test:
        test = test[(test["in_a"] == 1) | (test["in_b"] == 1)]
    n_test = write_texts(raw, out / "test.csv", test, ["text_sha256", "dataset", "label", "n_bytes", "in_a", "in_b"],
                         TEST_KEYS)
    sets["counts"].to_csv(out / "counts.csv", index=False, lineterminator="\n")
    log(f"written: mage.csv ({n_mage:,} texts), test.csv ({n_test:,} texts) and counts.csv in {out}")
    return sets


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Data preparation of Section III-A of the paper.")
    p.add_argument("--raw", required=True, help="folder of the raw files, one subfolder per dataset key")
    p.add_argument("--out", help="folder of the prepared CSV files (without it, --download only downloads)")
    p.add_argument("--download", action="store_true", help="fetch the missing raw files from their sources first")
    p.add_argument("--seed", type=int, default=SEED, help="seed of part 1 of the random draw (part 2: seed + 1)")
    p.add_argument("--priority", help="digests of the earlier draw (a list, or a CSV file with text_sha256) to use "
                                      "instead of the draw computed again from the raw files")
    p.add_argument("--holdout", help="digests of the hold-out to mark in mage.csv (a list, or a CSV file whose rows "
                                     "with role = validation are taken); without it the hold-out is drawn")
    p.add_argument("--order", help="the order of the rows of mage.csv (a list of digests, or a CSV file with "
                                   "text_sha256; its rows with role = validation are the hold-out unless --holdout "
                                   "is given)")
    p.add_argument("--opening-scope", choices=("subsample", "all"), default="subsample",
                   help="the MAGE AI texts whose openings are measured: those of the subsample of the paper's data "
                        "(default) or all those of the balanced set")
    p.add_argument("--all-test", action="store_true", help="write every test text left by the leave-out rule, not "
                                                           "only those of the two protocols")
    p.add_argument("--no-check", action="store_true", help="do not compare the raw files with those of the paper")
    args = p.parse_args(argv)
    if not (args.download or args.out):
        p.error("give --out, --download or both")
    if args.download:
        download(args.raw)
    if args.out:
        prepare(args.raw, args.out, args.seed, args.priority, args.holdout, args.opening_scope, args.all_test,
                not args.no_check, args.order)
    return 0


if __name__ == "__main__":
    sys.exit(main())

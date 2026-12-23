"""Data preparation (Section III-A of the paper): from the raw files of the six datasets to the CSV files of the
training and test texts that the other modules read. Needs numpy and pandas only.

    python prepare_data.py --download --raw RAW                fetch the raw files from their sources (14 files, 2.2 GB)
    python prepare_data.py --raw RAW --out data                prepare the texts (10 to 20 minutes, 3 GB of memory)
    python prepare_data.py --raw RAW --out data --order ../csv/per_text/mage_texts.csv.gz
                                                               the same, in the order and hold-out of the paper's runs

Raw files: RAW/<key>/<file>. SOURCES gives the source, size and SHA-256 digest of every file used in the paper. A
file that differs is reported, since another version of a dataset gives other texts.

    key             dataset          files                                                           role
    mage            MAGE             train.csv, valid.csv, test.csv                                  training
    gpt_wiki_intro  GPT-wiki-intro   GPT-wiki-intro.csv.zip                                          test
    hc3             HC3              reddit_eli5, open_qa, wiki_csai, medicine, finance (.jsonl)     test
    idmgsp          IDMGSP           classifier_input.zip, ood_gpt3.zip, ood_real.zip                test
    m4gt            M4GT-Bench       SubtaskA.jsonl (subtask A, English)                             test
    raid            RAID             train_none.csv (training split, no adversarial attack)          test

The steps of Section III-A (the numbers are those of the paper's data):

 1. Loading (load_<key>, clean). One row per text, label 1 = AI, 0 = Human. White space at both ends is removed and
    empty texts are dropped. MAGE: its train, valid and test splits as one dataset (MAGE itself marks a human text
    with 1). The model of a MAGE text is its src (domain, setting and generator). GPT-wiki-intro: the Wikipedia
    introduction and the GPT-3 Curie introduction of every topic. HC3: the human and ChatGPT answers of its five
    domains, with the spacing of the Penn Treebank tokenization ("do n't", "books .") undone by fixed rules
    (detokenize_ptb). IDMGSP: classifier_input, ood_gpt3 and ood_real, with every section of a paper as one text.
    M4GT-Bench: labels 0 and 1. RAID: the rows without an attack. The rows keep the order of the raw files, on which
    the random draw depends.
 2. Hybrid texts (hybrid_step, MAGE only). 243,216 of the 281,824 MAGE AI texts continue a human-written opening
    (setting "continuation" in their src).
      The cut (cut_opening gives the details): the opening covers the first PROMPT_WORDS = 30 whitespace words of the
      text, or more when the text shares a longer prefix with a MAGE Human text that begins with the same twelve
      words. The text after the end of the sentence that holds the end of the opening is kept (cut_text). 59,582 texts
      with nothing left are dropped.
      The ten-word check (ten_word_hits): an AI text that still shares a run of ten words (word tokens in lower case)
      with a MAGE Human text of its domain is dropped: 9,273 texts, 622 of them not continuation texts. 174,983 cut
      texts stay.
      The last check, of the balanced texts: step 5.
 3. Length filter. Texts longer than MAX_BYTES = 4,999 bytes (UTF-8) are removed, and the others stay whole.
 4. Deduplication (deduplicate). A text is identified by the SHA-256 digest of its canonical form (canonical, digest:
    Unicode NFC, every run of white space one space, no white space at either end). Of the copies of a text the first
    stays, in the dataset order DEDUP_ORDER (M4GT-Bench, HC3, IDMGSP, RAID, MAGE, GPT-wiki-intro) and then in the
    order of the rows. Every copy of a text found with both labels is removed.
 5. Balancing (MAGE). In every 1,000-byte window (n_bytes // 1000) the larger class is cut at random to the size of
    the smaller one (random_draw): 293,818 texts. numpy's default_rng gives every text of a part of the draw a uniform
    number, in the order of the part's rows (datasets in the listed order, then rows), and in every (dataset, window,
    label) the texts with the smallest numbers stay. Part 1 is M4GT-Bench (seed SEED = 42), part 2 HC3, IDMGSP, RAID,
    MAGE and GPT-wiki-intro (seed 43). The last check (short_pieces) then removes the AI texts that are short
    pieces of MAGE Human texts (254: 5 to 9 words found whole in a Human text of their domain, or 5 to 11 words equal
    to the first words of a Human text) or have no word character (18), each with one Human text (pair_partners):
    293,274 texts, 146,637 per class.
 6. Leave-out rule (test datasets). The 9,000 SCIgen texts of IDMGSP, generated from a grammar, are removed: the
    1,062,979 texts of test set (b), 70.4% of them AI.
 7. Matching by length (match_by_length). In every dataset and at every length in bytes, the larger class is cut to
    the size of the smaller one and keeps its texts with the smallest digests. MAGE: the training set, 244,062 texts.
    Test datasets: test set (a), 325,766 texts. Here the larger class keeps first the 378,806 texts of an earlier
    random draw (the draw of step 5 on the test datasets, the leave-out rule, the windows balanced again by digest).

The test sets were fixed before step 2 was added: their deduplication and the earlier draw use the MAGE texts as
loaded, and a MAGE text that equals a text of test set (b) after step 2 leaves MAGE before its deduplication (95
Human texts, which the deduplication removes anyway, and 10 cut texts).

The hold-out of the fine-tuned classifiers (holdout_mask) is 5% of every cell (label, min(n_bytes // 1000, 4)) of the
293,818 balanced texts, drawn by default_rng([20261120, label, tier]) over the order of the runs, less the texts of the
last check: 14,654 texts. The classifiers learn from the other 278,620. The Human text that leaves with an AI text of
the last check has, if one is left, the same role (train or validation). In the training set it has the same length,
and outside the training set the same window. Of the candidates, the one with the largest digest leaves. The order of
the runs cannot be rebuilt from the raw files: --order gives it (a list of digests, or a CSV file with text_sha256 and
role, such as csv/per_text/mage_texts.csv.gz), and its role column is the hold-out. The 544 texts of the last check are
not in that list. The 38 of them that were in the hold-out are LAST_CHECK_HOLDOUT. Without --order the rows follow the
raw files and the hold-out is drawn over that order, so it is not the paper's (14,664 texts instead of 14,654).

Outputs (in OUT):
  mage.csv    the 293,274 balanced MAGE texts: text_sha256, label, n_bytes, in_training_set (1 for the 244,062 of the
              training set), role (train, or validation for the hold-out: the paper's 14,654 with --order), text. The
              rows follow --order (the rows of the training set in it are its fit order), or the raw files.
  test.csv    the 1,062,979 texts of test set (b): text_sha256, dataset, label, n_bytes, in_a (1 for the 325,766 of
              test set (a)), text. The datasets follow the order of TEST_KEYS, and the rows follow the raw files.
  counts.csv  AI and Human texts of every dataset at every stage (dataset, stage, ai, human, total). Stages of every
              dataset: loaded, length_filter, dedup, matched (the training set, test set (a)). MAGE also has
              continuation, nothing_left, ten_words (ten_words_not_continuation), cut, hybrid_free and test_copies
              before length_filter, and balanced, last_check (last_check_short_piece, last_check_no_word), pool and
              validation (the hold-out) after dedup. The test datasets also have leave_out (test set (b)) and
              earlier_draw after dedup.
Read the files with pandas.read_csv(path, keep_default_na=False), so that a text such as "NA" stays a text.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import shutil
import sys
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

MAX_BYTES = 4999            # step 3: the longest text kept, in bytes (UTF-8)
WINDOW = 1000               # step 5: the width of a balancing window, in bytes
SEED = 42                   # step 5: the seed of part 1 of the random draw (part 2: SEED + 1)
OPENING_WORDS = 12          # step 2: the first words that an AI text and a MAGE Human text must share to be compared
PROMPT_WORDS = 30           # step 2: the human-written opening of a MAGE continuation text, in whitespace words
SHARED_WORDS = 10           # step 2: the run of words that an AI text may not share with a Human text of its domain
SHORT_PIECE = (5, 9, 11)    # step 5: 5 to 9 words found in a Human text, or 5 to 11 words opening one
HOLDOUT_SHARE, HOLDOUT_SEED = 0.05, 20261120   # the hold-out of the fine-tuned classifiers

NAMES = {"mage": "MAGE", "gpt_wiki_intro": "GPT-wiki-intro", "hc3": "HC3", "idmgsp": "IDMGSP", "m4gt": "M4GT-Bench",
         "raid": "RAID"}
TRAIN_KEY = "mage"
TEST_KEYS = ("gpt_wiki_intro", "hc3", "idmgsp", "m4gt", "raid")
# The order of the datasets in the deduplication (the first copy of a text stays) and in the random draw: part 1 of
# the draw holds the first dataset, part 2 the others.
DEDUP_ORDER = ("m4gt", "hc3", "idmgsp", "raid", "mage", "gpt_wiki_intro")
DRAW_PARTS = (("m4gt",), ("hc3", "idmgsp", "raid", "mage", "gpt_wiki_intro"))

# The 38 texts that left with the last check (step 5) and were in the hold-out of the paper's runs (19 AI and 19
# Human texts), by the first 16 hexadecimal digits of their digests. The hold-out was drawn before the last check, over
# an order of the runs that is not stored, so the list of the 293,274 texts cannot give these roles.
LAST_CHECK_HOLDOUT = frozenset((
    "10a9320f9f195258", "265fda17a34611b1", "2bb893766ca6a86d", "3798667541e59028", "3cf379229687a430",
    "4ba0776d8c23721e", "535e272a7f7b8359", "5b33c7d0190887a6", "6e4e3242a8b18466", "a67317ca66e2b6af",
    "ae12dbcd0c764803", "b0861d2c28394579", "b1a233bdee3ba60d", "be0f228d42224f95", "c43e3399c3418812",
    "ca6aa7c108ed2d30", "d406a90687fdbc3d", "e4ab475b2dc8590f", "e57f7807abcbe69a", "e84c538e7fe25073",
    "ec87af5ac852fe4b", "f46868a298240865", "fa37bbaa3d4432c4", "fed39fd7fd877aa7", "fed9bf83421dbaa1",
    "fedd472156397608", "ff0db859dc7a5609", "ff3db157b2505005", "ff68cee74108174e", "ff6f7d29cdab3af3",
    "ff923ec13d0e4188", "ff98dada3d0cda8f", "ff98e0620c3f4ca5", "ffab191ab2fbc924", "ffaee1c83ab04918",
    "ffd1582ae34b75d7", "ffd3b65087b3c760", "fff5665540354940"))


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
    there is kept. A new file is written as <name>.part and renamed when it is complete."""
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


# --------------------------------------------------------------------------- canonical form, digest, word tokens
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


def word_tokens(text: str) -> list:
    """The words of a text for the checks of step 2 and the last check: the runs of word characters of its canonical
    form, in lower case."""
    return _WORD.findall(canonical(text).lower())


def opening_key(text: str):
    """The first OPENING_WORDS words of a text (runs of word characters, in lower case) as an 8-byte key, or None for
    a text with fewer words. An AI text is compared with the Human texts of the same key only."""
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
    """The records of a JSON Lines file in blocks of ``batch`` (empty lines skipped). The size of a block changes the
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
    """MAGE: the rows of train.csv, valid.csv and test.csv (in this order) with label 0 (machine) or 1 (human). The
    model of a text is its src, such as yelp_human or hswag_machine_topical_gpt-3.5-trubo."""
    for split in ("train", "valid", "test"):
        for chunk in pd.read_csv(Path(folder) / f"{split}.csv", usecols=["text", "label", "src"], dtype=str,
                                 keep_default_na=False, chunksize=100_000, encoding="utf-8-sig"):
            lab = chunk["label"].str.strip()
            ok = lab.isin(["0", "1"]).to_numpy()
            yield _frame(chunk["text"].to_numpy(dtype=object)[ok], (lab == "0").to_numpy()[ok],
                         chunk["src"].to_numpy(dtype=object)[ok])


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
    """HC3: the five domains in this order. Every question gives its human answers, then its ChatGPT answers, and
    every answer is detokenized (detokenize_ptb)."""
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
    """IDMGSP: classifier_input (train, test), ood_gpt3 (train, test) and ood_real (test). Every file gives the
    abstracts, then the introductions, then the conclusions. ood_gpt3 holds AI papers and ood_real Human papers, while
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
    """RAID: the rows of train_none.csv without an attack (attack "none"). The model "human" marks a Human text."""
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
    """(row, block of cleaned rows) for dataset ``key``, where row is the position of the block's first text among the
    loaded texts of the dataset."""
    row = 0
    for chunk in LOADERS[key](Path(raw) / key):
        chunk = clean(chunk)
        yield row, chunk
        row += len(chunk)


def scan(raw, keys, log=print) -> pd.DataFrame:
    """Step 1 for the datasets ``keys``: one row per loaded text with dataset, row (its position in the dataset),
    label, n_bytes, text_sha256 and model. No text is kept."""
    frames = []
    for key in keys:
        parts = []
        for row, chunk in iter_texts(raw, key):
            texts = chunk["text"].tolist()
            parts.append(pd.DataFrame({"dataset": key, "row": np.arange(row, row + len(texts), dtype=np.int64),
                                       "label": chunk["label"].to_numpy(dtype=np.int8),
                                       "n_bytes": np.fromiter(map(n_bytes, texts), dtype=np.int64, count=len(texts)),
                                       "text_sha256": [digest(t) for t in texts],
                                       "model": chunk["model"].astype(str)}))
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


# ---------------------------------------------------------------------------------------- step 2: hybrid texts
_SRC = re.compile(r"^(.*)_machine_(continuation|topical|specified)_(.*)$")
_NONSPACE = re.compile(r"\S+")
_CLOSERS = "\"'\u201c\u201d\u2018\u2019)\\]"
_END_WORD = re.compile(r"[.!?\u2026]+[" + _CLOSERS + r"]*$")
_LINE_BREAK = re.compile("[\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")


def mage_src(src: str):
    """(domain, setting) of a MAGE src: setting continuation, topical or specified for an AI text, human for a Human
    text."""
    m = _SRC.match(src)
    if m:
        return m.group(1), m.group(2)
    if src.endswith("_human"):
        return src[:-len("_human")], "human"
    return src, "other"


def cut_text(s: str, words: int):
    """The cut after an opening of the first ``words`` whitespace words of the stripped text s: the position in s of
    the first word after the end of the sentence that holds the opening's last word, or None when nothing follows.
    A sentence ends after a word that ends with . ! ? or an ellipsis (closing quotes or brackets may follow), or where
    the white space after a word holds a line break."""
    spans = [m.span() for m in _NONSPACE.finditer(s)]
    if words >= len(spans):
        return None
    for j in range(max(0, words - 1), len(spans) - 1):
        a, b = spans[j]
        if _END_WORD.search(s, a, b) or _LINE_BREAK.search(s, b, spans[j + 1][0]):
            return spans[j + 1][0]
    return None


def aligned_reach(human_words, ai_words, n_prompt: int, max_offset: int = 5) -> int:
    """The index in ``ai_words`` of the last word aligned with one of the first ``n_prompt`` of ``human_words``
    (difflib matching blocks at most ``max_offset`` words off the diagonal), or -1 when none is aligned."""
    reach = -1
    for a, b, size in difflib.SequenceMatcher(None, human_words, ai_words, autojunk=False).get_matching_blocks():
        if size == 0 or a >= n_prompt or abs(b - a) > max_offset:
            continue
        reach = max(reach, b + (min(a + size, n_prompt) - 1 - a))
    return reach


def cut_opening(s: str, humans: dict):
    """The cut of a MAGE continuation text (step 2) on its stripped text s: the position in s where the kept text
    begins, or None when nothing is left. ``humans`` maps an opening_key to the canonical forms of the MAGE Human
    texts with that key, in the order of the rows. The first of them with the longest common prefix is the source. The
    opening covers the first PROMPT_WORDS whitespace words, or the words of that prefix if more, or, when the text
    does not begin with the source's first PROMPT_WORDS words, up to the last word aligned with them (aligned_reach).
    The cut follows the end of the sentence that holds the end of the opening (cut_text). While the kept text begins
    with the opening of a Human text (the same key and a common prefix), it is cut again after that prefix."""
    c = canonical(s)
    key = opening_key(s)
    best, source = 0, None
    for h in humans.get(key, ()) if key is not None else ():
        n = _common_prefix(c, h)
        if n > best:
            best, source = n, h
    words = PROMPT_WORDS
    if source is not None:
        words = max(words, len(c[:best].split()))
        prompt = source.split()[:PROMPT_WORDS]
        if not c.startswith(" ".join(prompt)):
            reach = aligned_reach([w.lower() for w in source.split()[:80]], c.lower().split()[:80], len(prompt))
            words = max(words, reach + 1)
    at = cut_text(s, words)
    while at is not None:
        rest = s[at:]
        key = opening_key(rest)
        if key is None or key not in humans:
            break
        c = canonical(rest)
        best = max(_common_prefix(c, h) for h in humans[key])
        if best <= 0:
            break
        step = cut_text(rest, len(c[:best].split()))
        at = None if step is None else at + step
    return at


# The ten-word check hashes every run of SHARED_WORDS words to 64 bits, salted with the MAGE domain of its text. The
# constants are those of the paper's runs. Two different runs of words have the same hash with a probability of 2^-64.
_RUN_K = np.array([0x579E7ED959ECBAE3, 0x1AB14F5783EB7FF3, 0xAD98F55BDB3B486F, 0x1422A5DEC5A97B3F,
                   0x62A878BA8197C863, 0x76BE3D922198CCD7, 0x4932B45DECC61145, 0xCA3DE75812E2E06F,
                   0xB39C320F9C79E139, 0xC3E4B25E8592D2E5], dtype=np.uint64)
_WORD_HASH: dict = {}


def _h64(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def domain_salt(domain: str) -> int:
    """The salt of a MAGE domain in the hashes of runs of words."""
    return _h64(("domain:" + domain).encode("utf-8"))


def word_hashes(tokens) -> np.ndarray:
    """The 64-bit hash (blake2b) of every word token."""
    if len(_WORD_HASH) > 500_000:
        _WORD_HASH.clear()
    out = []
    for w in tokens:
        h = _WORD_HASH.get(w)
        if h is None:
            h = _WORD_HASH[w] = _h64(w.encode("utf-8"))
        out.append(h)
    return np.array(out, dtype=np.uint64)


def _mix(x: np.ndarray) -> np.ndarray:
    x = x ^ (x >> np.uint64(30))
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> np.uint64(27))
    x = x * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def run_hashes(hashes, salts):
    """The salted hashes of every run of SHARED_WORDS words that lies inside one text of a batch. ``hashes`` holds the
    word hashes of every text and ``salts`` the domain salt of every text. Returns (run hashes, index of the text)."""
    lens = np.fromiter((len(h) for h in hashes), dtype=np.int64, count=len(hashes))
    k, n = SHARED_WORDS, int(lens.sum())
    if n < k:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int64)
    w = np.concatenate(hashes)
    m = n - k + 1
    acc = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(k):
            acc += w[j:j + m] * _RUN_K[j]
    text = np.repeat(np.arange(len(hashes), dtype=np.int64), lens)[:m]
    end = np.repeat(np.cumsum(lens), lens)[:m]
    at = np.flatnonzero(np.arange(m) + k <= end)
    with np.errstate(over="ignore"):
        return _mix(acc[at] ^ np.asarray(salts, dtype=np.uint64)[text[at]]), text[at]


def ten_word_hits(hashes, salts, human_runs: np.ndarray) -> np.ndarray:
    """The texts of a batch (indices) with a run of SHARED_WORDS words whose salted hash is among ``human_runs`` (the
    sorted hashes of the runs of the MAGE Human texts)."""
    g, text = run_hashes(hashes, salts)
    if len(g) == 0 or len(human_runs) == 0:
        return np.zeros(0, dtype=np.int64)
    pos = np.minimum(np.searchsorted(human_runs, g), len(human_runs) - 1)
    return np.unique(text[human_runs[pos] == g])


def short_pieces(candidates, human, human_domain) -> set:
    """The last check of step 5 on the AI texts ``candidates`` ((index, domain, word tokens) of texts of 5 to 11 words):
    the indices of those whose words are found whole, as consecutive words, in a MAGE Human text of their domain (5 to
    9 words), or are the first words of a MAGE Human text (5 to 11 words). ``human`` holds the canonical forms of the
    MAGE Human texts and ``human_domain`` their domains."""
    lo, hi_inside, hi_first = SHORT_PIECE
    first, inside, starts = {}, {}, {}
    for idx, dom, toks in candidates:
        toks = tuple(toks)
        if lo <= len(toks) <= hi_first:
            first.setdefault(toks, []).append(idx)
        if lo <= len(toks) <= hi_inside:
            inside.setdefault((dom, toks), []).append(idx)
            starts.setdefault(dom, {}).setdefault(toks[0], set()).add(len(toks))
    first_lengths = sorted({len(t) for t in first})
    found = set()
    for c, dom in zip(human, human_domain):
        toks = _WORD.findall(c.lower())
        for n in first_lengths:
            if len(toks) >= n and tuple(toks[:n]) in first:
                found.update(first[tuple(toks[:n])])
        lengths_of = starts.get(dom)
        if lengths_of:
            for i, w in enumerate(toks):
                for n in lengths_of.get(w, ()):
                    hit = inside.get((dom, tuple(toks[i:i + n])))
                    if hit:
                        found.update(hit)
    return found


def hybrid_step(raw, log=print):
    """Steps 1 and 2 for MAGE. Returns (meta, hybrid). meta: one row per loaded MAGE text as scan gives it (the texts
    before step 2). hybrid: the same rows with domain, setting, status (human, kept (an AI text that is not a
    continuation text), cut, nothing_left or ten_words), cut_at (the position in the loaded text where the text of
    step 2 begins, or -1 for a dropped text), n_bytes and text_sha256 of that text, and last (no_word or short_piece:
    the AI texts that the last check of step 5 removes if they are balanced texts). No text is kept."""
    # the MAGE Human texts: their canonical forms (by opening key) and the hashes of their runs of ten words
    human, human_domain, by_key, runs, batch, salts, salt_of = [], [], {}, [], [], [], {}
    for _, chunk in iter_texts(raw, TRAIN_KEY):
        for t, y, src in zip(chunk["text"].tolist(), chunk["label"].tolist(), chunk["model"].tolist()):
            if y != 0:
                continue
            c = canonical(t)
            dom = mage_src(src)[0]
            key = opening_key(t)
            if key is not None:
                by_key.setdefault(key, []).append(c)
            human.append(c)
            human_domain.append(dom)
            batch.append(word_hashes(_WORD.findall(c.lower())))
            salts.append(salt_of.setdefault(dom, domain_salt(dom)))
            if len(batch) == 20_000:
                runs.append(np.unique(run_hashes(batch, salts)[0]))
                batch, salts = [], []
    if batch:
        runs.append(np.unique(run_hashes(batch, salts)[0]))
    human_runs = np.concatenate(runs) if runs else np.zeros(0, dtype=np.uint64)
    del runs, batch, salts
    human_runs.sort()                                   # in place: np.unique would hold two more copies
    if len(human_runs):
        new = np.empty(len(human_runs), dtype=bool)
        new[0] = True
        np.not_equal(human_runs[1:], human_runs[:-1], out=new[1:])
        human_runs = human_runs[new]
        del new
    log(f"MAGE: {len(human):,} Human texts, {len(human_runs):,} distinct runs of ten words")

    # every MAGE text: the cut, then the ten-word check of the AI texts
    parts, flagged, short, pending = [], [], [], ([], [], [])
    row = 0
    for _, chunk in iter_texts(raw, TRAIN_KEY):
        n = len(chunk)
        sha0, nb0, sha, nb = [], np.zeros(n, np.int64), [], np.zeros(n, np.int64)
        dom_col, set_col, status, last = [], [], [], []
        cut_at = np.zeros(n, np.int64)
        for i, (t, y, src) in enumerate(zip(chunk["text"].tolist(), chunk["label"].tolist(),
                                            chunk["model"].tolist())):
            c0 = canonical(t)
            sha0.append(hashlib.sha256(c0.encode("utf-8")).hexdigest())
            nb0[i] = n_bytes(t)
            dom, setting = mage_src(src)
            dom_col.append(dom)
            set_col.append(setting)
            last.append("")
            if y == 0:
                status.append("human")
                sha.append(sha0[-1])
                nb[i] = nb0[i]
                continue
            at = cut_opening(t, by_key) if setting == "continuation" else 0
            if at is None:
                status.append("nothing_left")
                sha.append("")
                nb[i], cut_at[i] = -1, -1
                continue
            v = t[at:]
            c = canonical(v) if at else c0
            toks = _WORD.findall(c.lower())
            status.append("cut" if setting == "continuation" else "kept")
            sha.append(hashlib.sha256(c.encode("utf-8")).hexdigest())
            nb[i], cut_at[i] = n_bytes(v), at
            if not toks:
                last[-1] = "no_word"
            elif SHORT_PIECE[0] <= len(toks) <= SHORT_PIECE[2]:
                short.append((row + i, dom, toks))
            pending[0].append(word_hashes(toks))
            pending[1].append(salt_of.setdefault(dom, domain_salt(dom)))
            pending[2].append(row + i)
            if len(pending[0]) == 10_000:
                flagged.extend(np.asarray(pending[2])[ten_word_hits(pending[0], pending[1], human_runs)].tolist())
                pending = ([], [], [])
        parts.append(pd.DataFrame({"row": np.arange(row, row + n, dtype=np.int64),
                                   "label": chunk["label"].to_numpy(dtype=np.int8), "n_bytes0": nb0,
                                   "sha0": sha0, "src": chunk["model"].astype(str).to_numpy(dtype=object),
                                   "domain": dom_col, "setting": set_col, "status": status, "cut_at": cut_at,
                                   "n_bytes": nb, "text_sha256": sha, "last": last}))
        row += n
    if pending[0]:
        flagged.extend(np.asarray(pending[2])[ten_word_hits(pending[0], pending[1], human_runs)].tolist())
    del human_runs, by_key
    _WORD_HASH.clear()
    hybrid = pd.concat(parts, ignore_index=True)
    del parts
    ten = np.zeros(len(hybrid), dtype=bool)
    ten[np.asarray(flagged, dtype=np.int64)] = True
    hybrid.loc[ten, "status"] = "ten_words"
    hybrid.loc[ten, ["cut_at", "n_bytes"]] = -1
    hybrid.loc[ten, "text_sha256"] = ""
    hybrid.loc[ten, "last"] = ""
    pieces = short_pieces([s for s in short if not ten[s[0]]], human, human_domain)
    hybrid.loc[np.asarray(sorted(pieces), dtype=np.int64), "last"] = "short_piece"
    del human, human_domain, short
    st = hybrid["status"]
    log(f"MAGE step 2: {int((hybrid['setting'] == 'continuation').sum()):,} continuation texts, "
        f"{int((st == 'nothing_left').sum()):,} with nothing left, {int((st == 'ten_words').sum()):,} dropped by the "
        f"ten-word check, {int((st == 'cut').sum()):,} cut texts kept. {int(st.isin(('kept', 'cut')).sum()):,} AI "
        f"and {int((st == 'human').sum()):,} Human texts are left")
    meta = pd.DataFrame({"dataset": TRAIN_KEY, "row": hybrid["row"], "label": hybrid["label"],
                         "n_bytes": hybrid["n_bytes0"], "text_sha256": hybrid["sha0"], "model": hybrid["src"]})
    hybrid = hybrid.drop(columns=["n_bytes0", "sha0"])
    log(f"MAGE: {len(meta):,} texts loaded (AI {int(meta['label'].sum()):,})")
    return meta, hybrid


# ------------------------------------------------------------------------------------------ steps 3 and 4
def length_filter(frame: pd.DataFrame, max_bytes: int = MAX_BYTES) -> np.ndarray:
    """Step 3: True for the texts of at most ``max_bytes`` bytes."""
    return frame["n_bytes"].to_numpy() <= max_bytes


def _codes(datasets, order) -> np.ndarray:
    """The position of every dataset key in ``order`` (-1 for a key that is not in it)."""
    pos = {k: i for i, k in enumerate(order)}
    return np.fromiter((pos.get(d, -1) for d in datasets), dtype=np.int64, count=len(datasets))


def deduplicate(frame: pd.DataFrame, order=DEDUP_ORDER) -> np.ndarray:
    """Step 4: True for the texts that stay. Of the texts with the same digest the first stays (datasets in
    ``order``, then rows). Every copy of a digest that occurs with both labels is removed."""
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
    smaller one. The texts of the larger class stay in this order: those of ``priority`` (a boolean array) first,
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
    """As many Human as AI texts in every (dataset, window = n_bytes // width), without chance: the larger class keeps
    the texts of ``priority`` first, then those with the smallest digests."""
    return _balance(frame, frame["n_bytes"].to_numpy() // width, priority)


def match_by_length(frame: pd.DataFrame, priority=None) -> np.ndarray:
    """Step 7: as many Human as AI texts at every length in bytes of every dataset. The larger class keeps the texts
    of ``priority`` first, then those with the smallest digests."""
    return _balance(frame, frame["n_bytes"].to_numpy(), priority)


def random_balance(frame: pd.DataFrame, seed: int, datasets, width: int = WINDOW):
    """One part of the random draw of step 5, over the texts of ``datasets``: numpy's default_rng(seed) gives every
    text a uniform number in the order of the part's rows (datasets in the order of ``datasets``, then rows). In every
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
    """Step 5 at random: the parts of DRAW_PARTS drawn by random_balance with seeds seed, seed + 1, ... Returns
    (kept, rank) over ``frame``."""
    kept, rank = np.zeros(len(frame), dtype=bool), np.full(len(frame), -1, dtype=np.int64)
    for i, datasets in enumerate(parts):
        k, r = random_balance(frame, seed + i, datasets, width)
        inside = r >= 0
        kept[inside], rank[inside] = k[inside], r[inside]
    return kept, rank


def leave_out(frame: pd.DataFrame, drop, width: int = WINDOW) -> np.ndarray:
    """True for the texts that stay when the texts of ``drop`` are removed and the windows are balanced again
    (balance_windows: the texts with the smallest digests stay)."""
    idx = np.flatnonzero(~np.asarray(drop, dtype=bool))
    keep = np.zeros(len(frame), dtype=bool)
    keep[idx[balance_windows(frame.iloc[idx], width=width)]] = True
    return keep


def is_scigen(frame: pd.DataFrame) -> np.ndarray:
    """Step 6: the SCIgen texts of IDMGSP (generated from a grammar, not by a language model)."""
    return ((frame["dataset"] == "idmgsp") & (frame["label"] == 1) & (frame["model"] == "scigen")).to_numpy()


def pair_partners(mage: pd.DataFrame, drop) -> np.ndarray:
    """The Human texts that leave with the AI texts of ``drop`` in the last check of step 5, one each, the AI texts
    taken in the order of the rows: for an AI text of the training set (in_training_set 1), a Human text of the
    training set of the same length in bytes, and for another AI text, a Human text outside the training set in the
    same 1,000-byte window. Among the candidates left, those of the AI text's role come first, and of these the one
    with the largest digest. Returns a boolean mask of the Human texts."""
    nb = mage["n_bytes"].to_numpy()
    in_c = mage["in_training_set"].to_numpy() == 1
    role = mage["role"].to_numpy(dtype=object)
    sha = mage["text_sha256"].to_numpy(dtype=object)

    def group(i):
        return (True, int(nb[i])) if in_c[i] else (False, int(nb[i]) // WINDOW)

    candidates = {}
    for i in np.flatnonzero(mage["label"].to_numpy() == 0):
        candidates.setdefault(group(i), []).append(i)
    for g in candidates:
        candidates[g].sort(key=lambda i: sha[i], reverse=True)
    taken = np.zeros(len(mage), dtype=bool)
    for i in np.flatnonzero(np.asarray(drop, dtype=bool)):
        left = [j for j in candidates.get(group(i), ()) if not taken[j]]
        if not left:
            raise RuntimeError("no Human text to leave with an AI text of the last check")
        same = [j for j in left if role[j] == role[i]]
        taken[(same or left)[0]] = True
    return taken


# ----------------------------------------------------------------------------------------------- the hold-out
def holdout_mask(labels, sizes, share: float = HOLDOUT_SHARE, seed: int = HOLDOUT_SEED) -> np.ndarray:
    """The hold-out of the fine-tuned classifiers: True for the validation texts. In every cell (label, tier =
    min(n_bytes // 1000, 4)), round(share x cell size) texts (ties to even) are drawn without replacement by
    numpy's default_rng([seed, label, tier]). The positions are those of the arrays."""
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


# ------------------------------------------------------------------------------------------------ the whole run
def counts(frame: pd.DataFrame, stage: str, keys) -> list:
    """Rows of counts.csv: the AI and Human texts of every dataset of ``keys`` in ``frame`` at ``stage``."""
    rows = []
    for key in keys:
        lab = frame.loc[frame["dataset"] == key, "label"].to_numpy()
        rows.append({"dataset": NAMES.get(key, key), "stage": stage, "ai": int((lab == 1).sum()),
                     "human": int((lab == 0).sum()), "total": int(len(lab))})
    return rows


def _put_in_order(frame: pd.DataFrame, order) -> pd.DataFrame:
    """The rows of ``frame`` in the order of the digests ``order``, and the others after them, in their own order."""
    position = {h: i for i, h in enumerate(order)}
    at = np.array([position.get(h, np.nan) for h in frame["text_sha256"]], dtype=float)
    missing = np.isnan(at)
    at[missing] = len(position) + np.arange(int(missing.sum()))
    return frame.iloc[np.argsort(at, kind="stable")].reset_index(drop=True)


def select(meta: pd.DataFrame, hybrid: pd.DataFrame, order=None, roles: dict | None = None, log=print) -> dict:
    """Steps 3 to 7. ``meta`` has one row per loaded text of the six datasets (MAGE before step 2), and ``hybrid`` is
    the output of step 2 (hybrid_step). ``order`` holds digests that give the order of the MAGE rows, and ``roles`` is
    {digest: role} of the hold-out (the role column of the --order list). Returns a dictionary with "mage" (the
    293,274 MAGE texts with cut_at, in_training_set and role, in the order of the rows of mage.csv), "test" (the
    1,062,979 texts of test set (b) with in_a), "counts" (the stage counts) and "balanced" (the 293,818 balanced MAGE
    texts before the last check, with last, in_training_set, role and left (the texts of the last check))."""
    keys = (TRAIN_KEY,) + TEST_KEYS
    stages = counts(meta, "loaded", keys)
    st, cont = hybrid["status"], (hybrid["setting"] == "continuation").to_numpy()

    def mage_row(stage, ai, human=0):
        return {"dataset": NAMES[TRAIN_KEY], "stage": stage, "ai": int(ai), "human": int(human),
                "total": int(ai) + int(human)}

    stages += [mage_row("continuation", cont.sum()), mage_row("nothing_left", (st == "nothing_left").sum()),
               mage_row("ten_words", (st == "ten_words").sum()),
               mage_row("ten_words_not_continuation", ((st == "ten_words") & ~cont).sum()),
               mage_row("cut", (st == "cut").sum()),
               mage_row("hybrid_free", st.isin(("kept", "cut")).sum(), (st == "human").sum())]

    # the test datasets, deduplicated and drawn with the MAGE texts as loaded
    frame = meta[length_filter(meta)].reset_index(drop=True)
    stages += counts(frame, "length_filter", TEST_KEYS)
    frame = frame[deduplicate(frame)].reset_index(drop=True)
    stages += counts(frame, "dedup", TEST_KEYS)
    before_mage = {k: set(frame.loc[frame["dataset"] == k, "text_sha256"]) for k in ("hc3", "idmgsp", "raid")}
    kept, _ = random_draw(frame)
    is_test = frame["dataset"].isin(TEST_KEYS).to_numpy()
    test = frame[is_test & ~is_scigen(frame)].reset_index(drop=True)                          # step 6: test set (b)
    stages += counts(test, "leave_out", TEST_KEYS)
    earlier = frame[kept & is_test].reset_index(drop=True)
    earlier = earlier[leave_out(earlier, is_scigen(earlier))]
    stages += counts(earlier, "earlier_draw", TEST_KEYS)
    first = test["text_sha256"].isin(set(earlier["text_sha256"])).to_numpy()
    test["in_a"] = match_by_length(test, first).astype(np.int8)                               # step 7: test set (a)
    stages += counts(test[test["in_a"] == 1], "matched", TEST_KEYS)
    test = test[["dataset", "row", "label", "n_bytes", "text_sha256", "in_a"]]
    log(f"test set (b): {len(test):,} texts ({test['label'].mean():.1%} AI), test set (a): "
        f"{int(test['in_a'].sum()):,} texts, earlier draw: {len(earlier):,}")
    del frame, earlier, kept, is_test, first

    # MAGE after step 2, without the texts of test set (b)
    m = hybrid[st.isin(("human", "kept", "cut")).to_numpy()]
    m = pd.DataFrame({"dataset": TRAIN_KEY, "row": m["row"], "label": m["label"], "n_bytes": m["n_bytes"],
                      "text_sha256": m["text_sha256"], "model": m["src"], "cut_at": m["cut_at"], "last": m["last"]})
    copy = m["text_sha256"].isin(set(test["text_sha256"])).to_numpy()
    stages += counts(m[copy], "test_copies", (TRAIN_KEY,))
    frame = pd.concat([meta[meta["dataset"] != TRAIN_KEY], m[~copy]], ignore_index=True)
    del m
    frame = frame[length_filter(frame)].reset_index(drop=True)                                  # step 3
    stages += counts(frame, "length_filter", (TRAIN_KEY,))
    frame = frame[deduplicate(frame)].reset_index(drop=True)                                    # step 4
    stages += counts(frame, "dedup", (TRAIN_KEY,))
    same = all(set(frame.loc[frame["dataset"] == k, "text_sha256"]) == v for k, v in before_mage.items())
    log(f"MAGE: {int((frame['dataset'] == TRAIN_KEY).sum()):,} texts after the deduplication. HC3, IDMGSP and RAID, "
        f"before MAGE in part 2 of the draw, are {'as' if same else 'NOT as'} in the draw of the test sets")
    kept, _ = random_draw(frame)                                                                # step 5
    bal = frame[kept & (frame["dataset"] == TRAIN_KEY).to_numpy()].reset_index(drop=True)
    del frame, kept
    bal["cut_at"] = bal["cut_at"].astype(np.int64)
    bal = bal[["dataset", "row", "label", "n_bytes", "text_sha256", "cut_at", "last"]]
    stages += counts(bal, "balanced", (TRAIN_KEY,))
    bal["in_training_set"] = match_by_length(bal).astype(np.int8)
    if order is not None:
        bal = _put_in_order(bal, order)
        n_in = int(bal["text_sha256"].isin(set(order)).sum())
        log(f"MAGE: {n_in:,} of the {len(bal):,} balanced texts in the given order, the others after them")
    if roles is not None:
        bal["role"] = [roles.get(h) or ("validation" if h[:16] in LAST_CHECK_HOLDOUT else "train")
                       for h in bal["text_sha256"]]
    else:
        bal["role"] = np.where(holdout_mask(bal["label"], bal["n_bytes"]), "validation", "train")

    # the last check, then the matching by length
    drop = ((bal["label"] == 1) & (bal["last"] != "")).to_numpy()
    partner = pair_partners(bal, drop)
    bal["left"] = (drop | partner).astype(np.int8)
    stages += [mage_row("last_check", drop.sum(), partner.sum()),
               mage_row("last_check_short_piece", (drop & (bal["last"] == "short_piece").to_numpy()).sum()),
               mage_row("last_check_no_word", (drop & (bal["last"] == "no_word").to_numpy()).sum())]
    mage = bal[bal["left"] == 0].drop(columns=["last", "left"]).reset_index(drop=True)
    stages += counts(mage, "pool", (TRAIN_KEY,))
    in_c = match_by_length(mage)                                                                # step 7
    if not (in_c == (mage["in_training_set"] == 1).to_numpy()).all():
        log("note: the matching of the pool differs from that of the balanced texts less the last check")
    mage["in_training_set"] = in_c.astype(np.int8)
    stages += counts(mage[in_c], "matched", (TRAIN_KEY,)) + counts(mage[mage["role"] == "validation"], "validation",
                                                                   (TRAIN_KEY,))
    log(f"MAGE: {len(bal):,} balanced texts, {int(drop.sum()):,} AI texts of the last check with as many Human texts, "
        f"{len(mage):,} left, {int(in_c.sum()):,} matched by length, {int((mage['role'] == 'validation').sum()):,} in "
        f"the hold-out")
    names = list(NAMES.values())
    order_of = {s: i for i, s in enumerate(["loaded", "continuation", "nothing_left", "ten_words",
                                             "ten_words_not_continuation", "cut", "hybrid_free", "test_copies",
                                             "length_filter", "dedup", "leave_out", "earlier_draw", "balanced",
                                             "last_check", "last_check_short_piece", "last_check_no_word", "pool",
                                             "matched", "validation"])}
    table = pd.DataFrame(stages)
    table = table.iloc[np.lexsort((table["stage"].map(order_of).to_numpy(),
                                   table["dataset"].map(names.index).to_numpy()))].reset_index(drop=True)
    return {"mage": mage, "test": test, "counts": table, "balanced": bal}


def write_texts(raw, path, selection: pd.DataFrame, columns, keys, keep_order: bool = False) -> int:
    """Writes the rows of ``selection`` (with the columns dataset and row, and cut_at for MAGE) with their texts to
    the CSV file ``path``: ``columns``, then text. The text of a row is its loaded text from the position cut_at on
    (the text of step 2). Datasets in the order of ``keys`` (a column dataset is written with the dataset's name) and
    rows in the order of the raw files, or with ``keep_order`` in the order of ``selection`` (its texts are then held
    in memory). The digest of every text is checked against its text_sha256. Returns the number of rows written."""

    def parts(key, sel):
        sel = sel.sort_values("row")
        rows = sel["row"].to_numpy()
        for start, chunk in iter_texts(raw, key):
            lo, hi = np.searchsorted(rows, [start, start + len(chunk)])
            if hi == lo:
                continue
            part = sel.iloc[lo:hi].copy()
            texts = chunk["text"].to_numpy(dtype=object)[rows[lo:hi] - start]
            if "cut_at" in part:
                texts = [t[int(c):] for t, c in zip(texts, part["cut_at"])]
            part["text"] = list(texts)
            if [digest(t) for t in part["text"]] != part["text_sha256"].tolist():
                raise RuntimeError(f"{key}: a text differs from the one scanned. Were the raw files changed?")
            part["dataset"] = NAMES[key]
            yield part

    written = 0
    with open(path, "w", encoding="utf-8", newline="") as fh:
        if keep_order:
            sel = selection.assign(_at=np.arange(len(selection)))
            done = pd.concat([p for key in keys for p in parts(key, sel[sel["dataset"] == key])])
            done = done.sort_values("_at")
            done[list(columns) + ["text"]].to_csv(fh, index=False, lineterminator="\n")
            return len(done)
        for key in keys:
            for part in parts(key, selection[selection["dataset"] == key]):
                part[list(columns) + ["text"]].to_csv(fh, index=False, header=written == 0, lineterminator="\n")
                written += len(part)
    return written


def prepare(raw, out, order_file=None, check: bool = True, log=print) -> dict:
    """Steps 1 to 7 from the raw files in ``raw``. Writes mage.csv, test.csv and counts.csv into ``out``. With
    ``order_file`` (read_list), mage.csv follows its order and its role column, if it has one, is the hold-out.
    Returns the output of select, with the output of hybrid_step as "hybrid"."""
    raw, out = Path(raw), Path(out)
    if check:
        check_raw(raw, log=log)
    order = read_list(order_file) if order_file else None
    roles = dict(zip(order["text_sha256"], order["role"])) if order is not None and "role" in order else None
    mage_meta, hybrid = hybrid_step(raw, log)
    meta = pd.concat([scan(raw, [k for k in DEDUP_ORDER if k != TRAIN_KEY], log), mage_meta], ignore_index=True)
    del mage_meta
    sets = select(meta, hybrid, order=None if order is None else order["text_sha256"].tolist(), roles=roles, log=log)
    del meta
    sets["hybrid"] = hybrid
    out.mkdir(parents=True, exist_ok=True)
    n_mage = write_texts(raw, out / "mage.csv", sets["mage"],
                         ["text_sha256", "label", "n_bytes", "in_training_set", "role"], (TRAIN_KEY,), keep_order=True)
    n_test = write_texts(raw, out / "test.csv", sets["test"], ["text_sha256", "dataset", "label", "n_bytes", "in_a"],
                         TEST_KEYS)
    sets["counts"].to_csv(out / "counts.csv", index=False, lineterminator="\n")
    log(f"written: mage.csv ({n_mage:,} texts), test.csv ({n_test:,} texts) and counts.csv in {out}")
    return sets


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Data preparation of Section III-A of the paper.")
    p.add_argument("--raw", required=True, help="folder of the raw files, one subfolder per dataset key")
    p.add_argument("--out", help="folder of the prepared CSV files (without it, --download only downloads)")
    p.add_argument("--download", action="store_true", help="fetch the missing raw files from their sources first")
    p.add_argument("--order", help="the order of the rows of mage.csv: a list of digests, or a CSV file with "
                                   "text_sha256 and possibly role (the hold-out), such as "
                                   "csv/per_text/mage_texts.csv.gz")
    p.add_argument("--no-check", action="store_true", help="do not compare the raw files with those of the paper")
    args = p.parse_args(argv)
    if not (args.download or args.out):
        p.error("give --out, --download or both")
    if args.download:
        download(args.raw)
    if args.out:
        prepare(args.raw, args.out, args.order, not args.no_check)
    return 0


if __name__ == "__main__":
    sys.exit(main())

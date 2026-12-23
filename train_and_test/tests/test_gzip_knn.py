"""Checks of methods/gzip_knn.py on synthetic texts (two classes that share a vocabulary and have words of their own):
  1. The lengths of the module (the state of the compressor copied) equal len(gzip.compress(...)) of the joined text,
     for texts of many sizes.
  2. nearest() equals a plain exact implementation (fractions, sorted by distance then row), with ties, with a query
     left out of its own neighbours and with a class smaller than K.
  3. A whole run from the command line with two workers: every stored neighbour list equals the definition computed
     apart, a query that is a reference text never has itself as a neighbour, and a second run computes only the shard
     that was removed.
  4. The vote and the decision value equal a plain k-nearest-neighbour vote with fractions, and the method separates
     the two synthetic classes.

    python tests/test_gzip_knn.py
"""
import gzip
import random
import subprocess
import sys
import tempfile
import zlib
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "methods"))
import gzip_knn as G  # noqa: E402

OK = []
rng = random.Random(20261126)


def check(name, ok, detail):
    OK.append(bool(ok))
    print(f"CHECK {'OK' if ok else 'FAILED'}: {name}: {detail}", flush=True)


def words(n, seed):
    r = random.Random(seed)
    return ["".join(r.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(r.randint(2, 9))) for _ in range(n)]


COMMON, ONLY = words(1500, 1), {0: words(700, 2), 1: words(700, 3)}


def text(cls, n_bytes):
    """English-like text of about n_bytes: a Zipf-like draw from a shared vocabulary and from the class's own."""
    out, size = [], 0
    while size < n_bytes:
        vocab = ONLY[cls] if rng.random() < 0.35 else COMMON
        w = vocab[min(int(rng.paretovariate(1.1)) - 1, len(vocab) - 1)]
        out.append(w)
        size += len(w) + 1
    return " ".join(out)[:n_bytes]


def definition_lengths(q, refs):
    return [len(gzip.compress(q + b" " + r, 9)) for r in refs]


def plain_nearest(c12, cq, cref, label, k, self_ref):
    out_i, out_v = [], []
    for c in (0, 1):
        rows = sorted((Fraction(int(c12[i]) - min(cq, int(cref[i])), max(cq, int(cref[i]))), i) for i in range(len(cref))
                      if label[i] == c and i != self_ref)[:k]
        out_i.append([i for _d, i in rows] + [G.NONE] * (k - len(rows)))
        out_v.append([int(c12[i]) for _d, i in rows] + [-1] * (k - len(rows)))
    return np.array(out_i, dtype=np.uint32), np.array(out_v, dtype=np.int32)


# ---------------------------------------------------------------- 1. the lengths
sizes = [0, 1, 2, 17, 100, 499, 1000, 2500, 4999]
pool = [text(rng.randint(0, 1), s).encode("utf-8") for s in sizes for _ in range(3)]
pool.append(("éè 中文 x " * 40).encode("utf-8"))
bad = pairs = 0
for q in pool:
    bad += sum(a != b for a, b in zip(G.pair_lengths(q, pool), definition_lengths(q, pool)))
    pairs += len(pool)
single = sum(G.gzip_len(x) != len(gzip.compress(x, 9)) for x in pool)
check("the lengths equal len(gzip.compress(q + b' ' + r)) and len(gzip.compress(x))", bad == 0 and single == 0,
      f"{pairs:,} pairs ({bad} differ), {len(pool)} single texts ({single} differ), sizes 0 to 4,999 bytes, with "
      f"non-ASCII text, zlib {zlib.ZLIB_RUNTIME_VERSION}")

# ---------------------------------------------------------------- 2. nearest()
nrng = np.random.default_rng(7)
bad = cases = 0
for trial in range(300):
    n_ref = int(nrng.integers(3, 40))
    label = nrng.integers(0, 2, n_ref).astype(np.uint8)
    if trial % 7 == 0:
        label[:] = 0
        label[: int(nrng.integers(0, 3))] = 1                 # a class with fewer texts than K
    cref = nrng.integers(20, 30, n_ref).astype(np.int64)      # few distinct values: many ties
    cq = int(nrng.integers(20, 30))
    c12 = (np.maximum(cref, cq) + nrng.integers(0, 6, n_ref)).astype(np.int64)
    k = int(nrng.integers(1, 9))
    self_ref = int(nrng.integers(0, n_ref)) if trial % 3 == 0 else -1
    members = [np.flatnonzero(label == c) for c in (0, 1)]
    got = G.nearest(c12, cq, cref, members, k, self_ref)
    want = plain_nearest(c12, cq, cref, label, k, self_ref)
    bad += not (np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1]))
    cases += 1
check("nearest() equals the plain exact implementation (ties by the lower row, a query left out, small classes)",
      bad == 0, f"{cases} random cases, {bad} differ")

# ---------------------------------------------------------------- 3. a whole run from the command line
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    n_ref, n_qry, K, SHARD = 120, 50, 6, 8
    ref = pd.DataFrame({"text_sha256": [f"{i:064x}" for i in range(n_ref)],
                        "label": [i % 2 for i in range(n_ref)],
                        "text": [text(i % 2, rng.randint(150, 900)) for i in range(n_ref)]})
    q_label = [i % 2 for i in range(n_qry)]
    qry = pd.DataFrame({"text_sha256": [f"{1000 + i:064x}" for i in range(n_qry)],
                        "text": [text(q_label[i], rng.randint(150, 900)) for i in range(n_qry)]})
    for j, i in ((3, 10), (17, 11), (40, 77)):                # three queries that are reference texts
        qry.loc[j, ["text_sha256", "text"]] = [ref.loc[i, "text_sha256"], ref.loc[i, "text"]]
        q_label[j] = int(ref.loc[i, "label"])
    ref.to_csv(tmp / "ref.csv", index=False)
    qry.to_csv(tmp / "qry.csv", index=False)
    out = tmp / "run"
    cmd = [sys.executable, "-B", str(HERE.parent / "methods" / "gzip_knn.py"), "neighbours", "--reference",
           str(tmp / "ref.csv"), "--queries", str(tmp / "qry.csv"), "--out", str(out), "--k", str(K), "--workers", "2",
           "--shard", str(SHARD)]
    r1 = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    res = G.load(str(out)) if r1.returncode == 0 else None
    refs_b = [t.encode("utf-8") for t in ref["text"]]
    cref = np.array([len(gzip.compress(r, 9)) for r in refs_b], dtype=np.int64)
    label = ref["label"].to_numpy()
    bad = own = 0
    if res is not None:
        for j in range(n_qry):
            q = qry.loc[j, "text"].encode("utf-8")
            self_ref = {3: 10, 17: 11, 40: 77}.get(j, -1)
            want = plain_nearest(np.array(definition_lengths(q, refs_b)), len(gzip.compress(q, 9)), cref, label, K, self_ref)
            bad += not (np.array_equal(res["idx"][j], want[0]) and np.array_equal(res["c12"][j], want[1])
                        and int(res["cq"][j]) == len(gzip.compress(q, 9)))
            own += int(self_ref >= 0 and self_ref in res["idx"][j])
    check("a run with two workers: the stored neighbours equal the definition, and no query has itself as a neighbour",
          r1.returncode == 0 and res is not None and bad == 0 and own == 0 and list(res["sha"]) == list(qry["text_sha256"]),
          f"{n_qry} queries, {n_ref} reference texts, K = {K}: {bad} lists differ, {own} queries with themselves. "
          f"{r1.stderr[-200:] if r1.returncode else ''}")
    files = sorted(out.glob("shard_*.npz"))
    stamps = {p.name: p.stat().st_mtime_ns for p in files}
    removed = files[2]
    kept = G.read_npz(removed)
    removed.unlink()
    r2 = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    again = G.read_npz(removed) if removed.is_file() else None
    same = again is not None and all(np.array_equal(kept[k], again[k]) for k in kept)
    untouched = all(p.stat().st_mtime_ns == stamps[p.name] for p in files if p != removed)
    check("a second run computes only the shard that is missing", r2.returncode == 0 and same and untouched
          and f"{SHARD:,} queries computed" in r2.stdout,
          f"{len(files)} shards. The removed one is back with the same content: {same}. The others untouched: "
          f"{untouched}. The run says: {r2.stdout.strip()[:60]}")

    # ------------------------------------------------------------ 4. the vote
    d = G.distances(res["idx"], res["c12"], res["cq"], res["cref"])
    bad = cases = 0
    for k in (1, 2, 3, 5, 6):
        share, margin = G.vote(d, k)
        dec = G.decision(share, margin, k)
        for j in range(n_qry):
            rows = sorted((Fraction(int(res["c12"][j, c, i]) - min(int(res["cq"][j]), int(cref[res["idx"][j, c, i]])),
                                    max(int(res["cq"][j]), int(cref[res["idx"][j, c, i]]))), c)
                          for c in (0, 1) for i in range(K))
            kth = rows[k - 1][0]
            below = [c for dist, c in rows if dist < kth]
            tied = [c for dist, c in rows if dist == kth]
            want = (Fraction(sum(below)) + Fraction(k - len(below)) * Fraction(sum(tied), len(tied))) / k
            first = {c: min(dist for dist, cc in rows if cc == c) for c in (0, 1)}
            sign = 1 if want > Fraction(1, 2) else -1 if want < Fraction(1, 2) else (
                1 if first[1] < first[0] else -1 if first[1] > first[0] else 0)
            got_sign = 1 if dec[j] > 0 else -1 if dec[j] < 0 else 0
            bad += not (abs(float(want) - share[j]) < 1e-12 and got_sign == sign)
            cases += 1
    share, margin = G.vote(d, 5)
    acc = float(np.mean((G.decision(share, margin, 5) > 0).astype(int) == np.array(q_label)))
    check("the vote and the sign of the decision value equal a plain k-nearest-neighbour vote with fractions",
          bad == 0, f"{cases} cases (k = 1, 2, 3, 5, 6), {bad} differ")
    check("gzip-kNN separates the two synthetic classes", acc > 0.9, f"accuracy {100 * acc:.1f}% on {n_qry} queries, k = 5")
    table = G.scores(str(out), 5)
    check("the table of the scores: one row per query, in the order of the queries",
          list(table.columns) == ["text_sha256", "share_ai", "margin", "decision"]
          and list(table["text_sha256"]) == list(qry["text_sha256"]), f"{len(table)} rows")

print(f"checks passed: {sum(OK)} of {len(OK)}")
sys.exit(0 if all(OK) else 1)

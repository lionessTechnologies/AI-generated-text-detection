"""gzip-kNN: the nearest reference texts of a text under the normalized compression distance of gzip.

The parameter-free classifier of Jiang et al., "'Low-Resource' Text Classification: A Parameter-Free Classification
Method with Compressors" (Findings of ACL 2023). For a query text x1 and a reference text x2, as bytes of UTF-8:

    NCD(x1, x2) = (C(x1 x2) - min(C(x1), C(x2))) / max(C(x1), C(x2)),      x1 x2 = x1 + b" " + x2,

with C(x) = len(gzip.compress(x)) at level 9. The reference texts are the MAGE texts of the training data with their
labels. The score of a query is the share of AI texts among its k nearest reference texts (a tie at the k-th place
counts each tied text by its share). The nearest AI text against the nearest Human text breaks a tie of the vote.

How C(x1 x2) is computed for every reference text: the compressor is fed x1 and the space once, its state is copied
for each x2 and only x2 is compressed (raw deflate, level 9, memLevel 8: the settings of Python's gzip module). The
result is the length of gzip.compress(x1 + b" " + x2), to the byte (tests/test_gzip_knn.py compares them).

What is stored per query: its K nearest reference texts OF EACH CLASS with the integer lengths C(x1 x2) and C(x1).
With C(x2) of the reference texts every distance is recomputed exactly afterwards, so any k up to K and any score can
be evaluated without another run. Ties of the distance are broken by the lower row of the reference text. A query
that is itself a reference text (the same SHA-256) is scored without itself.

    python gzip_knn.py neighbours --reference ../data/mage.csv --queries ../data/test.csv --out gzknn_test
                                  [--k 64] [--workers 8] [--shard 64] [--limit N]
    python gzip_knn.py score --neighbours gzknn_test --k 1 --out gzip_knn_test.csv

"neighbours" writes <out>/reference.npz and one file per shard of queries. A run that is started again computes only
the shards that are missing. "score" writes one row per query. With one k the row holds text_sha256, share_ai, margin
and decision (above 0: AI), and with a range of k it holds text_sha256 and the decision value with each k (k1 .. k64).
k and the threshold on the decision value are chosen on validation queries (training texts scored without themselves),
never on test texts. In the paper the reference texts are the 293,274 balanced MAGE texts (all of them, the 14,654
validation texts of the fine-tuned detectors included). k and the threshold were chosen in an earlier round of runs,
on 10,000 validation queries against the 291,630 MAGE texts of that round, and are kept (RULE): k = 1, and a text is
AI when its decision value is above 0.5067112673747144.

Cost: every query is compressed against every reference text, so the work grows with their product (293,274
reference texts and 1,062,979 test texts are 312 billion pairs: a job for a cluster).
"""
from __future__ import annotations

import argparse
import os
import sys
import zlib
from pathlib import Path

import numpy as np

LEVEL, MEM_LEVEL = 9, 8          # gzip.compress: level 9, zlib.DEF_MEM_LEVEL
GZIP_EXTRA = 18                  # the 10 bytes of the gzip header and the 8 of its trailer
NONE = 0xFFFFFFFF                # no neighbour (a class with fewer than K reference texts)
RULE = {"k": 1, "threshold": 0.5067112673747144}   # the rule of the paper: AI when the decision value is above it


def gzip_len(data: bytes) -> int:
    """C(x) = len(gzip.compress(x)) at level 9."""
    c = zlib.compressobj(LEVEL, zlib.DEFLATED, -zlib.MAX_WBITS, MEM_LEVEL, 0)
    return len(c.compress(data)) + len(c.flush()) + GZIP_EXTRA


def pair_lengths(q: bytes, refs: list) -> list:
    """C(q + b" " + r) for every reference text r, in order: the state after q and the space is copied for each r."""
    comp = zlib.compressobj(LEVEL, zlib.DEFLATED, -zlib.MAX_WBITS, MEM_LEVEL, 0)
    head = len(comp.compress(q + b" ")) + GZIP_EXTRA
    copy = comp.copy
    return [head + len((c := copy()).compress(r)) + len(c.flush()) for r in refs]


def nearest(c12, cq: int, cref, members, k: int, self_ref: int = -1):
    """The k nearest reference texts of each class. The argument ``c12`` holds C(q r) of every reference text, and
    ``members[c]`` holds the rows of the reference texts of class c (0 Human, 1 AI), ascending. The index ``self_ref``
    is the row of the query itself in the reference set (left out), or -1. Returns the rows ([2, k] uint32, NONE where
    there are fewer) and their C(q r) ([2, k] int32, -1 there). Order: the distance, then the row."""
    c12 = np.asarray(c12, dtype=np.int64)
    d = (c12 - np.minimum(cq, cref)) / np.maximum(cq, cref)
    if self_ref >= 0:
        d[self_ref] = np.inf
    idx = np.full((2, k), NONE, dtype=np.uint32)
    val = np.full((2, k), -1, dtype=np.int32)
    for c in (0, 1):
        m = members[c]
        dc = d[m]
        kk = min(k, int(np.isfinite(dc).sum()))
        if kk <= 0:
            continue
        cand = np.flatnonzero(dc <= np.partition(dc, kk - 1)[kk - 1]) if kk < len(dc) else np.arange(len(dc))
        order = cand[np.lexsort((m[cand], dc[cand]))][:kk]
        idx[c, :kk] = m[order]
        val[c, :kk] = c12[m[order]]
    return idx, val


def distances(idx, c12, cq, cref) -> np.ndarray:
    """NCD of every stored neighbour: [queries, 2, K] float64, inf where a class has fewer than K reference texts."""
    there = idx != NONE
    cr = np.asarray(cref, dtype=np.int64)[np.where(there, idx, 0)]
    cq = np.asarray(cq, dtype=np.int64)[:, None, None]
    d = (np.asarray(c12, dtype=np.int64) - np.minimum(cq, cr)) / np.maximum(cq, cr)
    return np.where(there, d, np.inf)


def vote(d: np.ndarray, k: int) -> tuple:
    """Returns the share of AI among the k nearest reference texts of both classes (a tie at the k-th place counts
    each tied text by its share) and the margin d_Human(1) - d_AI(1), positive when the nearest AI text is nearer."""
    kk = d.shape[2]
    if k > kk:
        raise ValueError(f"k is at most {kk}")
    both = np.concatenate([d[:, 0, :], d[:, 1, :]], axis=1)
    is_ai = np.concatenate([np.zeros(kk, dtype=bool), np.ones(kk, dtype=bool)])
    kth = np.partition(both, k - 1, axis=1)[:, k - 1][:, None]
    below, at = both < kth, both == kth
    need = k - below.sum(axis=1)                                   # places left for the tied texts
    ai = (below & is_ai).sum(axis=1) + need * (at & is_ai).sum(axis=1) / np.maximum(at.sum(axis=1), 1)
    return ai / k, d[:, 0, 0] - d[:, 1, 0]


def decision(share_ai: np.ndarray, margin: np.ndarray, k: int) -> np.ndarray:
    """One number per query, above 0: AI. The vote decides (share above one half), and the margin, squeezed into less
    than half a vote, orders the texts of an equal vote and breaks the tie at one half."""
    m = np.nan_to_num(np.asarray(margin, dtype=float), nan=0.0, posinf=1.0, neginf=-1.0)
    return (np.asarray(share_ai, dtype=float) - 0.5) + (0.5 / k) * m / (1.0 + np.abs(m))


# ---------------------------------------------------------------------------------- the run
_W = {}


def _read(path: str, with_label: bool):
    import pandas as pd

    cols = ["text_sha256", "text"] + (["label"] if with_label else [])
    t = pd.read_csv(path, usecols=cols, dtype={"text_sha256": str, "text": str}, keep_default_na=False)
    return t


def _start(reference: str, queries: str, k: int, shard: int, out: str) -> None:
    ref = _read(reference, True)
    _W["refs"] = [s.encode("utf-8") for s in ref["text"]]
    _W["label"] = ref["label"].to_numpy(dtype=np.uint8)
    _W["members"] = [np.flatnonzero(_W["label"] == c) for c in (0, 1)]
    _W["cref"] = np.array([gzip_len(r) for r in _W["refs"]], dtype=np.int64)
    _W["rsha"] = ref["text_sha256"].to_numpy().astype(str)
    place = {h: i for i, h in enumerate(_W["rsha"])}
    qry = _read(queries, False)
    _W["qsha"] = qry["text_sha256"].to_numpy()
    _W["qry"] = [s.encode("utf-8") for s in qry["text"]]
    _W["self"] = np.array([place.get(h, -1) for h in _W["qsha"]], dtype=np.int64)
    _W["k"], _W["shard"], _W["out"] = k, shard, Path(out)


def _shard(sid: int) -> int:
    a, b = sid * _W["shard"], min((sid + 1) * _W["shard"], len(_W["qry"]))
    k = _W["k"]
    idx = np.empty((b - a, 2, k), dtype=np.uint32)
    c12 = np.empty((b - a, 2, k), dtype=np.int32)
    cq = np.empty(b - a, dtype=np.int32)
    for j in range(a, b):
        q = _W["qry"][j]
        cq[j - a] = gzip_len(q)
        idx[j - a], c12[j - a] = nearest(pair_lengths(q, _W["refs"]), int(cq[j - a]), _W["cref"], _W["members"], k,
                                         int(_W["self"][j]))
    tmp = _W["out"] / f"shard_{sid:06d}.tmp.{os.getpid()}.npz"
    np.savez(tmp, q0=np.int64(a), sha=_W["qsha"][a:b].astype(str), idx=idx, c12=c12, cq=cq)
    os.replace(tmp, _W["out"] / f"shard_{sid:06d}.npz")
    return b - a


def neighbours(reference: str, queries: str, out: str, k: int = 64, workers: int = 1, shard: int = 64,
               limit: int = 0) -> int:
    """Computes the shards that are missing in ``out`` and returns the number of queries computed now."""
    import multiprocessing as mp

    Path(out).mkdir(parents=True, exist_ok=True)
    args = (reference, queries, k, shard, out)
    _start(*args)
    n_q = min(limit, len(_W["qry"])) if limit else len(_W["qry"])
    np.savez(Path(out) / "reference.npz", sha=_W["rsha"], label=_W["label"], cref=_W["cref"])
    todo = [s for s in range(-(-n_q // shard)) if not (Path(out) / f"shard_{s:06d}.npz").is_file()]
    if workers <= 1:
        return sum(_shard(s) for s in todo)
    with mp.Pool(workers, initializer=_start, initargs=args) as pool:
        return sum(pool.imap_unordered(_shard, todo))


def read_npz(path) -> dict:
    with np.load(path) as z:
        return {name: z[name] for name in z.files}


def load(out: str) -> dict:
    """The stored neighbours of every query of a run folder, in the order of the queries."""
    ref = read_npz(Path(out) / "reference.npz")
    parts = sorted((read_npz(p) for p in Path(out).glob("shard_[0-9]*.npz")), key=lambda z: int(z["q0"]))
    return {"sha": np.concatenate([z["sha"] for z in parts]), "idx": np.concatenate([z["idx"] for z in parts]),
            "c12": np.concatenate([z["c12"] for z in parts]), "cq": np.concatenate([z["cq"] for z in parts]),
            "cref": ref["cref"], "ref_label": ref["label"], "ref_sha": ref["sha"]}


def scores(out: str, k):
    """The table of the scores of a run folder. One k: text_sha256, share_ai, margin, decision. A range of k (a pair
    (first, last)): text_sha256 and the decision value with each k, in the columns k<first> .. k<last> (the input of
    evaluate.py, which chooses k and its threshold on the validation queries)."""
    import pandas as pd

    res = load(out)
    d = distances(res["idx"], res["c12"], res["cq"], res["cref"])
    if isinstance(k, tuple):
        cols = {}
        for kk in range(k[0], k[1] + 1):
            share, margin = vote(d, kk)
            cols[f"k{kk}"] = decision(share, margin, kk)
        return pd.DataFrame({"text_sha256": res["sha"], **cols})
    share, margin = vote(d, k)
    return pd.DataFrame({"text_sha256": res["sha"], "share_ai": share, "margin": margin,
                         "decision": decision(share, margin, k)})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("neighbours")
    a.add_argument("--reference", required=True, help="a CSV with the columns text_sha256, text and label (1 = AI)")
    a.add_argument("--queries", required=True, help="a CSV with the columns text_sha256 and text")
    a.add_argument("--out", required=True, help="the run folder")
    a.add_argument("--k", type=int, default=64)
    a.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a.add_argument("--shard", type=int, default=64)
    a.add_argument("--limit", type=int, default=0)
    b = sub.add_parser("score")
    b.add_argument("--neighbours", required=True, help="the run folder")
    b.add_argument("--k", required=True, help="one k (11) or a range of k (1-64)")
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.command == "neighbours":
        n = neighbours(args.reference, args.queries, args.out, args.k, args.workers, args.shard, args.limit)
        print(f"{n:,} queries computed, run folder {args.out}")
    else:
        k = tuple(int(x) for x in args.k.split("-")) if "-" in args.k else int(args.k)
        table = scores(args.neighbours, k)
        table.to_csv(args.out, index=False, float_format="%.17g")
        print(f"{len(table):,} queries scored with k = {args.k}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

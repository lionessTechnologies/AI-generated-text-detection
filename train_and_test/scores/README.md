# scores

The stored per-text values and scores of the paper: one row per text, keyed by the SHA-256 digest of the text, without
the text (label 1 = AI, 0 = Human). `evaluate.py` reads them; a rerun writes files with the same names and columns.

| File | Bytes | Rows | Columns |
|---|---|---|---|
| `test_texts.csv.gz` | 17,801,743 | the 425,160 test texts of the two protocols (386,586 in (a), 325,766 in (b)) | `text_sha256, dataset, label, n_bytes, in_a, in_b` |
| `ours_values.csv.gz` | 70,545,809 | the 240,082 training texts (`role` train, in the order of the fit) and the test texts | `text_sha256, role, dataset, label, n_bytes` and the values of `methods/ours_features.py` (Ettin-150M, float32) |
| `falcon_scores.csv.gz` | 25,530,597 | the test texts and the 10 training draws of Fast-DetectGPT (`train_fdg_r0` .. `train_fdg_r9`) | `text_sha256, role, dataset, label, fast_detectgpt, binoculars` |
| `lora-falcon-7b_scores.csv.gz` | 21,688,342 | the validation hold-out of the fine-tuning (14,582 MAGE texts) and the test texts | `text_sha256, role, dataset, label, score` |
| `gpttrace-1b_scores.csv.gz` | 21,713,586 | the same | the same |
| `deberta-v3-large_scores.csv.gz` | 21,691,719 | the same | the same |
| `gzip_knn_scores.csv.gz` | 27,439,023 | the 10,000 validation queries and the test texts | `text_sha256, role, dataset, label, k1 .. k64` |
| `mage_texts.csv.gz` | 12,392,729 | the 291,630 balanced MAGE texts in the order of the paper's runs | `text_sha256, label, n_bytes, in_training_set, role` |

`fast_detectgpt`: the z of `zero_shot_pair.py`; `binoculars`: the score of `binoculars_released.py`; `score`: the score
of `gpttrace.py`, `lora_classifier.py` or `deberta.py`; `k1 .. k64`: the decision value of `gzip_knn.py` with k neighbours (the test rows need
only the k that validation picks). `mage_texts.csv.gz` gives the row order of the paper's runs for
`prepare_data.py --order`.

SHA-256 of the files:

```
67fb2175bec9b120dfa7cb5df2c7ac5865eb6235b63c970d33dabc2def87a074  test_texts.csv.gz
e5092d068644690b416fb85c1980a3c7c52e9f81343a5dbf2740c05b11236987  ours_values.csv.gz
0d4c8b22b8fe7db5afb9ddcdfac23ab2b1fc4c822f9612b82a59688682cc222b  falcon_scores.csv.gz
d1c84efbd58c91b7b51d93eb20e96c803b818717b7d6de9e9b49b731a7a18dd3  lora-falcon-7b_scores.csv.gz
18017b1b24a0a145585008ab3f4ed015cfa79c4a7713d978adf5a991803e3af1  gpttrace-1b_scores.csv.gz
6b938ffbe671ffd0703ed1a37407c03814d0c0eff39abfaadc6ed47d481399d5  deberta-v3-large_scores.csv.gz
0e522f5ee8fde992d72b45eb8869cf3941d6b99aef895605c64b5c6fc926ab17  gzip_knn_scores.csv.gz
7f48a99259c7781909724c769a1211b462c6d17ac04ab01ba859fb034c6d8f85  mage_texts.csv.gz
```

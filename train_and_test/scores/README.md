# scores

This folder is empty in the repository. It is the place of the per-text values and scores of every method, one row
per text, keyed by the SHA-256 digest of the canonical form of the text and stored without the text itself (with the
label, 1 = AI and 0 = Human, the dataset and, where a method needs it, the size in bytes). `evaluate.py` reads these
files from any folder (`--scores`):

| File | Rows | Columns |
|---|---|---|
| `test_texts.csv.gz` | the 425,160 test texts of the two protocols | `text_sha256, dataset, label, n_bytes, in_a, in_b` |
| `ours_values.csv.gz` | the 240,082 training texts (`role` train, in the order of the fit) and the test texts | `text_sha256, role, dataset, label, n_bytes` and the values of `methods/ours_features.py` |
| `falcon_scores.csv.gz` | the test texts and the 10 training draws of Fast-DetectGPT (`train_fdg_r0` .. `train_fdg_r9`) | `text_sha256, role, dataset, label, fast_detectgpt, binoculars` |
| `lora-falcon-7b_scores.csv.gz`, `gpttrace-1b_scores.csv.gz`, `deberta-v3-large_scores.csv.gz` | the validation hold-out of the fine-tuning (14,582 MAGE texts) and the test texts | `text_sha256, role, dataset, label, score` |
| `gzip_knn_scores.csv.gz` | the 10,000 validation queries and the test texts | `text_sha256, role, dataset, label, k1 .. k64` |

`fast_detectgpt` is the criterion z of `methods/zero_shot_pair.py`, `binoculars` the score of
`methods/binoculars_released.py`, `score` the score of `methods/finetuned_detectors.py`, and `k1 .. k64` the decision
value of `methods/gzip_knn.py score` with k neighbours (the test rows need only the k that validation picks).

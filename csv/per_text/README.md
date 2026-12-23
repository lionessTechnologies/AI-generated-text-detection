# per_text

The stored per-text values and scores of every method of Tables 1 and 2, written by the runs behind the paper: one row
per text, keyed by `text_sha256`, the SHA-256 digest of the text (`canonical` and `digest` in
`train_and_test/prepare_data.py`). Numbers, labels (1 = AI, 0 = Human) and dataset names only, no text. Read a file
with `pandas.read_csv(path, dtype={"text_sha256": str})`: an empty field is a missing value, and every number reads
back as the float64 of the paper's runs.

| File | Rows | Columns |
|---|---|---|
| `mage_texts.csv.gz` | 293,274 balanced MAGE texts, in the order of the runs | `text_sha256, label, n_bytes, in_training_set, role, fit_order` |
| `train_values.csv.gz` | 244,062 texts of the training set, in the order of the fit | `text_sha256, role, dataset, label, n_bytes, fit_order`, the values of our method, `fast_detectgpt, binoculars` |
| `validation_scores.csv.gz` | 14,654 validation texts of the fine-tuned classifiers | `text_sha256, role, dataset, label, n_bytes, gpttrace_1b, lora_falcon_7b, deberta_v3_large` |
| `gzip_knn_validation.csv.gz` | 10,000 validation queries of gzip-kNN | `text_sha256, role, dataset, label, n_bytes, gzip_knn_k1 .. gzip_knn_k64` |
| `test_texts.csv.gz` | 1,062,979 texts of test set (b), with `in_a` = 1 for the 325,766 texts of test set (a) | `text_sha256, dataset, label, n_bytes, in_a` |
| `test_values_<dataset>.csv.gz` | the test texts of one dataset (RAID in two files) | `text_sha256, role, dataset, label, n_bytes, in_a`, the values of our method, `fast_detectgpt, binoculars, gpttrace_1b, lora_falcon_7b, deberta_v3_large, gzip_knn_k1` |

The value columns, each with the language model of its method:

| Columns | Method (language model) | Written by (`train_and_test/methods/`) |
|---|---|---|
| `h_adj_bits, entropy_bits, entropy_bits_alpha1, eof_bits, atemp_bits, alpha_best, temperature_star, temperature_gain_pct` | our method (Ettin-150M) | `ours_features.py` |
| `fast_detectgpt` | Fast-DetectGPT (Falcon-7B in both roles): the criterion, higher = AI | `zero_shot_pair.py` |
| `binoculars` | Binoculars (Ettin-150M in both roles): the released score, lower = AI | `zero_shot_pair.py` |
| `gpttrace_1b, lora_falcon_7b, deberta_v3_large` | GPTTrace-1B (Ettin-1B), the LoRA classifier (Falcon-7B), DeBERTa-v3-large: logit(AI) - logit(Human) | `gpttrace.py`, `lora_classifier.py`, `deberta.py` |
| `gzip_knn_k1 .. gzip_knn_k64` | gzip-kNN: the decision value with k neighbours | `gzip_knn.py` |
| `n_bytes` | Length only | |

Notes:

- `mage_texts.csv.gz`: `role` is the split of the fine-tuned classifiers (278,620 `train`, 14,654 `validation`). The
  column `in_training_set` is 1 for the 244,062 texts of the training set (matched by length), and `fit_order` gives
  their order in the fit (-1 for the other texts). The draws of our method, Fast-DetectGPT and Binoculars are by
  position, so this order is part of their models.
- In the other files, `role` names the texts of the file: `train` in every row of `train_values.csv.gz` (the whole
  training set, not the split of the fine-tuned classifiers), `validation` or `test` in the others.
- `fast_detectgpt` is empty for 48 test texts without a Falcon-7B score, so Fast-DetectGPT is measured on the other
  325,736 texts of test set (a) and 1,062,931 texts of test set (b).
- gzip-kNN takes the neighbours of a test text among the 293,274 MAGE texts and keeps the k = 1 and the threshold that
  its 10,000 validation queries chose against the 291,630 references of an earlier round of runs. The test files hold
  k = 1 only. 4,406 of the validation queries, all AI, are not among the 293,274 texts of `mage_texts.csv.gz` (4,231
  of them are continuation texts that the step on hybrid texts cut or dropped).
- The test files are sorted by `text_sha256`, and those of RAID are split by its first hex digit: 0 to 7 in `_1`,
  8 to f in `_2`.
- A digest does not hold its text, but the digest of a very short text can be found by trying every short string: 103
  texts have at most 4 bytes.

The files and their SHA-256:

| File | Rows | SHA-256 |
|---|---|---|
| `mage_texts.csv.gz` | 293,274 | `ee05801c993da35508bf9f8ede3101bfdae91bca4688680080795291ed355c40` |
| `train_values.csv.gz` | 244,062 | `900886ed0bb74e3c17419f26ee2aef3c9946a01c2a87e862e9bf6c254f30ec36` |
| `validation_scores.csv.gz` | 14,654 | `7815bd1433c26a8ad4338a1dd33c68fd3901e3a61776b627320743a6e2e323fc` |
| `gzip_knn_validation.csv.gz` | 10,000 | `6a4697d16b7b8875e4561ffe440780839e7eb832b8d9778be121d724ae154d2d` |
| `test_texts.csv.gz` | 1,062,979 | `1848b62b788c6bfa6795b7c03d51ac706cef0454c9fa3a6799be5c732e46779c` |
| `test_values_GPT-wiki-intro.csv.gz` | 298,206 | `efaaf374c1fe22bb1bb4db1ffb1cdc46d3aee3d38eba3e60b8ad91ce07f0a2cb` |
| `test_values_HC3.csv.gz` | 78,899 | `173cca47c25a8a61a6577ff41f729b66b661cc76f6dcc4e35fb16f4534553eb8` |
| `test_values_IDMGSP.csv.gz` | 81,240 | `b2214afc11117d30cd071c7642c0d04a0024c0c752e588b036e05ed481d76409` |
| `test_values_M4GT-Bench.csv.gz` | 139,080 | `12b64bae28c3a2cb265b2abf840d7891d8216e9725bf2bd230afebc12c6d9eda` |
| `test_values_RAID_1.csv.gz` | 232,969 | `e90a40e51c74855e2c4bebbf2aa9d7c29177752a599943196dc47725c5431161` |
| `test_values_RAID_2.csv.gz` | 232,585 | `edb1331b84898ddb813180575ecf9d4eafa44d9fbe39608c1b358070a07f4ef3` |

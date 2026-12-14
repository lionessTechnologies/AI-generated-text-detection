# AI-Generated Text Detection as a Compression Task: code

Code of the experiments of the paper *AI-Generated Text Detection as a Compression Task*: out-of-distribution detection
of AI-generated text, with every trained method trained on MAGE only and tested on five unseen datasets
(GPT-wiki-intro, HC3, IDMGSP, M4GT-Bench and RAID).

## Contents

| Path | What it does |
|---|---|
| `irc_pre_classification/` | the combined IRC automaton (IRC-RP and IRC-OT); NumPy only |
| `train_and_test/prepare_data.py` | downloads and prepares the six datasets (Section III-A) |
| `train_and_test/methods/ours_features.py` | the values of a text from one forward pass of Ettin-150M |
| `train_and_test/methods/ours.py` | our method: the scan of W and K, the training and the decision |
| `train_and_test/methods/zero_shot_pair.py`, `binoculars_released.py` | Fast-DetectGPT and Binoculars (Falcon-7B with Falcon-7B-Instruct) |
| `train_and_test/methods/gpttrace.py` | GPTTrace-1B (the Ettin encoder of 1B parameters, fine-tuned) |
| `train_and_test/methods/lora_classifier.py` | the LoRA classifier (Falcon-7B with low-rank adapters) |
| `train_and_test/methods/deberta.py` | DeBERTa-v3-large (fine-tuned) |
| `train_and_test/methods/finetuning.py` | the fine-tuning and scoring shared by these three classifiers |
| `train_and_test/methods/gzip_knn.py`, `length_only.py` | gzip-kNN and the Length only baseline |
| `train_and_test/evaluate.py` | the decision rules and Tables 1 and 2 |
| `train_and_test/scores/` | the stored per-text values and scores of the paper (numbers and SHA-256 digests, no text) |
| `train_and_test/tests/` | tests that run on a CPU |

Each module documents its definitions and its command line in its docstring.

## Install

```
python -m pip install -r requirements.txt
```

## Reproduce Tables 1 and 2 (CPU, one to two minutes)

```
python train_and_test/evaluate.py --scores train_and_test/scores --check
```

This fits our method (W = 775 bytes, K = 31, 10 refits) and the rules of the other methods on the stored scores,
prints Tables 1 and 2 for both test protocols and checks all 176 values against the paper. No text and no GPU are
needed.

## Rerun from the texts

Run from `train_and_test`:

```
# 1. data: download and prepare (about 10 minutes, 2 GB of memory); --order gives the row order of the paper's runs
python prepare_data.py --download --raw RAW --out data --order scores/mage_texts.csv.gz

# 2. values and scores of every method (GPU)
python methods/ours_features.py --texts data/mage.csv --out scores/ours_features_mage.csv --self-check 32
python methods/ours_features.py --texts data/test.csv --out scores/ours_features_test.csv
python methods/zero_shot_pair.py --texts data/mage.csv --out scores/falcon_mage.csv --dtype fp16
python methods/zero_shot_pair.py --texts data/test.csv --out scores/falcon_test.csv --dtype fp16
python methods/binoculars_released.py --texts data/test.csv --out scores/binoculars_test.csv --dtype fp16
python methods/gpttrace.py train --train data/mage.csv --out detectors/gpttrace-1b
python methods/gpttrace.py score --detector detectors/gpttrace-1b --texts data/test.csv --out scores/gpttrace-1b_test.csv
python methods/gzip_knn.py neighbours --reference data/mage.csv --queries data/test.csv --out gzknn_test --workers 8
python methods/gzip_knn.py score --neighbours gzknn_test --k 1-64 --out scores/gzip_knn_test.csv

# 3. our method (CPU): the scan of W and K, then the fit
python methods/ours.py scan --values scores/ours_values.csv.gz --out scan.csv --workers 3
python methods/ours.py fit  --values scores/ours_values.csv.gz --out models/ours.json

# 4. evaluation (CPU)
python evaluate.py --scores scores --check
```

`lora_classifier.py` and `deberta.py` run the same way, and `score --role validation` scores the validation hold-out
of a classifier. gzip-kNN scores its 10,000 validation queries in the same way (the rows with role
validation of `scores/gzip_knn_scores.csv.gz`). `scores/README.md` gives the file names and columns that `evaluate.py`
reads.

## Tests

```
python irc_pre_classification/combined_irc.py        # each file of irc_pre_classification/ runs its self-test
python train_and_test/tests/test_evaluate.py train_and_test/scores
python train_and_test/tests/test_ours.py
python train_and_test/tests/test_ours_features.py jhu-clsp/ettin-decoder-150m
python train_and_test/tests/test_prepare_data.py
python train_and_test/tests/test_finetuning.py
python train_and_test/tests/test_gzip_knn.py
python train_and_test/tests/test_zero_shot_pair.py SMALL_MODEL
python train_and_test/tests/test_binoculars_released.py SMALL_MODEL
```

## Notes

- **One IRC stage per text.** A text is called AI only by the first node of its branch (Section IV-C). The switch
  `stages` of `combined_irc.py` also gives `"two_stages"` and `"one_node"`.
- **What reproduces exactly.** From the stored scores, every value of Tables 1 and 2. From the stored training values,
  the paper's model and its scan of W and K. From the raw datasets, every set of texts of the paper. On other hardware,
  the values of `ours_features.py` differ by rounding only.
- **What does not.** The float32 weights of the fine-tuned classifiers were not kept, so a new fine-tuning repeats the
  recipe but not the exact scores.
- **Hardware of the paper.** Quadro RTX 6000 and B200 GPUs (PyTorch 2.14-2.15, Transformers 5.20-5.22) and a laptop CPU
  (Python 3.14, NumPy 2.5, pandas 3.1). Ettin-150M and the fine-tuned encoders ran in float32, the Falcon-7B models in
  16 bits.
- **Not included.** Supervised and recursive IRC automata (they did not pay off) and IRC-TP (future work).

# AI-Generated Text Detection as a Compression Task: code

Code and stored results of the paper *AI-Generated Text Detection as a Compression Task*: out-of-distribution
detection of AI-generated text. Every trained method is trained on MAGE only and tested on five unseen datasets
(GPT-wiki-intro, HC3, IDMGSP, M4GT-Bench and RAID): test set (a), the 325,766 test texts matched by length within
each dataset, and test set (b), all the 1,062,979 test texts.

## Contents

| Path | What it holds |
|---|---|
| `csv/per_text/` | the stored values and scores of every method, one row per training, validation or test text (keyed by its SHA-256 digest, without the text) |
| `csv/results/` | the values of the tables and figures of the paper (CSV files, readable by any tool, with no pickle files) |
| `irc_pre_classification/` | the combined IRC automaton (IRC-RP and IRC-OT), which needs only NumPy |
| `train_and_test/prepare_data.py` | downloads and prepares the six datasets (Section III-A) |
| `train_and_test/methods/ours_features.py` | the values of a text from one forward pass of Ettin-150M |
| `train_and_test/methods/ours_features_reference.py` | the plain implementation of these values, which `ours_features.py --self-check` compares with |
| `train_and_test/methods/ours.py` | our method (Ettin-150M): the scan of W and K, the fit and the decision |
| `train_and_test/methods/zero_shot_pair.py` | Fast-DetectGPT (Falcon-7B) and Binoculars (Ettin-150M), one model in both roles |
| `train_and_test/methods/gpttrace.py` | GPTTrace-1B (Ettin-1B, the Ettin encoder of 1B parameters, fine-tuned) |
| `train_and_test/methods/lora_classifier.py` | the LoRA classifier (Falcon-7B with low-rank adapters) |
| `train_and_test/methods/deberta.py` | DeBERTa-v3-large (fine-tuned) |
| `train_and_test/methods/finetuning.py` | the fine-tuning and scoring shared by the three fine-tuned classifiers |
| `train_and_test/methods/gzip_knn.py`, `length_only.py` | gzip-kNN and the Length only baseline |
| `train_and_test/methods/select_llm.py` | the validation score S that picks the language model of each method |
| `train_and_test/evaluate.py` | the decision rules and Tables 1 and 2 |
| `train_and_test/tests/` | tests that run on a CPU, and `paper_tables.json`, the 220 numbers printed in Tables 1 and 2, which `evaluate.py --check` compares with the computed ones |
| `train_and_test/data/`, `train_and_test/models/` | empty folders for the outputs of a rerun, each described in its README.md |

Each module documents its definitions and its command line in its docstring.

## Install

```
python -m pip install -r requirements.txt
```

Python 3.10 or later. Reproducing the tables needs only NumPy and pandas. PyTorch and Transformers serve the modules
that read a text with a language model.

## Reproduce Tables 1 and 2 (CPU, a few minutes)

From the root of the repository:

```
python train_and_test/evaluate.py --scores csv/per_text --check
```

This fits every method on the stored values of its training and validation texts (our method: the combined IRC
automaton and 10 refits of the calibrated pair, at W = 625 bytes and K = 105), prints Tables 1 and 2 for test set (a)
and test set (b) and checks all 220 numbers of the two tables against the paper. No text, no language model and no
GPU are needed. `--results DIR` writes the two tables as CSV files, `--models DIR` the fitted models.

The language model that the validation score S picks for each method:

```
python train_and_test/methods/select_llm.py --validation csv/results/validation_S.csv
```

S never reads a test text. For Fast-DetectGPT and Binoculars, the two TPRs of S are taken on all the training texts
(their score has no fitted part) and the balanced accuracy on the texts not drawn. The fine-tuned classifiers take the
balanced accuracy of S at the score 0, but on the test texts they decide at the threshold of the highest validation
accuracy.

## Rerun from the texts

From `train_and_test`:

```
# 1. data (CPU, 10 to 20 minutes, 3 GB of memory). The option --download fetches the raw files that are missing (2.2 GB)
python prepare_data.py --download --raw RAW --out data --order ../csv/per_text/mage_texts.csv.gz

# 2. per-text values and scores (GPU, and CPU cores for gzip-kNN)
python methods/ours_features.py --texts data/mage.csv --out out/ours_mage.csv --self-check 32
python methods/ours_features.py --texts data/test.csv --out out/ours_test.csv
python methods/zero_shot_pair.py --model tiiuae/falcon-7b --dtype fp16 --texts data/mage.csv --out out/falcon-7b_mage.csv
python methods/zero_shot_pair.py --model tiiuae/falcon-7b --dtype fp16 --texts data/test.csv --out out/falcon-7b_test.csv
python methods/zero_shot_pair.py --model jhu-clsp/ettin-decoder-150m --texts data/mage.csv --out out/ettin-150m_mage.csv
python methods/zero_shot_pair.py --model jhu-clsp/ettin-decoder-150m --texts data/test.csv --out out/ettin-150m_test.csv
python methods/gpttrace.py train --train data/mage.csv --out detectors/gpttrace-1b
python methods/gpttrace.py score --detector detectors/gpttrace-1b --texts data/mage.csv --role validation --out out/gpttrace-1b_validation.csv
python methods/gpttrace.py score --detector detectors/gpttrace-1b --texts data/test.csv --out out/gpttrace-1b_test.csv
python methods/gzip_knn.py neighbours --reference data/mage.csv --queries data/test.csv --out gzknn_test --workers 8
python methods/gzip_knn.py score --neighbours gzknn_test --k 1 --out out/gzip_knn_test.csv

# 3. our method (CPU), here on the stored values: the scan of W and K (7 to 14 minutes with 3 workers), then the fit
python methods/ours.py scan --values ../csv/per_text/train_values.csv.gz --out models/scan_ours.csv --workers 3
python methods/ours.py fit --values ../csv/per_text/train_values.csv.gz --out models/ours.json

# 4. Tables 1 and 2 (CPU), with the model of step 3
python evaluate.py --scores ../csv/per_text --ours-model models/ours.json --check
```

`lora_classifier.py` and `deberta.py` run like `gpttrace.py`. Fast-DetectGPT reads the column `fast_detectgpt` of the
Falcon-7B run and Binoculars the column `binoculars` of the Ettin-150M run. To evaluate new values and scores, join
them on `text_sha256` into files with the names and columns of `csv/per_text/README.md` (the training set: the rows of
`data/mage.csv` with `in_training_set` = 1, in their order, with `role` = train) and give that folder to `--scores`.
gzip-kNN keeps the k and the threshold of an earlier round of runs (`csv/per_text/gzip_knn_validation.csv.gz`).

## Tests

```
python irc_pre_classification/combined_irc.py        # each file of irc_pre_classification/ runs its self-test
python train_and_test/tests/test_evaluate.py csv/per_text
python train_and_test/tests/test_ours.py
python train_and_test/tests/test_select_llm.py
python train_and_test/tests/test_prepare_data.py
python train_and_test/tests/test_finetuning.py
python train_and_test/tests/test_gzip_knn.py
python train_and_test/tests/test_zero_shot_pair.py jhu-clsp/ettin-decoder-150m --model jhu-clsp/ettin-decoder-150m
python train_and_test/tests/test_ours_features.py jhu-clsp/ettin-decoder-150m --model jhu-clsp/ettin-decoder-150m
```

The last two read Ettin-150M from the local Hugging Face cache and never download it
(`hf download jhu-clsp/ettin-decoder-150m` puts it there).

## Notes

- **Both IRC stages.** A text is called AI when either node of its branch of the combined IRC automaton calls it
  (Section IV-C). The texts that neither node calls go to the calibrated pair.
- **No text.** No text of any dataset is in this repository. The script `prepare_data.py` builds the texts from the
  public sources, and `--order` gives the row order and the hold-out of the paper's runs, which the raw files alone do
  not give.
- **What reproduces exactly.** From `csv/per_text`: every number of Tables 1 and 2, the model of our method and the
  choices of W and K. From the raw datasets with `--order`: every set of texts of the paper (the same SHA-256
  digests). On other hardware, the values of `ours_features.py` differ by rounding only.
- **What does not.** The float32 weights of the fine-tuned classifiers were not kept, so a new fine-tuning repeats the
  recipe but not the exact scores. A new run of gzip-kNN may differ slightly with another build of zlib.
- **Hardware of the paper (Section III-B).** The language models and gzip-kNN ran on two Slurm clusters: Quadro RTX
  6000 GPUs (Python 3.10, PyTorch 2.14, Transformers 5.20) and NVIDIA B200 GPUs (PyTorch 2.15, Transformers 5.22). All
  other steps ran on a laptop CPU (AMD Ryzen 7 7730U) with Python 3.14, NumPy 2.5 and pandas 3.1. Ettin-150M and the
  fine-tuned encoders ran in float32, Falcon-7B in float16 (the LoRA adapters in float32).

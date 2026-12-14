# AI-Generated Text Detection as a Compression Task: code

This repository holds the code of the paper *AI-Generated Text Detection as a Compression Task*: the detection of
AI-generated text out of distribution, with every trained method trained on MAGE only and tested on five datasets
that it never sees in training (GPT-wiki-intro, HC3, IDMGSP, M4GT-Bench and RAID). It holds the code of the
experiments only; the figures of the paper are not drawn here.

## What the repository holds

The code is modular Python code in two folders (Section III-B of the paper).

- `irc_pre_classification/` holds the IRC pre-classification (Incremental Residual Compression): the combined IRC
  automaton (`combined_irc.py`) and the automata of its two stages, IRC-RP (`unsupervised_irc_rp.py`, the repetition
  penalty) and IRC-OT (`unsupervised_irc_ot.py`, the optimal softmax temperature). It needs only NumPy, and no
  automaton reads a label. `README.md` there describes the automata.
- `train_and_test/` holds the data preparation (`prepare_data.py`), the modules of the methods (`methods/`), the
  evaluation (`evaluate.py`) and the tests (`tests/`).

| Module | Method | Reads | Runs on |
|---|---|---|---|
| `prepare_data.py` | the six datasets prepared as in Section III-A: the training set and the test protocols (a) and (b) | the downloaded datasets | CPU |
| `methods/ours_features.py` | our method: the values of a text from one forward pass of Ettin-150M | texts | GPU (CPU for a few texts) |
| `methods/ours_features_reference.py` | the plain implementation of the same values, for the check of `ours_features.py` | texts | CPU or GPU |
| `methods/ours.py` | our method: the scan of the window W and of K, the training, and the decision | stored values | CPU |
| `methods/zero_shot_pair.py` | Fast-DetectGPT (Falcon-7B with Falcon-7B-Instruct) | texts | GPU |
| `methods/binoculars_released.py` | Binoculars as its authors released it (first 512 tokens, released thresholds) | texts | GPU |
| `methods/finetuned_detectors.py` | the fine-tuned classifiers: GPTTrace-1B (the Ettin encoder of 1B parameters), DeBERTa-v3-large and the LoRA classifier (Falcon-7B with low-rank adapters) | texts | GPU |
| `methods/gzip_knn.py` | gzip-kNN (the normalized compression distance of gzip) | texts | CPU cores |
| `methods/length_only.py` | Length only, the baseline that reads the length of a text only | sizes | CPU |
| `evaluate.py` | the decision rules of the other methods; Tables 1 and 2 of the paper | stored values and scores | CPU |

Every module documents its definitions and its command line in its docstring.

## Folder tree

```
AI-generated-text-detection/
    README.md
    requirements.txt
    irc_pre_classification/
        README.md
        __init__.py
        combined_irc.py
        irc_pre_classification.py
        unsupervised_irc_ot.py
        unsupervised_irc_rp.py
    train_and_test/
        prepare_data.py
        evaluate.py
        data/README.md          the prepared text files (not distributed)
        models/README.md        the fitted models (written by ours.py and evaluate.py)
        scores/README.md        the per-text values and scores (written by the modules of methods/)
        methods/
            binoculars_released.py
            finetuned_detectors.py
            gzip_knn.py
            length_only.py
            ours.py
            ours_features.py
            ours_features_reference.py
            zero_shot_pair.py
        tests/
            paper_tables.json   the values of Tables 1 and 2 of the paper (for evaluate.py --check)
            test_*.py
```

## Installation

Python 3.10 or later:

```
python -m pip install -r requirements.txt
```

The IRC pre-classification, `methods/ours.py`, `evaluate.py` and the other modules that read stored values need only
NumPy and pandas; the modules that read a text with a language model also need PyTorch and Transformers.

## Tables 1 and 2 from the stored values and scores (one command)

The stored per-text values and scores of the paper (about 220 MB: numbers and the SHA-256 digests of the texts only,
no text) are distributed separately from the code; their files are listed in `train_and_test/scores/README.md`.
With them in a folder `SCORES`:

```
python train_and_test/evaluate.py --scores SCORES --check
```

The command fits our method on the stored values of its training set (the combined IRC automaton and the 10 refits of
the calibrated pair, W = 775 bytes, K = 31), fits the decision rules of the other methods, prints Table 1 (the
accuracy on each test dataset) and Table 2 (TPR@FPR=1%, TPR@FPR=5%, the dataset-macro accuracy, the accuracy, the
dataset-macro AUROC and the AUROC) for both test protocols, and compares them with the 176 values printed in the
paper (`train_and_test/tests/paper_tables.json`). It takes about a minute and a half on a laptop CPU, reads no text
and needs neither a language model nor a GPU. `--out results.csv` writes every measure (also FPR and FNR, per
dataset), and `--models models` the fitted rules.

## A rerun in four steps

The commands below run from the folder `train_and_test`; the file names are examples, since every module takes its
input and output files as command-line arguments.

**(1) Data** (Section III-A). The six datasets are downloaded from their sources and prepared: MAGE for training, and
GPT-wiki-intro, HC3, IDMGSP, M4GT-Bench (subtask A, English) and RAID (its training split without adversarial
attacks) for testing. Texts longer than 4,999 bytes (UTF-8) are removed; duplicates are removed by the SHA-256 digest
of the canonical form of a text (Unicode NFC, runs of white space as one space); the classes are balanced in
1,000-byte windows; AI texts that are not plain language-model output are left out; and the classes are matched by
length. This gives the training set (240,082 MAGE texts matched by length, among the 291,630 balanced MAGE texts) and
the two test protocols, (a) 386,586 test texts balanced in 1,000-byte windows and (b) 325,766 test texts matched by
length within each dataset.

```
python prepare_data.py --download --raw RAW --out data
```

`--download` fetches the 14 raw files (2.2 GB) from the sources listed in the module, with their sizes and SHA-256
digests (a file that differs is reported: another version of a dataset gives other texts). The module writes
`data/mage.csv` (the 291,630 balanced MAGE texts, with the training set and the validation hold-out of the
fine-tuned classifiers marked), `data/test.csv` (the 425,160 test texts of the two protocols) and `data/counts.csv`
(the texts of every dataset at every stage). The order of the MAGE texts matters (the draws of our method and of
Fast-DetectGPT, and the order of the fine-tuning, are by position): the stored list `mage_texts.csv.gz` gives the
291,630 digests in the order of the paper's runs, with the training set and the hold-out marked, and
`prepare_data.py --order mage_texts.csv.gz` writes `mage.csv` in that order. Its docstring gives each step as it was run for the paper, with the
details that the paper leaves out (the order of the deduplication, the rules that undo the Penn Treebank spacing of
HC3, the seeds of the random draw and the measured subsample of the MAGE openings).

**(2) Per-text values and scores, on a GPU.** The modules that read a text compute the values and scores of every
method and fine-tune the classifiers; gzip-kNN finds its nearest neighbours on CPU cores. The commands that score
texts write one row per text and, started again, go on after the rows already written.

```
# our method: the values of one forward pass of Ettin-150M (float32) for the training and the test texts;
# --self-check compares the first texts with the plain implementation, value for value, before any row is written
python methods/ours_features.py --texts data/mage.csv --out scores/ours_features_mage.csv --self-check 32
python methods/ours_features.py --texts data/test.csv --out scores/ours_features_test.csv

# Fast-DetectGPT: Falcon-7B (reference) with Falcon-7B-Instruct (scoring), whole texts up to 2,048 tokens
python methods/zero_shot_pair.py --texts data/mage.csv --out scores/falcon_mage.csv --dtype fp16
python methods/zero_shot_pair.py --texts data/test.csv --out scores/falcon_test.csv --dtype fp16

# Binoculars as released (the first 512 tokens); the paper decides with the released threshold of its accuracy
# mode, 0.9015 (THRESHOLD_ACCURACY in the module)
python methods/binoculars_released.py --texts data/test.csv --out scores/binoculars_released.csv --dtype fp16

# the fine-tuned classifiers (presets gpttrace-1b, deberta-v3-large, lora-falcon-7b): fine-tuned on the balanced
# MAGE texts (the 5% validation hold-out apart; one 24 GB GPU each), then applied to the hold-out and the test texts
python methods/finetuned_detectors.py train --model gpttrace-1b --train data/mage.csv --out detectors/gpttrace-1b
python methods/finetuned_detectors.py score --detector detectors/gpttrace-1b --texts data/mage.csv --role validation --out scores/gpttrace-1b_validation.csv
python methods/finetuned_detectors.py score --detector detectors/gpttrace-1b --texts data/test.csv --out scores/gpttrace-1b_test.csv

# gzip-kNN on CPU cores: the nearest MAGE texts of every validation query (10,000 MAGE texts, each scored without
# itself) and of every test text, then their decision values for k = 1 .. 64
python methods/gzip_knn.py neighbours --reference data/mage.csv --queries data/gzip_validation.csv --out gzknn_val --workers 8
python methods/gzip_knn.py neighbours --reference data/mage.csv --queries data/test.csv --out gzknn_test --workers 8
python methods/gzip_knn.py score --neighbours gzknn_val --k 1-64 --out scores/gzip_knn_validation.csv
python methods/gzip_knn.py score --neighbours gzknn_test --k 1-64 --out scores/gzip_knn_test.csv
```

The files that `evaluate.py` reads join these scores with the label and the dataset of every text (from
`data/mage.csv` and `data/test.csv`, by `text_sha256`) and with its role (`train`, `validation` or `test`);
`train_and_test/scores/README.md` lists their columns. The training rows of our method are the texts of `mage.csv`
with `in_training_set` = 1. Their order is part of the model, since the draws of the calibrated pair (and those of
Fast-DetectGPT) are by position: the stored values hold them in the order of the paper's fit, and another order gives
other draws. The lists of the paper's validation hold-out (14,582 texts) and of the 10,000 validation queries of
gzip-kNN are the rows with `role` = `validation` of the stored scores; `prepare_data.py --holdout FILE` marks that
hold-out in `mage.csv`.

**(3) Our method, on the stored values (CPU).** `ours.py` chooses W and K by validation on the training texts that
are not drawn (Section IV-B; about six minutes with three worker processes on a laptop), and fits the combined IRC
automaton (without labels) and the 10 refits of the calibrated pair on the values of the training set:

```
python methods/ours.py scan  --values scores/ours_values.csv.gz --out scan.csv --workers 3
python methods/ours.py fit   --values scores/ours_values.csv.gz --out models/ours.json
python methods/ours.py score --model models/ours.json --values scores/ours_values.csv.gz --out scores/ours_decisions.csv
```

`fit` uses the window and K of the paper by default (`--window 775 --k 31`) and reads the rows with `role = train`
in their order (the draws are by position).

**(4) Evaluation (CPU).**

```
python evaluate.py --scores scores --check --out results.csv --models models
```

Steps (3) and (4) read only the per-text values and scores, stored without the texts, so they need neither a language
model nor a GPU.

## One IRC stage per text

The combined IRC automaton is fitted with two nodes on each branch (IRC-RP, then IRC-OT, or IRC-OT, then IRC-RP), and
each text takes its branch by the code of both nodes; a text is then called AI only when the first node of its branch
calls it (Section IV-C of the paper). This is the default, `stages="one_stage"`, of
`irc_pre_classification/combined_irc.py`. The switch also gives `"two_stages"` (either node of the branch calls; with
Ettin-150M the second nodes call 21 of the 386,586 test texts of protocol (a), and the accuracy is 93.37% instead of
93.36%) and `"one_node"` (an automaton with one node per branch, fitted and decided with that node alone; not the
configuration of the paper). `ours.py fit --stages`,
`ours.py scan --stages` and `evaluate.py --irc-stages` select it.

## Tests

```
python irc_pre_classification/combined_irc.py                # each file of irc_pre_classification/ runs its self-test
python train_and_test/tests/test_ours.py
python train_and_test/tests/test_evaluate.py [SCORES]         # with SCORES: also evaluate.py --check on the stored scores
python train_and_test/tests/test_ours_features.py TOKENIZER [--model MODEL]
python train_and_test/tests/test_prepare_data.py
python train_and_test/tests/test_finetuned_detectors.py
python train_and_test/tests/test_gzip_knn.py
python train_and_test/tests/test_zero_shot_pair.py SMALL_MODEL
python train_and_test/tests/test_binoculars_released.py SMALL_MODEL
```

All tests run on a CPU without a download. `test_ours_features.py` builds two tiny causal models with random weights
from the tokenizer that it is given (for example `jhu-clsp/ettin-decoder-150m` from the local cache) and checks
`ours_features.py` against `ours_features_reference.py` bit for bit; with `--model` it checks a real model as well.
The last two take the folder or the Hub name of a small causal language model whose tokenizer adds no special token to
a text.

## Computing environments of the paper

The language models and gzip-kNN ran on two Slurm clusters, and all other steps on a laptop CPU:

| Where | Software |
|---|---|
| RTX 6000 cluster (22 Quadro RTX 6000 GPUs of 24 GB on three nodes, and CPU nodes) | Python 3.10, PyTorch 2.14, Transformers 5.20 |
| B200 cluster (31 nodes of eight NVIDIA B200 GPUs) | PyTorch 2.15, Transformers 5.22 |
| laptop CPU (AMD Ryzen 7 7730U, 8 cores, 15 GB of memory) | Python 3.14, NumPy 2.5, pandas 3.1 |

Ettin-150M computed the values of our method in float32; GPTTrace-1B and DeBERTa-v3-large were fine-tuned and scored
in float32; the Falcon-7B models ran in 16 bits (float16 on the RTX 6000, where bfloat16 is nine times slower; most
scores of Fast-DetectGPT come from a run in bfloat16 on B200 GPUs), with the LoRA adapters of the LoRA classifier in
float32 (Table 3 of the paper).

## Language models

All models are public checkpoints on the Hugging Face Hub; every method that reads a language model runs the one that
its own validation on MAGE picks.

| Module | Hugging Face model |
|---|---|
| `methods/ours_features.py` | `jhu-clsp/ettin-decoder-150m` (Ettin-150M, the default of `--model`) |
| `methods/zero_shot_pair.py`, `methods/binoculars_released.py` | `tiiuae/falcon-7b` (the reference model of Fast-DetectGPT, the observer of Binoculars) and `tiiuae/falcon-7b-instruct` (the scoring model, the performer) |
| `methods/finetuned_detectors.py` | `jhu-clsp/ettin-encoder-1b` (GPTTrace-1B), `microsoft/deberta-v3-large` and `tiiuae/falcon-7b` (the LoRA classifier) |

## What reproduces exactly, and what does not

- From the stored per-text values and scores, `evaluate.py` gives every value of Tables 1 and 2 of the paper at two
  decimals (176 of 176), and every measure of the eight methods on both protocols (accuracy, FPR, FNR, AUROC and the
  two TPR values, on all the texts, on each dataset and as the macro-average) equals the value of the runs behind the
  paper within 5e-9.
- From the stored values of its training set, `ours.py fit` gives the model of the paper exactly (the automaton and
  the 20 refits), and `ours.py scan --stages two_stages` gives every row of the paper's scan of W and K (885 rows; the
  paper's scan took the calls of both nodes of a branch); with one IRC stage per text, the scan chooses the same
  W = 775 bytes and K = 31.
- `ours_features.py` gives the values of its plain implementation bit for bit on one machine (`--self-check`); on
  other hardware the values differ from the stored ones by floating-point rounding only.
- The 10 training draws of Fast-DetectGPT (K = 10 Human and 10 AI texts from every 1,725-byte window of the training
  set) are the CR samples of the 10 refits of our method at that window and K; they are stored with their scores, and
  `evaluate.py` fits its 10 rules from them (or draws them itself from z of the whole training set).
- The scores of the fine-tuned classifiers come from their float32 weights, which were not kept (a float16 copy was
  kept for DeBERTa-v3-large and for the adapters and the head of the LoRA classifier), so a new fine-tuning repeats
  their recipe but not their exact scores.

## Variants that did not pay off, and future work

Two variants of the IRC pre-classification were built and measured, and neither paid for its cost, so their code is
not part of this repository: supervised automata, fitted with labels (an automaton of AI texts and one of Human
texts), and a recursive automaton. The third member of the IRC family, IRC-TP (token perturbation), codes token edits
to undo a paraphraser; it is future work, a separate method that would run before our classification (Section VI-B
of the paper).

# csv

The stored results of the paper: numbers, labels and SHA-256 digests only, no text.

- `per_text/`: the per-text values and scores of every method on the training, validation and test texts, one row
  per text keyed by `text_sha256`. `python train_and_test/evaluate.py --scores csv/per_text --check` computes Tables 1
  and 2 from them.
- `results/`: the values of the tables and figures of the paper, one CSV file each.

The README.md of each folder lists its files and columns.

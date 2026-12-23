# data

This folder is empty in the repository. `prepare_data.py` writes the texts of Section III-A of the paper here, from
the raw files of the six public datasets (`--download` fetches them, and step 1 of the root README.md gives the
command):

- `mage.csv`: the 293,274 balanced MAGE texts, after the step on hybrid texts: `text_sha256, label, n_bytes,
  in_training_set, role, text`. `in_training_set` = 1 for the 244,062 texts of the training set (matched by length),
  and `role` = `validation` for the 14,654 texts that the fine-tuned classifiers hold out (they learn from the other
  278,620).
- `test.csv`: the 1,062,979 texts of test set (b): `text_sha256, dataset, label, n_bytes, in_a, text`, with `in_a` = 1
  for the 325,766 texts of test set (a), matched by length within each dataset.
- `counts.csv`: the AI and Human texts of every dataset at every stage.

`--order ../csv/per_text/mage_texts.csv.gz` gives `mage.csv` the row order and the hold-out of the paper's runs (the
rows of the training set in that order are its fit order). Without `--order`, the rows follow the raw files and the
hold-out is drawn over that order, so it is not the paper's (14,664 texts instead of 14,654). Label 1 = AI, 0 = Human.
`text_sha256` is the SHA-256 digest of the canonical form of a text (`canonical` and `digest` in `prepare_data.py`),
the key of the files in `csv/per_text/`. Read the files with `pandas.read_csv(path, keep_default_na=False)`, so that a
text such as "NA" stays a text.

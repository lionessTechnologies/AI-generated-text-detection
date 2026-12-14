# data

This folder is empty in the repository. It is the place of the prepared text files, written by
`python prepare_data.py --raw RAW --out data` (Section III-A of the paper):

- `mage.csv`: the 291,630 balanced MAGE texts, with `text_sha256, label, n_bytes, in_training_set, role, text`
  (`in_training_set` = 1 for the 240,082 texts of the training set, matched by length; `role` = `validation` for the
  5% hold-out of the fine-tuned classifiers);
- `test.csv`: the 425,160 test texts of the two protocols, with `text_sha256, dataset, label, n_bytes, in_a, in_b,
  text` (386,586 texts in protocol (a), 325,766 in protocol (b));
- `counts.csv`: the AI and Human texts of every dataset at every stage of the preparation.

Label 1 = AI, 0 = Human. Read the files with `pandas.read_csv(path, keep_default_na=False)`, so that a text such as
"NA" stays a text. The texts are not distributed here: they come from the six public datasets of the paper (MAGE,
GPT-wiki-intro, HC3, IDMGSP, M4GT-Bench and RAID), downloaded from their sources (`prepare_data.py --download`).
`text_sha256` is the SHA-256 digest of the canonical form of a text (`canonical` and `digest` in `prepare_data.py`).

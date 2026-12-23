# models

This folder is empty in the repository. It is the place of the fitted models, which hold numbers only:

- `ours.json`, the model of our method (the combined IRC automaton and the 10 refits of the calibrated pair, at
  W = 625 bytes and K = 105), written by `python methods/ours.py fit ... --out models/ours.json` or by
  `python evaluate.py ... --models models`.
- `decision_rules.json`, the fitted decision rules of every method (W, K and the refits of Fast-DetectGPT and
  Binoculars, the thresholds of the fine-tuned classifiers, the k and the threshold of gzip-kNN, the cuts of Length
  only) with the validation score S of each language model, written by `python evaluate.py ... --models models`.
- `scan_fdg.csv` and `scan_bino.csv`, every cell (W, K) of the scans of Fast-DetectGPT and Binoculars, written by
  `evaluate.py --models`.
- `scan_ours.csv`, the scan of our method, written by `python methods/ours.py scan ...`.

# models

This folder is empty in the repository. It is the place of the fitted models, which hold numbers only:

- `ours.json`, the model of our method (the combined IRC automaton and the 10 refits of the calibrated pair, at
  W = 775 bytes and K = 31), written by `python methods/ours.py fit ... --out models/ours.json` or by
  `python evaluate.py ... --models models`;
- `decision_rules.json`, the fitted decision rules of the other methods (thresholds, the refits of Fast-DetectGPT, the
  k of gzip-kNN, the cuts of Length only), written by `python evaluate.py ... --models models`.

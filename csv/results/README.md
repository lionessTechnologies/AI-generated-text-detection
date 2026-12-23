# results

The values behind the tables and figures of the paper, one CSV file each. Numbers, method names and labels only,
no text. Measures are in % and unrounded where the runs kept them (the paper prints two decimals). Counts are numbers
of texts. Test set (a): the 325,766 test texts matched by length within each dataset. Test set (b): all the
1,062,979 test texts.

`table1.csv` and `table2.csv` are written by
`python train_and_test/evaluate.py --scores csv/per_text --results csv/results`.

| File | Table or figure | Columns |
|---|---|---|
| `table1.csv` | Table 1 | `test_set`, `method`, `train_window_bytes`, `train_K` (empty: no window), one column per dataset (balanced accuracy, which equals the ACC in test set (a)). Beside the table of the paper, the file has `<dataset>_ACC` (test set (b)). Row `Texts`: texts per dataset |
| `table2.csv` | Table 2 | `test_set`, `method`, `FPR`, `balanced_ACC_macro`, `F1_macro`, `MacroF1_macro`, `TPR_at_FPR_1`, `TPR_at_FPR_5`, `S`. Here `_macro` = mean over the five datasets, `F1` = the F1 score of the AI class, `MacroF1` = the mean of the F1 scores of the two classes. Beside the table of the paper: `ACC_macro`, `ACC` (both empty in test set (a)), `balanced_ACC`, `F1`, `MacroF1` over all the texts of the test set at once, `AUROC_macro`, `AUROC` |
| `table3.csv` | Table 3, compute in seconds (Section III-B tells how they are counted) | `method`, `devices`, `precision`, then in device-seconds (GPU-seconds, or CPU-core-seconds summed over the processes) `train_fit_s`, `train_choice_of_settings_s`, `train_total_s` and `test_all_texts_s`, then in run time `test_per_text_s` (one text at a time), `retrain_s` and `retrain_per_training_text_s` (the LoRA classifier retrains on two GPUs), and `n_training_texts`, the texts by which the retraining time is divided (for gzip-kNN the 291,630 references of the earlier round, in which its time was measured) |
| `table4.csv` | Table 4 | `compressor_or_language_model`, `kind`, `CR_only`, `CR_plus_length`, `Tstar_only`, `Tstar_plus_length` (both empty for a compressor), `our_method` (dataset-macro balanced accuracy on test set (a): the mean over the five datasets), `test_texts_CR`, `test_texts_our_method` |
| `fig01_macro_measures.csv` | Fig. 1 | `method`, `macro_balanced_accuracy`, `macro_TPR_at_FPR_5`, `macro_TPR_at_FPR_1` (test set (a)) |
| `fig02_flow.csv` | Fig. 2 | `box`, `quantity`, `value` (the pair's counts are means over its 10 refits) |
| `fig03_datasets.csv` | Fig. 3 | `part` (TRAIN, TEST), `dataset`, `stage`, `test_set`, `AI`, `Human`, `total` |
| `fig04_llm_pick.csv` | Fig. 4 | `test_set`, `language_model` (empty: no choice of model), `method`, `dataset_macro_balanced_accuracy`, `validation_S` (it decides the frames and is not printed in the figure), `chosen` (1 = the model the method runs). In each test set, `Fine-tuned classifier` is GPTTrace (which runs Ettin-1B) in the four Ettin rows and the fine-tuned language model of the row in the others (Falcon-7B-Base: the LoRA classifier), so two of its rows are chosen |
| `fig05_llm_pick_s.csv` | Fig. 5 | `method`, `language_model`, `validation_S`, `dataset_macro_balanced_accuracy_test_a`, `chosen` |
| `fig06_train_window.csv` | Fig. 6 (a), (b) | `method`, `train_window_bytes`, `best_K`, `accuracy` (validation on the training texts not drawn) |
| `fig06_train_window_k.csv` | Fig. 6 (c), (d) | `method`, `train_window_bytes`, `K`, `texts_drawn`, `accuracy_mean`, `accuracy_sd` (10 draws), `chosen` |
| `fig07_pair_grid.csv` | Fig. 7 | `panel`, `compressor_or_language_model`, `classifier` (Our method: the calibrated pair with the combined IRC automaton), `dataset_macro_balanced_accuracy` (test set (a)) |
| `fig08_pair_scatter.csv` | Fig. 8 | `panel`, `classifier`, `dataset_macro_balanced_accuracy` (test set (a)). The 3,000 drawn points and the drawn boundaries are not included |
| `fig09_irc_automaton.csv` | Fig. 9 (b) to (e) | `panel`, `element`, `printed` (the label in the figure), `value`, `value_high` (end of a range), `of` (x of y texts, and in the legends of (c) and (e) the count in parentheses). The drawn points of (c) and (e) are not included |
| `fig10_test_sets.csv` | Fig. 10 | `test_set` (the figure shows a, and the rows of b are extra), `panel` (top: texts per 1,000-byte window, bottom: FPR), `row`, `quantity`, `value` |
| `fig11_irc_generators.csv` | Fig. 11 | `kind` (AI, Human), `dataset`, `generator` (as named in its dataset), `texts`, `called_IRC_RP`, `called_IRC_OT` (calls of the combined IRC automaton, test set (a)) |
| `fig12_llm_compare.csv` | Fig. 12 | `test_set`, `language_model`, `measure` (`dataset_macro_balanced_accuracy`, and TPR@FPR=5% and TPR@FPR=1% over all the texts), `value` |
| `validation_S.csv` | Fig. 5, and the frames of Fig. 4 | `method`, `language_model`, `tpr1`, `tpr5`, `balanced_acc`, `S`: the validation score S of every candidate language model (read by `train_and_test/methods/select_llm.py --validation`) |

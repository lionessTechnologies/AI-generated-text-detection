# IRC pre-classification (unsupervised)

IRC (Incremental Residual Compression) calls some texts AI before the classifier sees them. Its automata are fitted
on a pool of training texts without labels; they need only NumPy.

| File | What it is |
|---|---|
| `combined_irc.py` | the combined automaton (`CombinedIRC`) of our method: IRC-RP and IRC-OT in one automaton |
| `unsupervised_irc_rp.py` | the stage IRC-RP: the repetition penalty a* |
| `unsupervised_irc_ot.py` | the stage IRC-OT: the optimal softmax temperature T* |
| `irc_pre_classification.py` | the cascade IRC-RP, then IRC-OT (`IRCPreClassification`) |

## The rule of a stage

A value v (a* or T*) saves s bits of the code of a text. An automaton fitted on N pool texts, n of which it codes,
c_v of them with the value v (V values), prices the residual:

    "no"     c_0  = -log2((N - n + 1) / (N + 2))
    "yes"    c(v) = -log2((n + 1) / (N + 2)) - log2((c_v + 1) / (n + V))

A text is coded when s > c(v) - c_0. The coded set is found in rounds (first the texts that save more than 8 bits,
then until it no longer changes, at most 10 rounds). IRC-RP calls AI every text it codes; IRC-OT only when T* < 1.

## The combined automaton

```
Start --(RP first)--> IRC-RP --(no)--> IRC-OT --(no)--> the classifier
  |                     +--(yes)--> AI    +--(yes, T* < 1)--> AI
  +--(OT first)---> IRC-OT --(no)--> IRC-RP --(no)--> the classifier
                        +--(yes, T* < 1)--> AI    +--(yes)--> AI
```

- **Order arc.** Every text takes the branch (RO: IRC-RP first; OR: IRC-OT first) of its shorter code; the arc to a
  branch costs -log2((n_b + 1) / (N + 2)), with n_b the pool texts on that branch.
- **Nodes.** Each node is the automaton of its stage, fitted on the pool texts that reach it.
- **Fit.** By rounds: the texts choose their branch, the nodes and the arc are fitted again, until no text changes.
- **One IRC stage per text** (`stages="one_stage"`, the default and the paper). A text is called AI only by the first
  node of its branch; the second node still counts in the choice of the branch. `"two_stages"` lets either node call
  (with `force="RO"` this is the cascade), and `"one_node"` gives each branch its first node only.

## Use

```python
from irc_pre_classification import CombinedIRC

irc = CombinedIRC().fit(pool_measures)    # one dict per unlabeled text, no label read
out = irc.predict(measures)
out["called"]                             # the texts called AI
out["called_any_node"]                    # called at either node of the branch (taken out of the pair's samples)
saved = irc.to_dict()                     # plain numbers for JSON; CombinedIRC.from_dict(saved)
```

The measures of a text are the columns `entropy_bits_alpha1`, `entropy_bits`, `alpha_best`, `eof_bits`,
`temperature_star` and `temperature_gain_pct` of `train_and_test/methods/ours_features.py`. The pool should hold
thousands of texts, since the costs depend on its size.

Running a file runs its self-test (`python combined_irc.py`). Supervised and recursive variants were tried and did not
pay off; IRC-TP (token perturbation) is future work.

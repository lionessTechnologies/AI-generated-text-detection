# IRC pre-classification (unsupervised)

Standalone modules of the IRC pre-classification (Incremental Residual Compression). Automata fitted on a pool of
**unlabeled** texts call some texts AI before any classifier sees them. No label is read anywhere.

| File | What it is | Calls AI |
|---|---|---|
| `combined_irc.py` | **the combined automaton** (`CombinedIRC`), the IRC of our method: IRC-RP and IRC-OT in one automaton, in which the order of the two stages is an arc that every text chooses | a text called by the first node of its branch (one IRC stage per text; the switch `stages` gives the other rules) |
| `unsupervised_irc_rp.py` | the stage Unsupervised IRC-RP: the repetition penalty a* | every text it keeps |
| `unsupervised_irc_ot.py` | the stage Unsupervised IRC-OT: the optimal softmax temperature T* | a kept text with T* below 1 |
| `irc_pre_classification.py` | the cascade IRC-RP, then IRC-OT (`IRCPreClassification`); `CombinedIRC(force="RO", stages="two_stages")` is this cascade | a text called by any stage |

Our method (`train_and_test/methods/ours.py`) fits `CombinedIRC` on its training texts without labels; its model
file holds the fitted automaton under `"irc"`, of the kind `"combined_irc"`.

## The rule of a stage

A text is coded by a causal language model. A stage may change the model's distribution for that text by one value
v (the repetition penalty a*, or the temperature T*); the change saves s bits of the text's code. An automaton fitted
on a pool of N texts gives the cost of signalling "yes, with the value v" against "no":

    "no"     c_0   = -log2((N - n + 1) / (N + 2))
    "yes"    c(v)  = -log2((n + 1) / (N + 2)) - log2((c_v + 1) / (n + V))
    cost(v)  = c(v) - c_0

with n the pool texts that are kept, c_v of them with the value v, and V values. The kept set is found by rounds:
first the candidates that save more than 8 bits; then the costs from the kept texts and a new kept set (a candidate is
kept when s > cost(v)); until the kept set no longer changes, or 10 rounds. Every text, of the pool or not, is then
decided with these costs.

Every node of the combined automaton is such a stage, fitted on its own pool: the pool texts that reach the node.

## The combined automaton (`combined_irc.py`)

```
Start --(RP first)--> IRC-RP --(no, or rejected by the pool)--> IRC-OT --(no, or rejected)--> the classifier
  |                     |                                         |
  |                     +--(yes, kept by the pool)--> AI          +--(yes, kept, T* below 1)--> AI
  +--(OT first)---> IRC-OT --(no, or rejected; or kept above 1)--> IRC-RP --(no, or rejected)--> the classifier
                        |                                         |
                        +--(yes, kept, T* below 1)--> AI          +--(yes, kept by the pool)--> AI
```

**The order arc.** Every text first chooses where to turn: the branch RO (IRC-RP first, then IRC-OT) or the branch OR
(IRC-OT first, then IRC-RP). The arc is coded as any other arc of the automaton: c(b) = -log2((n_b + 1) / (N + 2)),
with N the pool texts and n_b of them on the branch b.

**The four nodes.** Each node is the automaton of its stage (the costs and rounds of `unsupervised_irc_rp.py` and
`unsupervised_irc_ot.py`, unchanged), fitted without labels on the pool texts that reach it:

| Node | Fitted on | Calls AI |
|---|---|---|
| RO, first: IRC-RP | the pool texts on RO | every text it keeps |
| RO, second: IRC-OT | the texts on RO that its IRC-RP node does not call | a kept text with T* below 1 |
| OR, first: IRC-OT | the pool texts on OR | a kept text with T* below 1 |
| OR, second: IRC-RP | the texts on OR that its IRC-OT node does not call | every text it keeps |

A text that a node does not call ("no", rejected by the pool, or kept by IRC-OT with T* above 1: such a text is coded
with its temperature) keeps its residual and goes on; the texts that no node calls go on to the classifier with their
residuals (in the method: the calibrated pair, with H_adj and T* unchanged).

**The code length of each branch**, in bits, counted from the code of the text without any arc (the order arc
included):

```
branch RO (IRC-RP, then IRC-OT)
    IRC-RP keeps it (AI):                   c(RO) + c0_RP - net_RP
    otherwise:                              c(RO) + c0_RP + c0_OT - max(net_OT, 0)
branch OR (IRC-OT, then IRC-RP)
    IRC-OT keeps it with T* below 1 (AI):   c(OR) + c0_OT - net_OT
    otherwise:                              c(OR) + c0_OT - max(net_OT, 0) + c0_RP - max(net_RP, 0)

net  = s - cost(v)                    of the text at that node (minus infinity when it is not a candidate);
                                      the node keeps the text when net > 0
c0   = -log2((N - n + 1) / (N + 2))   the "no" arc of the node (N its pool, n the texts it keeps)
```

**The decision: one IRC stage per text.** Every text takes the branch of its shorter code; it takes OR only when OR
is shorter by more than 10^-9 bits (`TIE`: a tie, within rounding, stays on RO, the order of the cascade). By default
(`stages="one_stage"`, the decision of the paper) it is called AI only when the FIRST node of its branch calls it:
IRC-RP on RO, IRC-OT on OR. A call of the second node of a branch is dropped, and that text goes on to the classifier;
the second nodes still take part in the fit and in the choice of the branch (with Ettin-150M they called 3 of the
240,082 training texts and 21 of the 386,586 test texts of protocol (a)). A text without values passes a node at its
"no" arc. The switch `stages` gives two other rules:

| `stages` | Which node may call a text |
|---|---|
| `"one_stage"` (default) | the first node of its branch (the numbers of the paper) |
| `"two_stages"` | either node of its branch (with `force="RO"`: the cascade, call for call) |
| `"one_node"` | a clean one-stage automaton: every branch has its first node only, and the fit, the order arc and the decision use that node alone; its code is c(RO) + c0_RP - max(net_RP, 0) or c(OR) + c0_OT - max(net_OT, 0) (an option, not the numbers of the paper) |

`predict` also returns `called_any_node`, the call of either node of the branch: our method takes these texts out of
the samples of its calibrated pair and decides with `called`.

**The fit by rounds.** First both branches are fitted on the whole pool (RO is then the cascade, OR the cascade with
IRC-OT first), with c(RO) = c(OR). Then every pool text takes its branch, every node is fitted again on the pool texts
that reach it, the order arc is counted again from the texts on each branch, and the texts choose again; until no
text changes its branch, or after 50 rounds (`ROUNDS`; then a warning: the nodes were fitted on the branches of the
round before the last choice).

**The cascade as a special case.** `CombinedIRC(force="RO", stages="two_stages")` puts every text on RO: it is the
cascade IRC-RP, then IRC-OT (`IRCPreClassification()`), call for call and stage for stage.
`CombinedIRC(force="OR", stages="two_stages")` is the cascade with IRC-OT first.

## Use

```python
from irc_pre_classification import CombinedIRC

irc = CombinedIRC()                                           # the combined automaton, one IRC stage per text
irc.fit(pool_measures)                                        # no label is read
result = irc.predict(measures)
result["called"]     # bool array: the texts called AI
result["called_any_node"]   # the texts called at either node of their branch
result["branch"]     # 0: IRC-RP first (RO), 1: IRC-OT first (OR)
result["stage"]      # the node that calls the text: 1 IRC-RP, 2 IRC-OT, 0 not called
result["bits"]       # the code length of the path taken, in bits

saved = irc.to_dict()                                         # plain numbers, for a JSON file (kind "combined_irc")
again = CombinedIRC.from_dict(saved)                          # decides every text as the fitted one did

both = CombinedIRC(stages="two_stages")                      # either node of a branch calls
cascade = CombinedIRC(force="RO", stages="two_stages")        # every text on RO: the cascade IRC-RP, then IRC-OT
```

The measures of a text are plain numbers in a dict (one dict per text): `entropy_bits_alpha1`, `entropy_bits`,
`alpha_best`, `eof_bits`, `temperature_star`, `temperature_gain_pct`, the columns that
`train_and_test/methods/ours_features.py` writes. (`irc.measure(coder, text)` computes them with an arithmetic coder
of a language model that has the methods of the stand-in coder of the self-test of `combined_irc.py`; such a coder is
not part of this repository.) Each stage file can also be used alone (`UnsupervisedIRCRP`, `UnsupervisedIRCOT`), and
the cascade stays as `IRCPreClassification` (stages `("rp", "ot")`, or one stage). The automata need only NumPy.

## Variations that were tried and are not kept here

Two variations were built and measured, and neither paid for its cost, so their code is not part of this folder:

- **Supervised automata** (an AI automaton and a Human automaton, fitted with labels; a text is called AI when the AI
  automaton codes it best).
- **A recursive automaton** (one automaton, one layer of operations, in the place of one tree with a node per
  history).

**IRC-TP** (IRC Token Perturbation), the third member of the IRC family, codes token edits to undo a paraphraser. It
is future work, a separate method that would run before the classification (Section VI-B of the paper), and its code
is not part of this folder.

## Notes

- The pool should hold thousands of texts: the costs of an automaton depend on the pool size.
- Each node is fitted on the pool texts that reach it: the second node of a branch on the texts of the branch that its
  first node does not call (in the cascade, each later stage on the pool texts that the earlier stages do not call AI).
- Running a file directly runs its self-test (`python unsupervised_irc_rp.py`, `python combined_irc.py`).

## Checks

- Self-test of `combined_irc.py` (synthetic measures): `force="RO"` is the cascade of the package, `force="OR"` the
  stages composed by hand; the free automaton agrees with a walk through the nodes, text by text (the code length of
  each branch, the branch, the call); at convergence every node is the fit on the texts that reach it; `to_dict` /
  `from_dict` (through JSON) decide as before; the class that the package exports is the same automaton; the round
  limit gives its warning; `measure` gives the measures of the cascade; with one IRC stage per text (the default) the
  fit, the branches and the code lengths are those of two stages, and a text is called only by the first node of its
  branch; the one-node automaton agrees with a walk through its two nodes.
- `to_dict` / `from_dict`: a pre-classification written and read again decides every text as before (self-test of
  `irc_pre_classification.py`).

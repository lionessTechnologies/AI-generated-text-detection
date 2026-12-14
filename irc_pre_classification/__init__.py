"""IRC pre-classification (Incremental Residual Compression): the automata that call a text AI before any classifier
sees it, each fitted on a pool of texts without labels.

Stages: Unsupervised IRC-RP (the repetition penalty) and Unsupervised IRC-OT (the softmax temperature). Our method
uses the combined automaton (combined_irc.py, CombinedIRC): IRC-RP and IRC-OT in one automaton, in which the order of
the two stages is an arc that every text chooses, with one IRC stage per text. The cascade IRC-RP, then IRC-OT
(irc_pre_classification.py, IRCPreClassification) is its special case CombinedIRC(force="RO", stages="two_stages").
README.md describes the automata."""
from .combined_irc import CombinedIRC
from .irc_pre_classification import IRCPreClassification
from .unsupervised_irc_ot import UnsupervisedIRCOT
from .unsupervised_irc_rp import UnsupervisedIRCRP

__all__ = ["CombinedIRC", "IRCPreClassification", "UnsupervisedIRCRP", "UnsupervisedIRCOT"]

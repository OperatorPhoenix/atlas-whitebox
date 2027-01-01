"""certify/ — THE TRUTH-DISTRIBUTION CERTIFICATE (instrument-completion package 4).

A frozen, hash-verified low-order truth distribution + a held-out certificate harness: turns "the model
gets this natural continuation right" into a calibrated claim (a declared divergence statistic against an
EXACT reference band) rather than an anecdote. Built on the genesis drawer's `markov_corpus` (whose
next-token conditionals are exactly computable) + the standard backend recon path (native reads only).
Gated by `--truthcert-check`.
"""
from .truthcert import SourceHashError, source_hash, freeze_source, load_source, exact_conditional, held_out_split, train_source_model, certificate_from_logits, certify, oracle_logits_of, uniform_logits_of
__all__ = ['SourceHashError', 'source_hash', 'freeze_source', 'load_source', 'exact_conditional', 'held_out_split', 'train_source_model', 'certificate_from_logits', 'certify', 'oracle_logits_of', 'uniform_logits_of']

"""One-site vocabulary prior from counts of the tokenizer's strict spelling classes."""
from collections import Counter
import unicodedata
import numpy as np

def vocabulary_prior(classes):
    kinds = [unicodedata.category(key[0])[0] if key else 'Z' for key in classes.keys]
    counts = Counter(kinds)
    class_sizes = np.asarray([counts[kind] for kind in kinds], dtype=np.float64)
    offsets = np.full(len(classes.labels), -np.inf)
    for_render = np.array([len(token) <= 64 for token in classes.vocab]) & (classes.labels >= 0)
    offsets[for_render] = -np.log(class_sizes[classes.labels[for_render]])
    return (offsets, dict(counts))

def _normalized(score):
    mass = np.exp(score - np.max(score))
    return mass / mass.sum()

def rank(ids, native, offsets, *, mixture):
    ids = np.asarray(ids)
    native = np.asarray(native, dtype=np.float64)
    if ids.ndim != 1 or ids.shape != native.shape or (not len(ids)) or (not np.issubdtype(ids.dtype, np.integer)):
        raise ValueError('Expected aligned native scores and token IDs')
    if np.any(ids < 0) or np.any(ids >= len(offsets)) or (not np.isfinite(native).all()):
        raise ValueError('Invalid native score or vocabulary ID')
    if np.any(np.isnan(offsets[ids])) or np.any(np.isposinf(offsets[ids])):
        raise ValueError('Invalid class prior')
    legal = np.isfinite(offsets[ids])
    ids, native = (ids[legal], native[legal])
    if not len(ids):
        raise ValueError('No renderable class')
    corrected = native + offsets[ids]
    score = (_normalized(native) + _normalized(corrected)) / 2 if mixture else corrected
    return ids[np.argsort(-score, kind='stable')]

def check():
    from .coda_trajectory import SpellingClasses
    vocab = [' Red', 'RED', 'blue', 'green', '7', ' ', '<|stop|>']
    classes = SpellingClasses(vocab, lambda t: t == '<|stop|>')
    bias, counts = vocabulary_prior(classes)
    if counts != {'L': 3, 'N': 1, 'Z': 1}:
        raise AssertionError('Vocabulary variants changed their class prior')
    ids = np.arange(len(vocab))
    logits = np.log([6, 4.5, 4, 3, 4.25, 0.1, 100])
    if rank(ids, logits, bias, mixture=False).tolist() != [4, 0, 1, 2, 3, 5]:
        raise AssertionError('Count correction changed within-class order')
    a = np.exp(logits[:-1])
    b = a / [3, 3, 3, 3, 1, 1]
    expected = np.argsort(-(a / a.sum() + b / b.sum()), kind='stable')
    if not np.array_equal(rank(ids, logits, bias, mixture=True), expected):
        raise AssertionError('Equal mixture differs from probability arithmetic')
    for bad in (logits[:-1], np.full(len(ids), np.nan)):
        try:
            rank(ids, bad, bias, mixture=True)
        except ValueError:
            continue
        raise AssertionError('Invalid native chart accepted')
    return True

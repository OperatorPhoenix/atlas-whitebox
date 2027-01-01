"""sufficiency/void.py — the TYPED VOID (the drawer's single most load-bearing type).

FM records the same defect across five drawers (the S3 class): a zero-width null laundered into a
`K=3` verdict (FM.365/FM.366), a `1e-12` denominator floor feeding hard `±0.05` labels (FM.429), a
signed ratio that is not in `[0,1]` (FM.426). Every one of them is the same move — a degenerate
denominator replaced by an epsilon so that a NUMBER comes out, and the number then carries a verdict.

This drawer does not do that. A zero norm, an empty fiber, a singular Gram, a zero total variance, or
an acyclic tape produces a `Void` — a first-class value with a REASON CODE and the diagnostic that
proves the degeneracy — never `1e-12`, never `1e-300`, never `nan`.

A `Void` is falsy, prints as `VOID(reason)`, and is NOT a float: arithmetic on it raises. That is
deliberate. A caller who wants a number must first decide what a degenerate case means; the reader
refuses to decide for them.
"""
from __future__ import annotations
from dataclasses import dataclass, field
VOID_REASONS = frozenset({'empty_input', 'non_finite_input', 'zero_weight_mass', 'singleton_partition', 'zero_total_variation', 'zero_width_null', 'zero_norm_axis', 'adjoint_failed', 'zero_operator_scale', 'singular_gram', 'no_cycles', 'empty_tape'})

@dataclass(frozen=True)
class Void:
    """A typed absence. `reason` is one of `VOID_REASONS`; `detail` carries the diagnostic that
    PROVES the degeneracy (the condition number, the zero total, the null's width, …) so the caller
    can see exactly which denominator vanished."""
    reason: str
    detail: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.reason not in VOID_REASONS:
            raise ValueError(f'Void: unknown reason code {self.reason!r} (the vocabulary is the contract; add it to VOID_REASONS)')

    def __bool__(self):
        return False

    def __repr__(self):
        if not self.detail:
            return f'VOID({self.reason})'
        bits = ', '.join((f'{k}={v!r}' for k, v in sorted(self.detail.items())))
        return f'VOID({self.reason}; {bits})'
    __str__ = __repr__

    def _no_arith(self, *_a, **_k):
        raise TypeError(f'arithmetic on {self!r}: this quantity has no value — the caller must decide what {self.reason!r} means before computing with it')
    __add__ = __radd__ = __sub__ = __rsub__ = _no_arith
    __mul__ = __rmul__ = __truediv__ = __rtruediv__ = _no_arith
    __float__ = _no_arith

def is_void(x):
    """True iff `x` is a typed VOID. Use this, never `if not x` (a legitimate 0.0 is also falsy —
    and telling a real zero residual from a refused one is exactly what this drawer is for)."""
    return isinstance(x, Void)

"""construct/pointer_counter.py -- THE [294] NORM-FILLER LIFO POINTER COUNTER, lifted once.

WHY THIS MODULE EXISTS (the B1 debt, OWED_SURFACES cycles 40/58(e)/67). The same calibration is
written out THREE times in this drawer:

    bus_plant.build_bus_net       l.491-522   the [301] recompute pole
    store_plant.build_store_net   l.366-396   the byte-exact store pole   (marked "(INHERITED)")
    return_plant.build_return_net l.419-447   the branch-and-return plant  (carries its own LIFT NOTE
                                              at l.409-413 saying the extraction is owed, not taken)

The three sites are NOT edited by this lift and this module does not call them. It is the ONE
parametrized form future consumers build against, and `_check_pointer_counter.py` ties it against all
three source sites' own realized numbers, on the live nets, by exact equality.

THE MECHANISM (copied from the sources, never re-derived -- napkin 5). The pointer state is injected
into the READ TOKEN's embedding row as

    read_base + depth*s_cnt*pcount + sqrt((dmax*s_cnt)^2 - (depth*s_cnt)^2)*pfiller

so the count block's norm is depth-INDEPENDENT: sigma is constant across depths, hence the layer-1
cumulative-threshold banks see UNIFORMLY SPACED pre-activations and the saturation margin is
DERIVABLE rather than fitted. `read_base` is the depth-free part of the row, which at all three sites
is `BG*bg + 3.0*qmag`; it is a parameter here because it is the caller's token convention, not the
counter's mechanism.

Calibration then reads the realized field slope FROM THE WEIGHTS (a native read: one recon_forward,
no hook, no removal) and sizes the bank gain from it:

    sig_ref    = sqrt(mean((ln2 - mean(ln2))^2) + 1e-5)   at layer `calib_layer`, read position
    raw        = (ln2 . pcount) / 2.0
    beta_field = raw / sig_ref                            normed-field units per unit depth
    g_fc       = (target_margin + w_step) / (0.5*|beta_field|)

and the bank pair for depth threshold k in 1..dmax is

    theta          = (k - 0.5)*beta_field
    c_fc[:, hi/lo] = g_fc*pcount                          (the SAME column vector for both)
    c_fc.bias[hi]  = -g_fc*theta + w_step
    c_fc.bias[lo]  = -g_fc*theta - w_step
    c_proj[hi, :]  = +0.1*k*pcount
    c_proj[lo, :]  = -0.1*k*pcount

THE ONE PARAMETRIZED AXIS -- SLOT ALLOCATION. bus/store write the LITERAL pair (2*(k-1), 2*(k-1)+1);
return uses `World.neuron(1)` twice per k. `default_bank_slots` and `allocated_bank_slots` are those
two conventions, kept apart on purpose. On the shipped configurations they realize the SAME integers
(return allocates no other layer-1 neuron before the banks), which is a MEASURED COINCIDENCE and not
a shared definition -- gate cell 3 asserts both halves so the coincidence can never be mistaken for
the identity (the s73 SC-16 discipline: extensional agreement is not a shared definition).

Arithmetic association is preserved verbatim from the sources: every expression here is written in
the source's own operand order, because float addition is not associative and the tie is by EXACT
equality, not by tolerance.

ASCII only. No training, no download, no removal; the one net touch is the calibration read.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Tuple
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
from atlas_whitebox.refusal import AtlasRefusal
from atlas_whitebox.backends.gpt2 import recon_forward
CALIB_DEPTH = 2
CALIB_LAYER = 1
LN_EPS = 1e-05

class PointerCounterRefusal(AtlasRefusal):
    """A malformed pointer-counter presentation, DECLINED with public fields.

    Every condition here is one that would otherwise produce a plausible-looking but wrong plant: a
    non-positive `dmax` silently plants no banks at all (an empty `range`), a slot roster of the wrong
    length silently plants a prefix, and a repeated slot silently overwrites a bank pair with the next
    one's weights. All three are the vacuous-green family -- a construction that "succeeded" having
    built nothing -- so they refuse rather than return."""
    code = 'POINTER_COUNTER_SHAPE'

@dataclass(frozen=True)
class PointerCalibration:
    """The field read, as measured. `raw` and `sig_ref` are carried beside the derived quantities
    because bus/store record them in their `consts` and a consumer tying against those sites needs
    the same grain (return records only `beta_field`/`g_fc`; the two extra fields are recomputed
    identically there)."""
    raw: float
    sig_ref: float
    beta_field: float
    g_fc: float
    target_margin: float
    w_step: float
    calib_depth: int
    calib_layer: int

@dataclass(frozen=True)
class PointerBank:
    """One cumulative-threshold bank pair: the two layer-`layer` neurons that read depth >= k."""
    k: int
    hi: int
    lo: int
    theta: float
    g_fc: float
    w_step: float

@dataclass(frozen=True)
class BankWrites:
    """Exactly the four tensors one bank pair writes, as arrays -- the PURE form of the plant, so a
    consumer (or a gate) can compare against live weights without planting anything."""
    fc_col: np.ndarray
    bias_hi: float
    bias_lo: float
    proj_hi: np.ndarray
    proj_lo: np.ndarray

@dataclass(frozen=True)
class PointerCounter:
    """The planted counter: its pointer setter, the calibration it measured, and its banks."""
    set_pointer: Callable[[int], None]
    calibration: PointerCalibration
    banks: Tuple[PointerBank, ...]
    dmax: int
    s_cnt: float
    read_tok: int
    src_tok: int
    layer: int

    @property
    def slots(self) -> Tuple[Tuple[int, int], ...]:
        return tuple(((b.hi, b.lo) for b in self.banks))

def pointer_fill(depth: int, dmax: int, s_cnt: float) -> float:
    """The filler magnitude that makes the count block's norm depth-independent. `max(0.0, ...)` is the
    sources' own guard: past `dmax` the radical would go negative and the filler saturates at zero
    rather than raising -- copied, because a consumer that clamped differently would not be planting
    the same counter."""
    return float(np.sqrt(max(0.0, (dmax * s_cnt) ** 2 - (depth * s_cnt) ** 2)))

def pointer_state(read_base, pcount, pfiller, depth: int, dmax: int, s_cnt: float) -> np.ndarray:
    """The read token's embedding row at `depth`. Operand order is the sources' verbatim."""
    fill = pointer_fill(depth, dmax, s_cnt)
    return np.asarray(read_base) + depth * s_cnt * np.asarray(pcount) + fill * np.asarray(pfiller)

def make_set_pointer(model, read_tok: int, read_base, pcount, pfiller, dmax: int, s_cnt: float) -> Callable[[int], None]:
    """The `set_pointer(depth)` closure the three sites each define inline. Writes ONLY the read
    token's row; the source token is the caller's (bus/store carry plant-specific content in it,
    return plants a bare background + kmag)."""

    def set_pointer(depth: int) -> None:
        with torch.no_grad():
            model.transformer.wte.weight[read_tok] = torch.as_tensor(pointer_state(read_base, pcount, pfiller, depth, dmax, s_cnt))
    return set_pointer

def calibrate_pointer_field(model, set_pointer: Callable[[int], None], *, src_tok: int, read_tok: int, pcount, target_margin: float, w_step: float, calib_depth: int=CALIB_DEPTH, calib_layer: int=CALIB_LAYER) -> PointerCalibration:
    """Read the pointer field's slope from the weights and size the bank gain from it.

    This is a READ (FM's rule of evidence): one `recon_forward` on the two-token injection, no hook,
    no removal. The read position is the READ TOKEN's, index 1 in `[src_tok, read_tok]` -- the
    sources' `[1]`, written here as the token's position so the convention is visible rather than a
    literal."""
    ids = [src_tok, read_tok]
    set_pointer(calib_depth)
    _l, _r, _wr, inn = recon_forward(model, ids)
    ln2 = np.asarray(inn[calib_layer]['ln2_in'], np.float64)[ids.index(read_tok)]
    sig2 = float(np.sqrt(((ln2 - ln2.mean()) ** 2).mean() + LN_EPS))
    raw = float(ln2 @ np.asarray(pcount)) / 2.0
    beta_field = raw / sig2
    g_fc = (target_margin + w_step) / (0.5 * abs(beta_field))
    return PointerCalibration(raw, sig2, beta_field, g_fc, float(target_margin), float(w_step), int(calib_depth), int(calib_layer))

def default_bank_slots(dmax: int) -> Tuple[Tuple[int, int], ...]:
    """bus/store's LITERAL convention: the banks own layer-1 neurons 0..2*dmax-1 outright."""
    return tuple(((2 * (k - 1), 2 * (k - 1) + 1) for k in range(1, dmax + 1)))

def allocated_bank_slots(world, dmax: int, layer: int=CALIB_LAYER) -> Tuple[Tuple[int, int], ...]:
    """return's ALLOCATOR convention: two `World.neuron(layer)` calls per k, hi first. Order is
    load-bearing -- it is what makes the realized integers reproducible."""
    slots = []
    for _k in range(1, dmax + 1):
        hi = world.neuron(layer)
        lo = world.neuron(layer)
        slots.append((hi, lo))
    return tuple(slots)

def pointer_bank_plan(calibration: PointerCalibration, dmax: int, slots: Optional[Sequence[Tuple[int, int]]]=None) -> Tuple[PointerBank, ...]:
    """The bank roster, PURE. `slots` defaults to the literal convention."""
    if int(dmax) < 1:
        raise PointerCounterRefusal(f'dmax must be >= 1 for the counter to plant any bank at all, got {dmax!r}', dmax=dmax)
    rows = tuple(slots) if slots is not None else default_bank_slots(int(dmax))
    if len(rows) != int(dmax):
        raise PointerCounterRefusal(f'the slot roster has {len(rows)} pairs for dmax={dmax} -- a short roster plants a PREFIX of the banks and the counter reads a lower depth ceiling than declared', n_slots=len(rows), dmax=int(dmax))
    flat = [s for pair in rows for s in pair]
    if len(set(flat)) != len(flat):
        raise PointerCounterRefusal(f"the slot roster repeats neuron(s) {sorted({s for s in flat if flat.count(s) > 1})} -- a repeated slot silently overwrites one bank pair with the next one's weights", slots=tuple((tuple(p) for p in rows)))
    banks = []
    for k, (hi, lo) in zip(range(1, int(dmax) + 1), rows):
        theta = (k - 0.5) * calibration.beta_field
        banks.append(PointerBank(int(k), int(hi), int(lo), theta, calibration.g_fc, calibration.w_step))
    return tuple(banks)

def bank_writes(bank: PointerBank, pcount) -> BankWrites:
    """The four arrays bank `k` writes. Operand order verbatim from the sources."""
    p = np.asarray(pcount)
    return BankWrites(fc_col=bank.g_fc * p, bias_hi=-bank.g_fc * bank.theta + bank.w_step, bias_lo=-bank.g_fc * bank.theta - bank.w_step, proj_hi=0.1 * bank.k * p, proj_lo=-0.1 * bank.k * p)

def apply_pointer_banks(model, banks: Sequence[PointerBank], pcount, layer: int=CALIB_LAYER) -> None:
    """Write the planned banks into `layer`'s MLP. Additive in the World sense: it touches only the
    columns/rows the plan names."""
    h = model.transformer.h[layer]
    with torch.no_grad():
        for bank in banks:
            wr = bank_writes(bank, pcount)
            h.mlp.c_fc.weight[:, bank.hi] = torch.as_tensor(wr.fc_col)
            h.mlp.c_fc.weight[:, bank.lo] = torch.as_tensor(wr.fc_col)
            h.mlp.c_fc.bias[bank.hi] = wr.bias_hi
            h.mlp.c_fc.bias[bank.lo] = wr.bias_lo
            h.mlp.c_proj.weight[bank.hi, :] = torch.as_tensor(wr.proj_hi)
            h.mlp.c_proj.weight[bank.lo, :] = torch.as_tensor(wr.proj_lo)

def read_live_bank(model, bank: PointerBank, layer: int=CALIB_LAYER):
    """What `layer`'s MLP currently holds at this bank's slots, as arrays -- the read side of the tie.
    Recomputes nothing; it is the weights themselves."""
    h = model.transformer.h[layer]
    return {'fc_hi': h.mlp.c_fc.weight[:, bank.hi].detach().cpu().numpy().copy(), 'fc_lo': h.mlp.c_fc.weight[:, bank.lo].detach().cpu().numpy().copy(), 'bias_hi': float(h.mlp.c_fc.bias[bank.hi].item()), 'bias_lo': float(h.mlp.c_fc.bias[bank.lo].item()), 'proj_hi': h.mlp.c_proj.weight[bank.hi, :].detach().cpu().numpy().copy(), 'proj_lo': h.mlp.c_proj.weight[bank.lo, :].detach().cpu().numpy().copy()}

def plant_pointer_counter(model, *, read_base, pcount, pfiller, src_tok: int, read_tok: int, dmax: int, s_cnt: float, target_margin: float, w_step: float, slots: Optional[Sequence[Tuple[int, int]]]=None, layer: int=CALIB_LAYER, calib_depth: int=CALIB_DEPTH, calib_layer: int=CALIB_LAYER) -> PointerCounter:
    """Plant the [294] counter on `model` and return it. Preconditions the caller owns: `src_tok` and
    `read_tok` are allocated token ids whose rows are already planted (the read token's row is
    immediately overwritten by the calibration's `set_pointer`, so only the SOURCE token's content is
    load-bearing), and layer-`layer`'s MLP slots in `slots` are free.

    Leaves the pointer at `calib_depth`, exactly as the three sites do."""
    set_pointer = make_set_pointer(model, read_tok, read_base, pcount, pfiller, dmax, s_cnt)
    calibration = calibrate_pointer_field(model, set_pointer, src_tok=src_tok, read_tok=read_tok, pcount=pcount, target_margin=target_margin, w_step=w_step, calib_depth=calib_depth, calib_layer=calib_layer)
    banks = pointer_bank_plan(calibration, dmax, slots)
    apply_pointer_banks(model, banks, pcount, layer=layer)
    return PointerCounter(set_pointer, calibration, banks, int(dmax), float(s_cnt), int(read_tok), int(src_tok), int(layer))

def recalibrate_from_site(model, consts: dict, *, src_tok: int, read_tok: int, pcount: Any=None) -> PointerCalibration:
    """Recompute a BUILT site's calibration from its finished weights and its own `consts`.

    This is how the gate ties the lift against the three sources without touching them: the
    calibration reads layer-`CALIB_LAYER`'s ln_2 INPUT, which no later step of any of the three
    builders writes (the banks live in that layer's MLP, downstream of ln_2; layer-1 attention is
    zeroed in all three), so recomputing here reproduces the build-time number EXACTLY rather than
    approximately. `pcount` falls back to `consts["pcount"]` -- return's consts do not carry it, so
    that site passes its own direction in."""
    p = consts['pcount'] if pcount is None else pcount
    set_pointer = consts['set_pointer']
    return calibrate_pointer_field(model, set_pointer, src_tok=src_tok, read_tok=read_tok, pcount=p, target_margin=consts['target_margin'], w_step=consts['w_step'])

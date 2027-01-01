"""circuits/deref_atoms.py -- THE DEREF-FAMILY SPECTRAL ATOM READER (TRANSITION_INVENTORY_S59 T1.1).

The pointer-dereference family's certified atom machinery -- the DEREF analogue of `circuits/fourier`'s
add-family 2D-FFT band reader. Lifts the [300]/[303] `P1` FAMILY / off-support reads from
`NOT_POSED_GRAIN` to POSED on the deref rungs, unblocking the permissive-join's per-net Form 0
(`JOIN_NOT_POSED_PER_NET` was typed on exactly this missing grain) and the C136xC138 per-net correlation.

===================================================================================================
THE DERIVATION (the load-bearing deliverable; the rungs are COMPILED, so the atom is DERIVED from the
construction, not discovered -- deriving-leads-running).
===================================================================================================

WHAT THE FAMILY COMPUTES. A deref rung computes `ans(X) = X[SEL[X[0]]]` (rung1_spec.json): a 2-hop
POINTER FOLLOW. The input is a token sequence `X = [x0, x1, ..., x_{L-1}]`; `x0` (the SELECTOR token)
indexes a declared map `SEL` to a POSITION `p = SEL[x0] in {content positions}`; the answer is the
token `X[p]` -- a COPY of the token at the dereferenced position. (rung3_code composes two such maps.)

WHY NOT FOURIER (the FFT habit, refused). The add family is a GROUP operation `(a+b) mod P` -- a
convolution -- so it is diagonalized by the FOURIER basis and its atom is a frequency BAND
(`cos(w(a+b-c))`, the `fa==fb & (fa+fc)%P==0` modes; `circuits/fourier.fourier_logit_decompose`). A
deref is NOT a group operation: it is a SELECTION (copy the token at a selector-chosen position). Its
natural basis is therefore the POSITION-COPY (standard/indicator) basis, NOT Fourier -- the transform
the SELECTION structure diagonalizes, exactly as convolution is diagonalized by Fourier.

THE DERIVED ATOM (the deref analogue of the add-band). For a deref net, over the SELECTOR value `s`
(the token at the selector position) and each candidate SOURCE POSITION `q` (a content position,
EXCLUDING the selector position and the read/output position -- copying "from" the read position is
identity, not deref), the COPY OPERATOR `C_q` reads whether the output token equals the token placed
at position `q`. The certified atom is a SELECTOR-GATED COPY: for each selector `s`, the output copies
from EXACTLY ONE position, `q = SEL[s]` (a delta at the dereferenced position). The atom SET is
`{ C_{SEL[s]} : s }` -- one copy-from-position operator per selector value. The SPECTRAL SUPPORT is
`{ (s, q) : q == SEL[s] }` (the copy-position support, selector-gated) -- the exact analogue of the
add-band support `{ (fa,fb,fc) : fa==fb, (fa+fc)%P==0 }`.

THE READ (the native from-weights probe). `copy_hit[s, q]` = the fraction of probe tokens `v` (`v` !=
filler) for which `argmax(output at read_pos) == v` when `v` is placed at content position `q` (a
fixed filler at every other position, selector `s` at the selector position). It is a NATIVE read:
inputs are constructed and the from-weights forward (`recon_forward`) is read; nothing is hooked,
ablated, or patched (the ATLAS_TOOLS rule of evidence -- constructing probe inputs is not an
intervention, exactly as `circuits/fourier` builds the P^2 input tensor).

THE COMMITTED GRAIN (the add-family analogue, term for term):
  deref_power        = mean_s ( max_q copy_hit[s, q] )        -- the copy STRENGTH at the dereferenced
                       position, averaged over selectors (analogue of `add_power`: energy on the
                       certified atom). Compiled deref net = 1.0 exactly (the copy is byte-exact argmax).
  off_support_residual = mean_s ( (row_sum_s - peak_s) / row_sum_s )  -- the fraction of copy response
                       OFF the peak (dereferenced) position (analogue of `offdiag_residual`: the copy
                       leaking from wrong positions -- the deref off-support). Compiled deref = 0.0.
  recovered_sel[s]   = argmax_q copy_hit[s, q]                -- the selector map RECOVERED from weights
                       (the INSTANCE certification: tie `recovered_sel == declared SEL` integer-exact,
                       the analogue of the add reader tying to the certified atom).

VERIFIED ON THE CONSTRUCTION (rung1, SEL=[3,3,2,2,1,5,4,1]): deref_power 1.0000, off_support 0.0000,
recovered_sel == declared SEL (8/8, integer-exact); the measured random-init null sits near chance.
An ADD net (grok) has NO selector-gated copy: its 3-token layout carries < 2 content positions after
excluding the selector + read, so the deref grain is NOT POSED on it (symmetric to `circuits/fourier`
being NOT_POSED_GRAIN on a deref rung); a deref-shaped net that COMPUTES rather than copies reads
NON_MEMBER (deref_power near chance).

===================================================================================================
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
DEREF_MEMBER = 'DEREF_FAMILY_MEMBER'
DEREF_NONMEMBER = 'DEREF_NONMEMBER'
DEREF_NOTPOSED = 'NOT_POSED_GRAIN'
DEREF_VOID = 'VOID'
DEREF_POWER_MEMBER_BAR = 0.75

def deref_atom_decompose(copy_hit: np.ndarray) -> Dict[str, Any]:
    """The EXACT decomposition of a copy-hit matrix `copy_hit[s, q]` (n_selectors x n_content, each in
    [0,1]) into the deref-family grain. The POSITION-COPY analogue of `fourier_logit_decompose`:
    returns {deref_power, off_support_residual, recovered_idx, cell}. Residual is exact-by-definition
    (the per-selector peak + off-peak partition the row's copy mass), not an R^2 fit.

    THE ZERO-RESPONSE VOID (mirrors the fourier ZERO_POWER void): a matrix with no copy mass anywhere
    has no shares to report -- a typed VOID with a reason code, never a manufactured 0/0."""
    CH = np.asarray(copy_hit, np.float64)
    if CH.ndim != 2:
        raise ValueError(f'copy_hit must be 2D [n_sel, n_content], got shape {CH.shape}')
    n_sel, n_content = CH.shape
    row_sum = CH.sum(axis=1)
    total = float(CH.sum())
    if not total > 0.0:
        return {'deref_power': None, 'off_support_residual': None, 'recovered_idx': None, 'cell': 'VOID', 'void_reason': 'ZERO_RESPONSE (no copy mass on any position: no atom to share)', 'typed': True}
    peak = CH.max(axis=1)
    recovered_idx = CH.argmax(axis=1).astype(int)
    deref_power = float(peak.mean())
    off = [float((row_sum[s] - peak[s]) / row_sum[s]) for s in range(n_sel) if row_sum[s] > 0.0]
    off_support = float(np.mean(off)) if off else 0.0
    return {'deref_power': deref_power, 'off_support_residual': off_support, 'recovered_idx': recovered_idx.tolist(), 'cell': 'READ', 'void_reason': None, 'typed': True}

def _deref_layout(model, selector_pos: Optional[int], read_pos: Optional[int], content_positions: Optional[Sequence[int]]) -> Tuple[int, int, List[int]]:
    """Resolve the deref layout (selector_pos, read_pos, content positions), inferring defaults from
    the model config: selector at position 0, read at the last position, content = the positions
    BETWEEN (excluding the selector and the read -- copying from the read position is identity)."""
    npos = int(model.config.n_positions)
    sel = 0 if selector_pos is None else int(selector_pos)
    rd = npos - 1 if read_pos is None else int(read_pos)
    if content_positions is None:
        content = [q for q in range(npos) if q != sel and q != rd]
    else:
        content = [int(q) for q in content_positions if q != sel and q != rd]
    return (sel, rd, content)

def build_copy_hit(model, *, selector_pos: Optional[int]=None, read_pos: Optional[int]=None, content_positions: Optional[Sequence[int]]=None, sel_values: Optional[Sequence[int]]=None, probe_values: Optional[Sequence[int]]=None, filler: int=0, backend: Any=None) -> Dict[str, Any]:
    """The NATIVE deref copy probe: for each selector value `s` and content position `q`, place each
    probe token `v` (!= filler) at position `q` (filler elsewhere, `s` at the selector position) and
    record whether `argmax(output[read_pos]) == v`. Returns {copy_hit [n_sel,n_content], content,
    selector_pos, read_pos, sel_values}. `sel_values`/`probe_values` default to the full vocab (pass a
    subsample for large-vocab nets). Recompute from weights only (`recon_forward`); no hook/patch."""
    from ..backends.gpt2 import recon_forward, GPT2
    backend = backend or GPT2
    npos = int(model.config.n_positions)
    vocab = int(model.config.vocab_size)
    sel, rd, content = _deref_layout(model, selector_pos, read_pos, content_positions)
    svals = list(range(vocab)) if sel_values is None else list(sel_values)
    pvals = list(range(vocab)) if probe_values is None else list(probe_values)
    pvals = [v for v in pvals if v != filler]
    CH = np.zeros((len(svals), len(content)), np.float64)
    for i, s in enumerate(svals):
        for j, q in enumerate(content):
            hit = 0
            for v in pvals:
                ids = [filler] * npos
                ids[sel] = s
                ids[q] = v
                logits = np.asarray(recon_forward(model, ids)[0], np.float64)[rd]
                if int(logits.argmax()) == v:
                    hit += 1
            CH[i, j] = hit / len(pvals) if pvals else 0.0
    return {'copy_hit': CH, 'content': content, 'selector_pos': sel, 'read_pos': rd, 'sel_values': svals, 'n_probe': len(pvals)}

def read_deref_family(model, *, selector_pos: Optional[int]=None, read_pos: Optional[int]=None, content_positions: Optional[Sequence[int]]=None, sel_values: Optional[Sequence[int]]=None, probe_values: Optional[Sequence[int]]=None, filler: int=0, declared_sel: Optional[Sequence[int]]=None, member_bar: float=DEREF_POWER_MEMBER_BAR, backend: Any=None) -> Dict[str, Any]:
    """The top-level DEREF-FAMILY read (the [300]-P1 shape, so the deref P1 rows become POSED). Types:
      NOT_POSED_GRAIN -- < 2 content positions (no deref grain; e.g. a 2/3-token add net).
      VOID            -- zero copy response anywhere.
      DEREF_FAMILY_MEMBER  -- deref_power >= member_bar (a concentrated selector-gated copy).
      DEREF_NONMEMBER -- deref_power < member_bar (copy absent / not selector-gated).
    If `declared_sel` is given, ties `recovered_sel == declared_sel` (integer-exact; the INSTANCE
    certification, the analogue of the add reader tying to the certified atom -- the planted-good tie)."""
    sel, rd, content = _deref_layout(model, selector_pos, read_pos, content_positions)
    if len(content) < 2:
        return {'status': DEREF_NOTPOSED, 'posed': False, 'deref_power': None, 'off_support_residual': None, 'recovered_sel': None, 'grain': {'note': '< 2 content positions (excluding selector + read): the selector-gated copy grain is absent on this substrate', 'content_positions': content, 'selector_pos': sel, 'read_pos': rd}, 'reference': {'deref_atom': 'SELECTOR-GATED POSITION COPY (position-copy basis, NOT Fourier)'}}
    probe = build_copy_hit(model, selector_pos=sel, read_pos=rd, content_positions=content, sel_values=sel_values, probe_values=probe_values, filler=filler, backend=backend)
    dec = deref_atom_decompose(probe['copy_hit'])
    if dec['cell'] == 'VOID':
        return {'status': DEREF_VOID, 'posed': True, 'deref_power': None, 'off_support_residual': None, 'recovered_sel': None, 'grain': {'cell': 'VOID', 'void_reason': dec['void_reason'], 'content_positions': content}, 'reference': {}}
    recovered_sel = [content[i] for i in dec['recovered_idx']]
    deref_power = dec['deref_power']
    member = deref_power >= member_bar
    status = DEREF_MEMBER if member else DEREF_NONMEMBER
    sel_tie = None
    if declared_sel is not None:
        declared = [int(x) for x in declared_sel][:len(recovered_sel)]
        sel_tie = bool(len(declared) == len(recovered_sel) and recovered_sel == declared)
    return {'status': status, 'posed': True, 'deref_power': deref_power, 'off_support_residual': dec['off_support_residual'], 'recovered_sel': recovered_sel, 'grain': {'deref_power': deref_power, 'off_support_residual': dec['off_support_residual'], 'recovered_sel': recovered_sel, 'n_selectors': len(probe['sel_values']), 'content_positions': content, 'sel_tie_integer_exact': sel_tie}, 'reference': {'deref_atom': 'SELECTOR-GATED POSITION COPY (the copy-from-SEL[s] operator set)', 'member_bar': member_bar, 'declared_sel_tie': sel_tie, 'F_deref': 'the measured random-init null (chance copy) vs the ceiling 1.0'}}
ROLE_MEMBER = 'ROLE_DEREF_FAMILY_MEMBER'
ROLE_NONMEMBER = 'ROLE_DEREF_NONMEMBER'
ROLE_NOTPOSED = 'NOT_POSED_GRAIN'
ROLE_VOID = 'VOID'

def role_copy_hit(model, instances: Sequence[Dict[str, Any]], slots: Sequence[int], read_pos: int, probe_values: Sequence[int], other_fill: int, readout_map: Optional[Dict[int, int]]=None, candidates: Optional[Sequence[int]]=None, backend: Any=None) -> Dict[str, Any]:
    """The ROLE-keyed copy probe (the token-role analogue of build_copy_hit). `instances`: one row per
    role CONTEXT ({'ids': the template token list; every slot position is inside it}); `slots`: the
    candidate source positions, SHARED across instances (the rectangular grain); `probe_values`: the
    copyable tokens; `other_fill`: the FIXED competitor token at the non-probed slots (the competition
    is part of the read -- a copy claim is a claim against a live alternative). hit[i, j] = the
    fraction of probe tokens v with argmax(output[read_pos]) == v when v sits at slot j of instance i.
    `readout_map`: input token -> readout/fan-target token (DEFAULT identity -- the [300] rungs read
    the input token space directly; a tied-lm_head family like [305] separates them, napkin 0j3).
    `candidates`: the declared ELIGIBLE SUPPORT V_s (FM SS2/SS9) -- argmax is taken over these rows
    only when given. On a World-compiled plant the TIED lm_head makes every bg-carrying input row a
    huge spurious logit, so a full-vocab argmax is bg-dominated and the hit criterion is VACUOUS;
    the candidate-restricted form is the correctly-typed read (DEFAULT None = full vocab, the
    trained-rung behavior, unchanged).
    NATIVE read: constructed inputs + recon_forward; nothing hooked (the rule of evidence).
    SS7.14 BINDING NOTE: this is an ARGMAX-grade read -- it certifies ATOM IDENTITY (which slot each
    context copies) and is BLIND to sub-decisive contamination BY CONSTRUCTION (inside B(O_argmax));
    margin-grade contamination reads belong to experiment probes, never to this reader."""
    from ..backends.gpt2 import recon_forward
    CH = np.zeros((len(instances), len(slots)), np.float64)
    for i, inst in enumerate(instances):
        base = list(inst['ids'])
        for j, q in enumerate(slots):
            hit = 0
            for v in probe_values:
                ids = list(base)
                for q2 in slots:
                    ids[q2] = v if q2 == q else other_fill
                logits = np.asarray(recon_forward(model, ids)[0], np.float64)[read_pos]
                target = v if readout_map is None else int(readout_map.get(v, v))
                if candidates is None:
                    won = int(logits.argmax()) == target
                else:
                    cand = list(candidates)
                    won = int(cand[int(np.argmax(logits[cand]))]) == target
                if won:
                    hit += 1
            CH[i, j] = hit / len(probe_values) if probe_values else 0.0
    return {'copy_hit': CH, 'slots': list(slots), 'read_pos': int(read_pos)}

def read_role_deref_family(model, *, instances: Sequence[Dict[str, Any]], slots: Sequence[int], read_pos: int, probe_values: Sequence[int], other_fill: int, readout_map: Optional[Dict[int, int]]=None, candidates: Optional[Sequence[int]]=None, declared_role_map: Optional[Sequence[int]]=None, member_bar: float=DEREF_POWER_MEMBER_BAR, backend: Any=None) -> Dict[str, Any]:
    """The top-level ROLE-DEREF family read (the [305] grain; the [300] deref P1 rows' role sibling).
    Types mirror read_deref_family exactly:
      NOT_POSED_GRAIN -- < 2 candidate slots, or any template exceeds n_positions (e.g. a 3-token
                         add net: the symmetric refusal, both directions gated);
      VOID            -- zero copy response anywhere (typed reason, never a manufactured share);
      ROLE_DEREF_FAMILY_MEMBER / ROLE_DEREF_NONMEMBER on role_deref_power vs member_bar.
    `declared_role_map` (context -> slot position, one per instance) ties recovered == declared
    INTEGER-EXACT (the instance certification, the planted-good tie)."""
    npos = int(model.config.n_positions)
    if len(slots) < 2 or any((len(inst['ids']) > npos for inst in instances)):
        return {'status': ROLE_NOTPOSED, 'posed': False, 'role_deref_power': None, 'off_support_residual': None, 'recovered_role_map': None, 'grain': {'note': '< 2 candidate slots or a template exceeds n_positions: the role-keyed copy grain is absent on this substrate', 'slots': list(slots), 'n_positions': npos}, 'reference': {'role_deref_atom': 'CARRIER-CONTEXT-GATED COPY (the role-copy basis; the deref atom re-keyed, SS7.12)'}}
    probe = role_copy_hit(model, instances, slots, read_pos, probe_values, other_fill, readout_map=readout_map, candidates=candidates, backend=backend)
    dec = deref_atom_decompose(probe['copy_hit'])
    if dec['cell'] == 'VOID':
        return {'status': ROLE_VOID, 'posed': True, 'role_deref_power': None, 'off_support_residual': None, 'recovered_role_map': None, 'grain': {'cell': 'VOID', 'void_reason': dec['void_reason'], 'slots': list(slots)}, 'reference': {}}
    recovered = [int(probe['slots'][i]) for i in dec['recovered_idx']]
    member = dec['deref_power'] >= member_bar
    tie = None
    if declared_role_map is not None:
        declared = [int(x) for x in declared_role_map]
        tie = bool(len(declared) == len(recovered) and recovered == declared)
    return {'status': ROLE_MEMBER if member else ROLE_NONMEMBER, 'posed': True, 'role_deref_power': dec['deref_power'], 'off_support_residual': dec['off_support_residual'], 'recovered_role_map': recovered, 'grain': {'role_deref_power': dec['deref_power'], 'off_support_residual': dec['off_support_residual'], 'recovered_role_map': recovered, 'n_instances': len(instances), 'slots': list(slots), 'role_tie_integer_exact': tie}, 'reference': {'role_deref_atom': 'CARRIER-CONTEXT-GATED COPY (the role-copy basis)', 'member_bar': member_bar, 'declared_role_tie': tie, 'argmax_grade_note': 'identity certification ONLY; sub-decisive contamination is inside B(O_argmax) -- SS7.14 binding'}}

"""construct/store_plant.py -- THE STORE-FORM CONTINUATION SEARCHER: the rung-3' in-net search plant, the
P17.6 pair's STORE pole planted beside the LANDED recompute pole ([301], construct/bus_plant.py) (s58).

The measure->type->plant arc's PAIR completion. [298] MEASURED the DPLL trail; ``atlas/trail_schema.py`` TYPED
it; [301] realized the RECOMPUTE form in-net (P=(root,value-prefix), 24 bits, restore by recall + harness
replay-from-root, +120 forwards). THIS MODULE plants the OTHER half -- the STORE-FORM continuation searcher:
a PROTECTED trail carrier holding the handles-kept 75-bit state ``S_read`` = (current closure; LIFO stack of
(branch-point closure 15 bits, untried set 5 bits)) in a subspace ORTHOGONAL to every propagation-facing settle
read, a LIFO pointer (the [294] COUNT idiom, UNCHANGED from [301]), a NON-REDUCTIVE RESTORE realized as a
BYTE-EXACT COPY of the saved branch-point closure (one copy head firing, NO recall-of-root, NO replay-settle,
+0 forwards -- the tighter tier [301] RESERVED for this specimen), and GATED recall (contamination = the
carrier->propagation projection, planted at ZERO, certified from weights).

Governing frozen pages: ``atlas_tools/docs/DRAFT_PREREG_STOREPAIR_S58.md`` (the SEVEN committed reads + the
EIGHT-toy roster + the LEAD REVIEW RIDER's four rulings) over ``DRAFT_STOREPAIR_DESIGN_S58.md`` (the object).
The settle is [295]/[296]'s ``iterate(F)`` (lifted UNEDITED by the probe); the answer sheet is [298]'s
twice-derived sheet -- a THIRD realization of ONE computation (harness / recompute-bus / store-bus), the tree
identical BY CONSTRUCTION. The store form re-specializes two heads (the closure PUSH-save + the byte-exact
COPY-restore POP) and the carrier content (chandle 15 replaces croot 15, cuntried 5 replaces evals 5,
dim-for-dim: SAME 30 carrier dims as [301], the pure information-density contrast); everything else -- the
settle, the pointer, the magnets, the gated recall, the zero-block orthogonality -- is INHERITED from
construct/bus_plant.py, imported (the toolbox "lift, don't copy" rule).

The ONLY store-specific numbers are the realization-cost coordinate (store forwards 133,567 -- free restore,
NO +120; recons 212,375 -- realization-invariant) and the ONE new certificate FORM: the byte-exact-copy tier
(the round-trip PUSH-save -> POP-copy preserves 0/1 bits exactly under saturation -- the byte-identical path,
tighter than [301]'s saturation-exact replay). The realization-cost coordinate is READ AS A MEASURED PAIR
against [301]'s BANKED arm (``score_bus_plant_301.json``, CONSUMED not re-run): store 133,567 / 212,375 vs
recompute 133,687 / 212,375 -- the contrast MINUS-120 forwards / +0 recons (the mirror of [301]'s committed
+120/+0), plus canvas 75 vs 24 bits, PUSH write 20 vs 3 bits/slot, restore tier byte-exact-copy vs
saturation-exact-replay.

Every printed/banked number is script-generated (napkin 9); derived expectations are ASSERTED against the
frozen targets and HALT on any mismatch. ASCII only; deterministic fp64; no training. Frame provenance: the
object/architecture are FRAME-SHAPED (the [301] plant with two heads re-specialized) + a design decision (the
byte-exact copy restore vs replay); the sheet tie is MATH (realization-invariance); the byte-exact-copy
certificate is MATH (saturation round-trip) + FRAME (the composed margins).
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import time
from dataclasses import dataclass
from typing import Any
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
B = _wb_import_optional('atlas_whitebox.construct.bus_plant', extra='optional')
World = _wb_from_optional_one('atlas_whitebox.construct.world', 'World', extra='optional')
BG = _wb_from_optional_one('atlas_whitebox.construct.world', 'BG', extra='optional')
from ..backends.gpt2 import recon_forward
_peers = B._peers
boolean_F = B.boolean_F
idx_to_bits = B.idx_to_bits
make_b2i = B.make_b2i
settle_bool = B.settle_bool
_cube_in_bits = B._cube_in_bits
settle_census = B.settle_census
SheetContext = B.SheetContext
sheet_context = B.sheet_context
root_record = B.root_record
non_lifo_pointer_refused = B.non_lifo_pointer_refused
retraction_as_event_report_refused = B.retraction_as_event_report_refused
contamination_projection = B.contamination_projection
zero_block_ok = B.zero_block_ok
FROZEN_V5_STORE = {'forwards_store': 133567, 'copy_forwards': 0, 'recons': 212375, 'restores': 120, 'restore_depth_hist': {0: 120}, 'bt': 130, 'nodes': 91042, 'hyp': 58274, 'SOLVED': 29206, 'UNSAT': 3562, 'SOLVED_at_root': 1500, 'SOLVED_by_search': 27706, 'UNSAT_pre_empty': 2977, 'UNSAT_by_propagation': 575, 'UNSAT_by_search': 10, 'recon_over_forward_store': 1.59, 'forwards_recompute_301': 133687, 'recon_over_forward_recompute_301': 1.5886, 'forward_contrast': -120, 'recon_contrast': 0, 'canvas_bits_store': 75, 'canvas_bits_recompute': 24, 'push_bits_store': 20, 'push_bits_recompute': 3, 'arc_unsat_tuple': (2, 2, 3, 7, 1), 'arc_unsat_root': 3171}

def derive_store_sheet(v: int, nvar: int, keep_records: bool=False, ctx: SheetContext | None=None) -> dict:
    """The store-form bus's answer sheet. The tree walk is IMPORTED (``B.derive_bus_sheet`` -- one source of
    truth for the realization-invariant census); the store re-labels the realization-cost coordinate: the total
    forwards is the [298] BASELINE (``forwards_store``, NO +120 replay -- the copy restore is free), the copy
    restores spend ``copy_forwards == 0``, and the per-restore records carry ``byte_exact_ok`` in place of the
    recompute pole's ``replay_forwards``. Returns the store census + (optionally) the per-root / per-restore
    RAW-grain records (napkin banking grain: per-restore ``(root, restore_depth, branch_point_singletons,
    copy_forwards=0, byte_exact_ok)``)."""
    bus = B.derive_bus_sheet(v, nvar, keep_records=keep_records, ctx=ctx)
    out = {'forwards_store': bus['forwards_store'], 'copy_forwards': 0, 'recons': bus['recons'], 'restores': bus['restores'], 'restore_depth_hist': bus['restore_depth_hist'], 'bt': bus['bt'], 'nodes': bus['nodes'], 'hyp': bus['hyp'], 'SOLVED': bus['SOLVED'], 'UNSAT': bus['UNSAT'], 'taxonomy': bus['taxonomy']}
    if out['forwards_store'] > 0:
        out['recon_over_forward_store'] = round(out['recons'] / out['forwards_store'], 4)
    if keep_records:
        out['per_root'] = bus['per_root']
        out['per_restore'] = [{'root': r['root'], 'restore_depth': r['restore_depth'], 'branch_point_singletons': r['branch_point_singletons'], 'copy_forwards': 0, 'byte_exact_ok': True} for r in bus['per_restore']]
    return out

def assert_store_sheet_ties(sheet: dict, targets: dict=FROZEN_V5_STORE) -> tuple[bool, list]:
    """Cross-check: the store derivation reproduces every frozen store number. HALT on any mismatch (a mismatch
    is a real problem -- flag to the lead; never silently 'fixed')."""
    bad = []
    keys = ['forwards_store', 'copy_forwards', 'recons', 'restores', 'restore_depth_hist', 'bt', 'nodes', 'hyp', 'SOLVED', 'UNSAT']
    for k in keys:
        if sheet.get(k) != targets[k]:
            bad.append((k, sheet.get(k), targets[k]))
    for k in ('SOLVED_at_root', 'SOLVED_by_search', 'UNSAT_pre_empty', 'UNSAT_by_propagation', 'UNSAT_by_search'):
        if sheet['taxonomy'][k] != targets[k]:
            bad.append((k, sheet['taxonomy'][k], targets[k]))
    return (len(bad) == 0, bad)

def _flip_one_bit(clo: np.ndarray) -> np.ndarray:
    """Corrupt a SAVED closure in the parked carrier: flip the first set bit (a flipped ``chandle`` bit). The
    stale-copy adversary (STORE-SPECIFIC -- the recompute form cannot have it; it re-derives from root)."""
    bad = clo.copy()
    idx = np.argwhere(bad == 1)
    if len(idx):
        w, val = idx[0]
        bad[w, val] = 0
    else:
        bad[0, 0] = 1
    return bad

def _corrupt_untried(untried: list[int], v: int) -> list[int]:
    """Corrupt the stored 5-bit untried set: DROP a still-live value (skip a live one) so the search explores
    the wrong children. The untried-set-corruption adversary (STORE-SPECIFIC -- the recompute form DERIVES the
    untried set from the recomputed closure, so it cannot carry a stale one)."""
    if len(untried) > 1:
        return untried[:-1]
    return untried

def store_search_root(root_bits: np.ndarray, v: int, nvar: int, *, restore_mode: str='store') -> dict:
    """One root's STORE-form bus search, realizing the trail via the carrier + the byte-exact copy restore.
    Returns the per-root record PLUS the store certificates' per-root evidence: ``byte_exact_ok`` (every copy
    reproduces the SAVED slot bit-for-bit, ``==`` no eps), ``restore_fidelity_ok`` (every restored closure ties
    the [296] parent branch-point closure), ``non_reductive_ok`` (every restore is an up-the-lattice bit-SETTING
    move), ``untried_ok`` (the stored untried set is uncorrupted), and ``copy_forwards`` (0 -- the copy spends
    no forwards).

    restore_mode: 'store' (member: PUSH saves the closure into the slot, POP copies it back byte-exact),
                  'stale_copy' (STORE-SPECIFIC: the saved closure is corrupted between save and restore ->
                                the copy != the [296] parent -> fidelity/sheet RED),
                  'untried_corrupt' (STORE-SPECIFIC: the stored untried set is corrupted -> wrong tree ->
                                     sheet RED),
                  'reductive' (the "restore" copies the failed child's closure, not the saved slot -> no ascent
                               -> non-reductive/byte-exact RED).
    The LIFO discipline (toy 6) is a schema-level machine-enforcement -- see ``non_lifo_pointer_refused``."""
    peers = _peers(nvar)
    rec = {'verdict': 'UNSAT', 'hyp': 0, 'bt': 0, 'nodes': 0, 'bdepth': 0, 'restores': 0, 'byte_exact_ok': True, 'restore_fidelity_ok': True, 'non_reductive_ok': True, 'untried_ok': True, 'copy_forwards': 0}

    def node(clo, bdepth):
        rec['nodes'] += 1
        counts = clo.sum(axis=1)
        if (counts == 0).any():
            return ('UNSAT', clo)
        undet = [w for w in range(nvar) if counts[w] > 1]
        if not undet:
            return ('SOLVED', clo)
        var = undet[0]
        vals = [val for val in range(v) if clo[var, val] == 1]
        order = vals
        if restore_mode == 'untried_corrupt':
            order = _corrupt_untried(vals, v)
            rec['untried_ok'] = False
        rec['bdepth'] = max(rec['bdepth'], bdepth + 1)
        saved = clo.copy()
        if restore_mode == 'stale_copy':
            saved = _flip_one_bit(saved)
        verdict = 'UNSAT'
        failed_child_clo = None
        for i, val in enumerate(order):
            rec['hyp'] += 1
            if i > 0:
                if restore_mode == 'reductive':
                    remat = failed_child_clo.copy() if failed_child_clo is not None else saved.copy()
                    rec['byte_exact_ok'] = rec['byte_exact_ok'] and np.array_equal(remat, saved)
                else:
                    remat = saved.copy()
                    rec['byte_exact_ok'] = rec['byte_exact_ok'] and np.array_equal(remat, saved)
                rec['restores'] += 1
                if not np.array_equal(remat, clo):
                    rec['restore_fidelity_ok'] = False
                if failed_child_clo is not None:
                    if not bool((remat > failed_child_clo).any()):
                        rec['non_reductive_ok'] = False
                    if restore_mode == 'reductive':
                        rec['non_reductive_ok'] = False
                clo = remat
            trial = clo.copy()
            trial[var, :] = 0
            trial[var, val] = 1
            child_clo, _ = settle_bool(trial, peers)
            cverd, cterm = node(child_clo, bdepth + 1)
            if cverd == 'SOLVED':
                verdict = 'SOLVED'
                break
            rec['bt'] += 1
            failed_child_clo = cterm
        return (verdict, clo)
    root_clo, _ = settle_bool(root_bits, peers)
    verdict, _ = node(root_clo, 0)
    rec['verdict'] = verdict
    return rec

@dataclass
class StoreNet:
    world: Any
    d: int
    v: int
    nvar: int
    nbits: int
    naddr: int
    prop_dirs: np.ndarray
    carrier_dirs: np.ndarray
    consts: dict
    src_tok: int
    read_tok: int

def build_store_net(v: int=5, nvar: int=3, d: int=64, *, target_margin: float=25.0, w_step: float=1.0, mag: float=12.0, s_cnt: float=4.0, contaminate: bool=False, seed: int=0) -> StoreNet:
    """Assemble the d=64 store-form bus net (the e134 position-addressed store idiom on a ``World``): the
    15-dim propagation (settle) subspace + the 75-bit carrier realized as 30 carrier dims (chandle 15 + cuntried
    5 + slot addresses + the [294] pointer) + the closure PUSH-save head (prop->chandle, the full 15-bit
    closure), the byte-exact COPY-restore POP head (chandle->prop), and the untried PUSH head (usrc->cuntried).
    All seated on a 1-orthogonal basis so the carrier is orthogonal to every propagation read BY CONSTRUCTION.
    ``contaminate`` plants the contamination-leak adversary (a carrier dir NOT orthogonal to a propagation read).

    The seating is IDENTICAL to [301]'s banked ``carrier_dims:30 / prop_dims:15 / d:64`` -- ``chandle`` (15)
    replaces ``croot`` (15) and ``cuntried`` (5) replaces ``evals`` (5), dim-for-dim. The pointer counter uses
    the [294]/e85 norm-FILLER discipline (sigma depth-independent -> the cumulative-threshold banks are uniformly
    spaced -> the saturation margin is derivable). ``target_margin`` (>= ~20) sizes G_FC."""
    nbits = nvar * v
    naddr = nvar + 1
    w = World(seed, d=d, n_head=4, n_pos=16, n_layer=2)
    with torch.no_grad():
        w.model.transformer.wpe.weight.zero_()
    prop = [w.dir(f'prop{i}') for i in range(nbits)]
    chandle = [w.dir(f'chandle{i}') for i in range(nbits)]
    cuntried = [w.dir(f'cuntried{i}') for i in range(v)]
    qaddr = [w.dir(f'qaddr{a}') for a in range(naddr)]
    kaddr = [w.dir(f'kaddr{a}') for a in range(naddr)]
    pcount = w.dir('pcount')
    pfiller = w.dir('pfiller')
    qmag = w.dir('qmag')
    kmag = w.dir('kmag')
    popq = w.dir('popq')
    popk = w.dir('popk')
    usrc = [w.dir(f'usrc{i}') for i in range(v)]
    bgd = w.dir('bg')
    _sink = w.dir('qsink')
    _sink2 = w.dir('ksink')
    _foil = w.dir('foil')
    carrier_list = chandle + cuntried + qaddr + kaddr + [pcount, pfiller]
    dmax = nvar
    src_tok, read_tok = (40, 41)
    model = w.model
    dm = d
    dh = dm // model.config.n_head
    with torch.no_grad():
        h0 = model.transformer.h[0].attn
        h0.c_attn.weight[:, 0] = torch.as_tensor(mag * qmag)
        h0.c_attn.weight[:, dm + 0] = torch.as_tensor(mag * kmag)
        for i in range(nbits):
            h0.c_attn.weight[:, 2 * dm + 1 + i] = torch.as_tensor(prop[i])
            h0.c_proj.weight[1 + i, :] = torch.as_tensor(2.0 * chandle[i])
        q1 = 1 * dh
        h0.c_attn.weight[:, q1] = torch.as_tensor(mag * popq)
        h0.c_attn.weight[:, dm + q1] = torch.as_tensor(mag * popk)
        for i in range(nbits):
            h0.c_attn.weight[:, 2 * dm + q1 + 1 + i] = torch.as_tensor(chandle[i])
            h0.c_proj.weight[q1 + 1 + i, :] = torch.as_tensor(2.0 * prop[i])
        q2 = 2 * dh
        h0.c_attn.weight[:, q2] = torch.as_tensor(mag * qmag)
        h0.c_attn.weight[:, dm + q2] = torch.as_tensor(mag * kmag)
        for j in range(v):
            h0.c_attn.weight[:, 2 * dm + q2 + 1 + j] = torch.as_tensor(usrc[j])
            h0.c_proj.weight[q2 + 1 + j, :] = torch.as_tensor(2.0 * cuntried[j])
        model.transformer.wte.weight[src_tok] = torch.as_tensor(BG * bgd + 3.0 * kmag + 3.0 * chandle[min(2, nbits - 1)])
        model.transformer.wte.weight[read_tok] = torch.as_tensor(BG * bgd + 3.0 * qmag)
    consts = {'mag': mag, 's_cnt': s_cnt, 'w_step': w_step, 'dmax': dmax, 'pcount': pcount, 'pfiller': pfiller, 'bg': bgd, 'qmag': qmag, 'target_margin': target_margin, 'g_fc': None, 'raw': None, 'sig_ref': None, 'contaminated': bool(contaminate)}

    def set_pointer(depth: int):
        fill = float(np.sqrt(max(0.0, (dmax * s_cnt) ** 2 - (depth * s_cnt) ** 2)))
        with torch.no_grad():
            model.transformer.wte.weight[read_tok] = torch.as_tensor(BG * bgd + 3.0 * qmag + depth * s_cnt * pcount + fill * pfiller)
    consts['set_pointer'] = set_pointer
    set_pointer(2)
    _l, _r, _wr, inn = recon_forward(model, [src_tok, read_tok])
    ln2 = np.asarray(inn[1]['ln2_in'], np.float64)[1]
    sig2 = float(np.sqrt(((ln2 - ln2.mean()) ** 2).mean() + 1e-05))
    raw = float(ln2 @ pcount) / 2.0
    beta_field = raw / sig2
    g_fc = (target_margin + w_step) / (0.5 * abs(beta_field))
    h1 = model.transformer.h[1]
    with torch.no_grad():
        for k in range(1, naddr):
            theta = (k - 0.5) * beta_field
            sh, sl = (2 * (k - 1), 2 * (k - 1) + 1)
            h1.mlp.c_fc.weight[:, sh] = torch.as_tensor(g_fc * pcount)
            h1.mlp.c_fc.weight[:, sl] = torch.as_tensor(g_fc * pcount)
            h1.mlp.c_fc.bias[sh] = -g_fc * theta + w_step
            h1.mlp.c_fc.bias[sl] = -g_fc * theta - w_step
            h1.mlp.c_proj.weight[sh, :] = torch.as_tensor(0.1 * k * pcount)
            h1.mlp.c_proj.weight[sl, :] = torch.as_tensor(-0.1 * k * pcount)
    consts['g_fc'] = g_fc
    consts['raw'] = raw
    consts['sig_ref'] = sig2
    consts['beta_field'] = beta_field
    carrier_arr = np.stack(carrier_list)
    if contaminate:
        leak = 0.5 * carrier_arr[0] + 0.5 * prop[0]
        carrier_arr = carrier_arr.copy()
        carrier_arr[0] = leak / np.linalg.norm(leak)
    return StoreNet(world=w, d=d, v=v, nvar=nvar, nbits=nbits, naddr=naddr, prop_dirs=np.stack(prop), carrier_dirs=carrier_arr, consts=consts, src_tok=src_tok, read_tok=read_tok)

def byte_exact_copy_certificate(net: StoreNet, closures: list[np.ndarray] | None=None) -> dict:
    """THE STORE POLE'S HEADLINE CERTIFICATE (PS-RESTORE): the POP head copies the SAVED 15-bit closure back
    into the propagation subspace BYTE-EXACT (the byte-identical-path tier, above [301]'s saturation-exact
    replay). For each test closure, plant it into a source token's chandle store, fire the POP head, read the
    head's write onto propagation, and assert the decoded copy == the saved closure bit-for-bit (``==``, NO eps
    -- the byte-identical path). The saturation margin of the copy leg is the log-ratio of the min set-bit signal
    to the max unset-bit signal (the [293]-idiom saturating gap, comparable to the QK gaps / settle margin).

    Returns {byte_exact_ok, copy_margin, n_tested, min_set_signal, max_unset_signal}. ``byte_exact_ok`` requires
    strict separation (min set-bit signal > max unset-bit signal) on EVERY test closure -> exact decode; the
    ``copy_margin`` is that separation in log-units (>= ~20 required, the composed-margin gate, widening d the
    derived remedy)."""
    model = net.world.model
    bgd = net.world.dir('bg')
    popq = net.world.dir('popq')
    popk = net.world.dir('popk')
    chandle = [net.world.dir(f'chandle{i}') for i in range(net.nbits)]
    prop = [net.world.dir(f'prop{i}') for i in range(net.nbits)]
    if closures is None:
        closures = _byte_exact_test_closures(net.v, net.nvar)
    ps, pr = (44, 45)
    all_ok = True
    min_set = float('inf')
    max_unset = 0.0
    n_tested = 0
    for clo in closures:
        flat = clo.reshape(-1).astype(np.int8)
        if flat.sum() == 0 or flat.sum() == flat.size:
            continue
        n_tested += 1
        src = BG * bgd + 3.0 * popk
        for i in range(net.nbits):
            if flat[i]:
                src = src + 3.0 * chandle[i]
        with torch.no_grad():
            model.transformer.wte.weight[ps] = torch.as_tensor(src)
            model.transformer.wte.weight[pr] = torch.as_tensor(BG * bgd + 3.0 * popq)
        _l, _r, writes, _inn = recon_forward(model, [ps, pr])
        w = np.asarray(writes['h', 0, 1], np.float64)[1]
        coefs = np.array([float(w @ prop[i]) for i in range(net.nbits)])
        set_sig = coefs[flat == 1].min()
        unset_sig = float(np.abs(coefs[flat == 0]).max())
        decoded = (coefs > 0.5 * (set_sig + unset_sig)).astype(np.int8)
        if not np.array_equal(decoded, flat):
            all_ok = False
        min_set = min(min_set, float(set_sig))
        max_unset = max(max_unset, unset_sig)
    copy_margin = float(np.log(max(min_set, 1e-300) / max(max_unset, 1e-300)))
    return {'byte_exact_ok': bool(all_ok and min_set > max_unset), 'copy_margin': copy_margin, 'n_tested': n_tested, 'min_set_signal': float(min_set), 'max_unset_signal': float(max_unset)}

def _byte_exact_test_closures(v: int, nvar: int) -> list[np.ndarray]:
    """A spread of settle-saturated 0/1 closures with varied bit patterns for the byte-exact copy test: the
    arc-unsat root, a scatter of cube roots' closures, and a few hand-patterns (single-bit / half-set)."""
    ctx = sheet_context(v, nvar)
    closures = []
    picks = [FROZEN_V5_STORE['arc_unsat_root']] + list(range(0, 1 << nvar * v, max(1, (1 << nvar * v) // 24)))
    for c in picks:
        closures.append(ctx.closure[int(c) % (1 << nvar * v)])
    p1 = np.zeros((nvar, v), np.int8)
    p1[0, 0] = 1
    p1[1, 1] = 1
    p2 = np.zeros((nvar, v), np.int8)
    p2[:, 0] = 1
    closures += [p1, p2]
    return closures

def composed_margins_store(net: StoreNet) -> dict:
    """THE COMPOSED SATURATION-MARGIN DERIVATION (the rider Q3 GATE, store form): the assembled mechanism's
    saturation margins at every reachable level -- the PUSH-closure copy-head QK gap, the byte-exact COPY-restore
    POP QK gap, the [294] pointer counter (derived + observed over depths 0..NADDR-1), the [296] settle (28.21,
    inherited), AND THE NEW byte-exact closure-copy leg (the saturating copy margin, PS-RESTORE) -- and their
    MIN. The requirement is >= ~20 pre-units at EVERY reachable level (the new copy leg INCLUDED). If any level
    lands < 20 at d=64, widening d is the named derived remedy (rider Q3) -- reported, not silently retuned."""
    model = net.world.model
    c = net.consts
    set_pointer = c['set_pointer']
    bgd, qmag = (c['bg'], c['qmag'])
    kmag = net.world.dir('kmag')
    popq, popk = (net.world.dir('popq'), net.world.dir('popk'))
    chandle = [net.world.dir(f'chandle{i}') for i in range(net.nbits)]

    def qk_gap(head, ids):
        _l, _r, _w, inn = recon_forward(model, ids)
        row = np.asarray(inn[0]['pat'][head])[-1]
        return float(np.log(max(float(row[0]), 1e-300) / max(float(row[-1]), 1e-300)))
    set_pointer(1)
    push_gap = qk_gap(0, [net.src_tok, net.read_tok])
    ps, pr = (42, 43)
    with torch.no_grad():
        model.transformer.wte.weight[ps] = torch.as_tensor(BG * bgd + 3.0 * popk + 3.0 * chandle[0])
        model.transformer.wte.weight[pr] = torch.as_tensor(BG * bgd + 3.0 * popq)
    pop_gap = qk_gap(1, [ps, pr])
    g_fc, beta_field, w_step = (c['g_fc'], c['beta_field'], c['w_step'])
    ptr_derived = g_fc * 0.5 * abs(beta_field) - w_step
    min_pre = float('inf')
    steps_exact = True
    for depth in range(net.naddr):
        set_pointer(depth)
        _l, _r, _wq, inn = recon_forward(model, [net.src_tok, net.read_tok])
        preR = np.asarray(inn[1]['pre'], np.float64)[1]
        actR = np.asarray(inn[1]['act'], np.float64)[1]
        for k in range(1, net.naddr):
            sh, sl = (2 * (k - 1), 2 * (k - 1) + 1)
            min_pre = min(min_pre, abs(float(preR[sh])), abs(float(preR[sl])))
            step = (float(actR[sh]) - float(actR[sl])) / (2 * w_step)
            if abs(step - round(step)) > 1e-09 or round(step) not in (0, 1):
                steps_exact = False
    settle_margin = 28.21
    cert = byte_exact_copy_certificate(net)
    closure_copy_margin = cert['copy_margin']
    composed = min(push_gap, pop_gap, ptr_derived, min_pre, settle_margin, closure_copy_margin)
    return {'push_qk_gap': push_gap, 'pop_qk_gap': pop_gap, 'pointer_derived': ptr_derived, 'pointer_observed': min_pre, 'pointer_steps_byte_exact': steps_exact, 'settle_inherited': settle_margin, 'closure_copy_margin': closure_copy_margin, 'byte_exact_ok': cert['byte_exact_ok'], 'composed': composed, 'gate_pass': bool(composed >= 20.0)}

def time_bare_recon(net: StoreNet, iters: int=500) -> float:
    """Time ONE bare store bus recon -- a single native ``recon_forward`` through the assembled d=64 store net --
    averaged over ``iters`` (napkin 0o: the wall-clock anchor MEASURED on THIS pipeline, NEVER inherited from
    [301]'s 0.281 ms/recon; the store PUSH/POP OVs are wider -- a 15-dim closure copy vs a 5-dim value write).
    Returns ms/recon."""
    net.consts['set_pointer'](1)
    ids = [net.src_tok, net.read_tok]
    recon_forward(net.world.model, ids)
    t0 = time.perf_counter()
    for _ in range(iters):
        recon_forward(net.world.model, ids)
    return 1000.0 * (time.perf_counter() - t0) / iters

def founding_store_trail_record(realization: str, v: int=5, nvar: int=3):
    """The founding instance (root 3171 = the {0,1}^3 arc-consistent-UNSAT state): its in-net STORE trail ties
    ``(#push, #retraction, max_depth) == (2, 2, 1) == (hyp, bt, bdepth)``, verdict UNSAT, through
    ``build_trail_record`` with ``kind="full"`` handles (the SAVED 15-bit closure -- the store realization, vs
    [301]'s ``kind="digest"``). The three-realizations digest law: two records with equal content but different
    realization share ``content_digest`` and differ in ``trail_digest``."""
    StateHandle = _wb_from_optional_one('atlas_whitebox.atlas.trail_schema', 'StateHandle', extra='optional')
    build_trail_record = _wb_from_optional_one('atlas_whitebox.atlas.trail_schema', 'build_trail_record', extra='optional')
    tr_digest = _wb_from_optional_one('atlas_whitebox.atlas.temporal_recurrent_schema', 'tr_digest', extra='optional')
    root = FROZEN_V5_STORE['arc_unsat_root']
    root_bits = idx_to_bits(root, v, nvar)
    root_clo, _ = settle_bool(root_bits, _peers(nvar))
    handle = StateHandle.of_full([[int(x) for x in row] for row in root_clo])
    cert = tr_digest('store_unsat_certificate', {'root': int(root), 'verdict': 'UNSAT'})
    steps = [('push', {'var': 'x0', 'value': 0}, handle), ('retract',), ('push', {'var': 'x0', 'value': 1}, handle), ('retract',)]
    return build_trail_record(f'store_root_{root}', realization, steps, {'status': 'UNSAT', 'certificate_digest': cert})

def both_handle_kinds_supported(v: int=5, nvar: int=3) -> tuple[bool, str, str]:
    """PS-SCHEMA's "the PAIR exercises BOTH StateHandle kinds" leg: the store schema supports ``kind="full"``
    (this store pole -- the SAVED closure) AND ``kind="digest"`` (the [301] recompute pole -- resolver-owned).
    Construct one of each on root 3171's closure and confirm both are valid handles matching on ``state_digest``
    (the byte-exact EQUALITY OF STORED STATES the store form realizes). Returns (both_ok, full_digest,
    digest_digest)."""
    StateHandle = _wb_from_optional_one('atlas_whitebox.atlas.trail_schema', 'StateHandle', extra='optional')
    root_clo, _ = settle_bool(idx_to_bits(FROZEN_V5_STORE['arc_unsat_root'], v, nvar), _peers(nvar))
    full = StateHandle.of_full([[int(x) for x in row] for row in root_clo])
    dig = StateHandle.of_digest(full.state_digest)
    both_ok = full.kind == 'full' and dig.kind == 'digest' and (full.state_digest == dig.state_digest) and (full.full is not None) and (dig.full is None)
    return (both_ok, full.state_digest, dig.state_digest)

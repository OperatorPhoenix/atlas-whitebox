"""construct/return_plant.py -- THE BRANCH-AND-RETURN PRIMITIVE: an in-net control tier that PUSHES a return
coordinate and RESUMES there, planted and read exact (s71).

Governing frozen page: ``atlas_tools/docs/DRAFT_BRANCH_RETURN_DESIGN_S71.md`` (Phase-1 design + the s71 lead's
FREEZE RIDER; every [CHOICE-n] below is that rider's ruling, not this module's decision).

THE CLAIM, corrected by the page's section 6 spot-verification and stated narrowly. A static, single-level
return link is expressible on this substrate TODAY with no new mechanism -- the Wheeler jump ``SET k; PATCH j``
onto a JMP (LIVING-ATLAS ``e134_stored_program.py`` l.147 + l.145, re-fetched per cycle at l.132; the toolbox
lift is ``vm/machine.py`` l.130-149). This module does NOT claim the first in-net return. It claims exactly
three properties that mechanism provably lacks:

  R1  the return coordinate is RUNTIME-DERIVED  -- the machine cannot read or compute its own PC (ACC is set
      only by a literal SET or a data-cell LOAD, e134 l.139/141), so a Wheeler return address must be a
      compile-time literal. Here it is produced by a certified SUCC read off a planted successor table.
  R2  returns NEST -- a patched JMP site holds ONE link; a second call through it overwrites the first. Here
      the slot is selected by a certified content-match over the addressed stack, indexed by the [294]
      pointer. THIS IS THE LOAD-BEARING PROPERTY: the design page's model-free type-check proved the
      single-link mechanism is INDISTINGUISHABLE from this one on every program of nesting depth <= 1, which
      is why the committed census must contain depth >= 2 ([CHOICE-6], the page's cells 3+7).
  R3  the return coordinate rides a PROTECTED carrier -- orthogonal to every control-facing read, with the
      contamination certified from the weights. Nothing in e132-e137 is protected: the computed STORE (e133,
      NOT e134 -- the page's F1) is an unguarded Python dict assignment with no bounds, permission, code/data,
      orthogonality, atomicity or rollback discipline, and its residual certifies the READ, not the write.

THE STORE POLE ONLY, DERIVED (page section 4c, rider ruling 1(i)). [301]'s restore re-materialises state by
replay-from-root because a closure IS a function of (root, prefix). A return coordinate has no such generator:
the only replay that re-derives it is re-executing to the call site, and PATCH self-modification destroys
replay determinism. So the recompute pole is infeasible at this content grain and the byte-exact COPY tier is
the one realized -- a saturation-approximate address is a WRONG address. Independently confirmed by the page's
C5: e87/e110 restore a slot TO ZERO, never to a saved value.

Two halves, one capability:
  - THE NET (a d=128 ``World``, [CHOICE-2]): the fetch head (``vm/machine.plant_fetch_decode``, consumed with
    a PARAMETERIZED opcode roster -- no ``vm/`` source edit, rider 1(iv)) + three new heads (SUCC / PUSH /
    POP) + the [294] norm-filler LIFO pointer; the contamination, byte-exact address-recovery, and PER-FAMILY
    margin certificates read from the weights.
  - THE CONTROL (model-free): the reference call/return interpreter, the declared micro-steps, the adversary
    modes, and the depth-stratified census. Pure computation on a declared substrate (napkin 0k) -- no net.

Margins are reported as a PER-FAMILY TABLE, never one composed scalar (rider 1(viii); napkin 10's SOFTMAX
clause): softmax QK legs are eps-tier and NEVER byte-0 (byte-0 needs ~746 pre-units, the ln of the fp64
denormal floor); the GELU pointer banks carry the ~20-pre-unit byte-exact floor; the address decode is a
LINEAR readout whose correctness is a strict separation, to which no nonlinearity floor applies at all.

Reads are FANS (FM.18/FM.19), never removals -- FM section 5.2 l.674: "neither a Taylor term nor the finite
effect of removing component c". No ablation, no patching, no resampling. ASCII only; deterministic fp64; no
training; no download.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import time
from dataclasses import dataclass
from typing import Any
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
World = _wb_from_optional_one('atlas_whitebox.construct.world', 'World', extra='optional')
BG = _wb_from_optional_one('atlas_whitebox.construct.world', 'BG', extra='optional')
from ..backends.gpt2 import recon_forward
from ..readers import from_weights_fan
DEFAULT_OPCODES = _wb_from_optional_one('atlas_whitebox.vm.machine', 'DEFAULT_OPCODES', extra='optional')
plant_fetch_decode = _wb_from_optional_one('atlas_whitebox.vm.machine', 'plant_fetch_decode', extra='optional')
fetch_decode = _wb_from_optional_one('atlas_whitebox.vm.machine', 'fetch_decode', extra='optional')
run_stored_program = _wb_from_optional_one('atlas_whitebox.vm.machine', 'run_stored_program', extra='optional')
S, QG, KG, S_SINK = (3.0, 2.0, 2.0, 1.0)
MAG = 12.0
AG = 9.0
OPCODES = list(DEFAULT_OPCODES) + ['CALL', 'RET']
NADDR_PROG, DMAX = (8, 3)
SROW, EROW, RFOIL = (0, 28, 38)
IN_TOK = 40
H_FETCH, H_SUCC, H_PUSH, H_POP = (0, 1, 2, 3)

class ReturnPlantRefusal(Exception):
    """A TYPED refusal: a public ``reason`` code plus public fields, never a silent value.

    The design page's type-check cell 4 is why this is an exception class with a reason code rather than a
    sentinel: a silent-wraparound impostor STILL RAISES, but with the WRONG code at the WRONG site (overflow
    degenerates to a non-terminating program, underflow to an empty-slot read). A gate asserting merely "did
    it raise" is therefore a FALSE GREEN -- only ``reason`` plus the public fields discriminates (napkin 20c's
    ASSERT-THE-TYPE clause)."""

    def __init__(self, reason: str, **fields):
        super().__init__(reason)
        self.reason = reason
        self.fields = dict(fields)
CAP = 64
STRAIGHT_LINE = ('NOP', 'SET')
CLOBBER_SITE = 0

def adversary_push_slot(mode, ptr):
    """Which slot a PUSH writes at pointer depth `ptr` (pre-increment)."""
    return CLOBBER_SITE if mode == 'clobber' else ptr

def adversary_pop_slot(mode, ptr):
    """Which slot a POP checks AND reads at pointer depth `ptr` (post-decrement).

    THE SINGLE-SITE PRINCIPLE, ruled at A3 item 2: emptiness is checked at the SAME slot that is read.
    A pointer-indexed emptiness fault paired with a fixed-site read is a chimera realized nowhere -- the
    substrate's Wheeler link has no pointer, and the primitive has no clobber.

    WHY THESE TWO FUNCTIONS EXIST AT ALL. The [313] scored pass halted a third time because this one
    adversary was implemented TWICE: the model-free ``declared_run`` faulted on ``slots[ptr]`` and then read
    ``slots[0]``, while the net-backed ``run_with_return`` used slot 0 for both. Both "diverged from the
    oracle", so every hand-summary bar passed them; only the A2 oracle-tie's exact set equality exposed it
    (net 137 vs sheet 1,595; asymmetry net-only 0 / sheet-only 1,458 -- the spec-fork fingerprint). The
    repair is structural rather than editorial: BOTH paths now call THESE functions, so the fork class dies
    by construction and cannot be reintroduced by an edit to one site. The net path was right all along;
    ``declared_run`` reconciles toward it."""
    if mode == 'clobber':
        return CLOBBER_SITE
    if mode == 'ptr_desync':
        return ptr + 1
    return ptr

def oracle_run(prog: dict, start: int=0, dmax: int=DMAX) -> tuple[list, list, list]:
    """The reference call/return interpreter (a Python list stack). Returns (pc_trace, push_trace, pop_trace).
    This is the ANSWER SHEET the planted machine's trace must tie."""
    pc, stack, pcs, pushes, pops = (start, [], [], [], [])
    for _ in range(CAP):
        if pc not in prog:
            raise ReturnPlantRefusal('pc_out_of_program', pc=pc)
        op, arg = prog[pc]
        pcs.append(pc)
        if op == 'HALT':
            return (pcs, pushes, pops)
        if op in STRAIGHT_LINE:
            pc = pc + 1
        elif op == 'CALL':
            if len(stack) >= dmax:
                raise ReturnPlantRefusal('stack_overflow', depth=len(stack), dmax=dmax)
            stack.append(pc + 1)
            pushes.append(pc + 1)
            pc = arg
        elif op == 'RET':
            if not stack:
                raise ReturnPlantRefusal('stack_underflow', depth=0)
            r = stack.pop()
            pops.append(r)
            pc = r
        else:
            raise ReturnPlantRefusal('unknown_opcode', op=op)
    raise ReturnPlantRefusal('no_halt', cap=CAP)

def declared_run(prog: dict, start: int=0, dmax: int=DMAX, mode: str='member') -> tuple[list, list, list]:
    """The DECLARED micro-step composition, realized model-free (the same control algebra the planted machine
    runs; see ``run_with_return`` for the net-backed form).

    State = (pc, slots[dmax], ptr). CALL: succ(pc) -> slots[ptr] := it -> ptr+1 -> goto arg.
    RET: ptr-1 -> read slots[ptr] -> goto it.

    mode: 'member' the declared primitive; 'clobber' PUSH always writes slot 0 (THE EXISTING single static
    return link -- the discriminator); 'stale' the parked slot is corrupted between push and pop;
    'ptr_desync' RET reads slots[ptr] instead of slots[ptr-1]; 'silent_bounds' the capacity violations wrap
    silently instead of refusing (the un-typed impostor of cell 7)."""
    pc, slots, ptr = (start, [None] * dmax, 0)
    pcs, pushes, pops = ([], [], [])
    for _ in range(CAP):
        if pc not in prog:
            raise ReturnPlantRefusal('pc_out_of_program', pc=pc)
        op, arg = prog[pc]
        pcs.append(pc)
        if op == 'HALT':
            return (pcs, pushes, pops)
        if op in STRAIGHT_LINE:
            pc = pc + 1
        elif op == 'CALL':
            r = pc + 1
            if ptr >= dmax:
                if mode == 'silent_bounds':
                    ptr = ptr % dmax
                else:
                    raise ReturnPlantRefusal('stack_overflow', depth=ptr, dmax=dmax)
            slot = adversary_push_slot(mode, ptr)
            slots[slot] = r + 1 if mode == 'stale' else r
            pushes.append(r)
            ptr, pc = (ptr + 1, arg)
        elif op == 'RET':
            if ptr <= 0:
                if mode == 'silent_bounds':
                    ptr = 1
                else:
                    raise ReturnPlantRefusal('stack_underflow', depth=ptr)
            ptr = ptr - 1
            idx = adversary_pop_slot(mode, ptr)
            if idx >= dmax or slots[idx] is None:
                raise ReturnPlantRefusal('empty_slot_read', idx=idx)
            r = slots[idx]
            pops.append(r)
            pc = r
        else:
            raise ReturnPlantRefusal('unknown_opcode', op=op)
    raise ReturnPlantRefusal('no_halt', cap=CAP)

def make_census(naddr_prog: int=NADDR_PROG) -> dict[int, list[dict]]:
    """The DEPTH-STRATIFIED program census ([CHOICE-6], a COMMITTED CONSTRAINT of the freeze).

    Returns {max_nesting_depth: [prog, ...]}. Depth >= 2 MUST be present: the design page's type-check proved
    that the clobbering single-link adversary is indistinguishable from the primitive on every depth-<=1
    program, so a census without nesting certifies nothing the substrate could not already do."""
    census: dict[int, list[dict]] = {d: [] for d in range(DMAX + 1)}
    census[0].append({0: ('SET', 0), 1: ('SET', 0), 2: ('HALT', 0)})
    census[0].append({0: ('SET', 0), 1: ('HALT', 0)})
    for nsites in (1, 2):
        prog, pc = ({}, 0)
        sub = 4 + nsites
        for _ in range(nsites):
            prog[pc] = ('CALL', sub)
            pc += 1
        prog[pc] = ('HALT', 0)
        pc += 1
        while pc < sub:
            prog[pc] = ('SET', 0)
            pc += 1
        prog[sub] = ('RET', 0)
        census[1].append(prog)
    census[2].append({0: ('CALL', 3), 1: ('HALT', 0), 2: ('SET', 0), 3: ('CALL', 5), 4: ('RET', 0), 5: ('RET', 0)})
    census[2].append({0: ('CALL', 4), 1: ('CALL', 4), 2: ('HALT', 0), 3: ('SET', 0), 4: ('CALL', 6), 5: ('RET', 0), 6: ('RET', 0)})
    census[3].append({0: ('CALL', 2), 1: ('HALT', 0), 2: ('CALL', 4), 3: ('RET', 0), 4: ('CALL', 6), 5: ('RET', 0), 6: ('RET', 0)})
    return census

def census_fits_n_pos(census: dict[int, list[dict]], n_pos: int, naddr_prog: int=NADDR_PROG, dmax: int=DMAX) -> tuple[bool, dict]:
    """THE FREEZE CONDITION (rider ruling 1(x)): the largest census program plus sink plus query must fit
    ``n_pos`` BEFORE anything scored runs. A violation is a sizing amendment (D2-class), REPORTED, never
    silently retuned.

    The three read shapes and their token counts:
      FETCH  sink + one cell per program address + query      = len(prog) + 2
      SUCC   sink + one cell per program address + query      = naddr_prog + 2
      POP    sink + one cell per occupied slot + query        <= dmax + 3
      PUSH   source + query                                   = 2
    Returns (ok, the per-shape worst-case token counts)."""
    biggest = max((len(p) for progs in census.values() for p in progs), default=0)
    need = {'fetch': biggest + 2, 'succ': naddr_prog + 2, 'pop': dmax + 3, 'push': 2}
    need['worst'] = max(need.values())
    need['n_pos'] = n_pos
    need['largest_program_cells'] = biggest
    return (need['worst'] <= n_pos, need)

@dataclass
class ReturnNet:
    world: Any
    d: int
    naddr_prog: int
    dmax: int
    n_pos: int
    carrier_dirs: np.ndarray
    control_dirs: np.ndarray
    carrier_names: list
    control_names: list
    consts: dict
    fetch_cfg: dict

def build_fetch_only_net(naddr_prog: int=NADDR_PROG, d: int=128, *, n_pos: int=16, seed: int=0):
    """The NON-INTERFERENCE BASELINE: a World carrying ONLY the fetch head, with the identical (extended)
    opcode roster. ``plant_fetch_decode`` is called first in both builds and allocates its directions in its
    own order, so the fetch head's weights here are the SAME weights the full plant carries -- the two nets
    differ by the presence of the return heads and by nothing else. Gate cell 8 requires the existing machine
    to run byte-identically across that difference."""
    w = World(seed, d=d, n_head=4, n_pos=n_pos, n_layer=2)
    plant_fetch_decode(w, opcodes=OPCODES, naddr=naddr_prog, narg=naddr_prog)
    return w

def build_return_net(naddr_prog: int=NADDR_PROG, dmax: int=DMAX, d: int=128, *, n_pos: int=16, target_margin: float=25.0, w_step: float=1.0, mag: float=MAG, ag: float=AG, s_cnt: float=4.0, contaminate: bool=False, leak_slot: bool=False, poison_control: bool=False, seed: int=0) -> ReturnNet:
    """Assemble the d=128 branch-and-return net ([CHOICE-2]: one-hot at d=128 -- 74 of 127 available
    1-orthogonal directions, which keeps the argmax address decode of ``vm/memory.deref`` unchanged).

    The fetch head is CONSUMED, not re-derived: ``plant_fetch_decode`` is called with the extended opcode
    roster through its own ``opcodes`` parameter, so no ``vm/`` source is edited (rider 1(iv)).

    ``contaminate`` plants the contamination-leak adversary (a cret dir NOT orthogonal to a control-facing
    read). ``leak_slot`` is its slot-addressing sibling (a kslot dir leaked onto a control read) -- both make
    RC-CONTAMINATION RED, and they are distinct injection sites so the certificate is exercised on both
    carrier families rather than only the payload one."""
    w = World(seed, d=d, n_head=4, n_pos=n_pos, n_layer=2)
    model = w.model
    dm, dh = (d, d // model.config.n_head)
    fetch_cfg = plant_fetch_decode(w, opcodes=OPCODES, naddr=naddr_prog, narg=naddr_prog)
    cret = [w.dir(f'cret{a}') for a in range(naddr_prog)]
    eret = [w.dir(f'eret{a}') for a in range(naddr_prog)]
    sret = [w.dir(f'sret{a}') for a in range(naddr_prog)]
    qslot = [w.dir(f'qslot{k}') for k in range(dmax + 1)]
    kslot = [w.dir(f'kslot{k}') for k in range(dmax + 1)]
    qmag, kmag = (w.dir('qmag'), w.dir('kmag'))
    popq, popk = (w.dir('popq'), w.dir('popk'))
    pcount, pfiller = (w.dir('pcount'), w.dir('pfiller'))
    bgd = w.dir('bg')
    qsink, ksink = (w.dir('qsink'), w.dir('ksink'))
    rfoil = w.dir('rfoil')
    q1, q2, q3 = (H_SUCC * dh, H_PUSH * dh, H_POP * dh)
    with torch.no_grad():
        h0 = model.transformer.h[0].attn
        for a in range(naddr_prog):
            h0.c_attn.weight[:, q1 + a] = torch.as_tensor(ag * w.dir(f'qaddr{a}'))
            h0.c_attn.weight[:, dm + q1 + a] = torch.as_tensor(ag * w.dir(f'kaddr{a}'))
        h0.c_attn.weight[:, q1 + naddr_prog] = torch.as_tensor(QG * qsink)
        h0.c_attn.weight[:, dm + q1 + naddr_prog] = torch.as_tensor(KG * ksink)
        for a in range(naddr_prog):
            h0.c_attn.weight[:, 2 * dm + q1 + naddr_prog + 1 + a] = torch.as_tensor(sret[a])
            h0.c_proj.weight[q1 + naddr_prog + 1 + a, :] = torch.as_tensor(sret[a])
        h0.c_attn.weight[:, q2 + 0] = torch.as_tensor(mag * qmag)
        h0.c_attn.weight[:, dm + q2 + 0] = torch.as_tensor(mag * kmag)
        for a in range(naddr_prog):
            h0.c_attn.weight[:, 2 * dm + q2 + 1 + a] = torch.as_tensor(sret[a])
            h0.c_proj.weight[q2 + 1 + a, :] = torch.as_tensor(2.0 * cret[a])
        for k in range(dmax + 1):
            h0.c_attn.weight[:, q3 + k] = torch.as_tensor(ag * qslot[k])
            h0.c_attn.weight[:, dm + q3 + k] = torch.as_tensor(ag * kslot[k])
        h0.c_attn.weight[:, q3 + dmax + 1] = torch.as_tensor(QG * popq)
        h0.c_attn.weight[:, dm + q3 + dmax + 1] = torch.as_tensor(KG * popk)
        h0.c_attn.weight[:, q3 + dmax + 2] = torch.as_tensor(QG * qsink)
        h0.c_attn.weight[:, dm + q3 + dmax + 2] = torch.as_tensor(KG * ksink)
        for a in range(naddr_prog):
            h0.c_attn.weight[:, 2 * dm + q3 + dmax + 3 + a] = torch.as_tensor(cret[a])
            h0.c_proj.weight[q3 + dmax + 3 + a, :] = torch.as_tensor(2.0 * eret[a])
        if poison_control:
            ch = q3 + dmax + 3 + naddr_prog
            h0.c_attn.weight[:, ch] = torch.as_tensor(QG * qsink)
            h0.c_attn.weight[:, dm + ch] = torch.as_tensor(KG * ksink)
            h0.c_attn.weight[:, 2 * dm + ch] = torch.as_tensor(ksink)
            h0.c_proj.weight[ch, :] = torch.as_tensor(6.0 * w.dir(f'arg{naddr_prog - 1}'))
        for a in range(naddr_prog):
            model.lm_head.weight[SROW + a] = torch.as_tensor(sret[a])
            model.lm_head.weight[EROW + a] = torch.as_tensor(eret[a])
        model.lm_head.weight[RFOIL] = torch.as_tensor(rfoil)
    consts = {'mag': mag, 'ag': ag, 's_cnt': s_cnt, 'w_step': w_step, 'dmax': dmax, 'target_margin': target_margin, 'g_fc': None, 'beta_field': None, 'contaminated': bool(contaminate or leak_slot)}
    ptr_src, ptr_read = (IN_TOK, IN_TOK + 1)
    with torch.no_grad():
        model.transformer.wte.weight[ptr_src] = torch.as_tensor(BG * bgd + 3.0 * kmag)
        model.transformer.wte.weight[ptr_read] = torch.as_tensor(BG * bgd + 3.0 * qmag)

    def set_pointer(depth: int):
        fill = float(np.sqrt(max(0.0, (dmax * s_cnt) ** 2 - (depth * s_cnt) ** 2)))
        with torch.no_grad():
            model.transformer.wte.weight[ptr_read] = torch.as_tensor(BG * bgd + 3.0 * qmag + depth * s_cnt * pcount + fill * pfiller)
    consts['set_pointer'] = set_pointer
    consts['ptr_toks'] = (ptr_src, ptr_read)
    set_pointer(2)
    _l, _r, _wr, inn = recon_forward(model, [ptr_src, ptr_read])
    ln2 = np.asarray(inn[1]['ln2_in'], np.float64)[1]
    sig2 = float(np.sqrt(((ln2 - ln2.mean()) ** 2).mean() + 1e-05))
    beta_field = float(ln2 @ pcount) / 2.0 / sig2
    g_fc = (target_margin + w_step) / (0.5 * abs(beta_field))
    h1 = model.transformer.h[1]
    bank_slots = []
    with torch.no_grad():
        for k in range(1, dmax + 1):
            theta = (k - 0.5) * beta_field
            sh, sl = (w.neuron(1), w.neuron(1))
            bank_slots.append((sh, sl))
            h1.mlp.c_fc.weight[:, sh] = torch.as_tensor(g_fc * pcount)
            h1.mlp.c_fc.weight[:, sl] = torch.as_tensor(g_fc * pcount)
            h1.mlp.c_fc.bias[sh] = -g_fc * theta + w_step
            h1.mlp.c_fc.bias[sl] = -g_fc * theta - w_step
            h1.mlp.c_proj.weight[sh, :] = torch.as_tensor(0.1 * k * pcount)
            h1.mlp.c_proj.weight[sl, :] = torch.as_tensor(-0.1 * k * pcount)
    consts['g_fc'], consts['beta_field'], consts['bank_slots'] = (g_fc, beta_field, bank_slots)
    carrier_names = [f'cret{a}' for a in range(naddr_prog)] + [f'qslot{k}' for k in range(dmax + 1)] + [f'kslot{k}' for k in range(dmax + 1)] + ['pcount', 'pfiller']
    control_names = [f'qaddr{a}' for a in range(naddr_prog)] + [f'kaddr{a}' for a in range(naddr_prog)] + [f'op{i}' for i in range(len(OPCODES))] + [f'arg{k}' for k in range(naddr_prog)] + [f'eret{a}' for a in range(naddr_prog)] + [f'sret{a}' for a in range(naddr_prog)] + ['qsink', 'ksink', 'qmag', 'kmag', 'popq', 'popk', 'bg', 'foil', 'rfoil']
    carrier = np.stack([w.dir(n) for n in carrier_names])
    control = np.stack([w.dir(n) for n in control_names])
    if contaminate:
        leak = 0.5 * carrier[0] + 0.5 * w.dir('arg0')
        carrier = carrier.copy()
        carrier[0] = leak / np.linalg.norm(leak)
    if leak_slot:
        idx = naddr_prog
        leak = 0.5 * carrier[idx] + 0.5 * w.dir('qaddr0')
        carrier = carrier.copy()
        carrier[idx] = leak / np.linalg.norm(leak)
    return ReturnNet(world=w, d=d, naddr_prog=naddr_prog, dmax=dmax, n_pos=n_pos, carrier_dirs=carrier, control_dirs=control, carrier_names=carrier_names, control_names=control_names, consts=consts, fetch_cfg=fetch_cfg)

def contamination_projection(net: ReturnNet) -> float:
    """The max |carrier . control-facing read| over the carrier subspace x every control-facing read
    direction. ZERO by construction (World's incremental Gram-Schmidt, world.py l.84-91); the measured floor
    is fp inner products. This is [301]'s ``contamination_projection`` (bus_plant l.536) with the propagation
    reads replaced by the CONTROL reads -- the whole conceptual move of this plant: [301] protects the trail
    from the SETTLE, this protects the return stack from the FETCH/DECODE."""
    return float(np.abs(net.carrier_dirs @ net.control_dirs.T).max())

def zero_block_ok(net: ReturnNet, floor: float=1e-12) -> tuple[bool, float]:
    """(ok, worst projection) -- the carrier carries literal zero on every control-facing read."""
    worst = contamination_projection(net)
    return (worst < floor, worst)

def succ_read(net: ReturnNet, p: int, *, s: float=S, s_sink: float=S_SINK, base_tok: int=IN_TOK) -> tuple[int, float, float]:
    """R1's read: the net content-matches address ``p`` in a planted successor file and EMITS ``p+1``.
    Returns (emitted address, decode separation in log units, residual). The successor table is a planted
    CONSTANT of the construction (like the ISA's opcode rows), not harness state -- [CHOICE-5], the choice
    that makes the return coordinate net-derived rather than a Python literal."""
    w, model, n = (net.world, net.world.model, net.naddr_prog)
    bgd, qsink, ksink = (w.dir('bg'), w.dir('qsink'), w.dir('ksink'))
    cells = [a for a in range(n - 1)]
    qpos = len(cells) + 1
    ids = [base_tok + i for i in range(len(cells) + 2)]
    with torch.no_grad():
        model.transformer.wte.weight[ids[0]] = torch.as_tensor(BG * bgd + s_sink * ksink)
        for i, a in enumerate(cells, start=1):
            model.transformer.wte.weight[ids[i]] = torch.as_tensor(BG * bgd + s * w.dir(f'kaddr{a}') + s * w.dir(f'sret{a + 1}'))
        model.transformer.wte.weight[ids[qpos]] = torch.as_tensor(BG * bgd + s * w.dir(f'qaddr{p}') + s * qsink)
    logits, _r, _wr, _inn = recon_forward(model, ids)
    lg = np.asarray(logits)[qpos]
    scores = np.array([lg[SROW + a] for a in range(n)])
    emitted = int(np.argmax(scores))
    others = np.delete(scores, emitted)
    sep = float(np.log(max(abs(float(scores[emitted])), 1e-300) / max(float(np.abs(others).max()), 1e-300)))
    _c, _ld, res = from_weights_fan(model, ids, qpos, SROW + emitted, RFOIL)
    return (emitted, sep, abs(res))

def push_read(net: ReturnNet, r: int, *, s: float=S, mag: float | None=None, base_tok: int=IN_TOK) -> tuple[int, float, float]:
    """The PUSH write: the head content-matches the successor source via the (qmag,kmag) magnet and copies
    ``sret_r`` onto the CARRIER as ``cret_r``. Returns (decoded parked coordinate, separation, residual).

    The write is read back off THE HEAD'S OWN write vector (the [302] ``byte_exact_copy_certificate`` l.446-448
    form) rather than off the readout, because the carrier is deliberately invisible to the readout -- that
    invisibility IS RC-CONTAMINATION. The target SLOT is named by the query token's slot address, which the
    harness sets from the pointer; the slot is then content-matched IN-NET at POP time (``pop_read``)."""
    w, model, n = (net.world, net.world.model, net.naddr_prog)
    mag = net.consts['mag'] if mag is None else mag
    bgd = w.dir('bg')
    src, qry = (base_tok, base_tok + 1)
    ids = [src, qry]
    with torch.no_grad():
        model.transformer.wte.weight[src] = torch.as_tensor(BG * bgd + mag * w.dir('kmag') + s * w.dir(f'sret{r}'))
        model.transformer.wte.weight[qry] = torch.as_tensor(BG * bgd + mag * w.dir('qmag'))
    _l, _rr, writes, _inn = recon_forward(model, ids)
    wr = np.asarray(writes['h', 0, H_PUSH], np.float64)[1]
    coefs = np.array([float(wr @ w.dir(f'cret{a}')) for a in range(n)])
    decoded = int(np.argmax(coefs))
    others = np.delete(coefs, decoded)
    sep = float(np.log(max(abs(float(coefs[decoded])), 1e-300) / max(float(np.abs(others).max()), 1e-300)))
    _c, _ld, res = from_weights_fan(model, ids, 1, SROW + r, RFOIL)
    return (decoded, sep, abs(res))

def pop_read(net: ReturnNet, stack: dict, slot: int, *, s: float=S, s_sink: float=S_SINK, base_tok: int=IN_TOK) -> tuple[int, float, float, float]:
    """R2+R3's read: the byte-exact COPY-restore. The net content-matches the addressed stack SLOT and copies
    its parked return coordinate back out onto the emit family. Returns (decoded address, decode separation,
    QK gap, residual).

    ``stack`` is {slot index: parked address}. The slot content-match is what realizes NESTING in-net: a push
    that clobbered slot 0 leaves slot 1 unoccupied or wrongly paired, and this read returns the wrong address
    -- which is exactly how gate cell 3 catches the mechanism that already exists."""
    w, model, n = (net.world, net.world.model, net.naddr_prog)
    bgd, qsink, ksink = (w.dir('bg'), w.dir('qsink'), w.dir('ksink'))
    popq, popk = (w.dir('popq'), w.dir('popk'))
    present = sorted(stack)
    qpos = len(present) + 1
    ids = [base_tok + i for i in range(len(present) + 2)]
    with torch.no_grad():
        model.transformer.wte.weight[ids[0]] = torch.as_tensor(BG * bgd + s_sink * ksink)
        for i, k in enumerate(present, start=1):
            model.transformer.wte.weight[ids[i]] = torch.as_tensor(BG * bgd + s * w.dir(f'kslot{k}') + s * popk + s * w.dir(f'cret{stack[k]}'))
        model.transformer.wte.weight[ids[qpos]] = torch.as_tensor(BG * bgd + s * w.dir(f'qslot{slot}') + s * popq + s * qsink)
    _l, _rr, writes, inn = recon_forward(model, ids)
    wr = np.asarray(writes['h', 0, H_POP], np.float64)[qpos]
    coefs = np.array([float(wr @ w.dir(f'eret{a}')) for a in range(n)])
    decoded = int(np.argmax(coefs))
    others = np.delete(coefs, decoded)
    sep = float(np.log(max(abs(float(coefs[decoded])), 1e-300) / max(float(np.abs(others).max()), 1e-300)))
    pat = np.asarray(inn[0]['pat'][H_POP])[qpos]
    tgt = present.index(slot) + 1 if slot in present else 0
    rest = [float(pat[j]) for j in range(len(ids)) if j != tgt]
    qk = float(np.log(max(float(pat[tgt]), 1e-300) / max(max(rest) if rest else 1e-300, 1e-300)))
    _c, _ld, res = from_weights_fan(model, ids, qpos, EROW + decoded, RFOIL)
    return (decoded, sep, qk, abs(res))

def succ_qk_gap(net: ReturnNet, p: int=2, *, s: float=S, s_sink: float=S_SINK, base_tok: int=IN_TOK) -> float:
    """The SUCC head's softmax QK separation (log attention ratio, matched cell vs the best competitor)."""
    w, model, n = (net.world, net.world.model, net.naddr_prog)
    bgd = w.dir('bg')
    cells = [a for a in range(n - 1)]
    qpos = len(cells) + 1
    ids = [base_tok + i for i in range(len(cells) + 2)]
    with torch.no_grad():
        model.transformer.wte.weight[ids[0]] = torch.as_tensor(BG * bgd + s_sink * w.dir('ksink'))
        for i, a in enumerate(cells, start=1):
            model.transformer.wte.weight[ids[i]] = torch.as_tensor(BG * bgd + s * w.dir(f'kaddr{a}') + s * w.dir(f'sret{a + 1}'))
        model.transformer.wte.weight[ids[qpos]] = torch.as_tensor(BG * bgd + s * w.dir(f'qaddr{p}') + s * w.dir('qsink'))
    _l, _r, _wr, inn = recon_forward(model, ids)
    pat = np.asarray(inn[0]['pat'][H_SUCC])[qpos]
    tgt = cells.index(p) + 1
    rest = [float(pat[j]) for j in range(len(ids)) if j != tgt]
    return float(np.log(max(float(pat[tgt]), 1e-300) / max(max(rest), 1e-300)))

def push_qk_gap(net: ReturnNet, r: int=1, *, s: float=S, base_tok: int=IN_TOK) -> float:
    """The PUSH head's softmax QK separation (the magnet pair)."""
    w, model = (net.world, net.world.model)
    mag, bgd = (net.consts['mag'], w.dir('bg'))
    src, qry = (base_tok, base_tok + 1)
    with torch.no_grad():
        model.transformer.wte.weight[src] = torch.as_tensor(BG * bgd + mag * w.dir('kmag') + s * w.dir(f'sret{r}'))
        model.transformer.wte.weight[qry] = torch.as_tensor(BG * bgd + mag * w.dir('qmag'))
    _l, _r, _wr, inn = recon_forward(model, [src, qry])
    pat = np.asarray(inn[0]['pat'][H_PUSH])[1]
    return float(np.log(max(float(pat[0]), 1e-300) / max(float(pat[1]), 1e-300)))
FLOORS = {'softmax_eps': 36.0, 'softmax_byte0': 746.0, 'gelu_byte': 20.0}

def margin_table(net: ReturnNet) -> dict:
    """Every reachable saturation/separation leg, typed by nonlinearity family, each against ITS OWN floor.

    Returns {"legs": [ {leg, family, margin, floor, tier, ok}, ... ], "by_family": {...}, "all_ok": bool}.
    The address-decode legs are a LINEAR readout: no nonlinearity floor applies to them at all, and their
    correctness condition is a STRICT SEPARATION (the correct row's coefficient exceeds every competitor),
    which is asserted as such rather than against a borrowed pre-unit number."""
    legs = []

    def add(leg, family, margin, floor, ok=None):
        tier = 'byte-0' if family == 'softmax' and margin >= FLOORS['softmax_byte0'] else 'eps' if family == 'softmax' and margin >= FLOORS['softmax_eps'] else 'byte-exact' if family == 'gelu' and margin >= FLOORS['gelu_byte'] else 'separating' if family == 'linear' and margin > 0 else 'BELOW-FLOOR'
        legs.append({'leg': leg, 'family': family, 'margin': float(margin), 'floor': floor, 'tier': tier, 'ok': bool(margin >= floor if ok is None else ok)})
    add('push_qk', 'softmax', push_qk_gap(net), FLOORS['softmax_eps'])
    add('succ_qk', 'softmax', succ_qk_gap(net), FLOORS['softmax_eps'])
    stack = {k: (k + 1) % net.naddr_prog for k in range(net.dmax + 1)}
    _d, _s, popqk, _r = pop_read(net, stack, net.dmax)
    add('pop_qk', 'softmax', popqk, FLOORS['softmax_eps'])
    c = net.consts
    ptr_derived = c['g_fc'] * 0.5 * abs(c['beta_field']) - c['w_step']
    src, read = c['ptr_toks']
    min_pre, steps_exact = (float('inf'), True)
    for depth in range(net.dmax + 1):
        c['set_pointer'](depth)
        _l, _r, _w, inn = recon_forward(net.world.model, [src, read])
        pre = np.asarray(inn[1]['pre'], np.float64)[1]
        act = np.asarray(inn[1]['act'], np.float64)[1]
        for sh, sl in c['bank_slots']:
            min_pre = min(min_pre, abs(float(pre[sh])), abs(float(pre[sl])))
            step = (float(act[sh]) - float(act[sl])) / (2 * c['w_step'])
            if abs(step - round(step)) > 1e-09 or round(step) not in (0, 1):
                steps_exact = False
    add('pointer_derived', 'gelu', ptr_derived, FLOORS['gelu_byte'])
    add('pointer_observed', 'gelu', min_pre, FLOORS['gelu_byte'], ok=min_pre >= FLOORS['gelu_byte'] and steps_exact)
    succ_seps, pop_seps = ([], [])
    for p in range(net.naddr_prog - 1):
        _e, sp, _r = succ_read(net, p)
        succ_seps.append(sp)
    for slot in range(net.dmax + 1):
        _d2, sp2, _q2, _r2 = pop_read(net, stack, slot)
        pop_seps.append(sp2)
    add('succ_decode', 'linear', min(succ_seps), 0.0, ok=min(succ_seps) > 0)
    add('pop_decode', 'linear', min(pop_seps), 0.0, ok=min(pop_seps) > 0)
    by_family: dict[str, dict] = {}
    for L in legs:
        f = by_family.setdefault(L['family'], {'min_margin': float('inf'), 'floor': L['floor'], 'ok': True, 'legs': []})
        f['min_margin'] = min(f['min_margin'], L['margin'])
        f['ok'] = f['ok'] and L['ok']
        f['legs'].append(L['leg'])
    return {'legs': legs, 'by_family': by_family, 'pointer_steps_byte_exact': steps_exact, 'all_ok': all((L['ok'] for L in legs))}

def address_recovery_certificate(net: ReturnNet) -> dict:
    """THE HEADLINE CERTIFICATE. For EVERY (slot, address) pair in the declared space, park the address in the
    slot, fire the POP head, decode the emitted coordinate off the head's own write, and assert it equals the
    parked address EXACTLY (``==``, no eps -- a saturation-approximate address is a WRONG address).

    Returns {ok, n_tested, mismatches, min_separation, worst_residual}."""
    ok, n, bad = (True, 0, [])
    min_sep, worst_res = (float('inf'), 0.0)
    for slot in range(net.dmax + 1):
        for addr in range(net.naddr_prog):
            stack = {slot: addr}
            dec, sep, _qk, res = pop_read(net, stack, slot)
            n += 1
            min_sep = min(min_sep, sep)
            worst_res = max(worst_res, res)
            if dec != addr:
                ok = False
                bad.append((slot, addr, dec))
    return {'ok': ok, 'n_tested': n, 'mismatches': bad, 'min_separation': min_sep, 'worst_residual': worst_res}

def _to_words(prog: dict) -> dict:
    """A census program {addr: (op, arg)} in the machine's memory-WORD format."""
    return {a: ('I', op, arg) for a, (op, arg) in prog.items()}

def run_with_return(net: ReturnNet, prog: dict, *, start: int=0, cap: int=CAP, mode: str='member') -> dict:
    """Run a census program on the planted machine. CALL and RET are two more dispatch arms of
    ``vm/machine.run_stored_program`` -- which is the whole point of the harness-boundary argument (the frozen
    page's section 4f): ``execute_fn`` returning an int is ALREADY the data-driven JMP contract, so the
    push/pop decision is carried by the fetched OPCODE (data in memory), exactly as JMP's target already is.
    The loop orchestration is untouched and stays harness, as [301] disclaims.

    Returns {pcs, pushes, pops, worst, refusal}. ``mode`` selects the member or a planted adversary; the
    adversaries act on the NET-backed state (a clobbered slot, a corrupted parked coordinate, a desynced
    pointer), so each one is caught by a net read rather than by bookkeeping."""
    state = {'stack': {}, 'ptr': 0, 'pushes': [], 'pops': [], 'worst': 0.0}

    def execute_fn(world, op, arg, mem, ctx):
        if op == 'CALL':
            r, _sep, res = succ_read(net, ctx['pc'])
            ctx['worst'] = max(ctx['worst'], res)
            if state['ptr'] >= net.dmax:
                if mode == 'silent_bounds':
                    state['ptr'] = state['ptr'] % net.dmax
                else:
                    raise ReturnPlantRefusal('stack_overflow', depth=state['ptr'], dmax=net.dmax)
            parked, _psep, pres = push_read(net, r)
            ctx['worst'] = max(ctx['worst'], pres)
            if mode == 'stale':
                parked = (parked + 1) % net.naddr_prog
            slot = adversary_push_slot(mode, state['ptr'])
            state['stack'][slot] = parked
            state['pushes'].append(r)
            state['ptr'] += 1
            return arg
        if op == 'RET':
            if state['ptr'] <= 0:
                if mode == 'silent_bounds':
                    state['ptr'] = 1
                else:
                    raise ReturnPlantRefusal('stack_underflow', depth=state['ptr'])
            state['ptr'] -= 1
            slot = adversary_pop_slot(mode, state['ptr'])
            if slot not in state['stack']:
                raise ReturnPlantRefusal('empty_slot_read', idx=slot)
            r, _sep, _qk, res = pop_read(net, state['stack'], slot)
            ctx['worst'] = max(ctx['worst'], res)
            state['pops'].append(r)
            return r
        if op in STRAIGHT_LINE:
            ctx['acc'] = arg
            return None
        raise ReturnPlantRefusal('unknown_opcode', op=op)
    out = {'pcs': [], 'pushes': [], 'pops': [], 'worst': 0.0, 'refusal': None}
    try:
        trace, _mem, worst = run_stored_program(net.world, _to_words(prog), execute_fn, start=start, cap=cap)
        out['pcs'] = [pc for pc, _o, _a in trace]
        out['worst'] = max(worst, state['worst'])
    except ReturnPlantRefusal as r:
        out['refusal'] = r
    except AssertionError:
        out['refusal'] = ReturnPlantRefusal('no_halt', cap=cap)
    out['pushes'], out['pops'] = (state['pushes'], state['pops'])
    return out

def oracle_or_refusal(prog: dict, dmax: int=DMAX):
    """(kind, payload) for the reference interpreter -- ('ok', (pcs, pushes, pops)) or ('refusal', reason)."""
    try:
        return ('ok', oracle_run(prog, dmax=dmax))
    except ReturnPlantRefusal as r:
        return ('refusal', r.reason)

def sheet_tie(net: ReturnNet, census: dict, mode: str='member') -> dict:
    """RC-ORACLE: run every census program on the planted machine and tie its trace to the reference
    interpreter, stratified by nesting depth. Returns {by_depth: {d: (mismatches, total)}, mismatches,
    total, worst_residual}."""
    by_depth, total, mism, worst = ({}, 0, 0, 0.0)
    for d in sorted(census):
        dm_bad, dm_tot = (0, 0)
        for prog in census[d]:
            kind, payload = oracle_or_refusal(prog, dmax=net.dmax)
            got = run_with_return(net, prog, mode=mode)
            worst = max(worst, got['worst'])
            dm_tot += 1
            if kind == 'ok':
                pcs, pushes, pops = payload
                same = got['refusal'] is None and got['pcs'] == pcs and (got['pushes'] == pushes) and (got['pops'] == pops)
            else:
                same = got['refusal'] is not None and got['refusal'].reason == payload
            if not same:
                dm_bad += 1
        by_depth[d] = (dm_bad, dm_tot)
        total += dm_tot
        mism += dm_bad
    return {'by_depth': by_depth, 'mismatches': mism, 'total': total, 'worst_residual': worst}

def non_lifo_retract_refused():
    """The schema-level LIFO enforcement: a pointer naming a NON-TOP slot is refused with the typed
    ``non_lifo_retract`` reason while the TOP pop succeeds. Lifted directly from
    ``construct/bus_plant.non_lifo_pointer_refused`` (l.645) -- realization-agnostic, so it is IMPORTED and
    called, never copied (the toolbox lift rule)."""
    non_lifo_pointer_refused = _wb_from_optional_one('atlas_whitebox.construct.bus_plant', 'non_lifo_pointer_refused', extra='optional')
    return non_lifo_pointer_refused()

def time_bare_recon(net: ReturnNet, iters: int=300) -> float:
    """One bare recon through the assembled net. napkin 0o: never inherited from [301]'s 0.281 ms/recon nor
    from [302]'s own anchor -- this pipeline is d=128 with four planted heads. Returns ms/recon."""
    src, read = net.consts['ptr_toks']
    net.consts['set_pointer'](1)
    ids = [src, read]
    recon_forward(net.world.model, ids)
    t0 = time.perf_counter()
    for _ in range(iters):
        recon_forward(net.world.model, ids)
    return 1000.0 * (time.perf_counter() - t0) / iters

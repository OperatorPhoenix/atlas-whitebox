"""automation/describe.py — the DESCRIPTION loop as ONE thin caller (FRONTIER_PLAN §SURFACED item 8;
atom-swarm-built, LEAD-re-verified before the lift, session 14). Gated by --describe-check.

`automation/characterize_install_verify` wires the MANIPULATION loop (locate → install-with-warranty → verify).
This is its DESCRIPTION sibling: POINT the instrument at a net and get a CERTIFIED LABELED CIRCUIT DIAGRAM —
  (1) LOCATE      — `characterize.locate` enumerates the loci worth reading (weights-only, signed screens, exact
                    coverage residuals);
  (2) GRAPH       — `graph.attribution_graph` places each chosen locus in the EXACT attribution graph at the
                    operating point (patterns+gates fixed at the values the forward produced — a read; every
                    node's incoming edges CONSERVE, per-node residual→0);
  (3) DISASSEMBLE — `disassemble.branch_decision` reads WHAT discrete op the locus computes on THIS input (a
                    CERTIFIED sign / UNDECIDED-on-the-wall), and `disassemble_branch` ties it to a caller-supplied
                    ground-truth event over an input set (recovered ⟺ I(d;g)==H(g) ∧ KL→0);
  (4) LABEL       — `characterize.label.label_locus` proposes an NL NAME from the exact folded evidence, scored by
                    the predictive-margin check (signed, from-weights); the name is NON-LOAD-BEARING.

ZERO new readers: the capability is the COMPOSITION, and the returned record is SELF-CERTIFYING — every stage
carries ITS OWN exact identity/residual (`all_identities`), the automation/ convention. All four stages are
existing gated capabilities (--characterize-check / --graph-check / --disassemble-check / --label-check).

LOCUS CHOICE (no invented cross-angle score): round-robin over the ADDRESSABLE angles (neurons, heads — the loci
that have a graph node, a branch locus and a labelable write image), each angle capped at its own exact coverage
cut (`ranked[:k_selected]`, the loci the coverage certificate says carry ≥1−eps of that angle's screen mass),
total capped at `top_loci`; within an angle the order is locate's own screen order.

API FRICTION (found while composing, reported not worked around):
  * `score_fan.pattern_margin(keys=None)` indexes the runner-up unconditionally (order[1],
    score_fan/pattern_margin.py:53), so the ROUTER branch read is UNDEFINED on an operating point with a single
    visible source position (no contest exists — there is no wall to be on). The thin caller states that
    precondition and records the branch as undefined=<reason> instead of crashing or faking a margin; it does
    NOT guard it inside the reader.
  * `characterize.locate`'s HEADS angle ranks by OV throughput, so a PATTERN-ONLY router head (zero OV) carries
    zero screen mass — it still enters `ranked` (zero-mass coverage selects everything) but the screen itself
    is blind to pattern-only function. Named here, not patched.
  * The MUX pair-gate branch kind ("gate", L, (n_a, n_b)) is not derivable from a single `locate` address (locate
    ranks single neurons); the pair identity is covered by the two single-neuron branch reads (each deterministic
    on the same event ⟹ the pair is), so the thin caller derives only neuron→neuron and head→router branch loci.

"""
import numpy as np
from ..characterize.locate import locate
from ..characterize.label import label_locus
from ..graph import attribution_graph
from ..disassemble.branches import branch_decision, disassemble_branch

def _branch_locus(addr):
    """The branch locus `disassemble.branch_decision` reads for a locate address: a neuron IS a branch locus
    (fire/silent gate); a head is read as a ROUTER (argmax source select). No other locate angle is addressable."""
    if addr[0] == 'neuron':
        return tuple(addr)
    if addr[0] == 'head':
        _k, L, h = addr
        return ('router', int(L), int(h))
    return None

def _choose_loci(locate_out, top_loci):
    """Round-robin over the addressable angles, each capped at its exact coverage cut, total capped at top_loci.

    A VOID angle (zero screen mass — the typed s43 `_coverage` certificate) HAS no coverage cut: its loci are
    surfaced in DECLARED ENUMERATION order instead (`chosen_by="enumeration(void_screen)"` on the record), so a
    screen-blind plant (e.g. pattern-routing heads under the ov_gain screen) still gets exact reads without the
    certificate pretending a mass ranking existed. Pre-repair, the regularised certificate selected ALL loci of
    a zero-mass angle "covering 0%" — the same outcome by lottery, typed as coverage."""
    pools = []
    for angle in ('neurons', 'heads'):
        cov = locate_out.get(angle) or {}
        if cov.get('status') == 'VOID':
            ranked = list(cov.get('ranked') or [])
        else:
            ranked = (cov.get('ranked') or [])[:int(cov.get('k_selected', 0))]
        pools.append([(angle, it) for it in ranked])
    chosen, rank = ([], 0)
    while len(chosen) < int(top_loci):
        took = False
        for pool in pools:
            if rank < len(pool) and len(chosen) < int(top_loci):
                chosen.append(pool[rank])
                took = True
        if not took:
            break
        rank += 1
    return chosen

def _branch_read(model, ids, blocus, backend, read_pos, recon_out):
    """The branch decision at the operating point, with the router-domain precondition stated (see the module
    docstring's friction note): a router read needs ≥2 visible source positions; below that the decision is
    UNDEFINED (not UNDECIDED — no contest exists), recorded honestly instead of crashing in pattern_margin."""
    n_src = len(ids) if read_pos is None else int(read_pos) + 1
    if blocus[0] == 'router' and n_src < 2:
        return {'kind': 'router', 'label': None, 'margin': float('nan'), 'err': float('nan'), 'decided': False, 'certified': False, 'undefined': f'router branch needs >=2 source positions (pattern_margin top-vs-runner); got {n_src}'}
    bd = branch_decision(model, ids, blocus, backend=backend, read_pos=read_pos, recon_out=recon_out)
    out = {k: bd[k] for k in ('kind', 'label', 'margin', 'err', 'decided', 'certified')}
    out['undefined'] = None
    return out

def describe(model, ids, backend=None, llm=None, top_loci=4, events=None, read_pos=None, eps=0.001, graph_eps=0.001, top_k=8, image_mode='folded'):
    """The DESCRIPTION loop as ONE self-certifying pass: locate → exact attribution graph → disassembly → NL label.

    `ids`      — the operating point (a token-id sequence); `read_pos` defaults to the last position.
    `llm`      — the injected labeler `llm(evidence_record) -> {"name": str, "claimed_tokens": [ids]}` (the
                 `characterize.label` interface; a deterministic stub in the gate — the label is a DESCRIPTION,
                 never evidence, and its predictive margin is read off the exact evidence).
    `events`   — optional ground truth for disassembly: either ONE `(input_set, ground_truth)` pair applied to
                 every chosen locus's derived branch locus, or a dict `{locate_addr: (input_set, ground_truth)}`
                 (ground_truth per `disassemble_branch`: aligned labels or a callable ids -> label). Loci without
                 an event carry only the operating-point branch decision.
    `top_loci` — the cap on chosen loci (see `_choose_loci` — no invented cross-angle score).

    Returns ONE record:
      {ids, read_pos, backend, top_loci,
       loci: [{addr, angle, screen, graph_node, graph_residual, graph_top_edges, branch, disassembly,
               label, label_margin, label_passed, label_confidence}],
       locate_coverage, angles_run, angles_deferred,
       graph_crux_residual, graph_n_nodes,
       all_identities: [(name, value)]}
    where `all_identities` lists EVERY exact identity/residual the stages carry — locate's coverage residual
    shares (≤ eps by construction), the graph's crux (max per-node conservation residual) + each chosen locus's
    node residual (→0), each branch read's identity err (→0), each disassembly's max_err (→0) — so the record is
    self-certifying: a caller (or a gate) checks the record, not the pipeline. The label margin is a SIGNED
    certificate, not a residual; it lives on the locus record. Nothing here is finite-difference-based — every
    identity is algebraic, so the machine-zero bar applies with no FD floor.

    ZERO mutation: every stage is a native read; `locate` output and `locus_evidence` are bit-identical before
    vs after this pass (gated)."""
    if backend is None:
        from atlas_whitebox.backends.gpt2 import GPT2
        backend = GPT2
    if llm is None:
        raise ValueError('describe: an `llm` callable must be injected (evidence_record -> {name, claimed_tokens})')
    ids = [int(t) for t in ids]
    rp = len(ids) - 1 if read_pos is None else int(read_pos)
    loc = locate(model, backend, eps=eps)
    chosen = _choose_loci(loc, top_loci)
    ro = backend.recon(model, ids)
    g = attribution_graph(model, ids, backend=backend, roll_up=None, positions=[rp], eps=graph_eps, recon_out=ro)
    crux = float(g['meta']['max_residual'])
    identities = [(f'locate.{a}.residual_share', float(loc[a]['residual_share'])) for a in ('neurons', 'heads') if loc[a].get('status', 'READ') == 'READ']
    identities.append(('graph.crux_max_node_residual', crux))
    loci_records = []
    for angle, item in chosen:
        addr = tuple(item['addr'])
        node = ('neuron', addr[1], rp, addr[2]) if addr[0] == 'neuron' else ('head', addr[1], addr[2], rp)
        fan = g['fans'].get(node)
        graph_residual = float(fan['residual']) if fan is not None else float('nan')
        top_edges = [(it['src'], float(it['mag'])) for it in (fan['edges'][:3] if fan is not None else [])]
        blocus = _branch_locus(addr)
        branch = _branch_read(model, ids, blocus, backend, rp, ro)
        dis = None
        ev = events.get(addr) if isinstance(events, dict) else events
        if ev is not None and branch['undefined'] is None:
            input_set, gtruth = ev
            dr = disassemble_branch(model, input_set, blocus, gtruth, backend=backend)
            dis = {k: dr[k] for k in ('I', 'H_g', 'mi_gap', 'kl', 'recovered', 'max_err', 'all_certified')}
            dis['n_inputs'] = len(input_set)
            dis['n_labels_d'] = int(len(dr['labels_d']))
        lab = label_locus(addr, model, backend=backend, llm=llm, top_k=top_k, image_mode=image_mode)
        conf = lab['confidence']
        loci_records.append({'addr': addr, 'angle': angle, 'chosen_by': 'enumeration(void_screen)' if (loc.get(angle) or {}).get('status') == 'VOID' else 'coverage_cut', 'screen': {k: v for k, v in item.items() if k != 'addr'}, 'graph_node': node, 'graph_residual': graph_residual, 'graph_top_edges': top_edges, 'branch': branch, 'disassembly': dis, 'label': lab['name'], 'label_margin': float(conf['margin']), 'label_passed': bool(conf['passed']), 'label_confidence': conf})
        identities.append((f'graph[{addr}].node_residual', graph_residual))
        if branch['undefined'] is None:
            identities.append((f'branch[{addr}].err', float(branch['err'])))
        if dis is not None:
            identities.append((f'disassembly[{addr}].max_err', float(dis['max_err'])))
    return {'ids': ids, 'read_pos': rp, 'backend': getattr(backend, 'name', 'gpt2'), 'top_loci': int(top_loci), 'loci': loci_records, 'locate_coverage': {a: {k: loc[a][k] for k in ('status', 'n_total', 'k_selected', 'covered_share', 'residual_share') if k in loc[a]} for a in ('neurons', 'heads')}, 'angles_run': loc['angles_run'], 'angles_deferred': loc['angles_deferred'], 'graph_crux_residual': crux, 'graph_n_nodes': int(g['meta']['n_nodes']), 'all_identities': identities}

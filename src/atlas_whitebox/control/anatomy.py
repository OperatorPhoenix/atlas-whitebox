"""control/anatomy.py — decision_anatomy: the shared [166]/[168] per-state DECISION-ANATOMY object.

The quantity-extraction of the ratified [166]-D4 seam-organ read (atlas-whitebox
`_swarm/ds14_seamorgan/seam_core.py:derive_organ`) and the [168]-D1 at-dose anatomy
(`_swarm/ds16_atdose_anatomy/atdose_anatomy.py`), lifted as ONE library object over the existing
gated readers. It COMPOSES — it does not fork — `readers.from_weights_fan` (component grain),
`readers.neuron_decompose` (neuron grain), and `calculus.corner.deciding_set` (the minimal closing
set); the residual → 0 fan identity is the verification, not a fit.

Given a state's next-token margin fan at `pos`, `decision_anatomy` returns

    A_s = { k_star, members, cap_hit, residual, n_pos,
            class_share (= pos_mass/M = the cancellation ratio CS),
            prior: { has_ln_f_bias_member, v_ln_f_bias, v_ln_f_bias_share (v_lnf/M) },
            layer_profile (per-L net/pos-mass shares of M),
            band_shares (net_total share of M by L-band + ln_f_bias + embed),
            band_counts (deciding-set MEMBER counts by band),
            organ_L3L8 (the STRICT L3-L8 deciding-set organ: neuron/head members),
            store_tier_neuron_members (deciding-set neuron members in the store tiers 9/10/11),
            overlaps (deciding-set neuron members ∩ a supplied roster / fired / unfired) }

At-dose is achieved by the CALLER wrapping the read in `grafted_write` — `decision_anatomy` reads
whatever weights the model presently carries (graft-agnostic; the [168] recipe). The two frozen
classifier rules (`classify_anatomy_166`, `classify_anatomy_ds16`) are versioned experiment rules,
documented as FROZEN in their docstrings — not tunable knobs.
"""
import numpy as np
from ..calculus.corner import deciding_set
from ..readers import from_weights_fan, neuron_decompose
ORGAN_BAND = (3, 8)
STORE_TIERS = (9, 10, 11)

def _default_backend():
    from ..backends.gpt2 import GPT2
    return GPT2

def _band_of(nm, organ_band=ORGAN_BAND):
    """The L-band label of a fine-fan component name (None for embed/ln_f_bias/no-layer names)."""
    if isinstance(nm, (list, tuple)) and len(nm) >= 2 and isinstance(nm[1], int):
        L = nm[1]
        return 'L0_2' if L <= 2 else 'L3_8' if L <= organ_band[1] else 'L9_11'
    return None

def _layer_of(nm):
    if isinstance(nm, (list, tuple)) and len(nm) >= 2 and isinstance(nm[1], int):
        return nm[1]
    return None

def decision_anatomy(model, ids, pos, roster=None, fired_neurons=None, backend=None, organ_band=ORGAN_BAND, store_tiers=STORE_TIERS, count_cap=1000, tol=0.0, decode=None):
    """The per-state decision anatomy A_s of the next-token margin fan at `pos` (derive_organ's
    quantity extraction, composed over the gated readers). `model` is read AS-IS — wrap the call in
    `grafted_write` for an at-dose read.

    roster         : optional iterable of (L, j) neuron loci — the overlap reference.
    fired_neurons  : optional iterable of (L, j) — the roster members that FIRED at the ORIGINAL
                     decision (the [168] bench split: unfired = roster − fired). Required for the
                     `overlaps.n_unfired` field the ds16 rule reads.
    Returns the A_s dict (see the module docstring). `class_share` IS the cancellation ratio CS
    (= positive_mass / M), already normalized (the ds16 meta note: NOT divided by M again).
    """
    backend = backend or _default_backend()
    cfg = model.config
    NH = cfg.n_head
    NIN = cfg.n_inner or 4 * cfg.n_embd
    NL = cfg.n_layer
    with backend.exact_context():
        ro = backend.recon(model, ids)
    logits = np.asarray(ro[0], np.float64)
    order = np.argsort(-logits[pos], kind='stable')
    top, runner = (int(order[0]), int(order[1]))
    margin = float(logits[pos, top] - logits[pos, runner])
    con, logit_diff, comp_resid = from_weights_fan(model, ids, pos, top, foil_id=runner, backend=backend)
    fine_names, fine_vals = ([], [])
    fine_names.append(('embed',))
    fine_vals.append(float(con['embed']))
    if 'ln_f_bias' in con:
        fine_names.append(('ln_f_bias',))
        fine_vals.append(float(con['ln_f_bias']))
    for L in range(NL):
        for hd in range(NH):
            fine_names.append(('head', L, hd))
            fine_vals.append(float(con['h', L, hd]))
        fine_names.append(('ab', L))
        fine_vals.append(float(con['ab', L]))
    neuron_gate_worst = 0.0
    for L in range(NL):
        contribs, gate_r = neuron_decompose(model, ids, pos, L, top, foil_id=runner, backend=backend)
        neuron_gate_worst = max(neuron_gate_worst, float(gate_r))
        mlp_bias = float(con['mlp', L]) - float(np.sum(contribs))
        fine_names.append(('mlp_bias', L))
        fine_vals.append(mlp_bias)
        for j in range(NIN):
            fine_names.append(('neuron', L, j))
            fine_vals.append(float(contribs[j]))
    fine_vals = np.asarray(fine_vals, np.float64)
    fine_resid = float(logit_diff - fine_vals.sum())
    idx = {nm: i for i, nm in enumerate(fine_names)}
    layer_profile = {}
    for L in range(NL):
        net_attn = float(sum((fine_vals[i] for i, nm in enumerate(fine_names) if len(nm) >= 2 and nm[1] == L and (nm[0] in ('head', 'ab')))))
        net_mlp = float(sum((fine_vals[i] for i, nm in enumerate(fine_names) if len(nm) >= 2 and nm[1] == L and (nm[0] in ('neuron', 'mlp_bias')))))
        idxs = [i for i, nm in enumerate(fine_names) if len(nm) >= 2 and nm[1] == L and (nm[0] in ('head', 'ab', 'neuron', 'mlp_bias'))]
        vals = fine_vals[idxs]
        pos_mass = float(vals[vals > 0].sum())
        net_tot = net_attn + net_mlp
        layer_profile[L] = dict(net_attn=net_attn, net_mlp=net_mlp, net_total=net_tot, pos_mass=pos_mass, share_net=net_tot / margin, share_posmass=pos_mass / margin)
    ds = deciding_set(list(fine_vals), margin, names=fine_names, tol=tol, count_cap=count_cap)
    members = [tuple(m) if isinstance(m, (list, tuple)) else m for m in ds['members']]
    has_lnf = ('ln_f_bias',) in members
    v_lnf = float(fine_vals[idx['ln_f_bias',]]) if ('ln_f_bias',) in idx else 0.0
    v_emb = float(fine_vals[idx['embed',]]) if ('embed',) in idx else 0.0

    def _band_net(Ls):
        return float(sum((layer_profile[L]['net_total'] for L in Ls)))
    lo, hi = organ_band
    L0_2 = [L for L in range(NL) if L <= 2]
    L3_8 = [L for L in range(NL) if lo <= L <= hi]
    L9_11 = [L for L in range(NL) if L > hi]
    band_shares = dict(L0_2=_band_net(L0_2) / margin, L3_8=_band_net(L3_8) / margin, L9_11=_band_net(L9_11) / margin, ln_f_bias=v_lnf / margin, embed=v_emb / margin)
    band_shares['sum_check'] = band_shares['L0_2'] + band_shares['L3_8'] + band_shares['L9_11'] + band_shares['ln_f_bias'] + band_shares['embed']
    bands_of_members = [_band_of(m, organ_band) for m in members]
    band_counts = dict(L0_2=sum((1 for b in bands_of_members if b == 'L0_2')), L3_8=sum((1 for b in bands_of_members if b == 'L3_8')), L9_11=sum((1 for b in bands_of_members if b == 'L9_11')))
    organ_strict = [m for m in members if _layer_of(m) is not None and lo <= _layer_of(m) <= hi and isinstance(m, tuple) and (m[0] in ('neuron', 'head'))]
    organ_empty = len(organ_strict) == 0
    store_tier_neuron_members = sorted(((m[1], m[2]) for m in members if isinstance(m, tuple) and m[0] == 'neuron' and (m[1] in store_tiers)))
    mem_neurons = set(((m[1], m[2]) for m in members if isinstance(m, tuple) and m[0] == 'neuron'))
    overlaps = None
    if roster is not None:
        roster_set = set(((int(L), int(j)) for L, j in roster))
        fired_set = set(((int(L), int(j)) for L, j in fired_neurons or []))
        unfired = roster_set - fired_set
        ov_cert = sorted(mem_neurons & roster_set)
        ov_fired = sorted(mem_neurons & fired_set)
        ov_unfired = sorted(mem_neurons & unfired)
        overlaps = dict(cert=[list(x) for x in ov_cert], fired=[list(x) for x in ov_fired], unfired=[list(x) for x in ov_unfired], n_cert=len(ov_cert), n_fired=len(ov_fired), n_unfired=len(ov_unfired))
    return dict(margin=dict(top=top, top_str=decode(top) if decode else None, runner=runner, runner_str=decode(runner) if decode else None, margin=margin, logit_top=float(logits[pos, top]), logit_runner=float(logits[pos, runner])), k_star=ds['k_star'], members=[list(m) if isinstance(m, tuple) else m for m in members], cap_hit=bool(ds['cap_hit']), residual=float(ds['residual']), n_pos=int(ds['n_pos']), class_share=float(ds['class_share']), cancellation_ratio=float(ds['class_share']), multiplicity=int(ds['multiplicity']), prior=dict(has_ln_f_bias_member=bool(has_lnf), v_ln_f_bias=v_lnf, v_ln_f_bias_share=v_lnf / margin), fan=dict(logit_diff=float(logit_diff), component_residual=float(comp_resid), fine_residual=fine_resid, neuron_gate_worst=neuron_gate_worst, n_fine=len(fine_vals)), layer_profile={f'L{L}': layer_profile[L] for L in layer_profile}, band_shares=band_shares, band_counts=band_counts, organ_L3L8=dict(members=[list(m) for m in organ_strict], n_strict=len(organ_strict), empty=organ_empty), store_tier_neuron_members=[list(x) for x in store_tier_neuron_members], overlaps=overlaps)

def classify_anatomy_166(A):
    """The FROZEN [166]-D4 decision-anatomy class (atlas-whitebox `_swarm/ds14_seamorgan`, the
    lead-ratified seam-organ rule). Precedence CAP_HIT → UPSTREAM-ORGAN → STORE-ORGAN → FLOOR:

      CAP_HIT        the deciding-set search capped / did not close (cap_hit==True OR k*==None) —
                     the honest miss; the organ class is undetermined.
      UPSTREAM-ORGAN the STRICT L3-L8 deciding-set organ is NON-EMPTY (a mid-stack neuron/head
                     decides) — the break-ecology organ ([159]/[166]).
      STORE-ORGAN    no upstream organ, but a store-tier (L9/10/11) neuron is a deciding member —
                     the decision is store-resident ([166]-D4 wk_enum; C90).
      FLOOR          neither — only the prior/ln_f_bias closes (the prior is the default decider,
                     C90; [166] figure_grow).

    FROZEN: this is the ratified experiment rule, NOT a tunable knob. A_s from `decision_anatomy`."""
    if A['cap_hit'] or A['k_star'] is None:
        return 'CAP_HIT'
    if A['organ_L3L8']['n_strict'] > 0:
        return 'UPSTREAM-ORGAN'
    if len(A['store_tier_neuron_members']) > 0:
        return 'STORE-ORGAN'
    return 'FLOOR'

def classify_anatomy_ds16(A):
    """The FROZEN [168]-D1 / ds16 at-dose decision-anatomy class (atlas-whitebox
    `_swarm/ds16_atdose_anatomy/atdose_anatomy.py`, the disclosed deterministic candidate rule).
    Requires `A` computed with a `roster` + `fired_neurons` (it reads A['overlaps']). Precedence:

      THE_BENCH                  a roster member that did NOT fire at the original decision is a
                                 deciding member here (n_unfired >= 1) — the bench re-enters.
      PRIOR_CLOSED_CANCELLATION  organ empty AND (ln_f_bias OR a late member) AND no early/mid
                                 members AND class_share >= 5 — the prior-only k*=1-style cancel.
      SECOND_COMMITTEE           k* is not None and <= 10, no roster overlap (n_cert==0), and at
                                 least one early/mid member — a fresh committee re-decides.
      UNRESOLVED                 none of the above.

    FROZEN: the ds16 disclosed heuristic, verbatim; the lead does the final classification. NOT a
    tunable knob. `class_share` here is pos_mass/M (already normalized)."""
    if A['overlaps'] is None:
        raise ValueError("classify_anatomy_ds16 requires A computed with roster + fired_neurons (A['overlaps'] is None)")
    ov = A['overlaps']
    organ_empty = A['organ_L3L8']['empty']
    has_lnf = A['prior']['has_ln_f_bias_member']
    bc = A['band_counts']
    n_early, n_mid, n_late = (bc['L0_2'], bc['L3_8'], bc['L9_11'])
    cs = A['class_share']
    kstar = A['k_star']
    if ov['n_unfired'] >= 1:
        return 'THE_BENCH'
    if organ_empty and (has_lnf or n_late >= 1) and (n_mid + n_early == 0) and (cs >= 5.0):
        return 'PRIOR_CLOSED_CANCELLATION'
    if kstar is not None and kstar <= 10 and (ov['n_cert'] == 0) and (n_mid + n_early >= 1):
        return 'SECOND_COMMITTEE'
    return 'UNRESOLVED'

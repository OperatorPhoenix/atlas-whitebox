"""characterize/locate.py — the weights-only locus-finder (the automated-characterization front half).

Point it at a net and it enumerates the loci worth reading — WITHOUT input. Every screen scalar is a signed
from-weights read (`neuron_controller` geometry, `head_ov_image` throughput, σ `self_gain`, `cycle_gain`), never an
unsigned magnitude (docs/ATLAS_TOOLS.md, the one rule of evidence). The finding itself is a read: the screening
quantities CONSERVE (write-mass, OV-mass, σ-mass), so ranking + truncating carries an EXACT coverage residual — the
residual→0 discipline applied to the search (napkin 19b: the screen ranks, the pointed reader decides). No silent
caps: the uncovered tail is always reported.

WEIGHTS-ONLY SCOPE. The standing structure is complete by sweep (every neuron/head read; σ probed over the whole
token set; cycles probed over the head-pairs). The realized (input-distribution) decision structure is NOT here —
that is the corpus half. So `locate` characterizes what the net CAN do over its own vocabulary, input-free.

MULTI-ANGLE (recall). The angles are BLIND to each other and unioned: an output-invisible 2-cycle is invisible to
the neuron/head/σ angles and shows up ONLY under the composition angle (`cycle_gain`) — the `dynamics/` hidden-cycle
plant is the proof a single-angle finder misses real structure with zero residual. The SELFFEED angle is a second
such witness: an induction/copy head fires only on a RECURRENCE (a prior occurrence of the read token), so the LOOPS
σ probe (a single append to a neutral primer) reads σ≈0 and MISSES it — the induction-aware recurrence probe is the
angle that recovers it. Gated by `--characterize-check` (run `locate` on the engine's own planted breadboards, assert
recall = 1 + the residual == the planted tail).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np

def _n_layers(model):
    c = model.config
    return int(getattr(c, 'n_layer', None) or getattr(c, 'num_hidden_layers'))

def _coverage(items, key, eps):
    """Rank `items` by |item[key]| descending; select the top-k covering ≥ 1−eps of the total mass; return the
    ranked list + the EXACT coverage certificate (status, n_total, k_selected, covered_share, residual_share).
    Complete sweeps have residual 0 over what was read; the residual is the UNREPORTED tail's share (never
    silently dropped).

    TYPED (s43, the FM.447/FM.448 in-place repair): the denominator is the EXACT total — no epsilon
    regularisation. On zero total mass (an all-zero or empty sweep) the certificate is `status="VOID"` with
    `k_selected=0` and UNDEFINED (None) shares: the pre-repair `+1e-300` form manufactured
    `covered_share=0, residual_share=1, k_selected=N` out of 0/0 — reporting "every locus selected, nothing
    covered" exactly when there was nothing to cover. `diff/weight_delta._coverage_typed` carried this repair
    first (fork-grade); the primitive is now fixed at the source for every consumer."""
    ranked = sorted(items, key=lambda it: -abs(it[key]))
    total = float(sum((abs(it[key]) for it in ranked)))
    if total <= 0.0:
        return {'status': 'VOID', 'ranked': ranked, 'n_total': len(ranked), 'k_selected': 0, 'covered_share': None, 'residual_share': None, 'total': total, 'reason': 'zero total mass: the covered/residual shares are UNDEFINED (0/0), not 0 and 1'}
    cum, k_sel = (0.0, len(ranked))
    for i, it in enumerate(ranked):
        cum += abs(it[key])
        if cum / total >= 1.0 - eps:
            k_sel = i + 1
            break
    return {'status': 'READ', 'ranked': ranked, 'n_total': len(ranked), 'k_selected': k_sel, 'covered_share': float(cum / total), 'residual_share': float(max(0.0, 1.0 - cum / total)), 'total': total}

def _angle_neurons(model, backend, eps, tol=1e-09):
    from ..readers import neuron_controller
    items = []
    for layer in range(_n_layers(model)):
        W = np.asarray(backend.mlp_neuron_writes(model, layer)[0], np.float64)
        for j in range(W.shape[0]):
            k = neuron_controller(model, layer, j, backend=backend)
            if k['k_write'] < -tol and k['cos_folded'] < -tol:
                cls = 'damper'
            elif k['k_write'] > tol and k['cos_folded'] > tol:
                cls = 'amplifier'
            else:
                cls = 'outward'
            items.append({'addr': ('neuron', layer, int(j)), 'cls': cls, 'write_norm': k['write_norm'], 'k_write': k['k_write'], 'cos_folded': k['cos_folded'], 'k_read': k['k_read'], 'c0': k['c0']})
    cov = _coverage(items, 'write_norm', eps)
    cov['dampers'] = [it['addr'] for it in items if it['cls'] == 'damper']
    return cov

def _angle_heads(model, backend, eps):
    from ..readers import head_ov_image
    E = np.asarray(backend.embed_matrix(model), np.float64)
    ov = head_ov_image(model, E, backend=backend)
    items = []
    for (L, h), r in ov['heads'].items():
        gain = np.atleast_1d(np.asarray(r['gain'], np.float64))
        cos = np.atleast_1d(np.asarray(r['cos'], np.float64))
        jmax = int(gain.argmax())
        items.append({'addr': ('head', int(L), int(h)), 'ov_gain': float(gain[jmax]), 'copy_cos': float(cos[jmax])})
    return _coverage(items, 'ov_gain', eps)

def _angle_loops(model, backend, eps, sigma_thresh=1.0, cycle_thresh=0.05, top_heads=6):
    from ..dynamics.sigma import self_gain, cycle_gain
    from ..readers import head_ov_image
    V = int(model.config.vocab_size)
    sig = []
    for w in range(V):
        primer = [t for t in range(min(V, 5)) if t != w][:4] or [(w + 1) % V]
        s = float(self_gain(model, primer, w, backend))
        sig.append({'addr': ('loop', int(w)), 'sigma': s, 'kind': 'capture' if s > sigma_thresh else 'strike' if s < -sigma_thresh else 'neutral'})
    sig_cov = _coverage(sig, 'sigma', eps)
    loops = [it for it in sig if it['kind'] != 'neutral']
    heads = _angle_heads(model, backend, eps)['ranked'][:top_heads]
    E = np.asarray(backend.embed_matrix(model), np.float64)
    img = {}
    for it in heads:
        _L, L, h = it['addr']
        rr = head_ov_image(model, E, backend=backend)['heads'][L, h]
        jmax = int(np.atleast_1d(np.asarray(rr['gain'], np.float64)).argmax())
        one = head_ov_image(model, E[jmax], backend=backend)['heads'][L, h]['image']
        d = np.asarray(one, np.float64)
        n = np.linalg.norm(d)
        img[L, h] = d / n if n > 1e-12 else d
    probe = [w for w in range(min(V, 6))]
    cycles = []
    ks = list(img.keys())
    for a in range(len(ks)):
        for b in range(len(ks)):
            if a == b:
                continue
            u, v = (img[ks[a]], img[ks[b]])
            _su, _sv, prod = cycle_gain(model, probe, u, v, min(1, len(probe) - 1), backend)
            if prod > cycle_thresh:
                cycles.append({'addr': ('cycle', ks[a], ks[b]), 'product': float(prod)})
    return {'sigma': sig_cov, 'loops': loops, 'cycles': cycles}

def _angle_selffeed(model, backend, eps, n_repeat=2, thresh=1e-06):
    """The INDUCTION / self-feed HEADS angle — WHICH heads deliver a token's OWN next-logit when that token RECURS.
    `_angle_loops`'s σ probe (`self_gain`: a single append to a NEUTRAL primer) is induction-BLIND: a copy/induction
    head needs a PRIOR occurrence of the read token to fire, and one neutral append has none, so a genuine induction
    head (gpt2 L10H1) reads σ≈0 there and is INVISIBLE to the loops angle (the E1 forecast — a single angle misses
    real structure with zero residual, like the hidden-cycle cell). This angle synthesizes the induction trigger the
    weights-only way: for each token w it builds a REPETITION context `primer + [w]*n_repeat` (n_repeat≥1 → a prior w
    exists → induction fires — exactly `dynamics.sigma.state_dependent_sigma`'s accumulate-[w]*n form), then reads
    WHICH heads deliver w's own centered next-logit via the σ-attribution fan `selffeed_heads` (an identity: Σ head
    contributions + d·β == the recon's centered logit, the returned gate residual → 0). A head's self-feed score is
    its summed POSITIVE (σ>0) contribution over the probe set — the copy/induction heads are the top positive
    contributors (exp31). Ranked by that score with an EXACT coverage residual (the residual→0 discipline applied to
    the search). Weights-only: the probe set is synthesized over the net's OWN vocabulary, input-free."""
    from ..dynamics.sigma import selffeed_heads
    V = int(model.config.vocab_size)
    score, gate_max = ({}, 0.0)
    for w in range(V):
        primer = [t for t in range(min(V, 5)) if t != w][:4] or [(w + 1) % V]
        ids = primer + [int(w)] * int(n_repeat)
        head_share, gate, _ranked = selffeed_heads(model, ids, len(ids) - 1, backend, target=int(w))
        gate_max = max(gate_max, gate)
        for k, val in head_share.items():
            addr = ('head', int(k[1]), int(k[2]))
            score[addr] = score.get(addr, 0.0) + (float(val) if val > thresh else 0.0)
    items = [{'addr': a, 'selffeed': s} for a, s in score.items()]
    cov = _coverage(items, 'selffeed', eps)
    cov['self_feeders'] = [it['addr'] for it in cov['ranked'] if it['selffeed'] > thresh]
    cov['gate_max'] = float(gate_max)
    return cov

def _angle_bifurcation(neuron_items, eps):
    """The bifurcation angle: rank the reflexive neurons by self-feed LOOP GAIN g = k_read·k_write — a SIGNED
    weights read (the eigenvalue term of the single-neuron map multiplier m = 1 + f′(u)·k_read·k_write/σ). SIGN is
    the classifier: g > 0 = SELF-REINFORCING (positive feedback → the fold/bistable/line-attractor candidates a
    1-D `fixed_point_spectrum` read is warranted on), g < 0 = SELF-CORRECTING (a damper, monostable). Ranked by
    |g| with an EXACT coverage residual (the residual→0 discipline applied to the search). Reuses the NEURONS
    sweep's controller reads (no second pass). This is the weights-only SCREEN — it enumerates WHERE bifurcation
    analysis is warranted, input-free; the pointed decider (`fixed_point_spectrum` / `loop_multiplier`) runs in
    `characterize`. The finding is exact + parameter-free (no decay/σ choice enters the screen)."""
    items = [{'addr': it['addr'], 'loop_gain': float(it['k_read'] * it['k_write']), 'k_read': it['k_read'], 'k_write': it['k_write'], 'c0': it['c0'], 'kind': 'self-reinforcing' if it['k_read'] * it['k_write'] > 0 else 'self-correcting'} for it in neuron_items]
    cov = _coverage(items, 'loop_gain', eps)
    cov['self_reinforcing'] = [it['addr'] for it in cov['ranked'] if it['loop_gain'] > 0]
    return cov

def _angle_subspace(model, backend, eps):
    """The per-component representational-SUBSPACE angle — resolve each locus to a b-DIMENSIONAL CHART (a
    coordinated subspace + SVD-ordered intrinsic coordinates) DERIVED from the weights (SVD/rank), NOT fit. Every
    STATIC angle above collapses a locus to 1-D (the neuron read axis, the head OV `jmax`, scalars); the only
    manifold-shaped loci were DYNAMICAL (`fixed_point_spectrum`). This closes that grain: HEADS become their OV
    IMAGE subspace (`head_ov_subspace` — the b-D generalization of the HEADS angle's `jmax`) and MLP layers become
    their neuron-group WRITE subspace (`neuron_write_subspace`). Each chart carries its OWN off-chart residual (the
    SVD tail mass, same coverage convention — presence = ‖proj‖, geometry = the SVD coords); the ANGLE ranks charts
    by singular-value MASS through `_coverage`, so the ranked + truncated inventory carries the residual→0 warranty
    (the residual→0 discipline applied to the search, the multi-D sibling of the 1-D angles). WEIGHTS-ONLY: the
    chart the component CAN read/write, input-free; any data-realized traversal (which chart directions a corpus
    actually excites) stays in `angles_deferred`. Returns a `_coverage` dict over the charts (each item carries
    addr/kind/b/sv_mass/sv/off_chart_resid/basis)."""
    from ..readers import head_ov_subspace, neuron_write_subspace
    E = np.asarray(backend.embed_matrix(model), np.float64)
    ov = head_ov_subspace(model, E, backend=backend, eps=eps)
    charts = []
    for (L, h), r in ov['heads'].items():
        charts.append({'addr': ('head', int(L), int(h)), 'kind': 'head_ov', 'b': int(r['b']), 'sv_mass': float(r['sv_mass']), 'sv': [float(s) for s in np.atleast_1d(r['sv'])], 'off_chart_resid': float(r['off_chart_resid']), 'basis': r['basis']})
    for L in range(_n_layers(model)):
        nb = neuron_write_subspace(model, L, backend=backend, eps=eps)
        charts.append({'addr': ('mlp', int(L)), 'kind': 'neuron_write', 'b': int(nb['b']), 'sv_mass': float(nb['sv_mass']), 'sv': [float(s) for s in np.atleast_1d(nb['sv'])], 'off_chart_resid': float(nb['off_chart_resid']), 'basis': nb['basis']})
    return _coverage(charts, 'sv_mass', eps)

def _native_axis_correction(model, backend, layer, j, bg_mag, dev=0, bg_seed=0):
    """A native 1-D self-correction map along neuron (layer, j)'s folded read axis ĝ, for the pointed
    `fixed_point_spectrum` decider — SELF-CERTIFYING. `corr(a) = (the MLP write at the residual a·ĝ + bg·perp) · ĝ`,
    recomputed FROM THE WEIGHTS (the injected state saved+restored on wte[dev] — no permanent mutation), with the
    σ-pinning background ⊥ ĝ. Returns (corr, restore, validity), where `validity(a)` = max|the recon's own MLP-input
    − the intended residual| — the injected-state map is CLEAN (validity → 0) only where position/attention do not
    contaminate the injected residual (inert/planted substrates); on a real net it is large, and the spectrum is
    deferred to `loop_multiplier` (the faithful operating-point read). GPT-2-family embed path (the neox/llama
    embed-write path is the backend-parametric follow-up); `loop_multiplier` already spans the GELU backends."""
    torch = _wb_import_optional('torch', extra='torch')
    from ..readers import neuron_controller
    tr = getattr(model, 'transformer', None)
    if tr is None:
        return (None, lambda: None, None)
    k = neuron_controller(model, layer, j, backend=backend)
    ghat = np.asarray(k['ghat'], np.float64)
    d = len(ghat)
    e = np.zeros(d)
    e[bg_seed % d] = 1.0
    perp = e - e @ ghat * ghat
    if np.linalg.norm(perp) < 1e-06:
        e = np.zeros(d)
        e[(bg_seed + 1) % d] = 1.0
        perp = e - e @ ghat * ghat
    perp = perp / np.linalg.norm(perp)
    saved = tr.wte.weight.data[dev].clone()

    def _target(a):
        return a * ghat + bg_mag * perp

    def corr(a):
        with torch.no_grad():
            tr.wte.weight.data[dev] = torch.as_tensor(_target(a), dtype=tr.wte.weight.dtype)
        writes = backend.recon(model, [dev])[2]
        return float(np.asarray(writes['mlp', layer], np.float64)[0] @ ghat)

    def validity(a):
        with torch.no_grad():
            tr.wte.weight.data[dev] = torch.as_tensor(_target(a), dtype=tr.wte.weight.dtype)
        mlp_in = np.asarray(backend.recon(model, [dev])[3][layer]['mlp_in'], np.float64)[0]
        return float(np.max(np.abs(mlp_in - _target(a))))

    def restore():
        with torch.no_grad():
            tr.wte.weight.data[dev] = saved
    return (corr, restore, validity)
_ALL_ANGLES = ('neurons', 'heads', 'loops', 'selffeed', 'bifurcation', 'subspace')

def locate(model, backend=None, eps=0.001, angles=None):
    """WEIGHTS-ONLY locus inventory: enumerate the loci worth characterizing, input-free, each ranked by a signed
    from-weights screen and carrying an exact coverage residual. Angles (blind, unioned): NEURONS (the regulation
    apparatus — dampers/amplifiers/outward, ranked by write-mass), HEADS (copy/readout-writers, ranked by OV
    throughput), LOOPS (σ capture/strike over the token set + the composition angle: output-invisible 2-cycles via
    `cycle_gain`), SELFFEED (the induction/copy self-feeders — the heads that deliver a token's OWN next-logit when it
    RECURS, read via the induction-AWARE recurrence probe the LOOPS σ angle is BLIND to; ranked by summed σ>0
    contribution), BIFURCATION (the self-feed landscape loci — self-reinforcing/self-correcting neurons ranked by
    loop gain g = k_read*k_write, the fold/bistable/line-attractor candidates `fixed_point_spectrum` reads),
    SUBSPACE (the per-component representational CHART — heads as their OV IMAGE subspace `head_ov_subspace`, MLP
    layers as their neuron-group WRITE subspace `neuron_write_subspace`, each a b-D chart DERIVED from the weights by
    SVD/rank with an exact off-chart residual, ranked by singular-value mass — the b-D lift of the 1-D static angles).

    THE `angles` RESTRICTION (the [111] scale lift): pass a subset of `_ALL_ANGLES` to run ONLY those screens — at
    scale the LOOPS/SELFFEED angles are vocab-sized recon censuses (50257 recons each on gpt2-xl, [102]/[111]) while
    the STATIC angles (neurons/heads/bifurcation/subspace) are weights-only cheap, so the autonomous install path at
    1.5B runs `angles=("neurons",)`. Skipped angles are NAMED in `angles_skipped` (no silent cap); `angles=None` runs
    everything (angle content bit-identical to the pre-`angles` behavior). BIFURCATION consumes the NEURONS screen —
    requesting it without "neurons" computes the screen internally (and omits it from the output).

    Returns {<each requested angle>, angles_run, angles_skipped, angles_deferred}. The `angles_deferred` names the
    corpus-decision angles NOT run (weights-only scope) — the honest completeness note."""
    from ..backends.gpt2 import GPT2
    backend = backend or GPT2
    sel = _ALL_ANGLES if angles is None else tuple(angles)
    unknown = [a for a in sel if a not in _ALL_ANGLES]
    if unknown:
        raise ValueError(f'characterize.locate: unknown angles {unknown}; valid: {_ALL_ANGLES}')
    out = {}
    neurons = _angle_neurons(model, backend, eps) if 'neurons' in sel or 'bifurcation' in sel else None
    if 'neurons' in sel:
        out['neurons'] = neurons
    if 'heads' in sel:
        out['heads'] = _angle_heads(model, backend, eps)
    if 'loops' in sel:
        out['loops'] = _angle_loops(model, backend, eps)
    if 'selffeed' in sel:
        out['selffeed'] = _angle_selffeed(model, backend, eps)
    if 'bifurcation' in sel:
        out['bifurcation'] = _angle_bifurcation(neurons['ranked'], eps)
    if 'subspace' in sel:
        out['subspace'] = _angle_subspace(model, backend, eps)
    _run_names = {'loops': ['loops(σ)', 'loops(cycle)']}
    out['angles_run'] = [nm for a in _ALL_ANGLES if a in sel for nm in _run_names.get(a, [a])]
    out['angles_skipped'] = [a for a in _ALL_ANGLES if a not in sel]
    out['angles_deferred'] = ['decisions@positions (corpus-relative)', 'chart-traversal@corpus (which chart dirs excited)']
    return out

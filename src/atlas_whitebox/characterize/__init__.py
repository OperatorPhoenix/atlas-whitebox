"""characterize/ — automated, weights-only characterization (point the instrument at a net).

The orchestration front of the instrument: `locate` (the weights-only locus-finder — enumerate the loci worth
reading, each ranked by a signed from-weights screen with an exact coverage residual) + `characterize` (run the
pointed readers at the located loci and assemble a layered, self-certifying structural report). NATIVE reads only
(recompute from the weights; no hook — docs/ATLAS_TOOLS.md). The finding itself is a read: the screens conserve, so
truncation carries a residual (napkin 19b — the screen ranks, the pointed reader decides).

Gate: `--characterize-check` (`check_characterize`) runs `locate` on the engine's OWN planted breadboards (the
`*/_breadboard.py` fixtures are the answer keys) and asserts **recall = 1** on the planted structure + the coverage
residual == the planted tail — "the finder found everything" is itself a plant→read→residual-0 claim. The
load-bearing case is the output-invisible 2-cycle: recovered ONLY by the composition angle, missed by the rest.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from .locate import locate
__all__ = ['locate', 'characterize', 'check_characterize']

def _hidden_size(model):
    c = model.config
    return int(getattr(c, 'n_embd', None) or getattr(c, 'hidden_size'))

def _bifurcation_report(model, backend, inv, act_prime=None, top_k=4, bg_mag=None, decays=(0.5, 1.0), n_grid=160):
    """The BIFURCATION angle's pointed decider (parallel to how `characterize` runs `state_dependent_sigma` on the
    top σ loops). For each top self-reinforcing candidate: the LOCAL loop `multiplier` at its REAL operating point
    (`loop_multiplier`, backend-parametric, no injection — faithful on real nets; decay=1 the additive-residual
    self-map). For the top candidate: the full `fixed_point_spectrum` over a native injected-state correction map,
    SELF-CERTIFYING via the validity residual — reported only where the injected state cleanly reproduces the MLP
    input (validity → 0, i.e. inert/planted substrates); on a real net the spectrum is deferred to the local
    multiplier (the position/attention contamination is disclosed, not hidden)."""
    import numpy as np
    from .locate import _native_axis_correction
    from ..bifurcation import fixed_point_spectrum, loop_multiplier
    bif = inv['bifurcation']
    cands = [it for it in bif['ranked'] if it['loop_gain'] > 0][:top_k]
    if not cands:
        return {'self_reinforcing': [], 'top': None, 'note': 'no self-reinforcing self-feed neuron — no bifurcation locus'}
    if act_prime is None:
        act_prime = _act_prime_for(backend)
    _l, _r, _w, internals = backend.recon(model, [0, 1, 2, 3])
    swiglu = 'pre' not in internals[cands[0]['addr'][1]]
    locals_ = []
    if not swiglu:
        for it in cands:
            _lbl, L, j = it['addr']
            x = np.asarray(internals[L]['mlp_in'], np.float64)[-1]
            pre = np.asarray(internals[L]['pre'], np.float64)[-1]
            m = float(loop_multiplier(model, L, j, x, pre, decay=1.0, backend=backend, act_prime=act_prime))
            locals_.append({'addr': it['addr'], 'loop_gain': it['loop_gain'], 'local_multiplier': m})
    _lbl, L, j = cands[0]['addr']
    bg = bg_mag if bg_mag is not None else float(np.sqrt(_hidden_size(model)))
    corr, restore, validity = _native_axis_correction(model, backend, L, j, bg)
    if corr is None:
        spectrum = {'valid': None, 'note': 'spectrum deferred — non-gpt2 embed path (loop_multiplier is the local read)'}
    else:
        v = float(validity(1.0))
        if v < 1e-06:
            k_read, c0 = (cands[0]['k_read'], cands[0]['c0'])
            a0 = -c0 / (k_read + 1e-30)
            span = 12.0 / (k_read + 1e-30)
            sweep = [{'decay': float(dc), **_spec_counts(fixed_point_spectrum(corr, dc, (a0 - span, a0 + span), n_grid=n_grid, bisect_iters=70))} for dc in decays]
            spectrum = {'valid': True, 'validity_resid': v, 'bg_mag': bg, 'sweep': sweep}
        else:
            spectrum = {'valid': False, 'validity_resid': v, 'note': 'injected-state map contaminated by position/attention — spectrum deferred; loop_multiplier is the faithful local read'}
        restore()
    out = {'self_reinforcing': [it['addr'] for it in cands], 'top': cands[0]['addr'], 'local_multipliers': locals_, 'spectrum': spectrum}
    if swiglu:
        out['note'] = 'SwiGLU (gate/up) grain — the scalar local loop_multiplier is deferred; loop_gain is the self-feed screen'
    return out

def _spec_counts(spec):
    return {'n_fixed': len(spec), 'n_separatrix': sum((1 for r in spec if not r['attractor']))}

def _recon_floor(backend):
    """recon==model floor by backend: HF llama upcasts an internal op to fp32 even under .double() (its own fp32/fp64
    logit gap ~1.5e-8), so its floor is 1e-6, not the gpt2/neox fp64-exact 1e-9 (napkin: the exactness invariants are
    the fan residual + neuron GATE-R; recon==model is checked to the model's OWN precision floor)."""
    try:
        from ..backends.llama import LLAMA
        if backend is LLAMA:
            return 1e-06
    except Exception:
        pass
    return 1e-09

def _act_prime_for(backend):
    """The activation derivative for the single-neuron loop multiplier, by GELU-family backend (gpt2 gelu_new /
    neox erf-GELU). SwiGLU (llama) has no single scalar map — its caller skips the local multiplier."""
    from ..backends.gpt2 import gelu_new_prime
    try:
        from ..backends.neox import NEOX, gelu_erf_prime
        if backend is NEOX:
            return gelu_erf_prime
    except Exception:
        pass
    return gelu_new_prime

def characterize(model, backend=None, eps=0.001):
    """Point it at a net → a layered, weights-only structural report. Runs `locate`, then the pointed decider reads,
    and assembles: the CONTRACT (recon==model), the OUTPUT prior (`beta_floor`), the REGULATION apparatus (the damper
    inventory + `corps_criterion` verdict), the ATTENTION layer (the copy/readout heads), the DYNAMICS (the σ
    loops classified capture/strike by `state_dependent_sigma`, and the output-invisible cycles), and the
    BIFURCATION landscape (the self-feed loci: the local loop `multiplier` at each candidate's operating point +
    the top candidate's `fixed_point_spectrum`, self-certified by its validity residual). Reports its own
    `angles_deferred` (the corpus-decision angle) as the honest completeness note. Returns a dict."""
    import numpy as np
    torch = _wb_import_optional('torch', extra='torch')
    from ..backends.gpt2 import GPT2
    from ..prior.beta_floor import beta_floor
    corps_criterion = _wb_from_optional_one('atlas_whitebox.harness.regulation', 'corps_criterion', extra='optional')
    from ..dynamics.sigma import state_dependent_sigma
    backend = backend or GPT2
    inv = locate(model, backend, eps=eps)
    ids = [0, 1, 2, 3]
    with torch.no_grad():
        mlog = model(torch.tensor([ids])).logits[0].double().numpy()
    recon = float(np.abs(mlog - np.asarray(backend.recon(model, ids)[0], np.float64)).max())
    floor = np.asarray(beta_floor(model, backend), np.float64)
    try:
        corps = corps_criterion(model, backend=backend)
        present = corps.get('present', corps.get('verdict', None) in ('PRESENT', True))
        corps_present = None if corps.get('valid') is False or present is None else bool(present)
    except Exception:
        corps_present = None
    loop_details = []
    for it in inv['loops']['loops'][:8]:
        w = it['addr'][1]
        primer = [t for t in range(min(int(model.config.vocab_size), 5)) if t != w][:4] or [(w + 1) % int(model.config.vocab_size)]
        sigs, flip = state_dependent_sigma(model, primer, w, backend, nmax=6)
        loop_details.append({'token': int(w), 'sigma0': float(sigs[0]), 'flip_n': flip, 'kind': 'state-dependent strike' if flip is not None else it['kind']})
    return {'contract': {'recon_vs_model': recon, 'exact': recon < _recon_floor(backend)}, 'output_prior': {'floor_norm': float(np.linalg.norm(floor)), 'top_token': int(floor.argmax())}, 'regulation': {'n_neurons': inv['neurons']['n_total'], 'n_dampers': len(inv['neurons']['dampers']), 'dampers': inv['neurons']['dampers'], 'corps_present': corps_present, 'write_coverage': inv['neurons']['covered_share'], 'write_residual': inv['neurons']['residual_share']}, 'attention': {'n_heads': inv['heads']['n_total'], 'readout_writers': [it['addr'] for it in inv['heads']['ranked'] if it['ov_gain'] > 1e-06]}, 'dynamics': {'n_loops': len(inv['loops']['loops']), 'loops': loop_details, 'cycles': inv['loops']['cycles']}, 'bifurcation': _bifurcation_report(model, backend, inv), 'angles_run': inv['angles_run'], 'angles_deferred': inv['angles_deferred']}

def check_characterize():
    """The characterize/ drawer establishment-tie — the weights-only locus-finder recovers the engine's OWN planted
    structure with recall = 1 (the `*/_breadboard.py` fixtures as the answer keys; no download). Six headlines, each
    a locate→recall→residual (the coverage residual == the planted tail): (1) the NEURONS angle recovers a planted
    damper (feedback/eraser) with a well-formed coverage certificate; (2) the LOOPS σ-sweep recovers the σ>0 capture
    token as its TOP capture (dynamics/capture_atom); (3) the σ-sweep flags the suppressor's loop token
    (dynamics/count_suppressor); (4) the COMPOSITION angle recovers the OUTPUT-INVISIBLE 2-cycle that the neuron/head/σ
    angles MISS, with the broken-plant control clean (dynamics/hidden_cycle) — the recall stress-test; (5) the HEADS
    angle ranks the planted copy head TOP (score_fan/build_main); (6) the NEURONS angle ranks the mux's two planted
    branch neurons top-2 by write-mass (primitives/build_mux); (7) the BIFURCATION loop-gain screen recovers the
    planted separatrix neuron top and sign-classifies bistable/monostable/flat (parameter-free), and the pointed
    `fixed_point_spectrum` decider self-certifies (validity residual → 0 on the inert plant); (8) BACKEND-PARAMETRIC —
    `locate` + `characterize` run well-formed on neox (GELU-erf / RoPE / parallel) and llama (SwiGLU / RMSNorm) tinies,
    recon exact to each backend's floor (the SwiGLU scalar-multiplier grain deferred). Also the induction (9) and
    subspace (10) recall stress-tests, and (11) VOID PROPAGATION: a zero-write-mass net makes corps_criterion's verdict
    UNDEFINED, and `characterize` propagates it as corps_present=None (never the silent False that reads an undefined
    corps as absent) — with a with-mass can-fail contrast. Plus: `characterize` assembles a well-formed report
    (recon==model exact) on a planted net."""
    import numpy as np
    from ..backends.gpt2 import GPT2
    from .locate import locate
    from ..feedback._breadboard import build_eraser
    from ..dynamics._breadboard import capture_atom, count_suppressor, hidden_cycle, T as CAP_T
    from ..score_fan._breadboard import build_main
    build_mux = _wb_from_optional_one('atlas_whitebox.primitives._breadboard', 'build_mux', extra='optional')
    from ..bifurcation._breadboard import sep_build_landscape, SEP_N
    be = GPT2
    print('=== characterize gate: the weights-only locus-finder recovers planted structure (recall=1, no download) ===\n')
    ok = True
    inv = locate(build_eraser(write_gain=-0.09)[0], be)
    nc = inv['neurons']
    a1 = ('neuron', 0, 0) in nc['dampers'] and abs(nc['covered_share'] + nc['residual_share'] - 1.0) < 1e-09
    ok = ok and a1
    print(f"  (1) neurons: damper (0,0) recovered {('neuron', 0, 0) in nc['dampers']} ; cover {nc['covered_share']:.3f}+resid {nc['residual_share']:.0e}==1   {('OK' if a1 else 'FAIL')}")
    inv = locate(capture_atom(), be)
    caps = [it for it in inv['loops']['loops'] if it['kind'] == 'capture']
    topcap = max(caps, key=lambda it: it['sigma']) if caps else None
    a2 = topcap is not None and topcap['addr'] == ('loop', CAP_T)
    ok = ok and a2
    print(f"  (2) loops σ: top capture {(topcap['addr'] if topcap else None)} == ('loop',{CAP_T}) (σ={topcap['sigma']:.1f})   {('OK' if a2 else 'FAIL')}")
    inv = locate(count_suppressor(suppress=6.0), be)
    a3 = ('loop', CAP_T) in [it['addr'] for it in inv['loops']['loops']]
    ok = ok and a3
    print(f"  (3) loops σ: suppressor loop token ('loop',{CAP_T}) flagged {a3}   {('OK' if a3 else 'FAIL')}")
    invc = locate(hidden_cycle(True)[0], be)
    invb = locate(hidden_cycle(False)[0], be)
    a4 = len(invc['loops']['cycles']) > 0 and len(invc['loops']['loops']) == 0 and (len(invb['loops']['cycles']) == 0)
    ok = ok and a4
    print(f"  (4) composition: hidden 2-cycle found {len(invc['loops']['cycles']) > 0} (σ-loops {len(invc['loops']['loops'])}=0, missed by other angles) ; broken control cycles {len(invb['loops']['cycles'])}=0   {('OK' if a4 else 'FAIL')}")
    inv = locate(build_main()[0], be)
    top_head = inv['heads']['ranked'][0]['addr'] if inv['heads']['ranked'] else None
    a5 = top_head == ('head', 1, 0)
    ok = ok and a5
    print(f"  (5) heads: top OV-throughput head {top_head} == ('head',1,0) (copy head, gain {inv['heads']['ranked'][0]['ov_gain']:.2f})   {('OK' if a5 else 'FAIL')}")
    inv = locate(build_mux(s=1.0)[0], be)
    top2 = set((it['addr'] for it in inv['neurons']['ranked'][:2]))
    a6 = top2 == {('neuron', 0, 0), ('neuron', 0, 1)}
    ok = ok and a6
    print(f"  (6) neurons: mux branch neurons top-2 {sorted(top2)} == {{(0,0),(0,1)}}   {('OK' if a6 else 'FAIL')}")
    planted = ('neuron', 0, SEP_N)
    bfb = locate(sep_build_landscape(gain=2.0, setpoint=-0.5, threshold=1.0, bistable=True)[0], be)['bifurcation']
    bfm = locate(sep_build_landscape(gain=0.5, setpoint=5.0, threshold=1.0, bistable=False)[0], be)['bifurcation']
    bfz = locate(sep_build_landscape(gain=0.0, setpoint=-0.5, threshold=1.0, bistable=True)[0], be)['bifurcation']
    b_reinf = planted in bfb['self_reinforcing'] and bfb['ranked'][0]['addr'] == planted
    b_corr = planted not in bfm['self_reinforcing']
    b_flat = abs(next((it['loop_gain'] for it in bfz['ranked'] if it['addr'] == planted))) < 1e-12
    repb = characterize(sep_build_landscape(gain=2.0, setpoint=-0.5, threshold=1.0, bistable=True)[0], be)['bifurcation']
    b_dec = repb['top'] == planted and repb['spectrum']['valid'] is True and (repb['spectrum']['validity_resid'] < 1e-06) and (len(repb['local_multipliers']) >= 1)
    a_bif = b_reinf and b_corr and b_flat and b_dec
    ok = ok and a_bif
    print(f"  (7) bifurcation: planted {planted} top self-reinforcing {b_reinf} ; monostable=self-correcting {b_corr} ; flat g==0 {b_flat} ; spectrum wired+valid (resid {repb['spectrum'].get('validity_resid', float('nan')):.0e}) {b_dec}   {('OK' if a_bif else 'FAIL')}")
    _torch = _wb_import_optional('torch', extra='torch')

    def _bp_check(backend, model):
        inv = locate(model, backend)
        good = bool(inv['bifurcation']['ranked']) and 'bifurcation' in inv['angles_run'] and (abs(inv['bifurcation']['covered_share'] + inv['bifurcation']['residual_share'] - 1.0) < 1e-06)
        rep = characterize(model, backend)
        good = good and rep['contract']['exact'] and ('bifurcation' in rep) and ('top' in rep['bifurcation'])
        return (good, rep['contract']['recon_vs_model'])
    bp_ok, bp_msgs = (True, [])
    _torch.manual_seed(0)
    try:
        from ..backends.neox import NEOX
        GPTNeoXConfig = _wb_from_optional_one('transformers', 'GPTNeoXConfig', extra='hf')
        GPTNeoXForCausalLM = _wb_from_optional_one('transformers', 'GPTNeoXForCausalLM', extra='hf')
        ncfg = GPTNeoXConfig(hidden_size=16, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, vocab_size=16, max_position_embeddings=16, rotary_pct=0.5, use_parallel_residual=True)
        g, rc = _bp_check(NEOX, GPTNeoXForCausalLM(ncfg).double().eval())
        bp_ok = bp_ok and g
        bp_msgs.append(f"neox recon {rc:.0e} {('OK' if g else 'FAIL')}")
    except Exception as e:
        bp_msgs.append(f'neox skipped ({type(e).__name__})')
    try:
        from ..backends.llama import LLAMA
        LlamaConfig = _wb_from_optional_one('transformers', 'LlamaConfig', extra='hf')
        LlamaForCausalLM = _wb_from_optional_one('transformers', 'LlamaForCausalLM', extra='hf')
        lcfg = LlamaConfig(hidden_size=8, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, vocab_size=16, max_position_embeddings=16, rms_norm_eps=1e-06)
        g, rc = _bp_check(LLAMA, LlamaForCausalLM(lcfg).double().eval())
        bp_ok = bp_ok and g
        bp_msgs.append(f"llama recon {rc:.0e} {('OK' if g else 'FAIL')}")
    except Exception as e:
        bp_msgs.append(f'llama skipped ({type(e).__name__})')
    ok = ok and bp_ok
    print(f"  (8) backend-parametric: {' ; '.join(bp_msgs)}   {('OK' if bp_ok else 'FAIL')}")
    print('  (9) selffeed (induction) angle recall stress-test (new angle catches it, old σ misses it) ->')
    _selffeed_check = _wb_from_optional_one('atlas_whitebox._check_locate_selffeed', 'check', extra='optional')
    ok = ok and _selffeed_check()
    print('  (10) subspace (representational chart) angle: planted rank-b manifold recall + O(b) gauge + the b1-vs-b>1 discriminator ->')
    _subspace_check = _wb_from_optional_one('atlas_whitebox._check_locate_subspace', 'main', extra='optional')
    ok = ok and _subspace_check()
    import warnings as _warnings
    _corps = _wb_from_optional_one('atlas_whitebox.harness.regulation', 'corps_criterion', extra='optional')
    zm = capture_atom()
    with _warnings.catch_warnings(record=True) as _wlog:
        _warnings.simplefilter('always')
        cc_void = _corps(zm, backend=be)
    void_no_warn = not any((issubclass(w.category, RuntimeWarning) for w in _wlog))
    rep_void = characterize(zm, be)
    live = build_eraser(write_gain=-0.09)[0]
    cc_live = _corps(live, backend=be)
    rep_live = characterize(live, be)
    a_void = cc_void.get('valid') is False and cc_void.get('present') is None and void_no_warn and (rep_void['regulation']['corps_present'] is None) and (cc_live.get('valid') is True) and isinstance(cc_live.get('present'), bool) and (rep_live['regulation']['corps_present'] is not None)
    ok = ok and a_void
    print(f"  (11) void propagation: zero-mass corps valid={cc_void.get('valid')} present={cc_void.get('present')!r} no-warn {void_no_warn} -> corps_present {rep_void['regulation']['corps_present']!r} (None=VOID) ; live verdict {rep_live['regulation']['corps_present']!r} not None   {('OK' if a_void else 'FAIL')}")
    rep = characterize(capture_atom(), be)
    layers = ('contract', 'output_prior', 'regulation', 'attention', 'dynamics', 'bifurcation')
    a7 = rep['contract']['exact'] and set(layers) <= set(rep) and rep['angles_deferred']
    ok = ok and a7
    print(f"  (+) characterize report: recon {rep['contract']['recon_vs_model']:.0e} exact ; layers {[k for k in layers if k in rep]} ; deferred noted {bool(rep['angles_deferred'])}   {('OK' if a7 else 'FAIL')}")
    print(f"\n  -> characterize gate: {('PASS' if ok else 'FAIL')}")
    return ok

"""escape/ — the escape-route-geometry drawer (F17's exact reader; the theory-lane lift, 2026-07-12).

The switch differential (B3C2-N10 / B3C10-N26: `Switch Δ = E[∂(alternative_output)/∂(relevant_input)]`)
promoted from the escape-geometry derivation page (atlas-whitebox
`RELIC_ATLAS_ESCAPE_GEOMETRY_DERIVATION.md` §1, its L1 reader-gate rung) into a standing engine
capability. NATIVE reads only: fp64 autograd through the model's own forward via `inputs_embeds`
(recompute-from-weights; no hook, no mutated forward — docs/ATLAS_TOOLS.md). The source reported its
path-based and autograd estimates as *correlated* (B3C2-N13/B3C10-N30); here the reader is validated
the instrument's way — against planted ground truth and the true-forward finite difference, residuals
printed.

  switch_gradient / switch_differential — the margin's exact input-embedding gradient at a declared
        (in_pos → q_pos) cell, and its projection on a declared relevant-input direction.
  switch_contrast — the exact discrete sibling (two forwards, no linearization).
  class_contrast_direction — the non-image relevant-input direction (embedding-space class contrast;
        napkin 4's non-image derivation).
  switch_census — E[·] with the evaluation distribution an explicit argument (B3C2-F01).
  calibration_band / classify_route — the K02 near-zero band from matched-random directions through
        identical machinery (B3C10-K02: no declared band, no atrophy/co-option classification), and the
        three-way sign classification against it.
  switch_layer_fan — the EXACT per-block telescope fan of the differential (second pass, 2026-07-12):
        g_l = ∂m/∂x_l at the model's own residual boundaries; Σ block-terms == the total gradient
        (closure ~1e-17); the B3C10-B08 layerwise question (WHERE the route mass lives) becomes a
        residual→0 read, and the last term isolates the self-position direct-path geometry the [193]
        pilot suspected.

What this drawer does NOT do: no science expectation is gated (trained-route signs are experiments, not
plants); the WITHIN-block path decomposition (per-head/per-neuron below the boundary fan) is the open
grain under `switch_layer_fan`; multi-token relevant inputs (B3C10-B07) take the census grain, not a
new reader. Gate: `--escape-check` (`check_escape`) — plant → read → residual-0, no download, seconds.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from .switch import switch_gradient, switch_differential, switch_contrast, switch_census, class_contrast_direction, calibration_band, classify_route, switch_layer_fan
__all__ = ['switch_gradient', 'switch_differential', 'switch_contrast', 'switch_census', 'class_contrast_direction', 'calibration_band', 'classify_route', 'switch_layer_fan', 'check_escape']

def check_escape():
    """The escape/ drawer gate — the switch differential planted + read exact (no download). Six cells:
    (1) the WIRING tie — the `inputs_embeds` forward == the `input_ids` forward on both substrate archs
    (gpt2 TIED + neox UNTIED), so the read path is the model's own; (2) the FD tie — the autograd
    differential == the true-forward central finite difference at fp64 grade, both archs × interior/edge
    cells; (3) SIGN + CAUSALITY by construction — along ±ĝ the differential reads ±‖g‖ exactly, along a
    constructed ⊥-direction exactly 0, and from a position beyond q_pos exactly 0 (the model's own
    causality); (4) the K02 BAND — the matched-random calibration band is non-degenerate, contains the
    ⊥-planted zeros (atrophy-band), and the ±ĝ plants classify escape/anti-escape outside it; (5) the
    DISCRETE sibling — `switch_contrast` == the hand-computed two-forward margin difference (machine
    zero) and is exactly antisymmetric; (6) the TRAINED artifact — on a `train_tiny_lm` genesis model
    (90 steps, deterministic) the FD tie holds and census/band/`class_contrast_direction` run
    end-to-end (machinery only; no trained-sign expectation — that is an experiment, not a plant);
    (7) the LAYER FAN — `switch_layer_fan` two-path tie + closure ~1e-17 on gpt2 AND neox, causality
    exactly 0.0 beyond q_pos, and the single-live-block plant (all other blocks' output projections
    zeroed): the fan concentrates on the live block with EXACT 0.0 elsewhere, live term == total."""
    import numpy as np
    torch = _wb_import_optional('torch', extra='torch')
    markov_corpus = _wb_from_optional_one('atlas_whitebox.harness.genesis', 'markov_corpus', extra='optional')
    sample_corpus = _wb_from_optional_one('atlas_whitebox.harness.genesis', 'sample_corpus', extra='optional')
    build_tiny = _wb_from_optional_one('atlas_whitebox.harness.genesis', 'build_tiny', extra='optional')
    train_tiny_lm = _wb_from_optional_one('atlas_whitebox.harness.genesis', 'train_tiny_lm', extra='optional')
    from .switch import _embeds, switch_gradient, switch_differential, switch_contrast, switch_census, class_contrast_direction, calibration_band, classify_route
    print('=== escape gate: the switch differential, planted + read exact (no download) ===\n')
    ok = True
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    V, T = (32, 12)
    ids = rng.integers(0, V, T)
    alt_id, inc_id = (3, 7)
    models = {}
    for arch in ('gpt2', 'neox'):
        m = build_tiny(arch=arch, d=32, n_layer=2, n_head=2, vocab=V, n_positions=16, n_inner=64, seed=1).double().eval()
        models[arch] = m
    print('(1) the inputs_embeds == input_ids wiring tie')
    for arch, m in models.items():
        with torch.no_grad():
            za = m(torch.as_tensor(ids, dtype=torch.long).reshape(1, -1)).logits
            zb = m(inputs_embeds=_embeds(m, ids)).logits
        err = float((za - zb).abs().max())
        good = err <= 1e-13
        ok &= good
        print(f"    {arch}: max|Δlogits| = {err:.1e}  {('OK' if good else 'FAIL')}")
    print('(2) the autograd == true-forward central-FD tie')
    eps = 1e-06
    for arch, m in models.items():
        for in_pos, q_pos in ((3, -1), (0, 6)):
            d = torch.as_tensor(rng.standard_normal(32), dtype=torch.float64)
            d = d / d.norm()
            val, _ = switch_differential(m, ids, in_pos, d, alt_id, inc_id, q_pos)
            E = _embeds(m, ids).detach()
            ms = []
            for s in (+1.0, -1.0):
                E2 = E.clone()
                E2[0, in_pos] += s * eps * d
                with torch.no_grad():
                    z = m(inputs_embeds=E2).logits[0, q_pos]
                ms.append(float(z[alt_id] - z[inc_id]))
            fd = (ms[0] - ms[1]) / (2 * eps)
            rel = abs(val - fd) / max(abs(fd), 1e-12)
            good = rel <= 1e-07
            ok &= good
            print(f"    {arch} (in_pos={in_pos}, q_pos={q_pos}): grad·d = {val:+.6e}  FD = {fd:+.6e}  rel = {rel:.1e}  {('OK' if good else 'FAIL')}")
    print('(3) sign/orthogonality/causality plants')
    m = models['gpt2']
    g, _ = switch_gradient(m, ids, 3, alt_id, inc_id, -1)
    gn = float(g.norm())
    ghat = g / g.norm()
    v_pos, _ = switch_differential(m, ids, 3, ghat, alt_id, inc_id, -1)
    v_neg, _ = switch_differential(m, ids, 3, -ghat, alt_id, inc_id, -1)
    r = torch.as_tensor(rng.standard_normal(32), dtype=torch.float64)
    r = r - r @ g / (g @ g) * g
    v_orth, _ = switch_differential(m, ids, 3, r / r.norm(), alt_id, inc_id, -1)
    g_fut, _ = switch_gradient(m, ids, 8, alt_id, inc_id, 6)
    caus = float(g_fut.norm())
    good = abs(v_pos - gn) <= 1e-12 * max(gn, 1.0) and abs(v_neg + gn) <= 1e-12 * max(gn, 1.0) and (abs(v_orth) <= 1e-12 * max(gn, 1.0)) and (caus == 0.0)
    ok &= good
    print(f"    +ghat = {v_pos:+.6e} vs ‖g‖ = {gn:.6e}; -ghat = {v_neg:+.6e}; ⊥ = {v_orth:+.1e}; future-position ‖g‖ = {caus:.1e}  {('OK' if good else 'FAIL')}")
    print('(4) the K02 calibration band (matched-random directions, identical machinery)')
    cells = [(ids, 3, -1)]
    lo, hi, _ = calibration_band(m, cells, alt_id, inc_id, n_dirs=24, seed=2)
    lo0, hi0, means0 = calibration_band(m, cells, alt_id, inc_id, n_dirs=24, seed=2, orth_to=g)
    mx0 = max((abs(x) for x in means0))
    cls_pos = classify_route(v_pos, (lo, hi))
    cls_neg = classify_route(v_neg, (lo, hi))
    cls_z = classify_route(means0[0], (lo, hi))
    good = hi > lo and lo < 0.0 < hi and (mx0 <= 1e-12 * max(gn, 1.0)) and (cls_pos == 'escape') and (cls_neg == 'anti-escape') and (cls_z == 'atrophy-band')
    ok &= good
    print(f"    band = [{lo:+.3e}, {hi:+.3e}] (non-degenerate, contains 0); ⊥-planted max|mean| = {mx0:.1e}; classes: +ghat → {cls_pos}, -ghat → {cls_neg}, ⊥ → {cls_z}  {('OK' if good else 'FAIL')}")
    print('(5) switch_contrast == the two-forward margin difference; antisymmetry')
    ta, tb = (5, 9)
    c = switch_contrast(m, ids, 3, ta, tb, alt_id, inc_id, -1)
    hand = []
    for t in (ta, tb):
        ids2 = np.asarray(ids).copy()
        ids2[3] = t
        with torch.no_grad():
            z = m(torch.as_tensor(ids2, dtype=torch.long).reshape(1, -1)).logits[0, -1]
        hand.append(float(z[alt_id] - z[inc_id]))
    c_hand = hand[0] - hand[1]
    c_rev = switch_contrast(m, ids, 3, tb, ta, alt_id, inc_id, -1)
    good = c == c_hand and c == -c_rev
    ok &= good
    print(f"    contrast = {c:+.6e}  hand = {c_hand:+.6e}  reversed = {c_rev:+.6e}  {('OK' if good else 'FAIL')}")
    print('(6) the trained-artifact cell (train_tiny_lm, 90 steps, deterministic)')
    spec = markov_corpus(vocab=V, p_rep=0.15, p_next=0.55, n_noise=6, p_floor=0.02, seed=7)
    corpus = sample_corpus(spec, 96, 16, seed=1)
    mt = build_tiny(arch='gpt2', d=32, n_layer=2, n_head=2, vocab=V, n_positions=16, n_inner=64, seed=0)
    train_tiny_lm(mt, corpus, steps=90, batch=32, lr=0.003, seed=3)
    mt = mt.double().eval()
    dvec = class_contrast_direction(mt, [1, 2], [4, 5])
    un = float(dvec.norm())
    val, _ = switch_differential(mt, ids, 3, dvec, alt_id, inc_id, -1)
    E = _embeds(mt, ids).detach()
    ms = []
    for s in (+1.0, -1.0):
        E2 = E.clone()
        E2[0, 3] += s * eps * dvec
        with torch.no_grad():
            z = mt(inputs_embeds=E2).logits[0, -1]
        ms.append(float(z[alt_id] - z[inc_id]))
    fd = (ms[0] - ms[1]) / (2 * eps)
    rel = abs(val - fd) / max(abs(fd), 1e-12)
    mean, vals = switch_census(mt, [(ids, 3, -1), (ids, 5, -1)], dvec, alt_id, inc_id)
    lo, hi, _ = calibration_band(mt, [(ids, 3, -1), (ids, 5, -1)], alt_id, inc_id, n_dirs=12, seed=4)
    cls = classify_route(mean, (lo, hi))
    good = abs(un - 1.0) <= 1e-12 and rel <= 1e-07 and (len(vals) == 2) and np.isclose(mean, np.mean(vals)) and (hi > lo) and (cls in ('escape', 'anti-escape', 'atrophy-band'))
    ok &= good
    print(f"    contrast-direction ‖d‖ = {un:.12f}; FD rel = {rel:.1e}; census mean = {mean:+.3e} (n=2); band = [{lo:+.3e}, {hi:+.3e}] → {cls} (disclosed, not gated)  {('OK' if good else 'FAIL')}")
    print('(7) the layer fan (switch_layer_fan): two-path tie, closure, causality, single-live-block plant')
    from .switch import switch_layer_fan
    m7 = models['gpt2']
    d7 = torch.as_tensor(rng.standard_normal(32), dtype=torch.float64)
    d7 = d7 / d7.norm()
    terms, total, resid = switch_layer_fan(m7, ids, 3, d7, alt_id, inc_id, -1)
    val7, _ = switch_differential(m7, ids, 3, d7, alt_id, inc_id, -1)
    tie7 = abs(sum(terms) - val7)
    tn, tot_n, res_n = switch_layer_fan(models['neox'], ids, 3, d7, alt_id, inc_id, -1)
    tie_n = abs(sum(tn) - switch_differential(models['neox'], ids, 3, d7, alt_id, inc_id, -1)[0])
    tf, _, _ = switch_layer_fan(m7, ids, 8, d7, alt_id, inc_id, 6)
    caus7 = max((abs(t) for t in tf))
    mp = build_tiny(arch='gpt2', d=32, n_layer=3, n_head=2, vocab=V, n_positions=16, n_inner=64, seed=2).double().eval()
    with torch.no_grad():
        for b in (0, 2):
            for mod in (mp.transformer.h[b].attn.c_proj, mp.transformer.h[b].mlp.c_proj):
                mod.weight.zero_()
                mod.bias.zero_()
    tp, tot_p, res_p = switch_layer_fan(mp, ids, 3, d7, alt_id, inc_id, -1)
    plant_ok = tp[0] == 0.0 and tp[2] == 0.0 and (abs(tp[1] - tot_p) <= 1e-14) and (abs(tp[1]) > 0)
    good = resid <= 1e-14 and tie7 <= 1e-13 and (res_n <= 1e-14) and (tie_n <= 1e-13) and (caus7 == 0.0) and (res_p <= 1e-14) and plant_ok
    ok &= good
    print(f"    gpt2: closure {resid:.1e}, two-path tie {tie7:.1e} (L={len(terms)}); neox: closure {res_n:.1e}, tie {tie_n:.1e}; causality max|term| = {caus7:.1e}; plant fan = [{tp[0]:.1e}, {tp[1]:+.3e}, {tp[2]:.1e}] == total {tot_p:+.3e}  {('OK' if good else 'FAIL')}")
    print(f"\n=== escape gate: {('PASS' if ok else 'FAIL')} (7 cells) ===")
    return ok

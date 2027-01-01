"""score_fan/ — the head's-wall drawer (the C32 score-fan flagship; atom-swarm lift).

The reusable readers promoted from the atom-swarm breadboard run (session 12; `ATLAS-SCRATCHPAD/canon-parallels/
swarm/`, agent-manufactured + machine-zero-gated + adversarially re-verified). CONNECTIONS C32 — "the score fan
is the head's wall": the head atom has no per-head controller identity, but ONE LEVEL UP the score ORDER is the
gate, and it is already an exact fan (A31 `query_score_account`). This drawer promotes that into a standing
coordinate. NATIVE reads (recompute from the weights via the A31 fan; no hook — docs/ATLAS_TOOLS.md).

  - pattern_margin — the (top-key, runner-up) SCORE MARGIN: a head's signed distance to its gate (the head-grain
                     analog of a neuron's pre-activation u), read off the A31 fan; its per-component MARGIN FAN
                     feeds `deciding_set` to locate the minimal query-writer set that decides the pattern.
  - escape_time    — the same coordinate OVER TIME (C32 form 3, atom-swarm run 2): `pattern_margin` as a first
                     zero-crossing over steps-into-lock; if the margin is monotone in the step count, the strike
                     time is arithmetic (the fix for 062's deterministic-but-unpredicted timing).

The RoPE Q-side (`rope_qside`, atom-swarm lift) is now IN: `query_score_account` (A31) is backend-parametric
across the WHOLE RoPE family — `NEOX.attn_qk_path` returns the per-position rotary tables and the reader applies
the linear rotation to keys + query components, so `pattern_margin` reads the head's wall on neox too (the gpt2
fan stays byte-identical). `LLAMA.attn_qk_path` carries the same fan to llama — RoPE + GQA (the Q-head→KV-group
map h//rep) + RMSNorm (the γ/rms fold, no centering, no β) at once. Gate: `--score-fan-check` (`check_score_fan`)
re-plants the breadboard ground truth and reads pattern_margin exact (plant → read → residual-0), the same
discipline as `--dynamics-check`.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from .pattern_margin import pattern_margin
from .escape_time import escape_time, rope_fourier_amplitude_bound, certify_oscillating_escape_bracket, decompose_periodic_drift_bracket
__all__ = ['pattern_margin', 'escape_time', 'rope_fourier_amplitude_bound', 'certify_oscillating_escape_bracket', 'decompose_periodic_drift_bracket', 'check_score_fan']

def check_score_fan():
    """The score_fan/ drawer establishment-tie — the head's-wall coordinate `pattern_margin`, re-planted on frozen
    tiny GPT-2s and read exact (the atom-swarm `pattern-margin` breadboard as the answer key). Nine headlines, each
    a plant→read→residual-0 (no download): (1) the CLOSED-FORM margin — recon==model + the A31 fan closes
    (err_sum/err_pat/err_margin) + pattern_margin == the planted closed-form margin; (2) the per-component MARGIN
    FAN == the planted closed form g·[b_embed,b_ab,b_mlp]; (3) `deciding_set` on the margin fan recovers the minimal
    deciding SET {embed, ab0} (k*=2, mult=1, the negative mlp0 excluded) == brute-force enumeration; (4) the WALL —
    a rank-2 head with two keys tied on the read axis reads margin 0, the two keys share the softmax mass
    (undecided); (5) the FLIP — a query perturbation δ·n flips the pattern and sign(pattern_margin) predicts the
    winning key for BOTH signs; (6) the BLIND axis (δ along an un-read axis) and the BROKEN plant (no discriminating
    content) never flip — the coordinate is specific; (7) the RoPE Q-side (`rope_qside`) — on a tiny neox net the
    A31 fan through `query_score_account` closes machine-zero over every (L,h,q) DESPITE the per-position rotary
    rotation, and the un-rotated fan does not (RoPE load-bearing); (8) the LLAMA Q-side (RoPE + GQA + RMSNorm at
    once) — on tiny llama nets (non-GQA AND GQA, n_kv_heads < n_heads) the A31 fan closes machine-zero over every
    (L,h,q) through the full rotary rotation + the GQA head→group map + the RMSNorm fold; the accessor's GQA-expanded
    Wk == the HAND-INDEXED kv group (g = h // rep) EXACTLY; causality holds (the causal pattern is 0 beyond q); the
    un-rotated control fails (RoPE load-bearing); (9) the ESCAPE-TIME coordinate (`escape_time`,
    C32 over time) — on a positional-ramp net `pattern_margin(step)` is a closed-form affine drift (σ_q exactly
    constant), and the reader's first-crossing == the realized pattern-flip step == the closed-form step (the
    strike is arithmetic); a flat or blind series returns None (no false crossing)."""
    import numpy as np
    torch = _wb_import_optional('torch', extra='torch')
    from ..backends.gpt2 import GPT2
    from ..calculus.corner import deciding_set
    from ._breadboard import build_main, build_null, build_rope_net, a_of, brute_deciding_set, D, NH, BG, EPS, MG, B_EMB, BETA_AB, BETA_MLP, IDS, Q_POS, B_TOTAL
    be = GPT2
    print("=== score_fan gate: the head's-wall coordinate pattern_margin, planted + read exact (no download) ===\n")
    ok = True

    def _model_logits(model, ids):
        torch = _wb_import_optional('torch', extra='torch')
        with torch.no_grad():
            return model(torch.tensor([ids])).logits[0].double().numpy()
    model, m, bg_dir = build_main()
    g0 = float(np.abs(_model_logits(model, IDS) - np.asarray(be.recon(model, IDS)[0], np.float64)).max())
    info = pattern_margin(model, IDS, Q_POS, layer=1, head=0, backend=be)
    g1 = max(info['err_sum'], info['err_pat'], info['err_margin'])
    top, runner = (info['top'], info['runner'])
    scale = 1.0 / np.sqrt(D // NH)
    m_closed = scale * MG * MG * a_of(B_TOTAL[Q_POS]) * (a_of(B_TOTAL[top]) - a_of(B_TOTAL[runner]))
    g2 = float(abs(info['margin'] - m_closed))
    a1 = g0 < 1e-09 and g1 < 1e-09 and (g2 < 1e-09)
    ok = ok and a1
    print(f"  (1) closed-form margin: recon {g0:.0e} ; fan(err_sum {info['err_sum']:.0e}/err_pat {info['err_pat']:.0e}/err_margin {info['err_margin']:.0e}) ; margin {info['margin']:.4f}==closed {g2:.0e}   {('OK' if a1 else 'FAIL')}")
    sig_q = np.sqrt((BG * BG + B_TOTAL[Q_POS] ** 2) / D + EPS)
    g = scale * MG * MG * (a_of(B_TOTAL[top]) - a_of(B_TOTAL[runner])) / sig_q
    fan_closed = {'embed': g * B_EMB[Q_POS], ('ab', 0): g * BETA_AB, ('mlp', 0): g * BETA_MLP}
    g3 = max((abs(info['fan'][c] - fan_closed[c]) for c in fan_closed))
    a2 = g3 < 1e-09
    ok = ok and a2
    print(f"  (2) margin fan == closed form (g={g:.4f}): embed {info['fan']['embed']:+.3f} ab0 {info['fan']['ab', 0]:+.3f} mlp0 {info['fan']['mlp', 0]:+.3f} ; max|Δ| {g3:.0e}   {('OK' if a2 else 'FAIL')}")
    names = {'embed': 'embed', ('ab', 0): 'ab0', ('mlp', 0): 'mlp0', ('h', 0, 0): 'h00', ('h', 0, 1): 'h01'}
    comps = list(info['fan'].keys())
    labels = [names.get(c, str(c)) for c in comps]
    contribs = [info['fan'][c] for c in comps]
    out = deciding_set(contribs, info['margin'], names=labels)
    bk, bmult, _ = brute_deciding_set(contribs, info['margin'])
    members = set(out['members'])
    a3 = out['k_star'] == 2 and members == {'embed', 'ab0'} and (out['multiplicity'] == 1) and ('mlp0' not in members) and (out['k_star'] == bk) and (out['multiplicity'] == bmult)
    ok = ok and a3
    print(f"  (3) deciding_set: k*={out['k_star']} members={sorted(members)} mult={out['multiplicity']} (mlp0 excluded {'mlp0' not in members}) == brute(k*={bk},mult={bmult})   {('OK' if a3 else 'FAIL')}")
    NQ, ids_n, dp = (2, [0, 1, 2], 0.05)

    def probe(delta, along='n', eta=2.0):
        mdl, *_ = build_null(delta, along=along, eta=eta)
        g0n = float(np.abs(_model_logits(mdl, ids_n) - np.asarray(be.recon(mdl, ids_n)[0], np.float64)).max())
        inf = pattern_margin(mdl, ids_n, NQ, layer=0, head=0, keys=(0, 1), backend=be)
        pat = np.asarray(be.recon(mdl, ids_n)[3][0]['pat'][0], np.float64)[NQ]
        winner = 0 if pat[0] > pat[1] else 1
        return (inf['margin'], winner, pat, g0n)
    mw, _ww, patw, g0w = probe(0.0, 'n')
    a4 = g0w < 1e-09 and abs(mw) < 1e-09 and (abs(patw[0] - patw[1]) < 1e-09)
    ok = ok and a4
    print(f"  (4) the wall: recon {g0w:.0e} ; margin(k0-k1) {mw:+.0e} ; pat {patw[0]:.4f}/{patw[1]:.4f} tied {abs(patw[0] - patw[1]) < 1e-09}   {('OK' if a4 else 'FAIL')}")
    predicts = True
    signs = []
    for dl in (+dp, -dp):
        mm, wn, _pat, _ = probe(dl, 'n')
        predicts = predicts and (0 if mm > 0 else 1) == wn and (np.sign(mm) == np.sign(dl))
        signs.append(f'δ{dl:+.2f}→margin{mm:+.3f}/key{wn}')
    a5 = predicts
    ok = ok and a5
    print(f"  (5) the flip: sign(pattern_margin) predicts the winner both signs — {' , '.join(signs)}   {('OK' if a5 else 'FAIL')}")
    mc, _wc, patc, _ = probe(+dp, 'bg')
    mb, _wb, patb, _ = probe(+dp, 'n', eta=0.0)
    a6 = abs(mc) < 1e-09 and abs(patc[0] - patc[1]) < 1e-09 and (abs(mb) < 1e-09) and (abs(patb[0] - patb[1]) < 1e-09)
    ok = ok and a6
    print(f"  (6) controls: blind-axis margin {mc:+.0e} (no flip {abs(patc[0] - patc[1]) < 1e-09}) ; broken-plant margin {mb:+.0e} (no flip {abs(patb[0] - patb[1]) < 1e-09})   {('OK' if a6 else 'FAIL')}")
    from ..backends.neox import NEOX
    from ..readers import query_score_account
    from ..atoms import ln_forward
    mr = build_rope_net(rotary_pct=1.0, seed=1)
    ids_r = [3, 7, 2, 5, 1, 6]
    with torch.no_grad():
        mrl = mr(torch.tensor([ids_r])).logits[0].double().numpy()
    ror = NEOX.recon(mr, ids_r)
    g_recon_r = float(np.abs(mrl - np.asarray(ror[0], np.float64)).max())
    worst_sum = worst_pat = 0.0
    for L in range(2):
        for h in range(2):
            for qq in range(1, len(ids_r)):
                _a, _c, _s, es, ep = query_score_account(mr, ids_r, qq, L, h, backend=NEOX, recon_out=ror)
                worst_sum = max(worst_sum, es)
                worst_pat = max(worst_pat, ep)
    g, bb, ep_, Wq, bq, Wk, bk, sc, cos, sin, rot = NEOX.attn_qk_path(mr, 1, len(ids_r))
    xr = np.asarray(ror[3][1]['resid_in'], np.float64)
    qr = len(ids_r) - 1
    Kraw = (ln_forward(xr, g, bb, ep_) @ Wk[:, 0, :] + bk[0])[:qr + 1]
    raw = sc * ((ln_forward(xr[qr][None], g, bb, ep_)[0] @ Wq[:, 0, :] + bq[0]) @ Kraw.T)
    e0 = np.exp(raw - raw.max())
    ctrl = float(np.abs(e0 / e0.sum() - np.asarray(ror[3][1]['pat'][0], np.float64)[qr, :qr + 1]).max())
    a7 = g_recon_r < 1e-09 and worst_sum < 1e-09 and (worst_pat < 1e-09) and (ctrl > 1e-06)
    ok = ok and a7
    print(f"  (7) RoPE Q-side (neox): recon {g_recon_r:.0e} ; A31 fan Σ==scores {worst_sum:.0e}/softmax==pat {worst_pat:.0e} (all L×h×q) ; un-rotated control |Δpat| {ctrl:.1e}≫0   {('OK' if a7 else 'FAIL')}")
    from ..backends.llama import LLAMA, rms_forward, npd
    from ._breadboard import build_llama_net
    ids_l = [3, 7, 2, 5, 1, 6]
    qr = len(ids_l) - 1
    worst_sum_l = worst_pat_l = worst_map = 0.0
    recon_floor = worst_caus = 0.0
    ctrl_l_min = 1e+30
    for nh, nkv in ((2, 2), (4, 2), (4, 1)):
        ml = build_llama_net(num_heads=nh, num_kv_heads=nkv, n_layer=2, seed=1)
        with torch.no_grad():
            lgt = ml(torch.tensor([ids_l])).logits[0].double().numpy()
        rol = LLAMA.recon(ml, ids_l)
        recon_floor = max(recon_floor, float(np.abs(lgt - np.asarray(rol[0], np.float64)).max()))
        for L in range(2):
            for h in range(nh):
                for qq in range(1, len(ids_l)):
                    _a, _c, sc_l, es, ep = query_score_account(ml, ids_l, qq, L, h, backend=LLAMA, recon_out=rol)
                    worst_sum_l = max(worst_sum_l, es)
                    worst_pat_l = max(worst_pat_l, ep)
                    if sc_l.shape[0] != qq + 1:
                        worst_caus = 1.0
        pat_L1 = np.asarray(rol[3][1]['pat'][0], np.float64)
        worst_caus = max(worst_caus, float(np.abs(pat_L1[2, 3:]).max()))
        rep = nh // nkv
        g_l, beta_l, ep_l, Wq_l, bq_l, Wk_l, bk_l, sc_scale, cos_l, sin_l, rot_l, center_l = LLAMA.attn_qk_path(ml, 1, len(ids_l))
        HD = Wk_l.shape[2]
        k_hand = npd(ml.model.layers[1].self_attn.k_proj.weight).T.reshape(-1, nkv, HD)
        for h in range(nh):
            worst_map = max(worst_map, float(np.abs(np.asarray(Wk_l)[:, h] - k_hand[:, h // rep]).max()))
        xr_l = np.asarray(rol[3][1]['resid_in'], np.float64)
        Kraw_l = (rms_forward(xr_l, g_l, ep_l) @ np.asarray(Wk_l)[:, 0, :])[:qr + 1]
        raw_l = sc_scale * (rms_forward(xr_l[qr][None], g_l, ep_l)[0] @ np.asarray(Wq_l)[:, 0, :] @ Kraw_l.T)
        e0_l = np.exp(raw_l - raw_l.max())
        ctrl_l_min = min(ctrl_l_min, float(np.abs(e0_l / e0_l.sum() - pat_L1[qr, :qr + 1]).max()))
    a8 = recon_floor < 1e-06 and worst_sum_l < 1e-09 and (worst_pat_l < 1e-09) and (worst_map == 0.0) and (worst_caus == 0.0) and (ctrl_l_min > 1e-06)
    ok = ok and a8
    print(f"  (8) llama Q-side (RoPE+GQA+RMSNorm): recon {recon_floor:.0e} (fp32 floor) ; A31 Σ==scores {worst_sum_l:.0e}/softmax==pat {worst_pat_l:.0e} (non-GQA+GQA, all L×h×q) ; GQA Wk==hand kv-group(h//rep) {worst_map:.0e} ; causal-beyond-q {worst_caus:.0e} ; un-rotated control |Δpat| {ctrl_l_min:.1e}≫0   {('OK' if a8 else 'FAIL')}")
    from .escape_time import escape_time
    from ._breadboard import build_escape, et_closed_form_margin, et_sigma_query, et_predicted_escape_step, ET_IDS0, ET_K0_POS, ET_K1_POS, ET_N_STEPS, ET_RAMP, ET_BASE, ET_BASE_FLAT
    mE, _ = build_escape(ET_RAMP, ET_BASE, disc='r')
    resE = escape_time(mE, ET_IDS0, layer=0, head=0, keys=(ET_K0_POS, ET_K1_POS), n_steps=ET_N_STEPS)
    g0e = 0.0
    sig_spread = 0.0
    for seq in resE['seqs']:
        g0e = max(g0e, float(np.abs(_model_logits(mE, seq) - np.asarray(be.recon(mE, seq)[0], np.float64)).max()))
        xq = np.asarray(be.recon(mE, seq)[3][0]['resid_in'], np.float64)[len(seq) - 1]
        sig_spread = max(sig_spread, abs(np.sqrt(((xq - xq.mean()) ** 2).mean() + EPS) - et_sigma_query()))
    g2e = float(np.abs(resE['margins'] - np.array([et_closed_form_margin(s) for s in range(ET_N_STEPS)])).max())
    realized_flip = next((i for i in range(len(resE['pat_argmax'])) if resE['pat_argmax'][i] != resE['pat_argmax'][0]), None)
    predicted = et_predicted_escape_step()
    g3e = resE['escape_time'] is not None and resE['escape_time'] == realized_flip == predicted and resE['monotone']
    rF = escape_time(build_escape(0.0, ET_BASE_FLAT, disc='r')[0], ET_IDS0, 0, 0, (ET_K0_POS, ET_K1_POS), ET_N_STEPS)
    rB = escape_time(build_escape(ET_RAMP, ET_BASE, disc='s')[0], ET_IDS0, 0, 0, (ET_K0_POS, ET_K1_POS), ET_N_STEPS)
    flat_ok = rF['escape_time'] is None and (not rF['monotone']) and (abs(rF['margins'][0]) > 1e-09) and (float(np.abs(rF['margins'] - rF['margins'][0]).max()) < 1e-09)
    blind_ok = rB['escape_time'] is None and abs(rB['margins'][0]) > 1e-09 and (float(np.abs(rB['margins'] - rB['margins'][0]).max()) < 1e-09) and all((a == rB['pat_argmax'][0] for a in rB['pat_argmax']))
    a8 = g0e < 1e-09 and resE['err_max'] < 1e-09 and (g2e < 1e-09) and (sig_spread < 1e-09) and g3e and flat_ok and blind_ok
    ok = ok and a8
    print(f"  (9) escape-time (C32 over time): recon {g0e:.0e} ; fan {resE['err_max']:.0e} ; margin==affine drift {g2e:.0e} (σ_q const {sig_spread:.0e}) ; escape_time={resE['escape_time']}==flip=={predicted} ; flat/blind→None {flat_ok and blind_ok}   {('OK' if a8 else 'FAIL')}")
    omegas = np.array([0.7, 1.3, 2.1, 2.9], dtype=np.float64)
    A_amp = np.array([0.35, -0.25, 0.2, 0.15], dtype=np.float64)
    B_amp = np.array([0.2, 0.3, -0.15, 0.1], dtype=np.float64)
    M_rope = rope_fourier_amplitude_bound(A_amp, B_amp)
    a_r, b_r = (4.2, 0.22)
    ks = np.arange(40, dtype=np.float64)
    osc_rope = np.sum(A_amp[:, None] * np.cos(omegas[:, None] * ks[None, :]) + B_amp[:, None] * np.sin(omegas[:, None] * ks[None, :]), axis=0)
    m_rope = a_r - b_r * ks + osc_rope
    br_rope = certify_oscillating_escape_bracket(m_rope, a=a_r, b=b_r, amp_bound=M_rope)
    ok_10a = br_rope['certified'] and (not br_rope['monotone']) and br_rope['crossing_in_window'] and br_rope['safe_zone_verified'] and br_rope['permanent_lockout_verified'] and (br_rope['obs_max_osc'] <= M_rope + 1e-12)
    phase4 = np.array([0.9, -0.7, 0.6, -0.8], dtype=np.float64)
    a_p, b_p = (3.5, 0.25)
    m_per = a_p - b_p * ks + phase4[ks.astype(int) % 4]
    br_per = decompose_periodic_drift_bracket(m_per, period=4)
    ok_10b = br_per['certified'] and (not br_per['monotone']) and br_per['crossing_in_window'] and (abs(br_per['drift'] - b_p) < 1e-12) and (abs(br_per['a'] - a_p) < 1e-12) and (br_per['drift_spread'] < 1e-12)
    br_null_drift = decompose_periodic_drift_bracket(2.0 + phase4[ks.astype(int) % 4], period=4)
    ok_10c = not br_null_drift['certified'] and br_null_drift['status'] == 'NO_SECULAR_DRIFT'
    br_null_env = certify_oscillating_escape_bracket(m_rope, a=a_r, b=b_r, amp_bound=0.1 * M_rope)
    ok_10d = not br_null_env['certified'] and br_null_env['status'] == 'ENVELOPE_VIOLATED'
    a10 = ok_10a and ok_10b and ok_10c and ok_10d
    ok = ok and a10
    print(f"  (10) oscillating escape bracket (RoPE+drift): 4-plane non-monotone window=[{br_rope['window_start']},{br_rope['lockout_min_step']}] cross={br_rope['first_crossing']} M_rope={M_rope:.3f} ; period-4 drift_err={abs(br_per['drift'] - b_p):.0e} cross={br_per['first_crossing']} ; nulls(b=0/bad-M)={ok_10c and ok_10d}   {('OK' if a10 else 'FAIL')}")
    print(f"\n  -> score_fan gate: {('PASS' if ok else 'FAIL')}")
    return ok

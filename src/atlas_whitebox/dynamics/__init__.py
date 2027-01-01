"""dynamics/ — the collapse-dynamics + σ/capture drawer (canon-parallels lift).

The reusable readers promoted from the canon-parallels sibling campaign (`ATLAS-SCRATCHPAD/canon-parallels/`;
CONNECTIONS C26/C27/C9/C30/C31), so the sibling workspace becomes a deletable archive and the capability lives here
as clean, gated library code (the atlas-whitebox mandate). Four modules, all NATIVE reads (recompute from the weights;
no hook):

  - sigma      — the self-feed composition sign σ (C26): `self_gain`, `state_dependent_sigma`, `selffeed_heads`,
                 `copy_source_fraction`, and the hidden-cycle detector `cycle_gain` (σ-composition around a loop).
  - vpartition — the input-grounded V-partition / hallucination reader (C31): `presence_reference`, `v_partition`.
  - collapse   — collapse-as-limit-cycle (C30): the "letter"/chart (`letter_bits`/`letter_hash`/`hamming`/
                 `chart_churn`), P7 compression (`same_phase_cos`), the T de-collapse curve (`decollapse_pT`/
                 `half_escape_T`).
  - recurrence — `state_recurrence`, the exact lag-similarity chart of residual states and per-step deltas from one
                 from-weights reconstruction. Byte-identical finite nonzero rows close at cosine 1 without a
                 tolerance; the deterministic p=3/p=5 plant, aperiodic null, and near-equal nonmerge are gated.
                 This is a declared recurrence read, not a general stability or natural-state theorem.

Gate: `--dynamics-check` (`check_dynamics`) re-plants the exp26/28/29/30 breadboard ground truth and reads each
exact (plant → read → residual-0), the same model as `--construct-check`.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from .sigma import self_gain, state_dependent_sigma, selffeed_heads, copy_source_fraction, cycle_gain, logit_of
from .vpartition import presence_reference, v_partition
from .collapse import letter_bits, letter_hash, hamming, chart_churn, same_phase_cos, decollapse_pT, half_escape_T
from .recurrence import state_recurrence
__all__ = ['self_gain', 'state_dependent_sigma', 'selffeed_heads', 'copy_source_fraction', 'cycle_gain', 'logit_of', 'presence_reference', 'v_partition', 'letter_bits', 'letter_hash', 'hamming', 'chart_churn', 'same_phase_cos', 'decollapse_pT', 'half_escape_T', 'state_recurrence', 'check_dynamics']

def _period_of(seq, tail=12):
    """The period of a sequence's tail (the last `tail` tokens repeat with period p), or None."""
    for p in range(1, len(seq) // 2 + 1):
        if all((seq[i] == seq[i - p] for i in range(len(seq) - tail, len(seq)))):
            return p
    return None

def check_dynamics():
    """The dynamics/ drawer establishment-tie — the σ/capture frame + the V-partition reader + the collapse readers,
    re-planted on frozen tiny GPT-2s and read exact (canon-parallels exp01/26/28/29/30 + swarm run-2 as the answer
    key). Eight headlines, each a plant→read→residual-0 (no download): (1) the σ>0 capture atom (recon==model
    machine-zero; the σ-read recovers the plant — specificity + calibration + capture basin); (2) the σ<0 release
    (state-dependent σ crosses zero = the basin boundary); (3) the recomposable-key OSCILLATOR vs the membership
    one-shot (C27 by construction); (4) the hidden output-invisible 2-cycle (token-identical closed/broken, revealed
    only by the σ-composition cycle_gain, control exact); (5) the V-partition reader (causality + the diagonal tie to
    `injection_response` machine-zero); (6) the collapse letter/chart metric (planted period-2 vs random walk) +
    the P7 same-phase and T de-collapse primitives; (7) letter-transition ([046]): a settled loop REVISITS one letter
    (hamming 0), a k-wall break lands on a FRESH letter differing in EXACTLY k bits (closed-form crossings), a
    sub-threshold null crosses 0 walls; (8) budget-bound (C30 "β = Φ_C exactly"): the final-LN bias β cancels EXACTLY
    in the loop gain Γ = token_self_gain (A24) — β-free closed form, config-closed loop → Γ=0."""
    import numpy as np
    torch = _wb_import_optional('torch', extra='torch')
    GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
    GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
    from ..backends.gpt2 import GPT2
    greedy_rollout = _wb_from_optional_one('atlas_whitebox.harness.loop', 'greedy_rollout', extra='optional')
    token_self_gain = _wb_from_optional_one('atlas_whitebox.harness.loop', 'token_self_gain', extra='optional')
    from ..readers import injection_response
    from ._breadboard import capture_atom, count_suppressor, recency_oscillator, hidden_cycle, T, READOUT_GAIN, letter_transition_plant, lt_closed_pre, lt_coeffs, lt_sigma, LT_LOOP, LT_BREAK, LT_NULL, LT_TARGET, LT_A, LT_THETA, budget_bound_plant, bb_closed_gamma, BB_IDS, BB_VTOK, BB_WTOK, BB_D
    be = GPT2
    print('=== dynamics gate: the σ/capture frame + V-partition + collapse readers, planted + read exact (no download) ===\n')
    ok = True
    m = capture_atom()
    ids = [3, T, 7, 2]
    with torch.no_grad():
        mlog = m(torch.tensor([ids])).logits[0].double().numpy()
    g_recon = float(np.abs(mlog - np.asarray(be.recon(m, ids)[0], np.float64)).max())
    sT = self_gain(m, [3, 7, 2], T, be)
    sx = self_gain(m, [3, 7, 2], 9, be)
    capT = all((t == T for t in greedy_rollout(m, [T], 8, backend=be)[1:]))
    brng = np.random.default_rng(0)
    basin = sum((all((t == T for t in greedy_rollout(m, [int(brng.integers(16))], 6, backend=be)[1:])) for _ in range(12)))
    cal = [self_gain(capture_atom(vscale=vs), [3, 7, 2], T, be) for vs in (0.5, 1.0, 2.0)]
    cal_mono = cal[0] < cal[1] < cal[2]
    a1 = g_recon < 1e-09 and sT > 10.0 and (sT > 4 * abs(sx)) and capT and (basin <= 6) and cal_mono
    ok = ok and a1
    print(f"  (1) σ capture atom: recon {g_recon:.0e} ; σ(T){sT:+.2f}≫σ(x){sx:+.2f} ; capture {capT}/basin {basin}/12 ; σ∝vscale {['%.1f' % c for c in cal]}   {('OK' if a1 else 'FAIL')}")
    mr = count_suppressor(suppress=6.0)
    with torch.no_grad():
        rlog = mr(torch.tensor([[1, 2, 3, 6, T, T]])).logits[0].double().numpy()
    g_rel = float(np.abs(rlog - np.asarray(be.recon(mr, [1, 2, 3, 6, T, T])[0], np.float64)).max())
    sigs, flip = state_dependent_sigma(mr, [1, 2, 3, 6], T, be, nmax=8)
    a2 = g_rel < 1e-09 and sigs[0] > 0 and (flip is not None)
    ok = ok and a2
    print(f"  (2) σ<0 release: recon {g_rel:.0e} ; σ(T|0){sigs[0]:+.2f}>0 → sign-flip@n={flip} (basin boundary)   {('OK' if a2 else 'FAIL')}")

    def _relocks(roll):
        return sum((1 for i in range(1, len(roll)) if roll[i] == T and roll[i - 1] != T))
    osc_roll = greedy_rollout(recency_oscillator(ramp=4.0, suppress=8.0), [1, 2, T], 30, backend=be)[2:]
    osc_relock = _relocks(osc_roll)
    n_T = sum((t == T for t in osc_roll))
    oscillates = osc_relock >= 2 and 0 < n_T < len(osc_roll)
    mem_roll = greedy_rollout(count_suppressor(suppress=6.0), [1, 2, 3, 6, T], 12, backend=be)[4:]
    mem_oneshot = _relocks(mem_roll) == 0
    a3 = oscillates and mem_oneshot
    ok = ok and a3
    print(f"  (3) recomposable OSCILLATES (re-locks {osc_relock}, T-frac {n_T / len(osc_roll):.2f}) ; membership one-shot {mem_oneshot} (C27 by construction)   {('OK' if a3 else 'FAIL')}")
    hids = [3, 7, 2, 8, 4, 6]
    hpos = 1
    m_c, u, v = hidden_cycle(True)
    m_b, _, _ = hidden_cycle(False)
    roll_c = greedy_rollout(m_c, hids, 8, backend=be)[len(hids):]
    roll_b = greedy_rollout(m_b, hids, 8, backend=be)[len(hids):]
    _su_c, _sv_c, prod_c = cycle_gain(m_c, hids, u, v, hpos, be)
    _su_b, sv_b, prod_b = cycle_gain(m_b, hids, u, v, hpos, be)
    a4 = roll_c == roll_b and prod_c > 0.2 and (abs(prod_b) < 0.01) and (abs(sv_b) < 1e-06)
    ok = ok and a4
    print(f"  (4) hidden 2-cycle: tokens closed==broken {roll_c == roll_b} ; cycle_gain closed {prod_c:+.2f} vs broken {prod_b:+.2e} (σ_vu control {sv_b:.0e})   {('OK' if a4 else 'FAIL')}")
    cfg = GPT2Config(vocab_size=32, n_positions=16, n_embd=32, n_layer=2, n_head=2, n_inner=64, tie_word_embeddings=False, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    vm = GPT2LMHeadModel(cfg).double().eval()
    vids = [5, 9, 2, 14, 7, 3, 11, 8]
    vpos = 3
    rng = np.random.default_rng(1)
    dd = rng.standard_normal(32)
    dd /= np.linalg.norm(dd)
    P, Vv = presence_reference(vm, vids, dd, vpos, be)
    caus = float(np.max(np.abs(np.concatenate([P[:vpos], Vv[:vpos]])))) if vpos > 0 else 0.0
    tie = abs(float(P[vpos]) - float(injection_response(vm, vids, dd, vpos, read_dd=dd, backend=be)[vpos]))
    part = v_partition(vm, vids, dd, vpos, [(0, 0), (1, 1)], be, kernel=3)
    a5 = caus < 1e-09 and tie < 1e-06 and np.isfinite(part['mean_H'])
    ok = ok and a5
    print(f"  (5) V-partition: causality max|P,V|(t<pos) {caus:.0e} ; diagonal tie |P(pos)−injection_response| {tie:.0e} ; v_partition cell={part['cell']}   {('OK' if a5 else 'FAIL')}")
    N = 4096
    A = rng.random(N) > 0.5
    B = rng.random(N) > 0.5
    periodic = [A, B] * 10
    ch_p = chart_churn(periodic)
    distinct_p = len(set((letter_hash(b) for b in periodic))) / len(periodic)
    revisit_p = np.mean([hamming(periodic[t], periodic[t - 1]) == 0 for t in range(1, len(periodic))])
    walk = [A.copy()]
    for _ in range(19):
        walk.append(walk[-1] ^ (rng.random(N) > 0.5))
    ch_w = chart_churn(walk)
    distinct_w = len(set((letter_hash(b) for b in walk))) / len(walk)
    x, y = (rng.standard_normal(16), rng.standard_normal(16))
    resids = [x, y] * 8
    sp2 = np.mean(same_phase_cos(resids, 2))
    sp1 = np.mean(same_phase_cos(resids, 1))
    row = np.zeros(32)
    row[7] = 6.0
    row[3] = 4.0
    pT = [decollapse_pT(row, 7, tt) for tt in (0.5, 1.0, 2.0)]
    thalf = half_escape_T(row, 7, [0.5, 0.7, 1.0, 1.5, 2.0])
    letter_ok = np.allclose(ch_p, hamming(A, B) / N) and abs(distinct_p - 0.1) < 1e-09 and (revisit_p == 0.0) and (np.median(ch_w) > 0.4) and (distinct_w == 1.0)
    p7_ok = sp2 > 0.999 and sp1 < 0.99
    T_ok = pT[0] > pT[1] > pT[2] and thalf is not None
    a6 = letter_ok and p7_ok and T_ok
    ok = ok and a6
    print(f"  (6) collapse: letter periodic distinct {distinct_p:.2f}/churn const {letter_ok} ; P7 same-phase lag2 {sp2:.3f}>lag1 {sp1:.3f} ; T de-collapse p_T {['%.2f' % p for p in pT]} T½={thalf}   {('OK' if a6 else 'FAIL')}")
    lt_m, lt_E, _lt_bg = letter_transition_plant()
    lt_ids = [LT_LOOP, LT_BREAK, LT_NULL]
    with torch.no_grad():
        lt_mlog = lt_m(torch.tensor([lt_ids])).logits[0].double().numpy()
    lt_lg, _lrf, _lw, lt_itn = be.recon(lt_m, lt_ids)
    lt_recon = float(np.abs(lt_mlog - np.asarray(lt_lg, np.float64)).max())
    lt_preres = max((float(np.abs(np.asarray(lt_itn[0]['pre'], np.float64)[pos] - lt_closed_pre(lt_coeffs(vv))).max()) for pos, vv in [(0, 'before'), (1, 'break'), (2, 'null')]))
    b_before, b_break, b_null = (letter_bits(lt_itn, 0), letter_bits(lt_itn, 1), letter_bits(lt_itn, 2))
    lt_roll = greedy_rollout(lt_m, [LT_LOOP], 8, backend=be)
    _lg2, _lrf2, _lw2, lt_loop_itn = be.recon(lt_m, lt_roll)
    lt_lb = [letter_bits(lt_loop_itn, p) for p in range(len(lt_roll))]
    lt_revisit = lt_roll == [LT_LOOP] * len(lt_roll) and all((hamming(lt_lb[t], lt_lb[t - 1]) == 0 for t in range(1, len(lt_lb)))) and (len(set((letter_hash(b) for b in lt_lb))) == 1)
    k = len(LT_TARGET)
    lt_sig = lt_sigma(lt_coeffs('before'))
    flipped = tuple(sorted((int(i) for i in np.nonzero(b_before != b_break)[0])))
    predicted = tuple((j for j in range(len(lt_E)) if -LT_A / lt_sig < LT_THETA < LT_A / lt_sig and j in LT_TARGET))
    lt_break = hamming(b_before, b_break) == k and flipped == tuple(sorted(LT_TARGET)) and (flipped == predicted) and (letter_hash(b_break) != letter_hash(b_before))
    lt_null = hamming(b_before, b_null) == 0 and letter_hash(b_null) == letter_hash(b_before)
    a7 = lt_recon < 1e-09 and lt_preres < 1e-11 and lt_revisit and lt_break and lt_null
    ok = ok and a7
    print(f"  (7) letter-transition: recon {lt_recon:.0e} ; loop REVISITS (hamming 0, 1 hash) {lt_revisit} ; break flips {hamming(b_before, b_break)}==k={k} walls {list(flipped)}==closed-form ; sub-thresh null 0-cross {lt_null}   {('OK' if a7 else 'FAIL')}")
    bb_rng = np.random.default_rng(7)
    bb_betar = bb_rng.standard_normal(BB_D) * 7.0
    bb_m = budget_bound_plant(bb_betar)
    bb_recon = 0.0
    for tok in (BB_VTOK, BB_WTOK):
        with torch.no_grad():
            _ml = bb_m(torch.tensor([BB_IDS + [tok]])).logits[0].double().numpy()
        bb_recon = max(bb_recon, float(np.abs(_ml - np.asarray(be.recon(bb_m, BB_IDS + [tok])[0], np.float64)).max()))
    bb_info = token_self_gain(bb_m, BB_IDS, v=BB_VTOK, w=BB_WTOK, backend=be, account=True)
    bb_lnf = bb_info['account']['ln_f_bias']
    bb_res = bb_info['residual']
    bb_g_r = bb_info['gain']
    bb_g_0 = token_self_gain(budget_bound_plant(np.zeros(BB_D)), BB_IDS, v=BB_VTOK, w=BB_WTOK, backend=be)['gain']
    bb_inv = abs(bb_g_r - bb_g_0)
    bb_closed = bb_closed_gamma(second_neuron=False)
    bb_g2 = abs(bb_g_r - bb_closed)
    bb_null_info = token_self_gain(budget_bound_plant(bb_betar, wte_w_axis='e0'), BB_IDS, v=BB_VTOK, w=BB_WTOK, backend=be, account=True)
    bb_null = abs(bb_null_info['gain']) < 1e-09 and abs(bb_null_info['m_after_v']) > 0.001
    a8 = bb_recon < 1e-09 and abs(bb_lnf) < 1e-15 and (bb_res < 1e-12) and (bb_inv < 1e-09) and (bb_g2 < 1e-09) and (bb_closed > 0.0) and bb_null
    ok = ok and a8
    print(f"  (8) budget-bound: recon {bb_recon:.0e} ; β cancels in read (ln_f_bias ΔΔ) {bb_lnf:.0e} ; Γ β-invariant {bb_inv:.0e} ; Γ==closed {bb_g2:.0e} ; config-closed null Γ=0 {bb_null}   {('OK' if a8 else 'FAIL')}")
    from .recurrence import state_recurrence
    rc_cfg = GPT2Config(vocab_size=64, n_positions=48, n_embd=24, n_layer=1, n_head=2, n_inner=16, tie_word_embeddings=False, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    rc_m = GPT2LMHeadModel(rc_cfg).double().eval()
    with torch.no_grad():
        for blk in rc_m.transformer.h:
            for prm in blk.parameters():
                prm.zero_()
        rc_m.transformer.wpe.weight.zero_()
        rc_m.transformer.wte.weight.zero_()
        rc_basis = torch.eye(rc_cfg.n_embd, dtype=rc_m.transformer.wte.weight.dtype, device=rc_m.transformer.wte.weight.device)
        rc_m.transformer.wte.weight[1:25].copy_(rc_basis)
        rc_m.transformer.wte.weight[25:33].copy_(-rc_basis[:8])
        rc_m.lm_head.weight.zero_()
        rc_m.transformer.ln_f.weight.fill_(1.0)
        rc_m.transformer.ln_f.bias.zero_()
    a9 = True
    for p_ in (3, 5):
        rc_ids = (list(range(1, 1 + p_)) * 8)[:32]
        rr = state_recurrence(rc_m, rc_ids, backend=be)
        sp = rr['profile_state'][rr['lags'].index(p_)]
        dp = rr['profile_delta'][rr['lags'].index(p_)]
        a9 = a9 and rr['peak_state'] == p_ and (rr['peak_delta'] == p_) and (abs(sp - 1.0) < 1e-12) and (abs(dp - 1.0) < 1e-12)
    rc_null = state_recurrence(rc_m, list(range(1, 33)), backend=be)
    a9 = a9 and max(rc_null['profile_state']) < 0.9
    with torch.no_grad():
        rc_m.transformer.wte.weight[33].copy_(rc_basis[0] + 0.001 * rc_basis[1])
    rc_near = state_recurrence(rc_m, [1, 33, 2, 3], backend=be, max_lag=1)
    near_cos = float(rc_near['C_state'][0, 1])
    a9 = a9 and 0.99 < near_cos < 1.0
    ok = ok and a9
    print(f"  (9) state_recurrence: planted p=3/5 recovered (peaks exact, s(p)-1 < 1e-12 both profiles) ; aperiodic null max s {max(rc_null['profile_state']):.2f} < 0.9 ; near-equal rows stay distinct {near_cos:.8f}<1   {('OK' if a9 else 'FAIL')}")
    print(f"\n  -> dynamics gate: {('PASS' if ok else 'FAIL')}")
    return ok

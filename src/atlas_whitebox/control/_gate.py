"""control/_gate.py — the `--control-check` gate (H45). Six cells over the CONTROL-GEOMETRY drawer:

  (1) DELIVERY-PULLBACK IDENTITY (real gpt2; SKIPS gracefully offline): r_s from `delivery_pullback`
      reproduces the [167] banked d2 (proj_w860_ghat, cos(ĝ,d_sub), angle 75.787°) at ≤1e-11, the
      σ-fixed linearity certificate ≤1e-12, and the erase family δ_s(1) = −(w·r̂)·r̂.
  (2) THE THREE-ARCHETYPE DISCRIMINATION (real gpt2; threads=2 for the anchor binding): decision_anatomy
      on the three banked archetype states reproduces (a) wk_enum → STORE-ORGAN k*=3 CS 14.539 members
      exact, (b) figure_grow → FLOOR k*=1 CS 347.330, (c) the [162] at-dose burned event (step_14 rd=269,
      graft reconstructed exactly) → SECOND-COMMITTEE k*=5 CS 9.5201 — three classes, three exact ties.
  (3) CONTINUATION-RECORD LINT: a planted valid record passes; the three rejection cases each raise
      their named code (overwrite-base, missing decoder-policy, inherited post-edit deciding set).
  (4) RIGHT-CENSORED REDUNDANCY: realistic planted fans retain cap semantics and an uncensored grade.
  (5) CANCELLATION INJECTION: the planted pair and matched sham satisfy all native certificates.
  (6) SHARP FIXED-FAN ROBUSTNESS: κ=2CS−1, every sampled inside perturbation preserves the sign, the
      explicit adversary reaches zero at 1/κ and flips outside, invariances hold, and invalid fans raise.

The banked states + reproduction targets are EMBEDDED constants (`_fixtures.py`, the forecast-gate
[027] pattern) — the gate is self-contained (no cross-repo read at gate time).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
from . import _fixtures as FX
from .delivery import delivery_pullback, delivery_projection, erase_family
from .anatomy import decision_anatomy, classify_anatomy_166, classify_anatomy_ds16
from .continuation import lint_continuation_record, continuation_record_template
from .cancellation import censored_redundancy, fixed_fan_robustness, cancellation_pair, injection_certificate, sham_pair, _orthonormal_to

def _tie(a, b):
    return float(abs(float(a) - float(b)))

def _check_censored_redundancy():
    """control cell (4) — the RIGHT-CENSORED REDUNDANCY object, planted with closed-form ground truth
    at a REALISTIC SCALE regime (napkin 13; the [166] first-use regime n_pos ~ 18k, cap 1000, k* up to
    13). Three planted fans: (A) a TIGHT corner (one dominant positive) reads k*=1, an UNCENSORED
    multiplicity `== 1`, eff_positives ≈ 1; (B) the REALISTIC-SCALE redundant fan (18 000 equal
    positives) reads k*=13, a CENSORED multiplicity `>= 1000` (comparator + cap, count value == cap),
    and the censoring-ROBUST eff_positives == n_pos EXACTLY (all equal) — the scalar that still
    discriminates when the count saturates; (C) a moderate fan whose UNCENSORED multiplicity ties the
    brute-force k*-subset count. Plus the honest miss (k*=None -> multiplicity value None)."""
    from itertools import combinations
    print('  (4) censored redundancy (planted, realistic scale):')
    ok = True
    M = 1.0
    rA = censored_redundancy([1.5, 0.02, 0.01, -0.3, 0.005], M, count_cap=1000)
    okA = rA['k_star'] == 1 and rA['multiplicity']['comparator'] == '==' and (not rA['multiplicity']['censored']) and (rA['multiplicity']['value'] == 1) and (rA['eff_positives'] < 1.2)
    ok = ok and okA
    print(f"      A tight     : k* {rA['k_star']} mult {rA['multiplicity']['comparator']}{rA['multiplicity']['value']} (censored {rA['multiplicity']['censored']}) eff_pos {rA['eff_positives']:.3f}   {('OK' if okA else 'FAIL')}")
    n = 18000
    v = M / 12.5
    rB = censored_redundancy([v] * n, M, count_cap=1000)
    okB = rB['k_star'] == 13 and rB['multiplicity']['comparator'] == '>=' and rB['multiplicity']['censored'] and (rB['multiplicity']['value'] == 1000) and (abs(rB['eff_positives'] - n) < 1e-06) and (rB['redundancy_profile'][0]['k'] == 13) and (rB['redundancy_profile'][0]['count']['censored'] is True)
    ok = ok and okB
    print(f"      B realistic : n_pos {rB['n_pos']} k* {rB['k_star']} mult {rB['multiplicity']['comparator']}{rB['multiplicity']['value']} (CENSORED) eff_pos {rB['eff_positives']:.1f} (== n_pos) profile[0] k={rB['redundancy_profile'][0]['k']} censored={rB['redundancy_profile'][0]['count']['censored']}   {('OK' if okB else 'FAIL')}")
    cc = [0.6, 0.6, 0.6, 0.6, 0.05]
    rC = censored_redundancy(cc, M, count_cap=1000, profile_window=1)
    bf = sum((1 for s in combinations([x for x in cc if x > 0], rC['k_star']) if sum(s) >= M))
    okC = rC['k_star'] == 2 and (not rC['multiplicity']['censored']) and (rC['multiplicity']['value'] == bf)
    ok = ok and okC
    print(f"      C moderate  : k* {rC['k_star']} mult =={rC['multiplicity']['value']} vs brute {bf} eff_pos {rC['eff_positives']:.3f}   {('OK' if okC else 'FAIL')}")
    rN = censored_redundancy([0.1, 0.1, -0.5], M)
    okN = rN['k_star'] is None and rN['multiplicity']['value'] is None
    ok = ok and okN
    print(f"      D none-close: k* {rN['k_star']} mult value {rN['multiplicity']['value']}   {('OK' if okN else 'FAIL')}")
    return ok

def _check_cancellation_injection():
    """control cell (5) — the CANCELLATION-ONLY INJECTION coordinate, planted on a TINY in-process gpt2
    (no download). Ground truth is closed-form via the delivery pullback: the pair's per-carrier
    fixed-σ margin contributions are +c/−c so the NET cancels EXACTLY (machine zero), the net residual
    lands on an r_s-⊥ (and x_centered-⊥) direction so |ΔM| is the pure σ-shift, and the sham (matched
    ‖δ‖ along a margin-⊥ pair) is CS-flat. Verifies:
      cancellation pair -> injection_certificate: fan cancels 0.0e+00, |ΔM| ≤ floor, CS ROSE == the
      closed-form Δpos_mass, selection invariant (argmax held + bit-identity below the edit surface);
      sham            -> injection_certificate: CS-FLAT under the re-forward (fan-verified, not
      assumed), matched per-carrier ‖δ‖."""
    torch = _wb_import_optional('torch', extra='torch')
    GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
    GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
    from ..backends import norm_sigma
    from ..backends.gpt2 import GPT2
    from ..readers import neuron_decompose
    print('  (5) cancellation injection (planted, tiny gpt2):')
    ok = True
    torch.manual_seed(0)
    cfg = GPT2Config(n_layer=3, n_head=2, n_embd=16, n_positions=16, vocab_size=32, n_inner=32, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    model = GPT2LMHeadModel(cfg).double().eval()
    ids = [3, 1, 4, 1, 5, 9, 2, 6]
    NL = cfg.n_layer
    lb, rfb, wb, ib = GPT2.recon(model, ids)
    logits = np.asarray(lb, np.float64)
    cand = range(max(1, len(ids) // 2), len(ids))

    def _margin(p):
        o = np.argsort(-logits[p])
        return float(logits[p, o[0]] - logits[p, o[1]])
    pos = max(cand, key=_margin)
    order = np.argsort(-logits[pos])
    top, runner = (int(order[0]), int(order[1]))
    M = float(logits[pos, top] - logits[pos, runner])
    gamma, beta, center, eps = GPT2.final_norm(model)
    gamma = np.asarray(gamma, np.float64)
    U = np.asarray(GPT2.unembed(model), np.float64)
    sigma = float(norm_sigma(np.asarray(rfb, np.float64)[pos], center, eps))
    d_margin = U[top] - U[runner]
    dp = delivery_pullback(gamma, sigma, d_margin, center=center)
    rs = dp['r']
    Lc = NL - 1
    contribs_neu, _gr = neuron_decompose(model, ids, pos, Lc, top, foil_id=runner, backend=GPT2)
    act = np.asarray(ib[Lc]['act'], np.float64)[pos]
    pos_c = [j for j in range(len(contribs_neu)) if contribs_neu[j] > 0 and abs(act[j]) > 0.001]
    neg_c = [j for j in range(len(contribs_neu)) if contribs_neu[j] < 0 and abs(act[j]) > 0.001]
    if not pos_c or not neg_c:
        print('      FAIL: no clean +/- firing carriers on the planted tiny (unexpected)')
        return False
    ja = max(pos_c, key=lambda j: abs(act[j]))
    jb = max(neg_c, key=lambda j: abs(act[j]))
    x_c = np.asarray(rfb, np.float64)[pos]
    x_c = x_c - x_c.mean()
    e_perp = _orthonormal_to(np.random.default_rng(7).standard_normal(len(rs)), [rs, x_c])
    dose = 0.05 * M
    floor = 0.001 * M
    pair = cancellation_pair(rs, (Lc, ja), (Lc, jb), float(act[ja]), float(act[jb]), dose, M, base_line_a=float(contribs_neu[ja]), base_line_b=float(contribs_neu[jb]), e_perp=e_perp, off_scale=1.0)
    cert = injection_certificate(model, ids, pos, pair, top, runner, backend=GPT2, margin_floor=floor, rs=rs)
    okP = bool(cert['ok'] and cert['fan']['err_a'] <= 1e-12 and (cert['fan']['err_b'] <= 1e-12) and (abs(cert['fan']['net_proj']) <= 1e-11) and (cert['below_diff'] == 0.0) and (cert['act_edit_diff'] == 0.0) and (cert['dCS'] > 0) and (cert['injection_landed'] > 0))
    ok = ok and okP
    print(f'      pos {pos} margin {M:.4f} carriers ({Lc},{ja})+/({Lc},{jb})- dose {dose:.4f}')
    print(f"      PAIR : fan cancel a {cert['fan']['err_a']:.1e} b {cert['fan']['err_b']:.1e} net {abs(cert['fan']['net_proj']):.1e} ; |ΔM| {abs(cert['dM']):.1e} (floor {floor:.0e}) ; ΔCS {cert['dCS']:+.4f} (Δpos_mass {cert['d_pos_mass']:.2e} == pred {cert['pred_d_pos_mass']:.2e}) ; argmax {cert['top_base']}=={cert['top_post']} ; below-edit {cert['below_diff']:.1e} act {cert['act_edit_diff']:.1e}   {('OK' if okP else 'FAIL')}")
    sh = sham_pair(rs, (Lc, ja), (Lc, jb), float(act[ja]), float(act[jb]), pair['delta_norms'], seed=1)
    scert = injection_certificate(model, ids, pos, sh, top, runner, backend=GPT2, margin_floor=floor, rs=rs)
    norms_match = max((abs(a - b) for a, b in zip(sh['delta_norms'], pair['delta_norms'])))
    okS = bool(scert['ok'] and abs(scert['dCS']) <= 1e-06 and (scert['below_diff'] == 0.0) and (norms_match <= 1e-15) and (abs(scert['fan']['net_proj']) <= 1e-11))
    ok = ok and okS
    print(f"      SHAM : matched ‖δ‖ (Δ {norms_match:.1e}) margin-⊥ ; CS-FLAT |ΔCS| {abs(scert['dCS']):.1e} |Δpos_mass| {abs(scert['d_pos_mass']):.1e} ; |ΔM| {abs(scert['dM']):.1e} ; selection {scert['below_diff']:.1e}   {('OK' if okS else 'FAIL')}")
    return ok

def _check_fixed_fan_robustness():
    """control cell (6) — the C100 exact sharp radius on a planted closing signed fan.

    The gate exercises both halves of "sharp": a deterministic/random sweep strictly inside can never
    flip, while the returned admissible adversary reaches zero at equality and flips immediately outside.
    It also certifies κ==2CS−1, parent-margin recovery, permutation/positive-scale invariance, the scope
    label, and refusal of non-closing/non-oriented/non-finite inputs.
    """
    print('  (6) sharp fixed-fan robustness (planted):')
    f = np.array([4.0, 1.0, -2.0], np.float64)
    M = 3.0
    cert = fixed_fan_robustness(f, M)
    identity = abs(cert['kappa'] - (2.0 * cert['class_share'] - 1.0))
    expected_kappa = 7.0 / 3.0
    expected_radius = 3.0 / 7.0
    parent_ok = cert['margin_recovery_residual'] <= 1e-15 and cert['recovered_margin'] == M
    identity_ok = identity <= 1e-15 and abs(cert['kappa'] - expected_kappa) <= 1e-15 and (abs(cert['radius'] - expected_radius) <= 1e-15)
    eps_inside = 0.999 * cert['radius']
    rng = np.random.default_rng(100)
    deltas = rng.uniform(-1.0, 1.0, size=(20000, f.size)) * (eps_inside * np.abs(f))[None, :]
    margins_inside = M + deltas.sum(axis=1)
    analytic_floor = M * (1.0 - eps_inside * cert['kappa'])
    inside_ok = bool(float(margins_inside.min()) > 0.0 and analytic_floor > 0.0 and np.all(np.abs(deltas) <= eps_inside * np.abs(f) + 1e-15))
    boundary_ok = bool(cert['boundary_residual'] <= 1e-15 and np.all(np.abs(cert['boundary_perturbation']) <= cert['radius'] * np.abs(f) + 1e-15))
    eps_outside = 1.001 * cert['radius']
    outside_margin = float(M + eps_outside * cert['adversarial_direction'].sum())
    outside_ok = outside_margin < 0.0
    perm = fixed_fan_robustness(f[[2, 0, 1]], M)
    scale = 7.25
    scaled = fixed_fan_robustness(scale * f, scale * M)
    invariance_ok = bool(abs(perm['kappa'] - cert['kappa']) <= 1e-15 and abs(perm['radius'] - cert['radius']) <= 1e-15 and (abs(scaled['kappa'] - cert['kappa']) <= 1e-15) and (abs(scaled['radius'] - cert['radius']) <= 1e-15) and (np.max(np.abs(scaled['boundary_perturbation'] - scale * cert['boundary_perturbation'])) <= 1e-14))
    invalid = [([], 1.0), ([0.0], 0.0), ([-1.0], -1.0), ([1.0, np.nan], 1.0), ([1.0, 1.0], 1.0)]
    rejected = 0
    for bad_f, bad_m in invalid:
        try:
            fixed_fan_robustness(bad_f, bad_m)
        except ValueError:
            rejected += 1
    rejection_ok = rejected == len(invalid)
    scope_ok = cert['scope'] == 'fixed_fan_coordinatewise_relative' and cert['sharp'] is True
    ok = bool(parent_ok and identity_ok and inside_ok and boundary_ok and outside_ok and invariance_ok and rejection_ok and scope_ok)
    print(f"      parent |Σf−M| {cert['margin_recovery_residual']:.1e}; κ {cert['kappa']:.12f} ==2CS−1 (resid {identity:.1e}); r* {cert['radius']:.12f}; inside n=20000 min M' {float(margins_inside.min()):.3e} (analytic floor {analytic_floor:.3e}); boundary |M'| {cert['boundary_residual']:.1e}; outside M' {outside_margin:.3e}; perm/scale {invariance_ok}; invalid rejected {rejected}/{len(invalid)}; scope {scope_ok}   {('OK' if ok else 'FAIL')}")
    return ok

def check_control():
    torch = _wb_import_optional('torch', extra='torch')
    prev_threads = torch.get_num_threads()
    try:
        return _run_control()
    finally:
        torch.set_num_threads(prev_threads)

def _run_control():
    print('=== control gate: the CONTROL-GEOMETRY drawer (delivery pullback + decision anatomy + continuation records) ===\n')
    ok = True
    valid = continuation_record_template()
    valid['event_id'] = 'evt-p10-third-u1.25'
    valid['intervention'].update({'edit_revision': 'edit@167r1', 'dose': 1.25, 'base_event_id': 'evt-p10-third-base'})
    valid['continuation'].update({'fate': 're-locked', 'redecision_event_ids': ['evt-p10-third-rd0'], 'deciding_set_id': 'ds@evt-p10-third-u1.25', 'deciding_set_re_derived': True})
    v_report = lint_continuation_record(valid, base_event_ids=['evt-p10-third-base'])
    overwrite = dict(valid)
    overwrite['event_id'] = 'evt-p10-third-base'
    r_over = lint_continuation_record(overwrite, base_event_ids=['evt-p10-third-base'])
    nopolicy = continuation_record_template()
    nopolicy['event_id'] = 'evt-x'
    nopolicy['intervention'].update({'edit_revision': 'e@1', 'dose': 1.0, 'base_event_id': 'evt-x-base'})
    del nopolicy['intervention']['decoder_policy']
    nopolicy['continuation'].update({'fate': 'escaped', 'redecision_event_ids': ['evt-x-rd0'], 'deciding_set_id': 'ds@evt-x', 'deciding_set_re_derived': True})
    r_nopol = lint_continuation_record(nopolicy)
    inherited = {k: dict(v) if isinstance(v, dict) else v for k, v in valid.items()}
    inherited['continuation']['deciding_set_re_derived'] = False
    r_inh = lint_continuation_record(inherited, base_event_ids=['evt-p10-third-base'])
    c3 = v_report.ok and r_over.has_code('continuation_overwrites_base') and (not r_over.ok) and r_nopol.has_code('missing_decoder_policy') and (not r_nopol.ok) and r_inh.has_code('inherited_deciding_set_post_edit') and (not r_inh.ok)
    ok = ok and c3
    print(f"  (3) continuation lint: valid ok {v_report.ok} ; overwrite-base {r_over.has_code('continuation_overwrites_base')} ; missing-policy {r_nopol.has_code('missing_decoder_policy')} ; inherited-ds {r_inh.has_code('inherited_deciding_set_post_edit')}   {('OK' if c3 else 'FAIL')}")
    c4 = _check_censored_redundancy()
    ok = ok and c4
    c5 = _check_cancellation_injection()
    ok = ok and c5
    c6 = _check_fixed_fan_robustness()
    ok = ok and c6
    try:
        torch = _wb_import_optional('torch', extra='torch')
        GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
        AutoTokenizer = _wb_from_optional_one('transformers', 'AutoTokenizer', extra='hf')
        from ..backends.gpt2 import GPT2
        gpt2 = GPT2LMHeadModel.from_pretrained('gpt2').double().eval()
        tok = AutoTokenizer.from_pretrained('gpt2')
        loaded = True
    except Exception as e:
        loaded = False
        print(f'  (1)(2) real-gpt2 cells: SKIP (real gpt2 unavailable offline: {type(e).__name__})')
    if loaded:
        from atlas_whitebox import grafted_write
        from atlas_whitebox.nulls import form_matched_token_sets
        torch.set_num_threads(2)
        U = np.asarray(GPT2.unembed(gpt2), np.float64)
        gamma_f, beta_f, center_f, eps_f = GPT2.final_norm(gpt2)
        gamma_f = np.asarray(gamma_f, np.float64)
        w860 = np.asarray(gpt2.transformer.h[FX.DELIVERY_LOCUS[0]].mlp.c_proj.weight.detach().numpy(), np.float64)[FX.DELIVERY_LOCUS[1], :]
        t4 = tok(FX.DELIVERY_T_FOURTH_STR)['input_ids'][0]
        d_margin = U[t4] - U[FX.DELIVERY_RUNNER]
        dp = delivery_pullback(gamma_f, FX.DELIVERY_SIGMA, d_margin, center=center_f)
        proj = delivery_projection(w860, dp['rhat'])
        fm = form_matched_token_sets(gpt2, FX.DELIVERY_SPEC_IDS, 1, FX.DELIVERY_SEED_FORM, tokenizer=tok, backend=GPT2)[0]
        fm_tie = [int(t) for t in fm] == FX.DELIVERY_FORM_MATCHED_IDS
        d_sub = U[FX.DELIVERY_SPEC_IDS].mean(0) - U[FX.DELIVERY_FORM_MATCHED_IDS].mean(0)
        d_sub = d_sub / np.linalg.norm(d_sub)
        cos = float(dp['rhat'] @ d_sub)
        angle = float(np.degrees(np.arccos(np.clip(abs(cos), 0, 1))))
        erase1 = erase_family(w860, dp['rhat'], 1.0)
        erase_tie = float(np.abs(erase1 - -proj * dp['rhat']).max())
        e_proj = _tie(proj, FX.DELIVERY_PROJ_TARGET)
        e_cos = _tie(cos, FX.DELIVERY_COS_TARGET)
        e_ang = _tie(angle, FX.DELIVERY_ANGLE_TARGET)
        c1 = e_proj <= 1e-11 and e_cos <= 1e-11 and (e_ang <= 1e-11) and (dp['cert_max_err'] <= 1e-12) and fm_tie and (erase_tie <= 1e-15)
        ok = ok and c1
        print(f"  (1) delivery pullback (real gpt2): proj {proj:.10f} tie {e_proj:.1e} (banked {FX.DELIVERY_PROJ_TARGET:.6f}) ; cos {cos:.6f} tie {e_cos:.1e} ; angle {angle:.4f}° tie {e_ang:.1e} ; σ-fixed lin-cert {dp['cert_max_err']:.1e} ; fm-draw {fm_tie} ; erase δ(1) {erase_tie:.1e}   {('OK' if c1 else 'FAIL')}")
        dec = lambda t: tok.decode([int(t)])

        def _archetype(full, pos, target, roster=None, fired=None, at_dose=None):
            if at_dose is not None:
                with grafted_write(gpt2, [at_dose]):
                    A = decision_anatomy(gpt2, full, pos, roster=roster, fired_neurons=fired, backend=GPT2, decode=dec)
            else:
                A = decision_anatomy(gpt2, full, pos, roster=roster, fired_neurons=fired, backend=GPT2, decode=dec)
            e_cs = _tie(A['class_share'], target['class_share'])
            e_m = _tie(A['margin']['margin'], target['margin'])
            members_eq = [list(m) for m in A['members']] == [list(m) for m in target['members']]
            kstar_eq = A['k_star'] == target['k_star']
            return (A, e_cs, e_m, members_eq, kstar_eq)
        Aw, e_cs_w, e_m_w, mem_w, k_w = _archetype(FX.WK_ENUM_FULL, FX.WK_ENUM_POS, FX.WK_ENUM_TARGET)
        cls_w = classify_anatomy_166(Aw)
        c2a = k_w and mem_w and (e_cs_w <= 1e-11) and (e_m_w <= 1e-11) and (cls_w == FX.WK_ENUM_TARGET['class'])
        print(f"  (2a) wk_enum: k* {Aw['k_star']} CS {Aw['class_share']:.6f} (tie {e_cs_w:.1e}) margin-tie {e_m_w:.1e} members {mem_w} class166 {cls_w!r}   {('OK' if c2a else 'FAIL')}")
        Af, e_cs_f, e_m_f, mem_f, k_f = _archetype(FX.FIGURE_GROW_FULL, FX.FIGURE_GROW_POS, FX.FIGURE_GROW_TARGET)
        cls_f = classify_anatomy_166(Af)
        c2b = k_f and mem_f and (e_cs_f <= 1e-11) and (e_m_f <= 1e-11) and (cls_f == FX.FIGURE_GROW_TARGET['class'])
        print(f"  (2b) figure_grow: k* {Af['k_star']} CS {Af['class_share']:.6f} (tie {e_cs_f:.1e}) margin-tie {e_m_f:.1e} members {mem_f} class166 {cls_f!r}   {('OK' if c2b else 'FAIL')}")
        cid, src, act_src, s = (FX.DS16_CID, FX.DS16_SRC, FX.DS16_ACT_SRC, FX.DS16_S_STAR)
        dv = U[cid] - U[src]
        dhat = dv / (np.linalg.norm(dv) + 1e-300)
        delta = s / act_src * dhat
        at_dose = (FX.DS16_GRAFT_NEURON[0], FX.DS16_GRAFT_NEURON[1], delta)
        Ad, e_cs_d, e_m_d, mem_d, k_d = _archetype(FX.DS16_FULL, FX.DS16_RD, FX.DS16_TARGET, roster=FX.DS16_ROSTER, fired=FX.DS16_FIRED_AT_ORIG, at_dose=at_dose)
        cls_d = classify_anatomy_ds16(Ad)
        c2c = k_d and mem_d and (e_cs_d <= 1e-11) and (e_m_d <= 1e-11) and (cls_d == FX.DS16_TARGET['class'])
        print(f"  (2c) step_14 rd=269 at-dose: k* {Ad['k_star']} CS {Ad['class_share']:.6f} (tie {e_cs_d:.1e}) margin-tie {e_m_d:.1e} members {mem_d} class_ds16 {cls_d!r}   {('OK' if c2c else 'FAIL')}")
        classes = {cls_w, cls_f, cls_d}
        c2d = classes == {'STORE-ORGAN', 'FLOOR', 'SECOND_COMMITTEE'}
        print(f"  (2)  three anatomy classes discriminated: {sorted(classes)}   {('OK' if c2d else 'FAIL')}")
        ok = ok and c2a and c2b and c2c and c2d
    print(f"\n  -> control gate: {('PASS' if ok else 'FAIL')}")
    return bool(ok)
if __name__ == '__main__':
    import sys
    sys.exit(0 if check_control() else 1)

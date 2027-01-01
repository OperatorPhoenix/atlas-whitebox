"""forecast/ — the CLOSED-FORM FINAL-BLOCK edit forecast + the warranty-grade LN output bound (the [026]/[027] lift).

Two NATIVE reads (arithmetic over ONE base recon; no hook — docs/ATLAS_TOOLS.md):
  - closed_form.closed_form_boost / boost_from_recon — the edited logits of a FINAL-BLOCK write edit (scale / clamp /
    set) in closed form from one recon (the [027] flip forecast, generalized to an edit spec; the [169] decoder-clamp
    negative-control consumer). + flip_forecast (argmax flips + flipped-to tokens + margins).
  - closed_form.ln_output_bound / ln_norm_invariant — a SOUND output-logit-movement bound via the LN norm invariant
    (‖(x−μ)/σ‖ ≤ √d), the warranty consumer.

Gate: `--closedform-check` (`check_forecast`) — the [027] identity + reproduction, the LN invariant, the bound
soundness, and the RMSNorm branch on a fresh Llama with its centering adversary (A17).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from .closed_form import closed_form_boost, boost_from_recon, flip_forecast, ln_output_bound, ln_norm_invariant
__all__ = ['closed_form_boost', 'boost_from_recon', 'flip_forecast', 'ln_output_bound', 'ln_norm_invariant', 'check_forecast']
_GUARDS_027 = [17, 672, 681, 1587, 1597, 1821, 2254, 2270, 2324, 2627, 2775, 2850, 2910]
_CODE_027 = "def merge_intervals(intervals):\n    # Sort by start, then sweep once, extending the current interval when the next one overlaps.\n    if not intervals:\n        return []\n    intervals.sort(key=lambda p: p[0])\n    merged = [list(intervals[0])]\n    for start, end in intervals[1:]:\n        last = merged[-1]\n        if start <= last[1]:\n            last[1] = max(last[1], end)\n        else:\n            merged.append([start, end])\n    return [tuple(p) for p in merged]\n\ndef test_merge_intervals():\n    assert merge_intervals([]) == []\n    assert merge_intervals([(1, 3)]) == [(1, 3)]\n    assert merge_intervals([(1, 3), (2, 6), (8, 10)]) == [(1, 6), (8, 10)]\n    # Touching endpoints count as overlap: [1,2] and [2,3] merge.\n    assert merge_intervals([(1, 2), (2, 3)]) == [(1, 3)]\n    # Unsorted input is handled by the initial sort.\n    assert merge_intervals([(8, 10), (1, 3), (2, 6)]) == [(1, 6), (8, 10)]\n    print('all merge_intervals tests passed')\n"
_S_027 = 2.0
_FRESH_027 = (48, 96)
_FLIP_027 = (45, 16)

def check_forecast():
    """The forecast/ drawer gate — the [026]/[027] closed-form boost + the warranty-grade LN output bound.

    (1) IDENTITY: `closed_form_boost` == an actual from-weights re-forward on a fresh in-process gpt2 — a SCALE edit
        (== `scaled_writes`) and a CLAMP edit (== recon transplant=), machine-zero at every position; + the set_write
        general-delta tie (set_write of a·Σw == clamp_act a).
    (2) THE [027] REPRODUCTION (real gpt2; SKIPS gracefully offline): the banked s=2.0 "code" flip cell (fresh-index
        45 → token 16) re-derived in closed form, and the forecast tied to the realized `scaled_writes` recon at the
        [027] P1 floor.
    (3) THE LN INVARIANT: ‖(x−μ)/σ‖ == √d at machine precision on real recon activations (eps=0), ≤ √d at eps>0.
    (4) BOUND SOUNDNESS: `ln_output_bound` ≥ actual |Δlogit| over a grid of random deltas × scales × directions
        (never violated) + a printed tightness ratio.
    (5) THE RMSNORM BRANCH (A17): `closed_form_boost(center=False)` == the `scaled_writes` recon on a fresh float64
        Llama at every position (the edit non-vacuous), and the same case forecast with centering on must NOT tie.
    """
    import numpy as np
    torch = _wb_import_optional('torch', extra='torch')
    GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
    GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
    from ..backends.gpt2 import GPT2
    scaled_writes = _wb_from_optional_one('atlas_whitebox.harness.loop', 'scaled_writes', extra='optional')
    from .closed_form import closed_form_boost, boost_from_recon, flip_forecast, ln_output_bound, ln_norm_invariant
    be = GPT2
    print('=== forecast gate: the [026]/[027] closed-form boost + the warranty-grade LN output bound ===\n')
    ok = True
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=48, n_positions=32, n_embd=16, n_layer=3, n_head=2, n_inner=32, tie_word_embeddings=False, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    m = GPT2LMHeadModel(cfg).double().eval()
    ids = [3, 1, 4, 1, 5, 9, 2, 6, 8, 7]
    Lstar = cfg.n_layer - 1
    gamma_f, beta_f, center_f, eps_f = be.final_norm(m)
    U = np.asarray(be.unembed(m), np.float64)
    W = np.asarray(be.mlp_neuron_writes(m, Lstar)[0], np.float64)
    _lg, resid_final, _w, itn = be.recon(m, ids)
    resid_final = np.asarray(resid_final, np.float64)
    act = np.asarray(itn[Lstar]['act'], np.float64)
    js = [1, 5, 20, 27]
    s_edit = 1.7
    cf_scale = closed_form_boost(resid_final, act, W, gamma_f, beta_f, eps_f, U, [{'neurons': js, 'kind': 'scale', 'value': s_edit}], center=center_f)['logits']
    with scaled_writes(m, [(Lstar, j) for j in js], s_edit):
        real_scale = np.asarray(be.recon(m, ids)[0], np.float64)
    e_scale = float(np.abs(cf_scale - real_scale).max())
    a_clamp = 0.3
    cf_clamp = closed_form_boost(resid_final, act, W, gamma_f, beta_f, eps_f, U, [{'neurons': js, 'kind': 'clamp_act', 'value': a_clamp}], center=center_f)['logits']
    real_clamp = np.asarray(be.recon(m, ids, transplant={('neuron', Lstar, j): a_clamp for j in js})[0], np.float64)
    e_clamp = float(np.abs(cf_clamp - real_clamp).max())
    v_set = a_clamp * W[js].sum(0)
    cf_set = closed_form_boost(resid_final, act, W, gamma_f, beta_f, eps_f, U, [{'neurons': js, 'kind': 'set_write', 'value': v_set}], center=center_f)['logits']
    e_set = float(np.abs(cf_set - cf_clamp).max())
    npos = resid_final.shape[0]
    a1 = e_scale <= 1e-12 and e_clamp <= 1e-12 and (e_set <= 1e-12) and (npos >= 2)
    ok = ok and a1
    print(f"  (1) IDENTITY (fresh gpt2, {npos} positions): scale==scaled_writes {e_scale:.1e} ; clamp==transplant {e_clamp:.1e} ; set_write==clamp {e_set:.1e}   {('OK' if a1 else 'FAIL')}")
    try:
        gpt2 = GPT2LMHeadModel.from_pretrained('gpt2').double().eval()
        AutoTokenizer = _wb_from_optional_one('transformers', 'AutoTokenizer', extra='hf')
        tok = AutoTokenizer.from_pretrained('gpt2')
        loaded = True
    except Exception as e:
        loaded = False
        print(f'  (2) [027] reproduction: SKIP (real gpt2 unavailable offline: {type(e).__name__})')
    if loaded:
        n_layer = gpt2.config.n_layer
        Lg = n_layer - 1
        b_last = [(Lg, j) for j in _GUARDS_027]
        cids = tok(_CODE_027)['input_ids'][:96]
        f0, f1 = _FRESH_027
        fidx, ftok = _FLIP_027
        out = boost_from_recon(gpt2, cids, [{'neurons': _GUARDS_027, 'kind': 'scale', 'value': _S_027}], positions=range(f0, f1), decode=lambda t: tok.decode([t]))
        cf_lg = out['logits'][f0:f1]
        base_lg = out['base_logits'][f0:f1]
        with scaled_writes(gpt2, b_last, _S_027):
            real_lg = np.asarray(be.recon(gpt2, cids)[0], np.float64)[f0:f1]
        p1 = float(np.abs(cf_lg - real_lg).max())
        cf_flip = int(cf_lg[fidx].argmax()) == ftok and int(base_lg[fidx].argmax()) != ftok
        real_flip = int(real_lg[fidx].argmax()) == ftok
        cf_flips = flip_forecast(base_lg, cf_lg)
        real_flips = flip_forecast(np.asarray(be.recon(gpt2, cids)[0], np.float64)[f0:f1], real_lg)
        set_eq = [(f['pos'], f['to']) for f in cf_flips] == [(f['pos'], f['to']) for f in real_flips]
        n_code = len(cf_flips)
        a2 = p1 <= 1e-12 and cf_flip and real_flip and set_eq and (n_code == 1)
        ok = ok and a2
        print(f"  (2) [027] reproduction (real gpt2): P1 max|fc−real| {p1:.1e} (banked 3.4e-13) ; code ×2 flips {n_code} ; cell (fresh {fidx}→tok {ftok}={tok.decode([ftok])!r}) fc {cf_flip} real {real_flip} set== {set_eq}   {('OK' if a2 else 'FAIL')}")
    n0, rootd = ln_norm_invariant(resid_final, center=True, eps=0.0)
    ne, _ = ln_norm_invariant(resid_final, center=True, eps=1e-05)
    inv_err = float(np.abs(n0 - rootd).max())
    eps_ok = bool(np.all(ne <= rootd + 1e-12)) and float((rootd - ne).max()) > 0.0
    a3 = inv_err <= 1e-12 and eps_ok
    ok = ok and a3
    print(f"  (3) LN invariant: max|‖n‖−√d| (eps=0) {inv_err:.1e} ; √d={rootd:.4f} ; eps>0 ‖n‖≤√d {eps_ok}   {('OK' if a3 else 'FAIL')}")
    d = resid_final.shape[1]
    x = resid_final[3]
    epsn = 1e-05

    def _n(y):
        yc = y - y.mean()
        return yc / np.sqrt((yc * yc).mean() + epsn)
    nx = _n(x)
    dirs = [U[7], U[2], U[7] - U[2]]
    dir_names = ['U[7]', 'U[2]', 'U[7]−U[2] (margin)']
    scales = [0.01, 0.05, 0.2, 1.0, 5.0, 25.0]
    rng = np.random.default_rng(1)
    min_ratio, worst_viol = (np.inf, -np.inf)
    for u in dirs:
        gu = gamma_f * u
        for R in scales:
            bound = float(ln_output_bound(R, x, gamma_f, u, eps=epsn, center=True))
            for _ in range(64):
                h = rng.standard_normal(d)
                h *= R / np.linalg.norm(h)
                actual = abs(float(gu @ (_n(x + h) - nx)))
                worst_viol = max(worst_viol, actual - bound)
                if actual > 1e-12:
                    min_ratio = min(min_ratio, bound / actual)
    a4 = worst_viol <= 1e-09
    ok = ok and a4
    print(f"  (4) bound soundness: worst (actual−bound) {worst_viol:+.1e} (≤0 = sound) over {len(dirs)}×{len(scales)}×64 ; min tightness bound/actual {min_ratio:.2f}   {('OK' if a4 else 'FAIL')}")
    print(f"       directions: {', '.join(dir_names)}")
    LlamaConfig = _wb_from_optional_one('transformers', 'LlamaConfig', extra='hf')
    LlamaForCausalLM = _wb_from_optional_one('transformers', 'LlamaForCausalLM', extra='hf')
    from ..backends.llama import LLAMA
    torch.manual_seed(5)
    lcfg = LlamaConfig(vocab_size=48, hidden_size=16, intermediate_size=40, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32, rms_norm_eps=1e-05, tie_word_embeddings=False)
    lm = LlamaForCausalLM(lcfg).double().eval()
    lids = [3, 1, 4, 1, 5, 9, 2, 6, 8, 7]
    L_l = lcfg.num_hidden_layers - 1
    g_l, b_l, c_l, eps_l = LLAMA.final_norm(lm)
    U_l = np.asarray(LLAMA.unembed(lm), np.float64)
    W_l = np.asarray(LLAMA.mlp_neuron_writes(lm, L_l)[0], np.float64)
    base_l, rf_l, _wl, it_l = LLAMA.recon(lm, lids)
    base_l = np.asarray(base_l, np.float64)
    act_l = np.asarray(it_l[L_l]['act'], np.float64)
    js_l, s_l = ([2, 11, 23, 37], -1.625)
    spec_l = [{'neurons': js_l, 'kind': 'scale', 'value': s_l}]
    cf_l = closed_form_boost(np.asarray(rf_l, np.float64), act_l, W_l, g_l, b_l, eps_l, U_l, spec_l, center=c_l)['logits']
    with scaled_writes(lm, [(L_l, j) for j in js_l], s_l):
        real_l = np.asarray(LLAMA.recon(lm, lids)[0], np.float64)
    adv_l = closed_form_boost(np.asarray(rf_l, np.float64), act_l, W_l, g_l, b_l, eps_l, U_l, spec_l, center=True)['logits']
    e_rms = float(np.abs(cf_l - real_l).max())
    moved = float(np.abs(real_l - base_l).max())
    e_adv = float(np.abs(adv_l - real_l).max())
    a5 = c_l is False and e_rms <= 1e-12 and (moved > 1e-06) and (e_adv > 1e-06)
    ok = ok and a5
    print(f"  (5) RMSNorm branch (fresh llama, {real_l.shape[0]} positions): closed form == scaled_writes recon {e_rms:.1e} ; the edit moved the logits {moved:.1e} ; ADVERSARY (centering on) {e_adv:.1e} (must not tie)   {('OK' if a5 else 'FAIL')}")
    print(f"\n  -> forecast gate: {('PASS' if ok else 'FAIL')}")
    return ok

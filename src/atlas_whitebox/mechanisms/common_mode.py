"""common-mode-hollow — MECHANISM atom (the run-3 scout find, atom-swarm lift): the common-mode write is
logit-invisible.

The final GPT-2 LayerNorm CENTERS the residual before the unembed. A residual write along the all-ones
vector 𝟙 (the common mode, ones/√d) is a CONSTANT shift of every coordinate; centering annihilates it
EXACTLY. So such a write contributes `dla(w_ones) == 0` for EVERY logit and its surviving fraction
`‖J_LN·𝟙‖/‖𝟙‖ ≈ 0`, regardless of ‖w_ones‖ — "loud-but-hollow" (A4). This grounds `construct/basis`'s
1-orthogonal law (`_ortho_to_ones`) and the ATLAS_MAP scale-1 / 078-r7 rider (weight-space push
coefficients are ANTI-informative through the final LN's common mode). A certification breadboard over
EXISTING readers (`dla_dir_through_lnf`, `ln_shadow_factor`, `ln_jacobian`, `from_weights_fan`) — no new
reader. Requires a CENTERING final norm (LayerNorm): gpt2 + neox; NOT RMSNorm (llama).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
from ..backends.gpt2 import recon_forward, npd
from ..native_compiler import from_weights_fan
from ..atoms import dla_dir_through_lnf, ln_shadow_factor, ln_jacobian
from ..construct.plant import inert_scaffold, plant_neuron, inject, set_readout
from ..construct.basis import orthonormal_1ortho, overlap_direction
D, VOCAB, N_INNER = (16, 8, 8)
DEV, TARGET, FOIL = (0, 1, 2)
NA, NB = (0, 1)
WGAIN, RGAIN, CUE, BG, OUTG, ALPHA = (3.0, 1.0, 6.0, 8.0, 5.0, 0.6)

def build_plant(write_dir_A):
    """The D=16 constructed one-layer GPT-2 plant: neuron NA writes along `write_dir_A`, neuron NB
    is the matched ⊥𝟙 control, and the readout reads TARGET vs FOIL.

    PUBLIC since s65 T3 (the conformance lane's naming pass). This builder stopped being one
    module's private helper when `_check_affine_seam.py` made it the Theorem 9.1 seam gate's plant:
    a constructed plant two gates depend on is a supported surface, and a leading underscore told
    every reader the opposite. `_build` stays bound below as a compatibility alias — the name is
    cited by the seam gate's banked certificate, so it must keep resolving."""
    GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
    GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
    cfg = GPT2Config(vocab_size=VOCAB, n_embd=D, n_layer=1, n_head=2, n_inner=N_INNER, tie_word_embeddings=False)
    torch.manual_seed(0)
    m = GPT2LMHeadModel(cfg).double().eval()
    inert_scaffold(m)
    cue, bg, tgt, foil = (np.asarray(v, np.float64) for v in orthonormal_1ortho(D, 4))
    inject(m, DEV, terms=[(CUE, cue)], bg=BG, bg_dir=bg)
    mlp = m.transformer.h[0].mlp
    plant_neuron(mlp, NA, read_dir=cue, write_dir=write_dir_A, read_gain=RGAIN, write_gain=WGAIN)
    plant_neuron(mlp, NB, read_dir=cue, write_dir=tgt, read_gain=RGAIN, write_gain=WGAIN)
    set_readout(m, TARGET, tgt, gain=OUTG)
    set_readout(m, FOIL, foil, gain=OUTG)
    return (m, dict(cue=cue, bg=bg, tgt=tgt, foil=foil))
_build = build_plant

def check():
    print('=== common-mode gate: the common-mode write is logit-invisible (loud-but-hollow, A4) — grounds the 1-orthogonal law ===\n')
    ones_unit = np.ones(D) / np.sqrt(D)
    ids = [DEV]
    rp = 0
    m, dirs = build_plant(ones_unit)
    with torch.no_grad():
        mlog = m(torch.tensor([ids])).logits[0].double().numpy()
    logits, resid_final, writes, internals = recon_forward(m, ids)
    g0 = float(np.abs(mlog - logits).max())
    gamma_f = npd(m.transformer.ln_f.weight)
    U = npd(m.lm_head.weight)
    d_margin = U[TARGET] - U[FOIL]
    r = resid_final[rp]
    sigma_f = float(np.sqrt(r.var() + 1e-05))
    cproj = npd(m.transformer.h[0].mlp.c_proj.weight)
    act = internals[0]['act'][rp]
    w_ones = act[NA] * cproj[NA]
    w_ctrl = act[NB] * cproj[NB]
    con, logit_diff, residual = from_weights_fan(m, ids, rp, TARGET, FOIL)
    g_fan = abs(float(residual))
    J = ln_jacobian(r, gamma_f)
    dla_ones = dla_dir_through_lnf(w_ones, gamma_f, sigma_f, d_margin)
    naive_ones = float(np.linalg.norm(gamma_f / sigma_f * (w_ones - w_ones.mean())))
    survfrac_ones = float(np.linalg.norm(J @ w_ones)) / float(np.linalg.norm(w_ones))
    dla_ctrl = dla_dir_through_lnf(w_ctrl, gamma_f, sigma_f, d_margin)
    shadow_ctrl = ln_shadow_factor(r, w_ctrl, gamma_f)
    matched = abs(float(np.linalg.norm(w_ones)) - float(np.linalg.norm(w_ctrl)))
    logits_rm, resid_rm, _, _ = recon_forward(m, ids, remove={('neuron', 0, NA)})
    d_logit = float(np.abs(logits - logits_rm).max())
    d_sigma = abs(sigma_f - float(np.sqrt(resid_rm[rp].var() + 1e-05)))
    perp = dirs['tgt']
    broken_dir = overlap_direction(ones_unit, perp, ALPHA)
    mb, _ = build_plant(broken_dir)
    with torch.no_grad():
        mblog = mb(torch.tensor([ids])).logits[0].double().numpy()
    lb, rfb, wb, intb = recon_forward(mb, ids)
    gb = float(np.abs(mblog - lb).max())
    Ub = npd(mb.lm_head.weight)
    d_margin_b = Ub[TARGET] - Ub[FOIL]
    rb = rfb[rp]
    sig_b = float(np.sqrt(rb.var() + 1e-05))
    gam_b = npd(mb.transformer.ln_f.weight)
    cprojb = npd(mb.transformer.h[0].mlp.c_proj.weight)
    actb = intb[0]['act'][rp]
    w_broken = actb[NA] * cprojb[NA]
    dla_broken = dla_dir_through_lnf(w_broken, gam_b, sig_b, d_margin_b)
    dla_perp_pure = dla_dir_through_lnf(actb[NA] * WGAIN * perp, gam_b, sig_b, d_margin_b)
    leak_err = abs(dla_broken - np.sqrt(1.0 - ALPHA ** 2) * dla_perp_pure)
    a0 = g0 < 1e-09 and gb < 1e-09
    a1 = g_fan < 1e-09
    a2 = abs(dla_ones) < 1e-12 and naive_ones < 1e-12 and (survfrac_ones < 1e-12)
    a3 = d_logit < 1e-09 and d_sigma < 1e-12
    an = abs(dla_ctrl) > 0.01 and 0.5 < shadow_ctrl < 1.5 and (matched < 1e-09)
    ab = leak_err < 1e-12
    ok = a0 and a1 and a2 and a3 and an and ab
    print(f"  (0) recon==model both configs   {max(g0, gb):.1e}   {('OK' if a0 else 'FAIL')}")
    print(f"  (1) signed fan closes           {g_fan:.1e}   {('OK' if a1 else 'FAIL')}")
    print(f"  (2) CLAIM dla==0 & ‖centered‖==0 & survive-frac==0   {max(abs(dla_ones), naive_ones, survfrac_ones):.1e}   {('OK' if a2 else 'FAIL')}")
    print(f"  (3) route-b removal: logits {d_logit:.1e} & σ {d_sigma:.1e} bit-identical (no dilution)   {('OK' if a3 else 'FAIL')}")
    print(f"  (N) matched ⊥𝟙 writer VISIBLE (dla {dla_ctrl:+.3f}, shadow {shadow_ctrl:.3f}, ‖·‖ matched)   {('OK' if an else 'FAIL')}")
    print(f"  (B) broken partial-ones leak == √(1−α²) exactly   {leak_err:.1e}   {('OK' if ab else 'FAIL')}")
    print(f"\n  -> common-mode gate: {('PASS' if ok else 'FAIL')}")
    return ok

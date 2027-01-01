"""dynamics/_breadboard.py — the σ/capture ground-truth plants (gate fixtures, not public reads).

The planted tiny GPT-2s the `--dynamics-check` gate re-builds and reads to certify the σ readers, promoted verbatim
from canon-parallels exp26/28/29/30. Each is an `inert_scaffold`'d frozen net with hand-planted copy heads
(construct/ drawer), so the recon closes machine-zero and the plant IS the answer key (plant → read → residual-0,
the --construct-check model). Nothing here is a reader; these are fixtures."""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
from ..construct.plant import inert_scaffold, inject, set_readout, plant_neuron
from ..construct.attention import plant_copy_head
from ..construct.basis import orthonormal_1ortho
from ..backends.gpt2 import GPT2, gelu_new
V, D, T = (16, 32, 5)
READOUT_GAIN = 4.0

def _scaffold(n_layer, n_pos=64, wpe=None):
    cfg = GPT2Config(vocab_size=V, n_positions=n_pos, n_embd=D, n_layer=n_layer, n_head=1, n_inner=D, tie_word_embeddings=False, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    model = GPT2LMHeadModel(cfg).double().eval()
    return (model, cfg)

def _set_common(model, wte, wpe=None):
    with torch.no_grad():
        model.transformer.wte.weight.copy_(torch.tensor(wte))
        if wpe is None:
            model.transformer.wpe.weight.zero_()
        else:
            model.transformer.wpe.weight.copy_(torch.tensor(wpe))
        for nm, p in model.named_parameters():
            if nm.endswith(('ln_1.weight', 'ln_2.weight', 'ln_f.weight')):
                p.fill_(1.0)
            if nm.endswith(('ln_1.bias', 'ln_2.bias', 'ln_f.bias')):
                p.zero_()
        model.lm_head.weight.copy_(torch.tensor(np.asarray(orthonormal_1ortho(D, V, seeds=list(range(300, 300 + V))), np.float64)))
    inert_scaffold(model)

def capture_atom(magnet_gain=4.0, vscale=1.0):
    """exp26/27 — the σ>0 capture atom. A self-feeding loop token T: its embedding is magnet+payload; a copy head
    copies the payload to r_T; set_readout emits T. r_T ⟂ the token-embedding span, so only the head's write emits T
    (clean control). σ(T) ∝ vscale below saturation (the σ-read is a meter). Returns the model."""
    model, _ = _scaffold(1)
    dirs = np.asarray(orthonormal_1ortho(D, V + 4, seeds=list(range(V + 4))), np.float64)
    magnet, payload, r_T, bg = (dirs[V], dirs[V + 1], dirs[V + 2], dirs[V + 3])
    _set_common(model, 0.5 * dirs[:V])
    inject(model, T, terms=[(1.0, magnet), (1.0, payload)], bg=1.0, bg_dir=bg)
    plant_copy_head(model, 0, 0, qcue=magnet, kcue=magnet, payload=payload, out_dir=r_T, magnet_gain=magnet_gain, vscale=vscale)
    set_readout(model, T, r_T, gain=READOUT_GAIN)
    return model

def count_suppressor(suppress=6.0):
    """exp28 — the σ<0 release. Layer-0 uniform-attention COUNT-suppressor writes −magnet·(T-fraction); layer-1 copy
    head reads the suppressed magnet → r_T. While T's are rare the copy fires (σ>0); as T's accumulate the count
    subtracts the magnet, the copy fails (σ<0). A MEMBERSHIP count (append-only) → one-shot escape (C27). Returns the
    model; the natural primer is [1,2,3,6]."""
    model, _ = _scaffold(2)
    dirs = np.asarray(orthonormal_1ortho(D, V + 4, seeds=list(range(V + 4))), np.float64)
    magnet, payload, r_T, bg = (dirs[V], dirs[V + 1], dirs[V + 2], dirs[V + 3])
    _set_common(model, 0.5 * dirs[:V])
    inject(model, T, terms=[(1.0, magnet), (1.0, payload)], bg=1.0, bg_dir=bg)
    z = np.zeros(D)
    plant_copy_head(model, 0, 0, qcue=z, kcue=z, payload=payload, out_dir=-magnet, magnet_gain=0.0, vscale=suppress)
    plant_copy_head(model, 1, 0, qcue=magnet, kcue=magnet, payload=payload, out_dir=r_T, magnet_gain=4.0, vscale=1.0)
    set_readout(model, T, r_T, gain=4.0)
    return model

def recency_oscillator(ramp=4.0, suppress=8.0, n_pos=64):
    """exp29 — the relaxation OSCILLATOR (C27 by construction). Swaps exp28's membership count for a RECENCY key: a
    positional ramp wpe[t]=ramp·(t/n_pos)·e_r makes a head with query=key=e_r attend recent positions; its value
    reads the T-indicator → recent-T density → −magnet. Recency RESETS when the strike token enters the window, so
    the strike (σ<0) and the re-lock (σ>0) compose into a limit cycle. Returns the model."""
    model, _ = _scaffold(2, n_pos=n_pos)
    dirs = np.asarray(orthonormal_1ortho(D, V + 5, seeds=list(range(V + 5))), np.float64)
    magnet, payload, r_T, bg, e_r = (dirs[V], dirs[V + 1], dirs[V + 2], dirs[V + 3], dirs[V + 4])
    wpe = np.outer(np.arange(n_pos) / n_pos * ramp, e_r)
    _set_common(model, 0.5 * dirs[:V], wpe=wpe)
    inject(model, T, terms=[(1.0, magnet), (1.0, payload)], bg=1.0, bg_dir=bg)
    plant_copy_head(model, 0, 0, qcue=e_r, kcue=e_r, payload=payload, out_dir=-magnet, magnet_gain=1.0, vscale=suppress)
    plant_copy_head(model, 1, 0, qcue=magnet, kcue=magnet, payload=payload, out_dir=r_T, magnet_gain=4.0, vscale=1.0)
    set_readout(model, T, r_T, gain=4.0)
    return model

def hidden_cycle(close_cycle=True):
    """exp30 — the hidden, output-invisible 2-cycle. Head A (u→v), head B (v→u), with u ⟂ v ⟂ lm_head so the (u,v)
    mode circulates across positions via the KV (capture) while the token stream stays default (output-invisible).
    close_cycle=False plants A only (the return leg broken — the exact control). Returns (model, u, v)."""
    model, _ = _scaffold(2)
    lm = np.asarray(orthonormal_1ortho(D, V, seeds=list(range(V))), np.float64)
    rng = np.random.default_rng(0)

    def ortho_to(w, *against):
        w = w - lm.T @ (lm @ w)
        for a in against:
            w = w - w @ a * a
        return w / np.linalg.norm(w)
    u = ortho_to(rng.standard_normal(D))
    v = ortho_to(rng.standard_normal(D), u)
    with torch.no_grad():
        model.transformer.wte.weight.copy_(torch.tensor(0.5 * np.asarray(orthonormal_1ortho(D, V, seeds=list(range(100, 100 + V))), np.float64)))
        model.transformer.wpe.weight.zero_()
        for nm, p in model.named_parameters():
            if nm.endswith(('ln_1.weight', 'ln_2.weight', 'ln_f.weight')):
                p.fill_(1.0)
            if nm.endswith(('ln_1.bias', 'ln_2.bias', 'ln_f.bias')):
                p.zero_()
        model.lm_head.weight.copy_(torch.tensor(lm))
    inert_scaffold(model)
    plant_copy_head(model, 0, 0, qcue=u, kcue=u, payload=u, out_dir=v, magnet_gain=4.0, vscale=1.2)
    if close_cycle:
        plant_copy_head(model, 1, 0, qcue=v, kcue=v, payload=v, out_dir=u, magnet_gain=4.0, vscale=1.2)
    return (model, u, v)
LT_V, LT_D, LT_K = (16, 32, 8)
LT_EPS = 1e-05
LT_A = 3.0
LT_BG = 4.0
LT_THETA = 0.2
LT_TARGET = (1, 3, 6)
LT_A_NULL = 2.0
LT_LOOP, LT_BREAK, LT_NULL = (0, 1, 2)

def lt_coeffs(variant):
    """The read-coefficient vector for the loop / break / null residual variant (closed-form ground truth)."""
    c = np.full(LT_K, LT_A, np.float64)
    if variant == 'break':
        for j in LT_TARGET:
            c[j] = -LT_A
    elif variant == 'null':
        for j in LT_TARGET:
            c[j] = LT_A_NULL
    return c

def lt_sigma(coeffs):
    """The exact LayerNorm σ for a residual x = Σ coeffs[j]·e_j + BG·bg on the 1-orthogonal basis (γ=1, e_j ⟂ 𝟙)."""
    return float(np.sqrt((np.sum(np.asarray(coeffs, np.float64) ** 2) + LT_BG * LT_BG) / LT_D + LT_EPS))

def lt_closed_pre(coeffs):
    """The closed-form pre-activation vector u_j = coeffs[j]/σ − θ (γ=1, β=0, e_j ⟂ 𝟙) — the letter's wall coordinate."""
    return np.asarray(coeffs, np.float64) / lt_sigma(coeffs) - LT_THETA

def letter_transition_plant():
    """[046] — a tiny untied GPT-2 whose scale-4 letter is chart-local: K neurons on a 1-orthogonal basis, each
    reading e_j at threshold θ. Token LT_LOOP self-predicts (a period-1 limit cycle → a frozen revisit); LT_BREAK
    flips the sign on the LT_TARGET axes (k fresh wall-crossings); LT_NULL is sub-threshold on the same axes (0
    crossings). wpe=0 (position-free residual) and γ=1/β=0 make the pre EXACTLY the closed-form u_j. Returns
    (model, E, bg) mirroring `hidden_cycle`; the closed forms are `lt_closed_pre`/`lt_coeffs`/`lt_sigma`."""
    cfg = GPT2Config(vocab_size=LT_V, n_positions=64, n_embd=LT_D, n_layer=1, n_head=1, n_inner=LT_K, tie_word_embeddings=False, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    model = GPT2LMHeadModel(cfg).double().eval()
    dirs = np.asarray(orthonormal_1ortho(LT_D, LT_K + 2, seeds=list(range(1, LT_K + 3))), np.float64)
    E, bg, payload = (dirs[:LT_K], dirs[LT_K], dirs[LT_K + 1])
    with torch.no_grad():
        model.transformer.wpe.weight.zero_()
        for nm, p in model.named_parameters():
            if nm.endswith(('ln_1.weight', 'ln_2.weight', 'ln_f.weight')):
                p.fill_(1.0)
            if nm.endswith(('ln_1.bias', 'ln_2.bias', 'ln_f.bias')):
                p.zero_()
    inert_scaffold(model)
    mlp = model.transformer.h[0].mlp
    for j in range(LT_K):
        plant_neuron(mlp, j, E[j], payload, read_gain=1.0, write_gain=1.0, threshold=LT_THETA)
    inject(model, LT_LOOP, terms=[(LT_A, E[j]) for j in range(LT_K)], bg=LT_BG, bg_dir=bg)
    inject(model, LT_BREAK, terms=[(lt_coeffs('break')[j], E[j]) for j in range(LT_K)], bg=LT_BG, bg_dir=bg)
    inject(model, LT_NULL, terms=[(lt_coeffs('null')[j], E[j]) for j in range(LT_K)], bg=LT_BG, bg_dir=bg)
    rf = np.asarray(GPT2.recon(model, [LT_LOOP])[1], np.float64)[0]
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.weight[LT_LOOP] = torch.tensor(20.0 * (rf - rf.mean()))
    return (model, E, bg)
BB_EPS = 1e-05
BB_D = 12
BB_V = 8
BB_VTOK, BB_WTOK, BB_CTOK = (0, 1, 2)
BB_N0, BB_N1 = (0, 1)
BB_G_R, BB_G_W = (0.6, 1.3)
BB_A, BB_C, BB_P = (1.2, 0.7, 0.9)
BB_G_R2, BB_G_W2 = (0.5, 1.1)
BB_IDS = [BB_CTOK]
_BB_SD = float(np.sqrt(BB_D))
_BB_SIG_LN2 = float(np.sqrt(1.0 + BB_EPS))

def budget_bound_plant(beta, wte_w_axis='e1', second_neuron=False):
    """C30 — a tiny untied GPT-2 with all LayerNorms identity EXCEPT ln_f.bias = β (a FREE conservative floor Φ_C).
    Attention inert + wpe=0 ⇒ the read-position residual depends only on the appended token. Neuron N0 reads v's axis
    e0 and writes onto e2 (a period-1 self-loop: consuming v entrenches v, Γ > 0). `wte_w_axis="e0"` makes w's
    embedding EQUAL v's (the config-closed NULL: Γ=0). `second_neuron` adds the context-keyed D_diss neuron on w's
    axis. β appears NOWHERE in `bb_closed_gamma`. Returns the model. Ported from swarm/budget-bound/atom.py."""
    e0, e1, e2 = [np.asarray(x, np.float64) for x in orthonormal_1ortho(BB_D, 3, seeds=[1, 2, 3])]
    cfg = GPT2Config(vocab_size=BB_V, n_positions=8, n_embd=BB_D, n_layer=1, n_head=1, n_inner=BB_D, tie_word_embeddings=False, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    model = GPT2LMHeadModel(cfg).double().eval()
    with torch.no_grad():
        model.transformer.wpe.weight.zero_()
        model.transformer.wte.weight[BB_VTOK] = torch.tensor(_BB_SD * e0)
        model.transformer.wte.weight[BB_WTOK] = torch.tensor(_BB_SD * (e0 if wte_w_axis == 'e0' else e1))
        model.transformer.wte.weight[BB_CTOK] = torch.zeros(BB_D, dtype=torch.float64)
        for nm, p in model.named_parameters():
            if nm.endswith(('ln_1.weight', 'ln_2.weight', 'ln_f.weight')):
                p.fill_(1.0)
            if nm.endswith(('ln_1.bias', 'ln_2.bias', 'ln_f.bias')):
                p.zero_()
        model.transformer.ln_f.bias.copy_(torch.tensor(np.asarray(beta, np.float64)))
    inert_scaffold(model)
    m = model.transformer.h[0].mlp
    plant_neuron(m, BB_N0, e0, e2, read_gain=BB_G_R, write_gain=BB_G_W, threshold=0.0)
    if second_neuron:
        plant_neuron(m, BB_N1, e1, e2, read_gain=BB_G_R2, write_gain=BB_G_W2, threshold=0.0)
    set_readout(model, BB_VTOK, BB_A * e0 + BB_P * e2, gain=1.0)
    set_readout(model, BB_WTOK, BB_C * e1, gain=1.0)
    return model

def bb_closed_gamma(second_neuron=False):
    """Γ from the plant ALONE (no forward): the β-free closed form (β has already cancelled)."""
    act_v0 = float(gelu_new(np.array([BB_G_R * _BB_SD / _BB_SIG_LN2]))[0])
    sig_v = float(np.sqrt(1.0 + (act_v0 * BB_G_W) ** 2 / BB_D + BB_EPS))
    g_v = (_BB_SD * BB_A + act_v0 * BB_G_W * BB_P) / sig_v
    if not second_neuron:
        sig_w = float(np.sqrt(1.0 + BB_EPS))
        return g_v + _BB_SD * BB_C / sig_w
    act_w1 = float(gelu_new(np.array([BB_G_R2 * _BB_SD / _BB_SIG_LN2]))[0])
    sig_w2 = float(np.sqrt(1.0 + (act_w1 * BB_G_W2) ** 2 / BB_D + BB_EPS))
    return g_v + (_BB_SD * BB_C - act_w1 * BB_G_W2 * BB_P) / sig_w2

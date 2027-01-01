"""feedback/_breadboard_swiglu.py — the ground-truth SwiGLU (llama) plants for `swiglu_loop_jacobian` +
`swiglu_erase_ratio` (gate fixtures), promoted from the atom-swarm breadboard `swarm/swiglu-feedback/`.

Nothing here is a reader; these are fixtures (cf. feedback/_breadboard.py, dynamics/_breadboard.py):

  - the SwiGLU LOOP plant — two mixed SwiGLU neurons (A: gate reads dirA, up reads the always-on background dirF,
    writes s_A·dirA + g_AB·dirB; B symmetric) on an inert llama net with γ=1. The up path reads dirF so the poised
    neuron still participates through its write; the operating residual has NO component on dirB (so the RMS
    Jacobian's −x xᵀ term cannot couple dirA↔dirB), making the closed-form off-diagonal exact and the
    finite-difference Jacobian of the recon's own SwiGLU write map the answer key.
  - the SwiGLU ERASER plant — one SwiGLU neuron reading ĝ (gate=up), writing on a chosen axis; the recon's isolated
    write (full − `recon(remove=('neuron',L,j))`) projected on ĝ is the measured erase fraction.

llama recon==model floors at the HF fp32-RMSNorm upcast ~1e-8 (not a recon bug — the engine's own --contract-check
uses 1e-6 for llama). The reader identities below are all fp64-internal (closed-form vs FD / vs the fp64 recon's own
removal), so they close to machine-zero regardless.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
LlamaConfig = _wb_from_optional_one('transformers', 'LlamaConfig', extra='hf')
LlamaForCausalLM = _wb_from_optional_one('transformers', 'LlamaForCausalLM', extra='hf')
from ..backends.llama import LLAMA, silu
from ..construct.basis import orthonormal_1ortho
SW_D, SW_NIN, SW_V = (32, 16, 16)
SW_LAYER = 0
SW_DEV, SW_POS = (5, 0)
SW_A, SW_B = (0, 1)
SW_RECON_TOL = 1e-06

def _t(v):
    return torch.tensor(np.asarray(v, np.float64))

def _npd(t):
    return t.detach().double().numpy()

def _new_net():
    cfg = LlamaConfig(hidden_size=SW_D, intermediate_size=SW_NIN, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, vocab_size=SW_V, max_position_embeddings=16, rms_norm_eps=1e-06)
    return LlamaForCausalLM(cfg).double().eval()

def _inert_llama(model):
    """Zero attention (q/k/v/o) + every MLP (gate/up/down), γ=1 everywhere, so the forward reduces to the bare
    planting substrate: embed[dev] -> post_ln -> SwiGLU(planted) -> final_ln -> lm_head (x = embed[dev] exactly:
    RoPE has no wpe, attention writes 0 because v=0)."""
    with torch.no_grad():
        for lyr in model.model.layers:
            at = lyr.self_attn
            for proj in (at.q_proj, at.k_proj, at.v_proj, at.o_proj):
                proj.weight.zero_()
                if getattr(proj, 'bias', None) is not None:
                    proj.bias.zero_()
            for proj in (lyr.mlp.gate_proj, lyr.mlp.up_proj, lyr.mlp.down_proj):
                proj.weight.zero_()
                if getattr(proj, 'bias', None) is not None:
                    proj.bias.zero_()
            lyr.input_layernorm.weight.fill_(1.0)
            lyr.post_attention_layernorm.weight.fill_(1.0)
        model.model.norm.weight.fill_(1.0)
    return model

def _plant_swiglu_neuron(model, layer, j, gate_dir, up_dir, write_row):
    """Plant ONE SwiGLU neuron j: gate_proj row j = gate_dir, up_proj row j = up_dir, down_proj col j = write_row.
    (gate/up_proj are [n_inner, d] so a neuron's read is a ROW; down_proj is [d, n_inner] so its write is a COL.)"""
    m = model.model.layers[layer].mlp
    with torch.no_grad():
        m.gate_proj.weight[j, :] = _t(gate_dir)
        m.up_proj.weight[j, :] = _t(up_dir)
        m.down_proj.weight[:, j] = _t(write_row)
    return j

def _inject_llama(model, dev, vec):
    with torch.no_grad():
        model.model.embed_tokens.weight[dev] = _t(vec)
    return np.asarray(vec, np.float64)

def sw_operating_x(model):
    """The recon's own mlp_in at POS (the operating point every read is taken at) = embed[dev] (attention inert)."""
    _lg, _rf, _w, internals = LLAMA.recon(model, [SW_DEV])
    return np.asarray(internals[SW_LAYER]['mlp_in'], np.float64)[SW_POS]

def sw_substrate_gate(model):
    """recon == model at the operating token (before any read)."""
    with torch.no_grad():
        mlog = model(torch.tensor([[SW_DEV]])).logits[0].double().numpy()
    return float(np.abs(mlog - np.asarray(LLAMA.recon(model, [SW_DEV])[0], np.float64)).max())

def build_swiglu_loop(s_A, s_B, g_AB, g_BA, c=1.0, F=2.0):
    """Two mixed SwiGLU neurons wired A↔B; operating residual x = c·dirA + F·dirF (NO dirB component). Returns
    (model, dirsAB [2,d]). Broken plant (g_AB=g_BA=0) ⇒ off-diagonal EXACTLY 0."""
    model = _inert_llama(_new_net())
    dirs = [np.asarray(v, np.float64) for v in orthonormal_1ortho(SW_D, 4, seeds=[1, 2, 3, 4])]
    dirA, dirB, dirF = (dirs[0], dirs[1], dirs[2])
    _plant_swiglu_neuron(model, SW_LAYER, SW_A, gate_dir=dirA, up_dir=dirF, write_row=s_A * dirA + g_AB * dirB)
    _plant_swiglu_neuron(model, SW_LAYER, SW_B, gate_dir=dirB, up_dir=dirF, write_row=s_B * dirB + g_BA * dirA)
    _inject_llama(model, SW_DEV, c * dirA + F * dirF)
    return (model, np.stack([dirA, dirB]))

def fd_swiglu_jacobian(model, layer, dirs, x, h=1e-05):
    """Finite-difference Jacobian of the RECON's OWN SwiGLU write map — the ground truth swiglu_loop_jacobian must
    equal: RMSNorm -> silu(gate)⊙up -> down, central difference (truncation-limited ~1e-10)."""
    lyr = model.model.layers[layer]
    gln = _npd(lyr.post_attention_layernorm.weight)
    gate = _npd(lyr.mlp.gate_proj.weight)
    up = _npd(lyr.mlp.up_proj.weight)
    down = _npd(lyr.mlp.down_proj.weight)
    eps = float(getattr(model.config, 'rms_norm_eps', 1e-06))

    def mlp_write(xrow):
        h2 = xrow / np.sqrt((xrow * xrow).mean() + eps) * gln
        return silu(h2 @ gate.T) * (h2 @ up.T) @ down.T
    k = len(dirs)
    J = np.zeros((k, k))
    for j in range(k):
        deriv = (mlp_write(x + h * dirs[j]) - mlp_write(x - h * dirs[j])) / (2.0 * h)
        for i in range(k):
            J[i, j] = float(deriv @ dirs[i])
    return J

def build_swiglu_eraser(write_gain, write_dir_idx=None, a_inject=1.0, bg=2.0):
    """One SwiGLU neuron j=0: gate=up=ĝ (dirs[0]), writes write_gain·write_dir (default write_dir=ĝ → self-eraser).
    Inject a_inject on ĝ + bg background. Returns (model, ĝ)."""
    model = _inert_llama(_new_net())
    dirs = np.asarray(orthonormal_1ortho(SW_D, 3, seeds=[1, 2, 3]), np.float64)
    ghat, bg_dir = (dirs[0], dirs[1])
    write_dir = ghat if write_dir_idx is None else dirs[write_dir_idx]
    _plant_swiglu_neuron(model, SW_LAYER, 0, ghat, ghat, write_gain * write_dir)
    _inject_llama(model, SW_DEV, a_inject * ghat + bg * bg_dir)
    return (model, ghat)

def measured_swiglu_erase(model, layer, j, ghat, a):
    """The recon's OWN erase fraction on ĝ: Δw_j·ĝ/a, Δw_j = neuron j's isolated write (full − remove), the one
    sanctioned from-weights removal."""
    _l, _rf, wf, _i = LLAMA.recon(model, [SW_DEV])
    _l2, _rf2, wr, _i2 = LLAMA.recon(model, [SW_DEV], remove={('neuron', layer, j)})
    dw = np.asarray(wf['mlp', layer], np.float64)[SW_POS] - np.asarray(wr['mlp', layer], np.float64)[SW_POS]
    return float(dw @ ghat) / a

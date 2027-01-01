"""feedback/_breadboard.py — the ground-truth plants for the loop-Jacobian + erase-ratio readers (gate fixtures).

The planted tiny GPT-2s the `--feedback-check` gate re-builds and reads to certify `loop_jacobian` and
`erase_ratio`, promoted from the atom-swarm breadboards `swarm/loop-jacobian-2x2/` + `swarm/erase-ratio/`. Nothing
here is a reader; these are fixtures (cf. dynamics/_breadboard.py):

  - the JACOBIAN plant — two mixed neurons (A reads dirA writes s_A·dirA + g_AB·dirB; B reads dirB writes
    s_B·dirB + g_BA·dirA) on an inert net with γ=1 and the operating residual on a third axis ⊥ {dirA,dirB}, so the
    closed-form Jacobian entries are exact and the finite-difference Jacobian of the recon's own MLP-write map is
    the answer key.
  - the ERASER plant — one MLP neuron reading ĝ, writing on ĝ (the self-eraser) with a chosen write_gain; the
    recon's isolated write (full − `recon(remove=neuron)`) projected on ĝ is the measured erase fraction.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
from ..construct.plant import inert_scaffold, plant_neuron, inject
from ..construct.basis import orthonormal_1ortho
from ..backends.gpt2 import GPT2, gelu_new
from ..atoms import ln_forward
JAC_V, JAC_D = (8, 24)
JAC_DEV = 0
JAC_A, JAC_B, JAC_LAYER = (0, 1, 0)

def _npd(t):
    return t.detach().double().numpy()

def build_jacobian(dirs, s_A, s_B, g_AB, g_BA, thresh, C):
    """A tiny untied GPT-2, inert, γ=1, operating residual x = C·dirC (⊥ dirA,dirB), two mixed neurons. Returns the
    model. With γ=1 (uniform) J_norm is scalar (1/σ) on span{dirA,dirB}, so J[i,i]=f'(pre_i)·s_i/σ,
    J[0,1]=f'(pre_B)·g_BA/σ, J[1,0]=f'(pre_A)·g_AB/σ exactly."""
    cfg = GPT2Config(vocab_size=JAC_V, n_positions=8, n_embd=JAC_D, n_layer=1, n_head=1, n_inner=JAC_D, tie_word_embeddings=False, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    model = GPT2LMHeadModel(cfg).double().eval()
    dirA, dirB, dirC = dirs
    with torch.no_grad():
        model.transformer.wpe.weight.zero_()
        for nm, p in model.named_parameters():
            if nm.endswith(('ln_1.weight', 'ln_2.weight', 'ln_f.weight')):
                p.fill_(1.0)
            if nm.endswith(('ln_1.bias', 'ln_2.bias', 'ln_f.bias')):
                p.zero_()
    inert_scaffold(model)
    m = model.transformer.h[JAC_LAYER].mlp
    plant_neuron(m, JAC_A, dirA, s_A * dirA + g_AB * dirB, read_gain=1.0, write_gain=1.0, threshold=thresh)
    plant_neuron(m, JAC_B, dirB, s_B * dirB + g_BA * dirA, read_gain=1.0, write_gain=1.0, threshold=thresh)
    inject(model, JAC_DEV, terms=[(C, dirC)], bg=0.0, bg_dir=None)
    return model

def jac_operating_point(model):
    """The recon's own mlp_in / pre at the single position (the operating point every read is taken at)."""
    _lg, _rf, _w, internals = GPT2.recon(model, [JAC_DEV])
    x = np.asarray(internals[JAC_LAYER]['mlp_in'], np.float64)[0]
    pre = np.asarray(internals[JAC_LAYER]['pre'], np.float64)[0]
    return (x, pre)

def fd_jacobian(model, dirs, x, h=1e-05):
    """Finite-difference Jacobian of the RECON's own MLP-write (correction) map — the ground truth loop_jacobian
    must equal: J_fd[i,j] = d(mlp_write(x)·dir_i)/d(state on dir_j), central difference (truncation-limited ~1e-6)."""
    h_ = model.transformer.h[JAC_LAYER]
    ln2w, ln2b = (_npd(h_.ln_2.weight), _npd(h_.ln_2.bias))
    fcW, fcb = (_npd(h_.mlp.c_fc.weight), _npd(h_.mlp.c_fc.bias))
    pjW, pjb = (_npd(h_.mlp.c_proj.weight), _npd(h_.mlp.c_proj.bias))

    def mlp_write(xrow):
        pre = ln_forward(xrow[None], ln2w, ln2b) @ fcW + fcb
        return (gelu_new(pre) @ pjW + pjb)[0]
    k = len(dirs)
    J = np.zeros((k, k))
    for j in range(k):
        deriv = (mlp_write(x + h * dirs[j]) - mlp_write(x - h * dirs[j])) / (2.0 * h)
        for i in range(k):
            J[i, j] = float(deriv @ dirs[i])
    return J
ER_V, ER_D = (12, 32)
ER_L, ER_J = (0, 0)
ER_DEV, ER_POS = (5, 0)

def build_eraser(read_gain=1.0, write_gain=-0.09, threshold=0.3, write_dir_idx=None, a_inject=1.0, bg=1.0):
    """inert_scaffold + inject a known component `a_inject` on ĝ + plant ONE neuron reading ĝ, writing on
    `write_dir_idx` (default = ĝ, the SELF-ERASER) with `write_gain`. 1-orthogonal dirs so the LN mean-artifact
    vanishes (ĝ_controller == the planted axis exactly). Returns (model, ĝ)."""
    cfg = GPT2Config(vocab_size=ER_V, n_positions=16, n_embd=ER_D, n_layer=1, n_head=1, n_inner=ER_D, tie_word_embeddings=False, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    model = GPT2LMHeadModel(cfg).double().eval()
    dirs = np.asarray(orthonormal_1ortho(ER_D, 4, seeds=[1, 2, 3, 4]), np.float64)
    ghat, bg_dir = (dirs[0], dirs[1])
    write_dir = ghat if write_dir_idx is None else dirs[write_dir_idx]
    with torch.no_grad():
        model.transformer.wpe.weight.zero_()
        for nm, p in model.named_parameters():
            if nm.endswith(('ln_1.weight', 'ln_2.weight', 'ln_f.weight')):
                p.fill_(1.0)
            if nm.endswith(('ln_1.bias', 'ln_2.bias', 'ln_f.bias')):
                p.zero_()
    inert_scaffold(model)
    inject(model, ER_DEV, terms=[(a_inject, ghat)], bg=bg, bg_dir=bg_dir)
    plant_neuron(model.transformer.h[ER_L].mlp, ER_J, read_dir=ghat, write_dir=write_dir, read_gain=read_gain, write_gain=write_gain, threshold=threshold)
    return (model, ghat)

def measured_ratio(model, ids, ghat, a):
    """The recon's OWN erase fraction on ĝ: Δw_j·ĝ / a, Δw_j = neuron J's isolated write (full − remove) — the one
    sanctioned from-weights removal (`recon(remove=('neuron',L,J))`)."""
    _l, _rf, wf, _i = GPT2.recon(model, list(ids))
    _l2, _rf2, wr, _i2 = GPT2.recon(model, list(ids), remove={('neuron', ER_L, ER_J)})
    dw = np.asarray(wf['mlp', ER_L], np.float64)[ER_POS] - np.asarray(wr['mlp', ER_L], np.float64)[ER_POS]
    return float(dw @ ghat) / a
REP_A, REP_B, REP_C = (0, 1, 2)
REP_THRESH = -0.5
REP_DECAY = 0.5

def build_repressilator(dirs, g, break_edge=False):
    """A tiny inert untied GPT-2 (γ=1, operating residual x = √D·dirOP ⊥ {dirA,dirB,dirC}) with three neurons in a
    cyclic inhibitory ring: A reads dirA writes −g·dirB, B reads dirB writes −g·dirC, C reads dirC writes −g·dirA.
    `dirs` = [dirA, dirB, dirC, dirOP] (1-orthogonal). `break_edge=True` cuts C's return leg (feed-forward CHAIN =
    the null: triangular Jacobian, purely REAL spectrum). Returns the model; read with `jac_operating_point` (DEV=0)
    + `loop_jacobian` at k=3 over dirs[:3]."""
    cfg = GPT2Config(vocab_size=JAC_V, n_positions=8, n_embd=JAC_D, n_layer=1, n_head=1, n_inner=JAC_D, tie_word_embeddings=False, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    model = GPT2LMHeadModel(cfg).double().eval()
    dirA, dirB, dirC, dirOP = dirs
    with torch.no_grad():
        model.transformer.wpe.weight.zero_()
        for nm, p in model.named_parameters():
            if nm.endswith(('ln_1.weight', 'ln_2.weight', 'ln_f.weight')):
                p.fill_(1.0)
            if nm.endswith(('ln_1.bias', 'ln_2.bias', 'ln_f.bias')):
                p.zero_()
    inert_scaffold(model)
    m = model.transformer.h[JAC_LAYER].mlp
    plant_neuron(m, REP_A, dirA, -g * dirB, read_gain=1.0, write_gain=1.0, threshold=REP_THRESH)
    plant_neuron(m, REP_B, dirB, -g * dirC, read_gain=1.0, write_gain=1.0, threshold=REP_THRESH)
    write_C = np.zeros(JAC_D) if break_edge else -g * dirA
    plant_neuron(m, REP_C, dirC, write_C, read_gain=1.0, write_gain=1.0, threshold=REP_THRESH)
    inject(model, JAC_DEV, terms=[(float(np.sqrt(JAC_D)), dirOP)], bg=0.0, bg_dir=None)
    return model

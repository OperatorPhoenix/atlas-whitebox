"""ln-scale-channel — MECHANISM atom (the run-3 scout find, atom-swarm lift): the TWO control channels of a
neuron's pre-activation — the NUMERATOR (read) vs the LN SCALE (denominator).

`u_j = numerator_j/σ(x) + c0_j` (`preact_channels`, factoring A28). An upstream writer ORTHOGONAL to the
target neuron's folded read axis contributes EXACTLY 0 to the numerator, yet changes u by inflating σ
(‖branch input‖ grows → σ grows → u shrinks): `Δu_j == (embed·gc_j)·(1/σ_2 − 1/σ_1)`, the change riding σ
ALONE. Grounds ATLAS_MAP scale-3 ("the corps is absent from u's NUMERATOR AND its SCALE term — two
non-interacting control surfaces [043+045]"), previously only MEASURED on real models, here a PLANTED
breadboard read machine-zero. Certifies the lifted `readers.preact_channels`. (This σ is the pre-MLP LN
denominator, DISTINCT from `dynamics/sigma`'s token self-gain σ(w).)
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
from ..backends.gpt2 import GPT2
from ..construct.plant import inert_scaffold, plant_neuron, inject
from ..construct.basis import orthonormal_1ortho
from ..readers import preact_channels
D, NH, NINNER, J = (16, 1, 16, 5)
BG, S, THETA, T, RG, DEV = (8.0, 6.0, 1.0, 10.0, 1.0, 3)
IDS, RPOS, LAYER = ([3], 0, 1)

def _set_lns_identity(model):
    with torch.no_grad():
        for nm, p in model.named_parameters():
            if nm.endswith(('ln_1.weight', 'ln_2.weight', 'ln_f.weight')):
                p.fill_(1.0)
            if nm.endswith(('ln_1.bias', 'ln_2.bias', 'ln_f.bias')):
                p.zero_()

def _build(writer_dir_key, t):
    GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
    GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
    cfg = GPT2Config(vocab_size=16, n_positions=64, n_embd=D, n_layer=2, n_head=NH, n_inner=NINNER, tie_word_embeddings=False, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    model = GPT2LMHeadModel(cfg).double().eval()
    dirs = np.asarray(orthonormal_1ortho(D, 4, seeds=[31, 32, 33, 34]), np.float64)
    r, o, bg_dir, out = (dirs[0], dirs[1], dirs[2], dirs[3])
    with torch.no_grad():
        model.transformer.wpe.weight.zero_()
    _set_lns_identity(model)
    inert_scaffold(model)
    plant_neuron(model.transformer.h[LAYER].mlp, J, read_dir=r, write_dir=out, read_gain=RG, write_gain=1.0, threshold=THETA)
    inject(model, DEV, terms=[(S, r)], bg=BG, bg_dir=bg_dir)
    writer_dir = o if writer_dir_key == 'o' else r
    with torch.no_grad():
        model.transformer.h[0].mlp.c_proj.bias.copy_(torch.tensor(t * writer_dir))
    return model

def _read(model):
    with torch.no_grad():
        mlog = model(torch.tensor([IDS])).logits[0].double().numpy()
    recon_out = GPT2.recon(model, IDS)
    g0 = float(np.abs(mlog - np.asarray(recon_out[0], np.float64)).max())
    ch = preact_channels(model, IDS, RPOS, LAYER, backend=GPT2, recon_out=recon_out)
    return dict(g0=g0, err=ch['err'], sigma=ch['sigma'], u=float(ch['pre'][J]), embed_numer=float(ch['component_numerator']['embed'][J]), total_numer=float(ch['numerator'][J]), o_numer=float(ch['component_numerator']['mlp', 0][J]))

def check():
    print('=== ln-scale-channel gate: numerator (read) vs LN-scale (denominator) — two non-interacting control surfaces of u_j ===\n')
    ok = True
    c0 = _read(_build('o', 0.0))
    cT = _read(_build('o', T))
    g0 = max(c0['g0'], cT['g0'])
    a0 = g0 < 1e-09
    ok = ok and a0
    print(f"  (G0) recon==model both configs   {g0:.1e}   {('OK' if a0 else 'FAIL')}")
    g1 = max(c0['err'], cT['err'])
    a1 = g1 < 1e-09
    ok = ok and a1
    print(f"  (G1) A28 identity Σacct+c0==pre   {g1:.1e}   {('OK' if a1 else 'FAIL')}")
    g2 = abs(cT['o_numer'])
    a2 = g2 < 1e-12
    ok = ok and a2
    print(f"  (G2) ⊥-writer numerator == 0 (READ channel closed to a perp writer)   {g2:.1e}   {('OK' if a2 else 'FAIL')}")
    g2b = abs(cT['total_numer'] - c0['total_numer'])
    a2b = g2b < 1e-09
    ok = ok and a2b
    print(f"  (G2b) total numerator config-invariant (the read channel never moved)   {g2b:.1e}   {('OK' if a2b else 'FAIL')}")
    du_recon = cT['u'] - c0['u']
    du_pred = c0['embed_numer'] * (1.0 / cT['sigma'] - 1.0 / c0['sigma'])
    g3 = abs(du_recon - du_pred)
    dsig = cT['sigma'] - c0['sigma']
    a3 = g3 < 1e-09 and abs(du_recon) > 0.001 and (dsig > 0.001)
    ok = ok and a3
    print(f"  (G3) Δu == (embed·gc_J)·(1/σ_T − 1/σ_0) [SIGMA-ALONE]   {g3:.1e}  (Δu {du_recon:+.4f}, Δσ {dsig:+.4f})   {('OK' if a3 else 'FAIL')}")
    n0 = _read(_build('r', 0.0))
    nT = _read(_build('r', T))
    null_mismatch = abs(nT['u'] - n0['u'] - n0['embed_numer'] * (1.0 / nT['sigma'] - 1.0 / n0['sigma']))
    numer_moved = abs(nT['total_numer'] - n0['total_numer'])
    an = abs(nT['o_numer']) > 0.001 and null_mismatch > 0.001 and (numer_moved > 0.001)
    ok = ok and an
    print(f"  (N) writer ALONG r: read channel OPEN (numer moved {numer_moved:.2f}), sigma-alone WRONG (mismatch {null_mismatch:.2f})   {('OK' if an else 'FAIL')}")
    brk = _read(_build('o', 0.0))
    ab = abs(brk['sigma'] - c0['sigma']) < 1e-12 and abs(brk['u'] - c0['u']) < 1e-12
    ok = ok and ab
    print(f"  (B) t=0: no dilution (Δσ, Δu machine-zero)   {('OK' if ab else 'FAIL')}")
    print(f"\n  -> ln-scale-channel gate: {('PASS' if ok else 'FAIL')}")
    return ok

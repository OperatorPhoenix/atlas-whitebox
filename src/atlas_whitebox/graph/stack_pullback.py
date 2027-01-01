"""graph/stack_pullback.py — the complete cross-position margin pullback (the FM.163 object
exposed for EVERY source position; the s50 payment on grain-0 row 84's executable half).

FM §10.10.8 names the gap exactly: the certified GPT-2 slice (FM.172/FM.173,
`gpt2_chain_fn`/`margin_pullback`) "does not expose the complete cross-position K_qp".
The derivation ALREADY EXISTS — FM.161 (the serial/parallel complete position blocks),
FM.162 (the whole-stack recursion `K_qp` with the STRUCTURAL causal zero and the
determinant factorizations), FM.163 (the pair-margin normal
`n_{p←(q,v,u)} = K_qpᵀ J_Nf(R_qᵀ)ᵀ (U_v − U_u)ᵀ`) — a napkin-0j catch: the register row
pointed at the slice, not at §10.10.4–.5. This reader pays the EXECUTABLE half at the
margin coordinate: one exact-autograd backward on `inputs_embeds` returns the FM.163 rows
`{n_p}` for ALL p simultaneously (the composite through `J_Nf` and the readout contrast —
no hook, no intervention: autograd on the native declared forward is exact arithmetic on
the declared program).

Attention contexts are the house contract (napkin 0): gpt2 = EAGER; GPTNeoX =
`sdpa_kernel([MATH])` (its eager upcasts attention to fp32 and breaks the fp64 grade).
fp64 end-to-end; the model's dtype is asserted, never silently cast.

NOT this reader (typed remainders, each named in the register row): the residual-grain
`K_qp` itself (pre-`ln_f` access needs the torch-recon extension of the FM.172 slice
machinery), FM.164's expected-return `G_qp`, the Llama/ViT family cells (the llama
`build_tiny` arm is the struck-P13 lane's object), and the multi-layer no-bypass
decomposition (§10.10.8's own scope note).
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np

def _eager(model):
    model.config._attn_implementation = 'eager'
    for mod in model.modules():
        if hasattr(mod, 'config'):
            mod.config._attn_implementation = 'eager'

def _embed(model, seq):
    torch = _wb_import_optional('torch', extra='torch')
    ids = torch.tensor([list(map(int, seq))], dtype=torch.long)
    tr = model.transformer if hasattr(model, 'transformer') else model.gpt_neox
    if hasattr(tr, 'wte'):
        E = tr.wte(ids)
    else:
        E = tr.embed_in(ids)
    return E.detach().to(torch.float64)

def margin_pullback_full(model, seq, q, v, u, *, family='gpt2'):
    """The FM.163 rows for EVERY source position: n_p = d(logit_v − logit_u at position q)
    / d(inputs_embeds row p), one exact-autograd backward. Returns (T, D) float64 numpy.
    `family` fixes the attention context per the house contract."""
    torch = _wb_import_optional('torch', extra='torch')
    p0 = next(model.parameters())
    if p0.dtype != torch.float64:
        raise ValueError('the fp64 grade is asserted, never cast — pass a .double() model')
    model.eval()
    E = _embed(model, seq).requires_grad_(True)

    def run():
        out = model(inputs_embeds=E)
        margin = out.logits[0, int(q), int(v)] - out.logits[0, int(q), int(u)]
        g, = torch.autograd.grad(margin, E)
        return g[0].detach().numpy()
    if family == 'gpt2':
        _eager(model)
        return run()
    if family == 'neox':
        SDPBackend = _wb_from_optional_one('torch.nn.attention', 'SDPBackend', extra='torch')
        sdpa_kernel = _wb_from_optional_one('torch.nn.attention', 'sdpa_kernel', extra='torch')
        with sdpa_kernel([SDPBackend.MATH]):
            return run()
    raise ValueError(f'family {family!r} not admitted (gpt2/neox; llama/vit are typed remainders — see the module docstring)')

def margin_fd(model, seq, q, v, u, p, d, eps, *, family='gpt2'):
    """Central-difference validation of the pullback along direction `d` at row `p`
    (machinery for the gate, never the reader)."""
    torch = _wb_import_optional('torch', extra='torch')

    def margin_at(E):
        with torch.no_grad():
            out = model(inputs_embeds=E)
            return float(out.logits[0, int(q), int(v)] - out.logits[0, int(q), int(u)])

    def run():
        E0 = _embed(model, seq)
        dt = torch.tensor(np.asarray(d, dtype=np.float64))
        Ep = E0.clone()
        Ep[0, int(p)] += eps * dt
        Em = E0.clone()
        Em[0, int(p)] -= eps * dt
        return (margin_at(Ep) - margin_at(Em)) / (2.0 * eps)
    if family == 'gpt2':
        _eager(model)
        return run()
    if family == 'neox':
        SDPBackend = _wb_from_optional_one('torch.nn.attention', 'SDPBackend', extra='torch')
        sdpa_kernel = _wb_from_optional_one('torch.nn.attention', 'sdpa_kernel', extra='torch')
        with sdpa_kernel([SDPBackend.MATH]):
            return run()
    raise ValueError(f'family {family!r} not admitted')

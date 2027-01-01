"""graph/stack_kqp.py — the residual-grain stack Jacobian K_qp and the expected-return loop
operator G_qp, exposed as exact-autograd ACTION ROWS (the s52 census-F1 payment on grain-0
row 84's ONE named executable gap: the [269]-certified seeds `kqp_residual_reader` +
`gqp_expected_return`; frozen contract STACK_KQP_INSTANTIATION_S52.md).

The derivation ALREADY EXISTS; this module pays only the executable half.

  FM.161  the complete serial/parallel position blocks (the M_q A_qr serial route vs the
          NeoX parallel law; an attention/bias write reshaped by the SAME-layer serial MLP
          but not the parallel one).
  FM.162  the whole-stack recursion K_qp = dR_q^T / d(X^0_p)^T with the STRUCTURAL causal
          zero (q < p  =>  K_qp = 0 for the causal decoder families; the block operators are
          block lower triangular, so the sum reduces to r = p..q). R_q is the PRE-final-norm
          residual at output position q.
  FM.163  the pair-margin normal n_{p<-(q,v,u)} = K_qp^T J_Nf(R_q^T)^T (U_v - U_u)^T (its
          executable landed s50 as graph/stack_pullback.margin_pullback_full; this module
          recomposes it from the K_qp rows plus the terminal factor, the gate's cell 4 tie).
  FM.164  G_qp = J_return(R_q^T) K_qp in R^{DxD} — the smooth expected-token loop operator,
          mapping an initial-residual direction at p to an expected-return embedding direction
          at q. Neither injection_response nor vocab_return currently returns it.
  FM.143  the smooth untruncated positive-temperature return: p(x) = softmax((U N_f(x)+b^U)/T_s),
          return(x) = E^T p(x), with E in R^{VxD} the INPUT token-embedding matrix (wte / embed_in
          — NOT the readout U unless weights are tied).
  FM.144  its Jacobian J_return = (1/T_s) E^T (diag(p) - p p^T) U J_Nf(x). THE RECORDED CAVEAT,
          PAID HERE: a fixed unembed bias b^U has zero DIRECT derivative but moves p and hence
          the softmax Jacobian, so the return is wrong for a biased readout if the bias is
          dropped from the operating point. This module reads the return off the model's OWN
          native logits (which carry b^U by construction), so the bias sits at the operating
          point with no separate bookkeeping.
  FM.147  the same-axis contraction g_q(d) = d^T G_qp d, and the rank-one PROJECTOR IMPOSTOR
          j_q k_q = d^T J_q P_d K_qp d (the two separate readers' product) whose deficit from
          the true loop is d^T J_q (I_D - P_d) K_qp d (FM.148) — a permanent gate adversary.

THE ONE RULE OF EVIDENCE. Both readers are ONE exact-autograd backward on the native declared
forward's `inputs_embeds` (the s50 stack_pullback pattern) — no hook, no intervention: autograd
on the native program is exact arithmetic on the declared program.

  R_q (pre-final-norm) is NOT exposed by any native output — output_hidden_states' last entry is
  POST-final-norm (the J-lens / HF ln_f-index gotcha) and its interior entries are block INPUTS,
  so the last block's OUTPUT (= R_q) is absent. This module recovers R_q by re-running the model's
  OWN final block module on the differentiable native block-input (output_hidden_states), which
  ties the house from-weights reconstruction's pre-final-norm residual to machine grain (the gate's
  cell 3). The reader's R_q is therefore the model's own native computation, never a capture-hook
  read (the atoms.py doctrine: a capture is legitimate only as an answer-key REFERENCE, never as
  the evidence a read produces).

  The return G reader needs no residual re-run: return(R_q) depends on R_q only through the native
  logits, and (U N_f(R_q) + b^U)/T_s == logits_q / T_s exactly, so return(R_q) = E^T softmax(
  logits_q / T_s) off the model's own logit row.

Attention contexts are the house contract (napkin 0): gpt2 = EAGER; GPTNeoX = sdpa_kernel([MATH])
(its eager upcasts attention to fp32 and breaks the fp64 grade). fp64 end-to-end; the model dtype
is asserted, never silently cast. llama / vit are TYPED REFUSALS (per-sibling remainders that
cannot be prepaid; the RMSNorm gauge and the ViT non-causal block are their own coverage debts).

NOT this reader (typed, carried per the contract's NONCLAIMS): the FM.146 selector/pathwise object
(the return is FM's own smooth surrogate); the multi-layer no-bypass decomposition; the llama/vit
family cells; any object at a grain beyond the declared action reads. vocab_return / injection_response
are untouched — this module is their missing composite, not their replacement.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np

def _eager(model):
    """Pin gpt2 to EAGER attention (the fp64 grade; flash/sdpa has no CPU 2nd-derivative path)."""
    model.config._attn_implementation = 'eager'
    for mod in model.modules():
        if hasattr(mod, 'config'):
            mod.config._attn_implementation = 'eager'
_ADMITTED = ('gpt2', 'neox')

def _check_family(family):
    """Typed refusal for the per-sibling remainders (llama RMSNorm gauge, ViT non-causal block) — they
    cannot be prepaid; raised BEFORE any family-specific lookup so the refusal is a clean ValueError."""
    if family not in _ADMITTED:
        raise ValueError(f'family {family!r} not admitted (gpt2/neox; llama/vit are typed remainders — the RMSNorm gauge and the ViT non-causal block are their own coverage debts)')

def _hidden(model):
    """D — the residual width (gpt2 config: n_embd; neox config: hidden_size)."""
    cfg = model.config
    return cfg.n_embd if hasattr(cfg, 'n_embd') else cfg.hidden_size

def _assert_fp64(model):
    torch = _wb_import_optional('torch', extra='torch')
    p0 = next(model.parameters())
    if p0.dtype != torch.float64:
        raise ValueError('the fp64 grade is asserted, never cast — pass a .double() model')

def _embed(model, seq):
    """The native INPUT embedding rows (fp64, detached) for token-id list `seq` — the leaf the
    exact-autograd backward differentiates. gpt2: wte; neox: embed_in (no learned positions)."""
    torch = _wb_import_optional('torch', extra='torch')
    ids = torch.tensor([list(map(int, seq))], dtype=torch.long)
    tr = model.transformer if hasattr(model, 'transformer') else model.gpt_neox
    E = tr.wte(ids) if hasattr(tr, 'wte') else tr.embed_in(ids)
    return E.detach().to(torch.float64)

def _input_embed_matrix(model, family):
    """E in R^{VxD}: the INPUT token-embedding matrix (FM.143 — NOT the readout unless tied).
    Returned as a live fp64 torch tensor (a model parameter view)."""
    torch = _wb_import_optional('torch', extra='torch')
    _check_family(family)
    if family == 'gpt2':
        return model.transformer.wte.weight.to(torch.float64)
    return model.gpt_neox.embed_in.weight.to(torch.float64)

def _final_norm(model, family):
    """The model's OWN final-norm module (N_f) — used only by the gate's recomposition / impostor
    machinery (the main G reader takes N_f implicitly through the native logits)."""
    _check_family(family)
    if family == 'gpt2':
        return model.transformer.ln_f
    return model.gpt_neox.final_layer_norm

def _unembed(model, family):
    """U in R^{VxD}: the readout matrix (fp64 torch), for the gate machinery."""
    torch = _wb_import_optional('torch', extra='torch')
    _check_family(family)
    if family == 'gpt2':
        return model.lm_head.weight.to(torch.float64)
    return model.embed_out.weight.to(torch.float64)

def _pre_final_residual(model, E, family):
    """R (T, D) torch, DIFFERENTIABLE on `E`: the pre-final-norm residual at every output position,
    recovered by re-running the model's OWN last block on the native differentiable block-input.

    output_hidden_states gives the L block INPUTS x_0..x_{L-1} plus the POST-final-norm state
    (hs[-1]); the last block's OUTPUT (= R) is absent (FM's ln_f-index gotcha). Re-running block L-1
    on hs[L-1] reconstructs R through the model's own module — the same native-program epistemic
    status as `model(inputs_embeds=E)`, tied to the house recon at machine grain (gate cell 3)."""
    torch = _wb_import_optional('torch', extra='torch')
    out = model(inputs_embeds=E, output_hidden_states=True)
    hs = out.hidden_states
    if family == 'gpt2':
        L = model.config.n_layer
        R = model.transformer.h[L - 1](hs[L - 1])[0]
        return R[0]
    ne = model.gpt_neox
    L = model.config.num_hidden_layers
    xin = hs[L - 1]
    n = xin.shape[1]
    pos_ids = torch.arange(n).unsqueeze(0)
    pe = ne.rotary_emb(xin, pos_ids)
    mask = torch.full((n, n), float('-inf'), dtype=xin.dtype).triu(1).reshape(1, 1, n, n)
    o = ne.layers[L - 1](xin, attention_mask=mask, position_ids=pos_ids, position_embeddings=pe)
    R = o[0] if isinstance(o, tuple) else o
    return R[0]

def _run_family(model, family, fn):
    """Execute `fn()` under the family's house attention context (gpt2 EAGER; neox MATH-sdpa).
    llama / vit are TYPED REFUSALS (per-sibling remainders — cannot be prepaid)."""
    _check_family(family)
    if family == 'gpt2':
        _eager(model)
        return fn()
    SDPBackend = _wb_from_optional_one('torch.nn.attention', 'SDPBackend', extra='torch')
    sdpa_kernel = _wb_from_optional_one('torch.nn.attention', 'sdpa_kernel', extra='torch')
    with sdpa_kernel([SDPBackend.MATH]):
        return fn()

def kqp_rows(model, seq, q, r, *, family='gpt2'):
    """The residual-grain K_qp ACTION ROWS (FM.162): row p is r^T K_qp = d(r . R_q) / d(E_p) for
    EVERY source position p in ONE exact-autograd backward, where R_q is the PRE-final-norm residual
    at output position q and E_p is initial-residual row p (the native `inputs_embeds` leaf).

    Returns (T, D) float64 numpy. By the FM.162 block-triangularity the rows for p > q are EXACTLY
    0.0 on the causal decoder families (the STRUCTURAL causal zero, read at machine grain). `r` is a
    length-D read covector (numpy / list), used as fp64. `family` fixes the house attention context."""
    torch = _wb_import_optional('torch', extra='torch')
    _check_family(family)
    _assert_fp64(model)
    model.eval()
    r_t = torch.as_tensor(np.asarray(r, dtype=np.float64))
    if r_t.shape[-1] != _hidden(model):
        raise ValueError(f'read covector r has length {int(r_t.shape[-1])}, want D={_hidden(model)} (the residual width)')

    def run():
        E = _embed(model, seq).requires_grad_(True)
        R = _pre_final_residual(model, E, family)
        scalar = r_t @ R[int(q)]
        g, = torch.autograd.grad(scalar, E)
        return g[0].detach().numpy()
    return _run_family(model, family, run)

def gqp_rows(model, seq, q, r, *, family='gpt2', temp=1.0):
    """The expected-return G_qp ACTION ROWS (FM.164): row p is r^T G_qp = d(r . return(R_q)) / d(E_p)
    for every p in ONE exact-autograd backward, where return(R_q) = E^T softmax(logits_q / T_s) is the
    FM.143 smooth expected-token embedding (E the INPUT embedding matrix) taken off the model's OWN
    native logit row logits_q = U N_f(R_q) + b^U. Reading the return off native logits places the
    unembed bias b^U at the operating point automatically — the FM.144 caveat PAID, not inherited.

    Returns (T, D) float64 numpy; rows for p > q are EXACTLY 0.0 (the FM.162 causal zero, inherited
    through the return composite). `temp` = T_s > 0."""
    torch = _wb_import_optional('torch', extra='torch')
    _check_family(family)
    _assert_fp64(model)
    model.eval()
    if not float(temp) > 0.0:
        raise ValueError('temp (T_s) must be strictly positive')
    r_t = torch.as_tensor(np.asarray(r, dtype=np.float64))
    E_emb = _input_embed_matrix(model, family)

    def run():
        E = _embed(model, seq).requires_grad_(True)
        logits_q = model(inputs_embeds=E).logits[0, int(q)]
        p = torch.softmax(logits_q / float(temp), dim=-1)
        ret = E_emb.t() @ p
        scalar = r_t @ ret
        g, = torch.autograd.grad(scalar, E)
        return g[0].detach().numpy()
    return _run_family(model, family, run)

def kqp_block(model, seq, q, p, *, family='gpt2'):
    """The dense D x D block K_qp at a single (q, p) — D action-row backwards over the standard basis
    (gate / tiny use only; NOT owed, and never the locate path). Row a is e_a^T K_qp at source p, so
    the returned matrix M has M[a] = (e_a^T K_qp)_p  =>  M = K_qp^T. Returns (D, D) float64 numpy."""
    D = _hidden(model)
    rows = np.empty((D, D), dtype=np.float64)
    for a in range(D):
        e = np.zeros(D, dtype=np.float64)
        e[a] = 1.0
        rows[a] = kqp_rows(model, seq, q, e, family=family)[int(p)]
    return rows

def gqp_block(model, seq, q, p, *, family='gpt2', temp=1.0):
    """The dense D x D block G_qp^T at a single (q, p) — the return analogue of `kqp_block`
    (gate / tiny use only). M[a] = (e_a^T G_qp)_p, so M = G_qp^T. Returns (D, D) float64 numpy."""
    D = _hidden(model)
    rows = np.empty((D, D), dtype=np.float64)
    for a in range(D):
        e = np.zeros(D, dtype=np.float64)
        e[a] = 1.0
        rows[a] = gqp_rows(model, seq, q, e, family=family, temp=temp)[int(p)]
    return rows

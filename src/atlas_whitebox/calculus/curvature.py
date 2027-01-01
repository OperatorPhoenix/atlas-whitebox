"""The curvature reader — the SECOND-ORDER sibling of F2 (the exact gradient).

The loss/edit calculus (F2–F5) reads the exact GRADIENT and the exact loss-from-an-edit. This reads the
exact HESSIAN of the loss in EDIT / CALIBRATION space (the per-neuron write-gains — the `scaled_writes`
edit expressed as a gain vector `s`, `s=1` the identity), and its spectrum: a FUNCTIONAL (pinned,
large-eigenvalue) subspace + a GAUGE (null, ~0-eigenvalue) subspace = the RE-SETTLEMENT freedom
(null(H)). Autograd double-backward of the exact forward's loss is a from-weights, deterministic, exact
quantity — no hook, no ablation — so it is a NATIVE read (the curvature analog of `closed_form`'s F2
gradient; the forward is `functional_call` on the weight-scaled model, recomputed from the weights).

The OBJECTIVE is FIRST-CLASS (the 086/088 finding — the Hessian is objective-specific: teacher-forced
loss for single-step computation, the generation/loop loss for regulators): the caller supplies
`logits_to_loss`, so the same reader reads TF-curvature or loop-curvature of the SAME calibration.

Readers:
  - `gain_loss`            — build loss_of_s (the scaled_writes edit in gain space → forward → scalar loss);
                             single-param OR multi-param (a list of (name, idx) pairs → the cross-layer block
                             Hessian, the 088 `tf_bracket.loss_of_s` form, lifted native)
  - `param_curvature`      — the exact (gradient, Hessian) at s (autograd, symmetrized)
  - `curvature_spectrum`   — eig / λ_max·min / functional-dim / gauge-dim+frac / effective rank / eigvecs.
                             ORDER CONTRACT (ENGINE FIX 2, FM.395/FM.746): `evals`/`evecs`/`score` come
                             back in ONE declared order — ASCENDING BY THE CLASSIFICATION SCORE (signed λ,
                             or |λ| under `abs_eig=True`) — so `evecs[:, -1]` really is the top functional
                             mode and `evecs[:, :gauge_dim]` really is the gauge basis. `eig` stays
                             signed-DESCENDING and is NOT column-paired with `evecs`.
  - `edit_decompose`       — split a calibration edit into functional (predictable ½δᵀHδ) + gauge (free);
                             masks on the convention the spectrum was CLASSIFIED with (FM.396 fix)
  - `forecast_edit`        — the 2nd-order Taylor loss forecast g·δ + ½δᵀHδ (the manipulation standard)
  - `directional_series` / `directional_coeffs` / `third_directional` / `vhv` — the THIRD-order rung
                             (Stage-3's first step, session 14; extended to D4 + arbitrary order session 20
                             for the Stage-3 BOUND): the exact 0th..Nth directional derivatives of L along
                             an edit direction v (one more backward per order past the double-backward), so
                             the O(δ³) truncation COEFFICIENT of the warranty is a READ — |R(α)| ≈ |D3|·α³/6
                             becomes an a-priori ESTIMATE; `directional_series` returns (L0,D1,D2,D3,D4) —
                             the D4 the between-samples Lipschitz slack of the path-sup BOUND needs;
                             `directional_coeffs(order)` the arbitrary-order engine (order=5 feeds the
                             `warranty_radius` Domb–Sykes ρ_v). Ties: the banked [098]/[100] pred-vs-actual
                             residuals scale ~α³ — the tie experiment reads D3 at those banked directions.
                             Degenerate orders return EXACT 0.0 by construction (an at-most-quadratic loss
                             has a constant vᵀHv with no graph; an exact CUBIC has D4≡0; a QUARTIC D5≡0).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
functional_call = _wb_from_optional_one('torch.func', 'functional_call', extra='torch')

def gain_loss(model, param_name, idx=None, logits_to_loss=None, inputs=None, read_pos=-1, axes=None):
    """Return a differentiable `loss_of_s`: scale the gain-axis slices[idx] of `param_name` by the gain
    vector `s` (the `scaled_writes` edit in gain space; s=1 the identity), run the forward FROM THE WEIGHTS
    (`functional_call`, no hook), and map the read-position logits → a scalar via `logits_to_loss`.

    THE GAIN AXIS (`axes`, the neox unblock): which axis of the param the per-gain scaling runs over — the
    param layout is BACKEND-SPECIFIC (gpt2 Conv1D `c_proj.weight` is [n_inner, d], neuron writes are ROWS
    → axis 0; neox Linear `dense_4h_to_h.weight` is [d, n_inner], neuron writes are COLUMNS → axis 1;
    `developmental.mlp_write_gain_axis(backend)` is the registry). `axes` = None (axis 0 for every pair —
    BIT-IDENTICAL to the pre-`axes` behavior), an int (that axis for every pair), or a per-pair list.
    Gated: `--diff-check` neox cells (7)/(8) — cell (8) ties `loss_of_s` to an explicitly column-scaled
    model, the tie that catches a wrong axis.

    MULTI-PARAM (the [088] `tf_bracket.loss_of_s` form, lifted native): pass `param_name` as a LIST of
    `(name, idx)` pairs and leave `idx` None. `s` is then the CONCATENATION of the per-pair gain
    sub-vectors in pair order (`s[off:off+len(idx_p)]` scales `pair_p`), so ONE gain vector scales rows
    ACROSS several params/layers — the combined `overrides` dict `functional_call`ed EXACTLY like
    `experiments/088-corps-loop-hessian/tf_bracket.py::loss_of_s` (a per-layer overrides dict). The
    cross-param `param_curvature` then reads the block Hessian that COUPLES the layers. The single-param
    string call is a BIT-IDENTICAL special case (the one-pair overrides reduces to the original scatter).
    Backend-general (any HF CausalLM whose forward is double-backward-able — gpt2/neox in eager attn)."""
    params = dict(model.named_parameters())
    if isinstance(param_name, str):
        pairs = [(param_name, idx)]
    else:
        if idx is not None:
            raise ValueError('multi-param gain_loss: pass (name, idx) pairs as `param_name` and leave `idx` None')
        pairs = [(nm, ix) for nm, ix in param_name]
    if axes is None:
        ax_list = [0] * len(pairs)
    elif isinstance(axes, int):
        ax_list = [axes] * len(pairs)
    else:
        ax_list = [int(a) for a in axes]
        if len(ax_list) != len(pairs):
            raise ValueError('gain_loss: `axes` list must align with the (name, idx) pairs')
    specs = []
    for (nm, ix), ax in zip(pairs, ax_list):
        if ax not in (0, 1):
            raise ValueError(f'gain_loss: gain axis must be 0 (rows) or 1 (columns), got {ax}')
        W0 = params[nm].detach()
        idx_t = torch.as_tensor(np.asarray(ix), dtype=torch.long)
        specs.append((nm, W0, int(W0.shape[ax]), idx_t, int(idx_t.numel()), ax))
    inp = torch.as_tensor(np.asarray(inputs), dtype=torch.long)
    if inp.ndim == 1:
        inp = inp[None, :]

    def _scaled(W0, n_gain, idx_t, sub, ax):
        gain = torch.ones(n_gain, dtype=W0.dtype).scatter(0, idx_t, sub)
        return W0 * (gain[:, None] if ax == 0 else gain[None, :])

    def loss_of_s(s):
        overrides = {}
        if len(specs) == 1:
            nm, W0, n_gain, idx_t, _, ax = specs[0]
            overrides[nm] = _scaled(W0, n_gain, idx_t, s, ax)
        else:
            off = 0
            for nm, W0, n_gain, idx_t, cnt, ax in specs:
                overrides[nm] = _scaled(W0, n_gain, idx_t, s[off:off + cnt], ax)
                off += cnt
        out = functional_call(model, overrides, (inp,))
        return logits_to_loss(out.logits[:, read_pos, :])
    return loss_of_s

def gain_loss_indexed(model, sites, logits_to_loss=None, inputs=None, read_pos=-1):
    """The ORDER-PRESERVING `gain_loss` (the [111] follow-up-2 lift): `sites` is a list of
    (param_name, index) or (param_name, index, gain_axis) entries, ONE PER GAIN, in ANY order — s[k]
    scales gain-axis slice `index_k` of `param_name_k`. The CALLER's site order defines the s coordinate,
    so a corps in GLOBAL z-order across interleaved layers is expressible (the [098]/[100]/[111] direction
    family needs s[0], s[1] == the top-2 z members; the per-param BLOCK form `gain_loss` cannot interleave
    layers). Grouping into per-param `functional_call` overrides happens internally. Duplicate sites and a
    param scaled along two different axes are errors. Gated: `--warranty-check` cells (1)/(2) — the
    block-form tie + the permuted-order semantics, both machine-zero."""
    params = dict(model.named_parameters())
    trip = []
    for s_ in sites:
        nm, ix = (s_[0], int(s_[1]))
        ax = int(s_[2]) if len(s_) > 2 else 0
        if ax not in (0, 1):
            raise ValueError(f'gain_loss_indexed: gain axis must be 0 or 1, got {ax}')
        trip.append((nm, ix, ax))
    if len(set(trip)) != len(trip):
        raise ValueError('gain_loss_indexed: duplicate sites')
    if len(set(((nm, ax) for nm, _ix, ax in trip))) != len(set((nm for nm, _ix, _ax in trip))):
        raise ValueError('gain_loss_indexed: a param scaled along two different axes')
    groups = {}
    for k, (nm, ix, ax) in enumerate(trip):
        groups.setdefault((nm, ax), []).append((k, ix))
    specs = []
    for (nm, ax), members in groups.items():
        W0 = params[nm].detach()
        ks = torch.as_tensor([k for k, _ in members], dtype=torch.long)
        idx_t = torch.as_tensor([ix for _, ix in members], dtype=torch.long)
        specs.append((nm, W0, int(W0.shape[ax]), ks, idx_t, ax))
    inp = torch.as_tensor(np.asarray(inputs), dtype=torch.long)
    if inp.ndim == 1:
        inp = inp[None, :]

    def loss_of_s(s):
        overrides = {}
        for nm, W0, n_gain, ks, idx_t, ax in specs:
            gain = torch.ones(n_gain, dtype=W0.dtype).scatter(0, idx_t, s[ks])
            overrides[nm] = W0 * (gain[:, None] if ax == 0 else gain[None, :])
        out = functional_call(model, overrides, (inp,))
        return logits_to_loss(out.logits[:, read_pos, :])
    return loss_of_s

def param_curvature(loss_of_s, s0):
    """The exact gradient + Hessian of `loss_of_s` at `s0` (autograd double-backward, fp64).
    Returns (grad [K], H [K,K] symmetrized). Wrapped in `enable_grad` so the read is robust to the caller's
    ambient grad state (a Hessian read must run with grad ON — e.g. when called after a `no_grad` region or
    inside a suite where an earlier step disabled grad globally); a no-op when grad is already enabled."""
    s0 = torch.as_tensor(np.asarray(s0), dtype=torch.float64)
    with torch.enable_grad():
        g = torch.autograd.functional.jacobian(loss_of_s, s0)
        H = torch.autograd.functional.hessian(loss_of_s, s0)
    H = 0.5 * (H + H.T)
    return (g.detach().numpy(), H.detach().numpy())

def hvp_operator(loss_of_s, s0):
    """MATRIX-FREE Hessian-vector products: returns (hvp, grad) where hvp(v) = H(s0)·v via ONE
    double-backward per call — the dense K×K Hessian is never formed. The graph is built ONCE (the
    gradient with create_graph) and retained across calls, so a k-product sweep costs k backwards, not
    k forwards+backwards. This is the SCALE UNLOCK for calibration spaces where `param_curvature`'s
    dense K×K is infeasible (the whole-net MLP write surface, K=36,864 on pythia-160m; xl-scale corps
    spaces) — pair with `lanczos_topk` for a certified top-|λ| eigenbasis. Exact (autograd, fp64)."""
    s = torch.as_tensor(np.asarray(s0), dtype=torch.float64).clone().requires_grad_(True)
    with torch.enable_grad():
        L = loss_of_s(s)
        g, = torch.autograd.grad(L, s, create_graph=True)

    def hvp(v):
        vt = torch.as_tensor(np.asarray(v), dtype=torch.float64)
        with torch.enable_grad():
            h, = torch.autograd.grad((g * vt).sum(), s, retain_graph=True)
        return h.detach().numpy()
    return (hvp, g.detach().numpy())

def _lanczos_factorize(hvp, K, m, seed=0, state=None):
    """Build OR EXTEND (thick-restart, H34 v2 fix iii) the deterministic Lanczos factorization
    (Q [K,m_eff], alph, bet) of the symmetric operator `hvp`, fixed-seed unit start + FULL
    twice-reorthogonalization. `state` = a previous return dict to EXTEND: because full
    reorthogonalization makes the Lanczos sequence q_0,q_1,… a deterministic function of the start
    vector ALONE, extending the factorization to a larger m recomputes NOTHING already done and yields
    the byte-identical q_j a fresh larger run would (proven by `--lanczos-check` (6), the thick-restart
    tie 0.0e+00). This is the reuse that makes the adaptive-k sweep cost ~linear (not ~quadratic) in the
    final k — every doubling only runs the NEW HVPs. Returns
    {Q, alph, bet, m_eff, exhausted, q_next, hvps, seed, K}. `hvps` counts the HVPs consumed (the
    progress/telemetry channel, fix ii)."""
    m = int(m)
    if state is None:
        rng = np.random.default_rng(seed)
        q = rng.standard_normal(K)
        q /= np.linalg.norm(q)
        Q = np.zeros((K, m))
        alph = np.zeros(m)
        bet = np.zeros(m)
        j0, hvps = (0, 0)
    else:
        if state['exhausted'] or m <= state['m_eff']:
            return state
        m1 = state['Q'].shape[1]
        Q = np.zeros((K, m))
        Q[:, :m1] = state['Q']
        alph = np.zeros(m)
        alph[:m1] = state['alph']
        bet = np.zeros(m)
        bet[:m1] = state['bet']
        q = state['q_next']
        j0, hvps = (m1, state['hvps'])
    m_eff, exhausted = (m, False)
    for j in range(j0, m):
        Q[:, j] = q
        w = np.asarray(hvp(q), np.float64)
        hvps += 1
        alph[j] = float(q @ w)
        w = w - alph[j] * q - (bet[j - 1] * Q[:, j - 1] if j > 0 else 0.0)
        w -= Q[:, :j + 1] @ (Q[:, :j + 1].T @ w)
        w -= Q[:, :j + 1] @ (Q[:, :j + 1].T @ w)
        b = float(np.linalg.norm(w))
        if b < 1e-14:
            m_eff = j + 1
            exhausted = True
            q = np.zeros(K)
            break
        bet[j] = b
        q = w / b
    return {'Q': Q[:, :m_eff], 'alph': alph[:m_eff], 'bet': bet[:m_eff], 'm_eff': m_eff, 'exhausted': exhausted, 'q_next': q, 'hvps': hvps, 'seed': seed, 'K': K}

def lanczos_topk(hvp, K, k, seed=0, krylov=None, state=None, progress=None, return_state=False):
    """Deterministic Lanczos (fixed-seed start, FULL twice-reorthogonalization) on the symmetric
    operator `hvp` over R^K: returns the top-k |λ| Ritz pairs as [(λ, v, resid)], resid = ‖H·v − λ·v‖
    EXACT (one extra HVP per returned pair) — the residual→0 discipline carried to the iterative
    eigensolver: the solver may iterate, the RESULT self-certifies pair by pair. `krylov` = the Krylov
    dimension (default min(K, max(4k, 60))). HONEST GRAIN: the certificate covers each returned pair
    and the threshold-crossing completeness check the caller runs (`locate_delta_functional`
    method="lanczos"); exact multiplicity inside a degenerate eigenvalue CLUSTER is not certified
    (Lanczos with a single random start resolves one vector per cluster in exact arithmetic).

    H34 v2 (the [116] fixes, all default-OFF so the bare `lanczos_topk(hvp,K,k)` call is BIT-IDENTICAL
    to the pre-v2 code — proven by `--lanczos-check` (2)): `state` = a prior factorization to EXTEND
    (thick-restart reuse across an adaptive doubling; pass `return_state=True` to get it back as
    `(pairs, state)`); `progress` = a callback fired once per build with a telemetry dict
    {seed,k,krylov,m_eff,lam_max,lam_min,hvps,exhausted} (fix ii — the reader is silent by
    construction, so a long real-model sweep can report per doubling)."""
    m = int(krylov or min(K, max(4 * k, 60)))
    fac = _lanczos_factorize(hvp, K, m, seed=seed, state=state)
    m_eff, Q, alph, bet = (fac['m_eff'], fac['Q'], fac['alph'], fac['bet'])
    T = np.diag(alph[:m_eff]) + np.diag(bet[:m_eff - 1], 1) + np.diag(bet[:m_eff - 1], -1)
    evals, evecs = np.linalg.eigh(T)
    V = Q[:, :m_eff] @ evecs
    order = np.argsort(-np.abs(evals))[:min(k, m_eff)]
    out = []
    for i in order:
        v = V[:, i] / np.linalg.norm(V[:, i])
        lam = float(evals[i])
        out.append((lam, v, float(np.linalg.norm(np.asarray(hvp(v), np.float64) - lam * v))))
    if progress is not None:
        lam_abs = np.abs(np.array([l for l, _v, _r in out])) if out else np.array([0.0])
        progress({'seed': int(seed), 'k': int(k), 'krylov': int(m), 'm_eff': int(m_eff), 'lam_max': float(lam_abs.max()), 'lam_min': float(lam_abs.min()), 'hvps': int(fac['hvps']), 'exhausted': bool(fac['exhausted'])})
    return (out, fac) if return_state else out

class SpectrumConventionError(ValueError):
    """A spectrum record was consumed under a DIFFERENT functional/gauge convention than it was computed
    with (or predates the convention being declared at all). Typed refusal — never a silent re-mask."""

def curvature_spectrum(H, gauge_rel=0.0001, func_rel=0.01, abs_eig=False):
    """The calibration Hessian's spectrum. `gauge_rel`/`func_rel` are RELATIVE to the reference scale.

    CONVENTION (`abs_eig`) — the CLASSIFICATION SCORE c_i:
      - SIGNED (default, `abs_eig=False`) — c_i = λ_i. The reference is λ_max (the largest SIGNED
        eigenvalue), FUNCTIONAL is (c ≥ func_rel·λ_max), GAUGE/null is (c < gauge_rel·λ_max). Correct for a
        PSD Hessian (teacher-forced loss at a converged net — all λ ≥ 0, so "small" == "near zero" ==
        free).
      - ABS (`abs_eig=True`) — c_i = |λ_i| (curvature in EITHER direction): the reference is max|λ|,
        FUNCTIONAL is (|λ| ≥ func_rel·max|λ|) and GAUGE is (|λ| < gauge_rel·max|λ|), so a genuinely
        NEGATIVE eigenvalue (a direction of negative curvature — the loss still MOVES along it) counts as
        FUNCTIONAL, not gauge. Required for an INDEFINITE Hessian (the corps-LOOP objective, λ ∈ [−,+];
        and — measured s36 — EVERY basin of the endpoint-ledger substrate at every capacity). The effective
        rank / functional-dim / gauge-dim / gauge-frac are all taken on |λ| under this option.

    THE ORDER CONTRACT (the FM.395/FM.396/FM.746 index-mismatch fix, ENGINE FIX 2). The pre-fix reader
    returned `eig` DESCENDING-SIGNED but left `evecs` in the ASCENDING-SIGNED column order `eigh` produced,
    while classifying on |λ| — so a positional consumer (`evecs[:, -1]` as "the top functional mode",
    `evecs[:, :gauge_dim]` as "the gauge basis") got the largest-SIGNED eigenvector, not the largest-|λ|
    one, and could put the MOST NEGATIVE — i.e. STRONGLY FUNCTIONAL — modes in the "gauge" basis of an
    INDEFINITE Hessian. Now:

        `evals`, `evecs`, `score` are returned in ONE DECLARED order: ASCENDING BY THE CLASSIFICATION
        SCORE c_i (signed λ under the default; |λ| under `abs_eig=True`). evals[i] ↔ evecs[:, i] ↔
        score[i], always. `order` names it. So `evecs[:, -1]` IS the top functional mode and
        `evecs[:, :gauge_dim]` IS the gauge basis — IN THE CONVENTION THE SPECTRUM WAS CLASSIFIED WITH.

    Under the default (signed) this permutation is the IDENTITY, so `evals`/`evecs` are BIT-IDENTICAL to
    the pre-fix reader. `eig` keeps its historical meaning — the SIGNED eigenvalues in DESCENDING order —
    and is therefore NOT column-paired with `evecs` when `abs_eig=True`; `eig_order` says so. Use
    `evals`/`score` for anything paired with a vector; `eig` is a display/λ-extreme channel.

    Returns: `eig` (signed, descending — unpaired), `evals` (signed, score-ascending — PAIRED with
    `evecs`), `evecs` (columns, score-ascending), `score` (the classification score, ascending),
    `order`, `abs_eig`, `eig_order`, `ref` (the reference scale), λ_max/λ_min (always the SIGNED
    extremes), the FUNCTIONAL dim, the GAUGE/null dim + fraction (null(H) = the re-settlement freedom),
    `func_idx` (functional columns, score-DESCENDING — func_idx[0] is the top mode), `gauge_idx` (gauge
    columns, score-ascending), `v_func` (the top-score eigenvector — the selection a consumer wants),
    `V_gauge` (the gauge basis, [K, gauge_dim]), and the effective functional rank (spectrum entropy
    exp(−Σp·ln p))."""
    Ht = torch.as_tensor(np.asarray(H), dtype=torch.float64)
    Ht = 0.5 * (Ht + Ht.T)
    evals_t, evecs_t = torch.linalg.eigh(Ht)
    ev0 = evals_t.numpy()
    V0 = evecs_t.numpy()
    eig = evals_t.flip(0).numpy()
    emax = float(eig[0])
    score_desc = np.abs(eig) if abs_eig else eig
    sref = float(score_desc.max())
    ref = sref if sref > 1e-300 else 1.0
    p = np.abs(eig) if abs_eig else np.clip(eig, 0.0, None)
    p = p / (p.sum() + 1e-30)
    eff_rank = float(np.exp(-(p * np.log(p + 1e-30)).sum()))
    score0 = np.abs(ev0) if abs_eig else ev0
    order = np.argsort(score0, kind='stable')
    evals = ev0[order]
    evecs = V0[:, order]
    score = score0[order]
    fdim = int((score_desc >= func_rel * ref).sum())
    gdim = int((score_desc < gauge_rel * ref).sum())
    func_idx = np.flatnonzero(score >= func_rel * ref)[::-1]
    gauge_idx = np.flatnonzero(score < gauge_rel * ref)
    return {'eig': eig, 'evals': evals, 'evecs': evecs, 'score': score, 'order': 'score_ascending', 'abs_eig': bool(abs_eig), 'eig_order': 'signed_descending (NOT paired with evecs)', 'ref': float(ref), 'func_rel': float(func_rel), 'gauge_rel': float(gauge_rel), 'lambda_max': emax, 'lambda_min': float(eig[-1]), 'functional_dim': fdim, 'gauge_dim': gdim, 'gauge_frac': float((score_desc < gauge_rel * ref).mean()), 'func_idx': func_idx, 'gauge_idx': gauge_idx, 'v_func': evecs[:, -1].copy() if evecs.shape[1] else np.zeros(0), 'V_gauge': evecs[:, gauge_idx], 'eff_rank': eff_rank}

def edit_decompose(spec, edit_vec, func_rel=0.01, abs_eig=None):
    """Split a calibration edit into its FUNCTIONAL component (projection onto the pinned eigenvectors —
    the part that changes the function, predictably ½δᵀHδ) and its GAUGE component (null(H) — the
    function-preserving re-settlement freedom). `spec` is a `curvature_spectrum` dict.

    THE CONVENTION FIX (FM.396, ENGINE FIX 2). The pre-fix body ALWAYS applied the SIGNED mask
    `evals ≥ func_rel·λ_max` — even on a spectrum classified with `abs_eig=True`. On an INDEFINITE H that
    silently placed the LARGEST-|λ| mode (a strongly functional direction of NEGATIVE curvature) wholly
    into `gauge`, i.e. it declared the most function-changing direction FREE. This now reads the
    classification score the spectrum was COMPUTED with (`spec["score"]`, `spec["abs_eig"]`) and masks on
    THAT. `abs_eig=None` (default) inherits the spectrum's convention; passing an explicit `abs_eig` that
    DISAGREES with the record is a typed refusal (`SpectrumConventionError`), never a silent re-mask — and
    a spectrum record that predates the convention fields is refused, not guessed at.

    On a `curvature_spectrum(H)` (signed default) record the mask is BIT-IDENTICAL to the pre-fix body."""
    if not isinstance(spec, dict) or 'score' not in spec or 'abs_eig' not in spec:
        raise SpectrumConventionError("edit_decompose: the spectrum record carries no declared convention (`score`/`abs_eig`) — it predates the FM.396 fix or was hand-built. Recompute it with `curvature_spectrum`; the functional/gauge mask is NOT guessable from `evals` alone (the signed mask silently calls a large NEGATIVE-curvature mode 'gauge').")
    spec_abs = bool(spec['abs_eig'])
    if abs_eig is not None and bool(abs_eig) != spec_abs:
        raise SpectrumConventionError(f'edit_decompose: caller asked for abs_eig={bool(abs_eig)} but the spectrum was classified with abs_eig={spec_abs}. The mask must match the classification the dims/gauge basis were counted under — recompute the spectrum under the convention you want.')
    score = np.asarray(spec['score'], np.float64)
    evecs = np.asarray(spec['evecs'], np.float64)
    r = np.asarray(edit_vec, np.float64)
    sref = float(score.max()) if score.size else 0.0
    ref = sref if sref > 1e-300 else 1.0
    mask = score >= func_rel * ref
    func = evecs[:, mask] @ (evecs[:, mask].T @ r)
    return {'functional': func, 'gauge': r - func, 'abs_eig': spec_abs, 'func_dim_used': int(mask.sum())}

def forecast_edit(grad, H, delta):
    """The 2nd-order Taylor loss forecast for a calibration edit δ (in gain space): Δloss ≈ g·δ + ½δᵀHδ —
    the manipulation-standard forecast (derive the edit's effect BEFORE applying it). Exact to O(δ³)."""
    g = np.asarray(grad, np.float64)
    Hm = np.asarray(H, np.float64)
    d = np.asarray(delta, np.float64)
    return float(g @ d + 0.5 * d @ Hm @ d)

def _dir64(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float64)

def third_directional(loss_of_s, s0, v):
    """The exact third directional derivative d³/dα³ L(s0 + α·v)|_{α=0} (triple-backward, fp64).
    `loss_of_s` is a callable returning a scalar tensor; `s0`, `v` are 1-D (tensor/array-like).
    Returns a python float. Grad state and inputs are left untouched."""
    return directional_series(loss_of_s, s0, v)[3]

def directional_coeffs(loss_of_s, s0, v, order):
    """The exact directional derivatives [D0=L0, D1, …, D_order] of L(s0 + α·v)|_{α=0} — the α-Taylor
    coefficients up to `order`, each read by ONE more autograd backward than the last (repeated ∇·v on
    the moving scalar). fp64, python floats, `enable_grad`-wrapped (robust to the caller's ambient grad
    state; inputs untouched). This is the arbitrary-order engine behind `directional_series` (order=4)
    and Stage-3's `warranty_radius` (order=5, one D5 grad past D4).

    THE DEGENERATE-ORDER-EXACT-0.0 PROPERTY (preserved from the original 3rd-order reader, ONE mechanism):
    once a directional derivative Dₖ(s) is CONSTANT in the base point s (its scalar carries no graph back
    to s), Dₖ and EVERY higher order are literal 0.0 — not by numeric cancellation but by construction. So
    an at-most-linear L returns 0.0 from D2 on, an at-most-quadratic from D3 on, an EXACT CUBIC from D4 on,
    an EXACT QUARTIC from D5 on. Two exit tests carry this: `requires_grad` (the fast constant test — a
    grad call on a graph-less scalar would raise) and `allow_unused=True` (the partial case where the
    scalar keeps a graph but s specifically drops out). `create_graph` is held only while a higher order
    is still wanted (`k < order`), so the last order costs no extra graph (matching the original reader,
    which took create_graph=False on its final D3 backward)."""
    order = int(order)
    s0 = _dir64(s0)
    v = _dir64(v)
    with torch.enable_grad():
        s = s0.clone().requires_grad_(True)
        cur = loss_of_s(s)
        out = [float(cur.detach())]
        for k in range(1, order + 1):
            if not cur.requires_grad:
                out.extend([0.0] * (order - k + 1))
                return out
            g, = torch.autograd.grad(cur, s, create_graph=k < order, allow_unused=True)
            if g is None:
                out.extend([0.0] * (order - k + 1))
                return out
            cur = (g * v).sum()
            out.append(float(cur.detach()))
    return out

def directional_series(loss_of_s, s0, v):
    """(L0, D1, D2, D3, D4): the exact 0th..4th directional derivatives of L at s0 along v — the α-Taylor
    coefficients L(α) ≈ L0 + α·D1 + α²/2·D2 + α³/6·D3 + α⁴/24·D4. One autograd chain past
    `param_curvature`'s double-backward (D3 the triple-backward; D4 one more), via
    `directional_coeffs(order=4)`. fp64, python floats, `enable_grad`-wrapped (robust to the caller's
    ambient grad state). Degenerate higher orders are EXACT 0.0 by construction, not by cancellation: an
    at-most-linear L returns (·,·,0,0,0), an at-most-quadratic (·,·,·,0,0), an EXACT CUBIC (·,·,·,·,0) —
    D4 ≡ 0 the SAME way D3 ≡ 0 for a quadratic (φ''' constant in s ⇒ no graph ⇒ D4 = literal 0.0). The
    return arity grew 4→5 (session-20 Stage-3 bound); `third_directional` (index [3]) is unaffected."""
    return tuple(directional_coeffs(loss_of_s, s0, v, 4))

def vhv(loss_of_s, s_at, v):
    """The exact Hessian quadratic form q(s_at) = vᵀH(s_at)v (double-backward, fp64) — q(α) sampled along
    an edit path ties `third_directional` by a FIRST difference of an exact quantity (the gate's tight
    supplementary tie: the FD noise floor of q′ is ~eps/h, orders tighter than a third difference of L)."""
    s_at = _dir64(s_at)
    v = _dir64(v)
    with torch.enable_grad():
        s = s_at.clone().requires_grad_(True)
        L = loss_of_s(s)
        g, = torch.autograd.grad(L, s, create_graph=True)
        gv = (g * v).sum()
        if not gv.requires_grad:
            return 0.0
        h, = torch.autograd.grad(gv, s)
        return float((h * v).sum().detach())

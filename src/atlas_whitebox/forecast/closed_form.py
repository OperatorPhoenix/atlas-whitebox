"""forecast/closed_form.py — the CLOSED-FORM FINAL-BLOCK edit forecast + the warranty-grade LN output bound.

The atlas-whitebox [026]/[027] closed form, lifted (the CANON §XIV debt, twice-rule discharged by two named
consumers: the [169] decoder-clamp negative-control edit, and warranty-grade output bounds). Two capabilities, both
NATIVE reads (arithmetic over ONE base recon — no hook, no live-forward mutation; docs/ATLAS_TOOLS.md, the one rule of
evidence):

1. `closed_form_boost` / `boost_from_recon` — for a FINAL-BLOCK-ONLY write edit (scales, clamps, or sets on the last
   MLP's per-neuron write vectors) nothing downstream of the final block recomputes and the neurons' own activations
   are UPSTREAM of their writes, so the edited logits are a closed form of one base recon:

       resid_edited[p] = resid_final_base[p] + Δ[p],   Δ[p] = Σ_j (new_contrib_j[p] − act_base[p,j]·w_j)
       logits(edit)[p] = norm_f( resid_edited[p] ) @ Uᵀ                                              (EXACT)

   — the ln_f nonlinearity applied EXACTLY (not linearized), NO edited forward. This is the [027] identity
   `logits(s)[p] = ln_f(resid_final + (s−1)·Σ_g act_g·w_g) @ Uᵀ` generalized to an arbitrary per-neuron edit spec:
     • scale     — new_contrib_j = s_j·act[p,j]·w_j       ([027]'s dose case; delta += (s−1)·Σ act·w)
     • clamp_act — new_contrib_j = a_j·w_j                (set the activation to a constant → a fixed write direction)
     • set_write — the SUMMED write of the listed neurons set to a fixed vector v (the [169] decoder-clamp: clamp a
                   component's write CONTRIBUTION to a fixed value — the same closed form with a different delta)
   The delivered account: Δ is the from-weights residual delta pushed THROUGH ln_f (recon-differenced), never a raw
   w@U product (napkin 19b/20 / C29) — the closed form IS the delivered logit account.

   This is the write-EDIT sibling of `calculus.closed_form.last_layer_calculator` (which reads the last MLP's
   OUTPUT-WEIGHT dW loss/grad); the [027] engine note named it `calculus/edits.last_layer_boost_forecast` — realized
   here as `closed_form_boost`, the general edit-spec form.

2. `ln_output_bound` — a SOUND (never-violated) upper bound on output-logit movement for a GIVEN final-residual
   perturbation budget ‖Δh‖ ≤ R, via the LayerNorm NORM INVARIANT (‖(x−μ)/σ‖ ≤ √d). See its docstring for the
   derivation. `ln_norm_invariant` exposes the invariant itself (the gateable architecture fact).

Backend-parametric: consumes the contract (recon / final_norm / unembed / mlp_neuron_writes) + `backends.norm_forward`,
so it runs on LayerNorm (gpt2/neox) AND RMSNorm (llama); the norm invariant holds for both (√d, centered iff LN).
gpt2 (fp64) is the gated requirement.
"""
import numpy as np
from ..backends import norm_forward

def _default_backend():
    from ..backends.gpt2 import GPT2
    return GPT2

def closed_form_boost(resid_final, act_last, W_last, gamma, beta, eps, U, edits, center=True):
    """The closed-form edited logits of a FINAL-BLOCK write edit, from ONE base recon (no edited forward).

    resid_final : [T, d]   the base final residual (entering the final norm), from `backend.recon`.
    act_last    : [T, M]   the LAST MLP's per-neuron activations (`recon` internals[L*]["act"]).
    W_last      : [M, d]   the LAST MLP's per-neuron WRITE rows (`backend.mlp_neuron_writes(model, L*)[0]`).
    gamma, beta : [d]      the final-norm affine params (beta None for RMSNorm).
    eps         : float    the final-norm epsilon.
    U           : [V, d]   the unembed.
    edits       : list of edit specs (applied ADDITIVELY — the deltas sum), each a dict:
        {"neurons": [j, …], "kind": "scale",     "value": s}        each contrib_j → s·act·w_j  (s scalar or [len])
        {"neurons": [j, …], "kind": "clamp_act",  "value": a}        each act_j clamped to constant a → contrib a·w_j
        {"neurons": [j, …], "kind": "set_write",  "value": v}        the SUMMED contrib of the listed neurons → v
                                                                     (v is [d] or [T, d]) — the decoder-clamp/set case
    center      : LayerNorm (True) vs RMSNorm (False).

    Returns {"logits" [T,V], "base_logits" [T,V], "delta_logits" [T,V], "resid_edited" [T,d], "delta_resid" [T,d]}.
    EXACT (== a from-weights re-forward with the same edit) iff the edited neurons are in the FINAL block: nothing
    downstream of the final MLP recomputes, and each neuron's activation is upstream of its own write.
    """
    resid_final = np.asarray(resid_final, np.float64)
    act_last = np.asarray(act_last, np.float64)
    W_last = np.asarray(W_last, np.float64)
    gamma = np.asarray(gamma, np.float64)
    beta = None if beta is None else np.asarray(beta, np.float64)
    U = np.asarray(U, np.float64)
    T = resid_final.shape[0]
    delta = np.zeros_like(resid_final)
    for edit in edits:
        js = np.asarray(edit['neurons'], dtype=int)
        kind = edit['kind']
        old = act_last[:, js] @ W_last[js]
        if kind == 'scale':
            s = np.asarray(edit['value'], np.float64)
            new = act_last[:, js] * s @ W_last[js]
        elif kind == 'clamp_act':
            a = np.asarray(edit['value'], np.float64)
            aa = np.broadcast_to(a, (T, js.shape[0]))
            new = aa @ W_last[js]
        elif kind == 'set_write':
            v = np.asarray(edit['value'], np.float64)
            new = np.broadcast_to(v, (T, resid_final.shape[1]))
        else:
            raise ValueError(f'closed_form_boost: unknown edit kind {kind!r} (scale/clamp_act/set_write)')
        delta = delta + (new - old)
    resid_edited = resid_final + delta
    base_logits = norm_forward(resid_final, gamma, beta, center, eps) @ U.T
    logits = norm_forward(resid_edited, gamma, beta, center, eps) @ U.T
    return {'logits': logits, 'base_logits': base_logits, 'delta_logits': logits - base_logits, 'resid_edited': resid_edited, 'delta_resid': delta}

def flip_forecast(base_logits, edited_logits, positions=None, decode=None):
    """The argmax-flip forecast between two logit fields [T, V]: the positions whose argmax MOVED, the flipped-to
    token, and the realized (edited) top-2 margin. `positions` restricts the scan (default: all). `decode` (a
    token-id → str) fills `to_str`. Returns a list of {"pos", "from", "to", "margin", "to_str"} sorted by pos."""
    base_logits = np.asarray(base_logits, np.float64)
    edited_logits = np.asarray(edited_logits, np.float64)
    base_am = base_logits.argmax(-1)
    ed_am = edited_logits.argmax(-1)
    rng = range(edited_logits.shape[0]) if positions is None else positions
    flips = []
    for p in rng:
        p = int(p)
        if int(ed_am[p]) != int(base_am[p]):
            top2 = np.sort(edited_logits[p])[-2:]
            tok = int(ed_am[p])
            flips.append({'pos': p, 'from': int(base_am[p]), 'to': tok, 'margin': float(top2[1] - top2[0]), 'to_str': decode(tok) if decode is not None else None})
    return sorted(flips, key=lambda f: f['pos'])

def boost_from_recon(model, ids, edits, layer=None, backend=None, positions=None, decode=None):
    """Convenience: run ONE base recon, extract (resid_final, last-MLP act + write rows, final-norm, U), apply
    `edits` in closed form, and forecast the flips. `layer` defaults to the LAST MLP (the only layer for which the
    closed form is EXACT — a non-final edit recomputes downstream, so it RAISES). Returns the `closed_form_boost`
    dict plus "flips" (`flip_forecast`) and "layer". Backend-parametric (gpt2 fp64 the gated requirement)."""
    backend = backend or _default_backend()
    logits, resid_final, writes, internals = backend.recon(model, ids)
    last = max(internals.keys())
    layer = last if layer is None else int(layer)
    if layer != last:
        raise ValueError(f'boost_from_recon: the closed form is EXACT only for the FINAL block (layer {last}); layer={layer} recomputes downstream — use a paired recon there.')
    W = np.asarray(backend.mlp_neuron_writes(model, layer)[0], np.float64)
    act = np.asarray(internals[layer]['act'], np.float64)
    gamma, beta, center, eps = backend.final_norm(model)
    U = np.asarray(backend.unembed(model), np.float64)
    out = closed_form_boost(np.asarray(resid_final, np.float64), act, W, gamma, beta, eps, U, edits, center=center)
    out['flips'] = flip_forecast(out['base_logits'], out['logits'], positions=positions, decode=decode)
    out['layer'] = layer
    return out

def ln_norm_invariant(x, center=True, eps=0.0):
    """The LayerNorm/RMSNorm NORM INVARIANT as a number: ‖n(x)‖ and √d, where n(x) = (x−μ)/σ (LayerNorm, center=True)
    or x/rms (RMSNorm, center=False), σ = √(mean(x_c²)+eps). At eps=0, ‖n(x)‖ == √d EXACTLY (σ = ‖x_c‖/√d divides the
    centered/raw vector to length √d); at eps>0, ‖n(x)‖ ≤ √d. x is [d] or [..., d]; returns (norm, sqrt_d) with norm
    the per-vector ‖n‖ (a scalar for [d]). The architecture fact `ln_output_bound` rests on."""
    x = np.asarray(x, np.float64)
    d = x.shape[-1]
    xc = x - x.mean(-1, keepdims=True) if center else x
    sig = np.sqrt((xc * xc).mean(-1, keepdims=True) + eps)
    n = xc / sig
    return (np.linalg.norm(n, axis=-1), float(np.sqrt(d)))

def ln_output_bound(delta_norm, resid, gamma, U_rows, eps=1e-05, center=True):
    """A SOUND (never-violated) upper bound on |Δ logit| for ANY final-residual perturbation Δh with ‖Δh‖ ≤ R
    (= `delta_norm`), at operating point x = `resid` — the warranty-grade output bound via the LN norm invariant.

    DERIVATION (LayerNorm; RMSNorm is the center=False specialization, P = I). Let
        n(x) = x_c/σ(x),  x_c = x − μ(x)·𝟙 (centered iff LayerNorm),  σ(x) = √(‖x_c‖²/d + eps),
    so post-norm y = γ⊙n(x) + β. For a logit direction u (a row of U, or U[v]−U[w] for a margin):
        Δz = u·(γ⊙Δn) = (γ⊙u)·Δn         (the constant β cancels)  ⇒  |Δz| ≤ ‖γ⊙u‖ · ‖Δn‖.        (Cauchy–Schwarz)
    THE INVARIANT: ‖n(x)‖ = ‖x_c‖/σ ≤ √d (exactly √d at eps=0), since σ ≥ ‖x_c‖/√d. Hence a DIRECTION-FREE cap
        ‖Δn‖ ≤ ‖n(x')‖ + ‖n(x)‖ ≤ 2√d.
    A ‖Δh‖-DEPENDENT bound: write δ = the centered part of Δh (‖δ‖ ≤ ‖Δh‖ ≤ R), σ' = σ(x+Δh). Then
        Δn = δ/σ' + x_c·(1/σ' − 1/σ),   ‖Δn‖ ≤ ‖δ‖/σ' + ‖x_c‖·|σ−σ'|/(σσ').
    With f(r) = √(r²/d + eps): f'(r) = r/(d·f) ≤ 1/√d ⇒ |σ−σ'| ≤ |‖x_c'‖−‖x_c‖|/√d ≤ ‖δ‖/√d; and ‖x_c‖ ≤ √d·σ ⇒
        ‖x_c‖·|σ−σ'|/(σσ') ≤ (√d·σ)·(‖δ‖/√d)/(σσ') = ‖δ‖/σ'.
    So ‖Δn‖ ≤ 2‖δ‖/σ' ≤ 2R/σ'. The adversary can shrink σ' toward √eps; a SOUND worst case uses
        σ'_min = √(max(0, ‖x_c‖ − R)²/d + eps)     (since ‖x_c'‖ ≥ ‖x_c‖ − ‖δ‖ ≥ ‖x_c‖ − R, and f increasing).
    THE BOUND (sound for every ‖Δh‖ ≤ R, loose by ≲2× the first-order local slope ‖γ⊙u‖/σ):
        |Δz| ≤ ‖γ⊙u‖ · min( 2√d, 2R/σ'_min ).

    delta_norm : R, scalar or array [S].
    resid      : x [d], the base final residual (the operating point).
    gamma      : [d] final-norm scale.
    U_rows     : u, [d] (one direction) or [K, d] (many; e.g. rows of U, or U[v]−U[w] margins).
    Returns |Δz| bounds: scalar if R and U are both single; else broadcast — [K] or [S], or [S, K] when both are
    arrays (rows = scales, cols = directions). SOUND, not tight (prefer never-violated over sharp — the warranty).
    """
    resid = np.asarray(resid, np.float64)
    gamma = np.asarray(gamma, np.float64)
    d = resid.shape[-1]
    xc = resid - resid.mean() if center else resid
    xcn = float(np.linalg.norm(xc))
    R = np.asarray(delta_norm, np.float64)
    sig_min = np.sqrt(np.maximum(0.0, xcn - R) ** 2 / d + eps)
    n_bound = np.minimum(2.0 * np.sqrt(d), 2.0 * R / sig_min)
    Ur = np.asarray(U_rows, np.float64)
    gu = np.linalg.norm(gamma * Ur, axis=-1)
    if n_bound.ndim and gu.ndim:
        return np.multiply.outer(n_bound, gu)
    return gu * n_bound

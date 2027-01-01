"""dynamics/sigma.py — the self-feed composition sign σ (the C26 frame's engine primitive).

Promoted from the canon-parallels sibling campaign (`ATLAS-SCRATCHPAD/canon-parallels/` exp26–31; CONNECTIONS
C26/C27). σ classifies standing context-triggered machinery: for a trigger with read condition K and push class P,
σ = the effect of emitting P on K's own acceptance. σ>0 = an ATTRACTOR-FOUNDER (entrenchment, induction copying,
repetition); σ<0 = a self-quenching STRIKE (an escape organ); the basin boundary is where σ crosses zero. Capture
and escape are the two SIGNS of one composition.

Every function here is a NATIVE read — it recomputes from the weights via the backend recon / `injection_response`
(docs/ATLAS_TOOLS.md, the one rule of evidence). Nothing hooks a live forward. Gated by `--dynamics-check`
(the exp26/28/29/30 breadboard re-planted + read exact).
"""
import numpy as np
from ..backends import norm_sigma, fan_through_norm
from ..readers import injection_response, head_source_split

def logit_of(model, ids, token, backend):
    """The exact recon logit of `token` at the last position of `ids` (from the weights)."""
    return float(np.asarray(backend.recon(model, list(ids))[0], np.float64)[-1][int(token)])

def self_gain(model, ctx_ids, w, backend):
    """σ(w) for a period-1 token loop: the marginal self-gain of emitting w — how much appending w to the context
    raises w's own next-logit (C26 form ii, on tokens):

        σ(w) = logit_w(ctx + [w]) − logit_w(ctx)

    σ>0 = self-feeding (the repetition/attractor pole); σ<0 = self-quenching (the strike). Two exact recons."""
    w = int(w)
    return logit_of(model, list(ctx_ids) + [w], w, backend) - logit_of(model, list(ctx_ids), w, backend)

def state_dependent_sigma(model, primer_ids, w, backend, nmax=8):
    """σ(w | n prior w's) as the loop accumulates — the STATE-DEPENDENT σ that exposes the basin boundary.
    Returns (sigmas, flip_n): sigmas[n] = self_gain(primer + [w]*n, w) for n in 0..nmax; flip_n = the first n where
    σ crosses from ≥0 to <0 (the release / escape sign-flip), or None if it never flips. A σ>0→σ<0 flip IS the
    basin boundary of a self-quenching strike (exp28); a purely σ>0 loop never flips (a capture atom, exp26)."""
    w = int(w)
    sigmas = [self_gain(model, list(primer_ids) + [w] * n, w, backend) for n in range(nmax + 1)]
    flip_n = next((n for n in range(1, nmax + 1) if sigmas[n] < 0 <= sigmas[n - 1]), None)
    return (sigmas, flip_n)

def selffeed_heads(model, ids, read_pos, backend, target=None):
    """The σ-attribution fan: WHICH attention heads deliver the loop-token logit (the self-feeding copy heads).
    The signed component fan into the margin d = U[target] − mean(U) at `read_pos`, through the final LayerNorm —
    an identity (Σ contributions + d·β == the recon's own centered logit, the returned `gate` residual → 0). Returns
    (head_share, gate, ranked): head_share maps ("h", L, h) → its summed signed contribution; ranked = heads sorted
    descending; gate = |Σ + d·β − centered_logit|. The σ>0 heads are the top positive contributors (exp31)."""
    logits, resid_final, writes, _internals = backend.recon(model, list(ids))
    U = np.asarray(backend.unembed(model), np.float64)
    tgt = int(ids[read_pos] if target is None else target)
    d = U[tgt] - U.mean(0)
    gamma, beta, center, eps = backend.final_norm(model)
    gamma = np.asarray(gamma, np.float64)
    beta = None if beta is None else np.asarray(beta, np.float64)
    sigma = norm_sigma(np.asarray(resid_final, np.float64)[read_pos], center, eps)
    con = {k: fan_through_norm(np.asarray(w, np.float64)[read_pos], gamma, sigma, d, center) for k, w in writes.items()}
    const = 0.0 if beta is None else float(d @ beta)
    row = np.asarray(logits, np.float64)[read_pos]
    centered = float(row[tgt] - row @ (np.ones(U.shape[0]) / U.shape[0]))
    gate = abs(sum(con.values()) + const - centered)
    head_share = {k: v for k, v in con.items() if isinstance(k, tuple) and k[0] == 'h'}
    ranked = sorted(head_share.items(), key=lambda kv: kv[1], reverse=True)
    return (head_share, float(gate), ranked)

def copy_source_fraction(model, ids, read_pos, layer, head, target, prior_positions, backend):
    """For the top self-feeding head, the fraction of its logit_target contribution delivered FROM given source
    positions — the induction test (a σ>0 head self-feeds BECAUSE it copies the token from its prior occurrence).
    Uses `head_source_split` (A30, exact by construction: Σ_sources == the head's own write). Returns (frac, sanity):
    frac = share from `prior_positions`; sanity = |Σ_sources fan − the head's fan contribution| → 0."""
    logits, resid_final, writes, internals = backend.recon(model, list(ids))
    recon_out = (logits, resid_final, writes, internals)
    U = np.asarray(backend.unembed(model), np.float64)
    d = U[int(target)] - U.mean(0)
    gamma, beta, center, eps = backend.final_norm(model)
    gamma = np.asarray(gamma, np.float64)
    sigma = norm_sigma(np.asarray(resid_final, np.float64)[read_pos], center, eps)
    split, _err = head_source_split(model, list(ids), read_pos, layer, head, backend=backend, recon_out=recon_out)
    per_src = np.array([fan_through_norm(split[k], gamma, sigma, d, center) for k in range(read_pos + 1)])
    total = float(per_src.sum())
    frac = float(per_src[list(prior_positions)].sum() / (total + 1e-12))
    con_head = fan_through_norm(np.asarray(writes['h', layer, head], np.float64)[read_pos], gamma, sigma, d, center)
    return (frac, abs(total - con_head))

def cycle_gain(model, ids, u, v, pos, backend, eps=0.0001):
    """The hidden-cycle detector: the σ-COMPOSITION around a two-direction loop (exp30). For directions u, v injected
    at `pos`, reads the cross-responses off the SAME from-weights block-chain (`injection_response` with read_dd):

        σ_uv = max_{q>pos} d(x_final[q]·v)/d(x_init[pos]·u)     (inject u, read v)
        σ_vu = max_{q>pos} d(x_final[q]·u)/d(x_init[pos]·v)     (inject v, read u)

    Returns (s_uv, s_vu, product). product > 0 ⇒ a positive 2-cycle ⇒ CAPTURE — even when u,v ⟂ the readout so the
    token stream is unchanged (output-invisible). The COMPOSITION is what detects it: either transfer alone indicates
    nothing (breaking the return leg drops σ_vu to 0 → product ≈ 0). The exact-read dual of the corps: population-
    causal, unit-invisible capture that no forward-pass method sees."""
    u = np.asarray(u, np.float64)
    v = np.asarray(v, np.float64)
    s_uv = float(np.max(injection_response(model, list(ids), dd=u, pos=pos, eps=eps, read_dd=v, backend=backend)[pos + 1:]))
    s_vu = float(np.max(injection_response(model, list(ids), dd=v, pos=pos, eps=eps, read_dd=u, backend=backend)[pos + 1:]))
    return (s_uv, s_vu, s_uv * s_vu)

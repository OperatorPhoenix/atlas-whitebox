"""
atoms.py — THE ATOMIC READERS of the ATLAS exact-read instrument (was exact_atlas.py).

⚑ atlas-whitebox: this is the import-only library of native readers (the fan kernel, neuron_decompose, the LN/attention
atoms, the edit calculus, the geometry, classify_component/component_roles, exact_behavior_decompose) + the planted
`self_test` + the fixture-backed gates (validate_real / ladder / comparator_edit). The CLI was lifted to `gates.py`. The
27 inert CLI demonstration DEPLOY functions (the gpt2 showcase wiring — coverage_exact*, map_*, cross_map*,
surgical_edit*, cf_*, mlp_neuron_read, trace_*) were EXCISED (Stage-0 debt closed, −1663 lines; the reusable atoms +
the role taxonomy stay).

WHAT LIVES HERE (the atomic-reader kernel; higher-grain reader families live in the sibling drawers — see
docs/CAPABILITIES.md):
- THE FROM-WEIGHTS ATOMS: the LN family (manual_layernorm / ln_jacobian / ln_shadow_factor), the fan kernel
  (dla_dir_through_lnf, residual_logit_decompose), neuron_decompose + internal_gate_r, the attention atoms
  (attn_scores / attn_pattern / attn_head_out, ov_route_contrib / ov_source_contrib, qk_composition_shift,
  softmax_jacobian), the closed-form activation reads (the ReLU/GELU Gaussian means, edgeworth_read,
  cloud_read_relu, chart_sum_ladder / chain_corrected), the RNN chart/cone machinery (chart_bits / cone_maps /
  solid_angle / walk_cells_T3 / t3_boundary_mass_from_weights), and the edit calculus (comparator_readout_edit /
  comparator_recurrence_edit, orthogonal_blade / minimal_ripple_blade / rank_one_edit, solve_argmax_scale).
- THE COVERAGE / CERTIFICATE ATOMS: exact_coverage_decompose, completeness_certificate, dla_trajectory,
  multiscale_certificate, rank_tie_partition / target_rank_verdict.
- THE GEOMETRY HELPERS: readout_subspace / readout_rank / subspace_overlap, participation_ratio,
  carrier_concentration, pathbasis_rank, decode_direction_to_tokens / sign_resolved_decode.
- THE ROLE TAXONOMY: classify_component / component_signature / component_roles, exact_behavior_decompose,
  inert_functional_native.
- THE FACT-FAMILY LOADER: _load_facts + the vendored fact_families/ pools (_atlas_pools) — the shared prompt sets.
- THE GATES (dispatched from gates.py; this module is import-only, no __main__): the planted self_test() (no model
  load), the fixture-backed validate_real / ladder_test / close_rung / comparator_edit_test, the network
  validate_real_gpt2, and emit_json_report — the machine-readable audit artifact (gates.py --json-out).

============================================================================
THE POLICY (the atlas_tools era — mirrors CLAUDE.md)
============================================================================
1. Capabilities live in the toolbox as clean library code; scripts elsewhere are thin callers. New ATOMIC readers
   land here; a new reader FAMILY lands in its own drawer with its own gate (see gates.py / docs/COMMAND_MATRIX.md).
2. A capability is a function + a self-test on PLANTED ground truth. It is NOT a result until its gate passes.
3. `python atlas_tools/gates.py --self-test` must stay green (the fast gate); `--all` is the regression backstop.

============================================================================
THE INSTITUTIONAL CONTRACT (the disciplines, baked in — the Guidebook in code form)
============================================================================
- THE TOOL CANON: docs/ATLAS_TOOLS.md defines which instruments are NATIVE vs deprecated /
  shadow / forbidden (the authoritative list; this contract is the in-code summary).
- NO FIELD TOOLS — NO ABLATION, NO EXCEPTIONS (especially when stuck; the carve-out IS the leak).
  Ablation is the field's tool for systems it cannot read exactly; a deterministic net IS exactly
  readable, so we do not use it at all. LOCATE BY THE EXACT SIGNED DECOMPOSITION (the FAN):
  dla_dir_through_lnf + ln_shadow_factor distinguish WRITER from SUPPRESSOR by SIGN without removing
  anything (Operating Note 8 — supersedes the old "locate by ablation-kills" / "mean-ablation" lines).
- THE CAUSAL EFFECT IS COMPUTED EXACTLY FROM THE WEIGHTS, NOT MEASURED BY ABLATION. Recompute the LN
  denominator sigma = sqrt(var(resid)+eps) in closed form on the residual minus a component's exact
  write, and re-evaluate every GELU/softmax gate exactly on its new pre-activation. No forward-pass
  ablation, no baseline artifact (no zero-off-manifold, no mean-carries-the-signal, no resample noise).
- READ-SITE != WRITE-SITE. Attention reads are nondestructive; evidence lands at the query.
- PROJECT-OUT NECESSITY IS SHADOW-RETIRED (superseded 2026-06-19): necessity + specificity are read off the EXACT
  COVERAGE DECOMPOSITION (minimal completing set + signed contribution) -- NO removal. A removal proxy for necessity
  is a shadow regardless of hook-vs-re-forward execution. See docs/ATLAS_TOOLS.md (the tool canon).
- GATE-R: per-component / per-neuron contributions must RECONSTRUCT the total to <=1%, and the
  gate must REJECT a deliberately-wrong total (it has teeth). The gate composes DOWN every grain.
- LAYERS-ON-LAYERS: do not flatten the computational hierarchy; one channel per scale.
- THE PATH, NOT THE STATIC CUT: read the realized route, not the population mixture.
- THE AGGREGATE IS THE SHADOW: |.|-mass / cumulant aggregates hide cancelling structure; read the
  NET / signed object (a mean is "where precise signal goes to die").
- LAYERNORM NORMALIZES PRE-LN COMPONENTS: linear attribution of a pre-LN write is an LN-SHADOW
  (the component inflates sigma and is divided back out); confirm CAUSALLY, never bank the linear read.
- DETERMINISTIC -> EXACTLY KNOWN: a precision floor on a deterministic system is an approximate
  instrument, never a wall. "Exact" is a GRAIN — name the grain closed and whether a finer one is owed.
- DESCRIBE-BEFORE-ASCRIBE; calibration register ("a foothold").

Run (via the gate CLI):
      python atlas_tools/gates.py --self-test       # the fast gate: NO model load; validates every capability on planted GT
      python atlas_tools/gates.py --validate-real   # establishment-tie: the folded machinery vs the banked planted-comparator
                                                    # numbers, on the vendored checkpoints (M_4,3 4.4e-13, median 6.4e-21)
      python atlas_tools/gates.py --validate-gpt2   # the COMPONENT READERS on real gpt2-small (network/cached): the folded
                                                    # atoms reconstruct the real logits + the PATH-COMPOSITION GATE-R closes
      python atlas_tools/gates.py --ladder / --close-rung <n> / --comparator-edit   # the fixture-backed rungs
      python atlas_tools/gates.py --json-out [<path>] [--with-gpt2]   # the machine-readable audit JSON (emit_json_report)
      See docs/COMMAND_MATRIX.md for the full gate matrix; `--all` is the whole suite.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import sys
import os
import json
import math
import itertools
import collections
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

def causal_redundancy_depth(margin_fn, n_units, max_depth=None, n_random=20, ctrl_seed=0):
    """The CAUSAL redundancy DEPTH of a behavior — the group-kill complement to the exact-decomposition FAN, and the
    'an exact decomposition is ATTRIBUTION not CAUSATION; close redundancy by GROUP-KILL' lesson as a validated,
    reusable primitive. `margin_fn(kill_set)` -> the behavior margin (target − foil) with the units in `kill_set` (a
    tuple of unit indices) REMOVED; `margin_fn(())` is the clean margin. RANK the `n_units` by their SINGLE-KILL drop
    (margin(()) − margin((j)); NOT by activation / attribution — that is the voided confound the program keeps re-
    learning), then CUMULATIVE-kill the top-ranked until the margin goes NEGATIVE (the behavior tips to the foil).
    depth = the smallest such k = the redundancy depth (the SPECIFIC substitutable set). rand_break = the fraction of
    RANDOM size-`depth` sets that ALSO break (the specificity control; ~0 => a specific set, not 'any k'). depth=None
    means the behavior is NOT AHEAD (base<=0) OR the units cannot carry the break within max_depth — a CO-CARRIER
    elsewhere holds the margin, which is NOT 'infinite redundancy' (name the co-carrier; never read None as a depth).
    LIMIT: single-kill ranking degrades on a FULLY-redundant set whose members each have ~0 single-kill effect (it
    cannot prioritize them) — the genuine edge, not a depth. Pure (margin_fn carries the forward; no model here).
    Returns {depth, base_margin, ranked, rand_break}."""
    base = float(margin_fn(()))
    if base <= 0:
        return {'depth': None, 'base_margin': base, 'ranked': None, 'rand_break': None}
    md = max_depth or n_units
    drops = sorted(((j, base - float(margin_fn((j,)))) for j in range(n_units)), key=lambda kv: -kv[1])
    order = [j for j, _ in drops]
    depth = None
    for k in range(1, md + 1):
        if float(margin_fn(tuple(order[:k]))) < 0:
            depth = k
            break
    rand_break = None
    if depth is not None and n_random > 0:
        rng = np.random.default_rng(ctrl_seed)
        nb = sum((1 for _ in range(n_random) if float(margin_fn(tuple((int(x) for x in rng.choice(n_units, size=depth, replace=False))))) < 0))
        rand_break = nb / n_random
    return {'depth': depth, 'base_margin': base, 'ranked': [(int(j), float(d)) for j, d in drops[:8]], 'rand_break': rand_break}

def manual_layernorm(x, w, b, eps=1e-05):
    """LayerNorm computed in x's own dtype (so a float64 residual does not crash a float32 nn.LayerNorm).
    Matches nn.LayerNorm when dtypes align."""
    mu = x.mean(dim=-1, keepdim=True)
    var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)
    return (x - mu) / torch.sqrt(var + eps) * w.to(x.dtype) + b.to(x.dtype)

def dla_dir_through_lnf(write_vec, gamma, sigma, direction):
    """The EXACT logit-direction contribution of a residual WRITE `write_vec` [d] through the frozen
    final-LN onto a logit `direction` [d]:
        contrib = ((write_vec - mean(write_vec)) * gamma / sigma) . direction
    The per-component / per-neuron contribution to (logit_dir - mean_v logits). Returns float."""
    w = write_vec - write_vec.mean()
    return float((w * gamma / sigma * direction).sum().item())

def neuron_decompose(cfc_input, cfc_w, cfc_b, act_fn, cproj_w, cproj_b, gamma, sigma, read_dir, write_dir):
    """Decompose an MLP at a position into per-neuron READ/WRITE contributions (the heart of the
    exact-MLP trace). cfc_w [d_model,d_mlp] (Conv1D: pre = input @ cfc_w + cfc_b);
    cproj_w [d_mlp,d_model] (out = act @ cproj_w + cproj_b). read_dir = the READ target (a feature
    direction); write_dir = the WRITE/logit target. Returns per-neuron arrays + the internal-GATE-R totals."""
    pre = cfc_input @ cfc_w + cfc_b
    act = act_fn(pre)
    read = cfc_w.t() @ read_dir
    cproj_centered = cproj_w - cproj_w.mean(dim=1, keepdim=True)
    write = cproj_centered * gamma / sigma @ write_dir
    contrib = act * write
    mlp_out = act @ cproj_w + cproj_b
    mlp_total_dla = dla_dir_through_lnf(mlp_out, gamma, sigma, write_dir)
    bias_contrib = dla_dir_through_lnf(cproj_b, gamma, sigma, write_dir)
    return {'pre': pre, 'act': act, 'read': read, 'write': write, 'contrib': contrib, 'mlp_total_dla': mlp_total_dla, 'bias_contrib': bias_contrib, 'neurons_sum': float(contrib.sum().item())}

def internal_gate_r(neurons_sum, bias_contrib, mlp_total_dla, rel=0.01):
    """GATE-R: per-neuron contributions + the c_proj bias must reconstruct the MLP's total DLA to
    <= rel. Returns (ok, recon). The gate must reject a wrong total (validated in self_test)."""
    recon = neurons_sum + bias_contrib
    ok = abs(recon - mlp_total_dla) <= rel * max(abs(mlp_total_dla), 1e-06)
    return (ok, recon)

def ov_route_contrib(attn_weight_final_to_src, v_src_head, W_O_head, gamma, sigma, read_dir):
    """ROUTING: the EXACT contribution of a source-position VALUE to the FINAL residual via one head's
    OV, projected onto a feature direction (RAW residual space — the feature lives there, NOT through LN).
    contribution = attn_weight * (v_src_head @ W_O_head). Returns (resid_contrib [d_model], routed float)."""
    resid_contrib = attn_weight_final_to_src * (v_src_head @ W_O_head)
    routed = float((resid_contrib @ read_dir).item())
    return (resid_contrib, routed)

def attn_scores_qk(Q, K, d_head, causal=True):
    """The attention scores from PRE-COMPUTED Q [T, d_head], K [T, d_head]: scores[i,j] = Q_i·K_j/√d_head,
    causally masked. (Real GPT-2 forms Q,K,V from c_attn WITH a bias, so the scores read off Q/K directly.)"""
    s = Q @ K.T / math.sqrt(d_head)
    if causal:
        s = np.where(np.triu(np.ones(s.shape, dtype=bool), k=1), -np.inf, s)
    return s

def attn_scores(x, W_Q, W_K, d_head, causal=True):
    """The exact pre-softmax attention SCORES for one head (bias-free form): scores[i,j] = (x_i W_Q)·(x_j W_K)/
    √d_head, causally masked. x: [T, d_model]; W_Q, W_K: [d_model, d_head]. The QK circuit — the nondestructive
    READ (which query attends where; the read-site is the key position). Returns scores [T, T]."""
    return attn_scores_qk(x @ W_Q, x @ W_K, d_head, causal)

def attn_pattern(scores):
    """The softmax attention PATTERN (each row = a query's distribution over keys) — the attention nonlinearity
    (smooth, like GELU, no kink): pattern[i,j] = softmax_j(scores[i,:]). Returns [T, T]."""
    e = np.exp(scores - np.nanmax(np.where(np.isfinite(scores), scores, -np.inf), axis=1, keepdims=True))
    e[~np.isfinite(scores)] = 0.0
    return e / e.sum(axis=1, keepdims=True)

def attn_head_out(x, W_Q, W_K, W_V, W_O, d_head, causal=True):
    """The composed HEAD: its exact write to the residual. z = pattern @ (x W_V) [T, d_head]; out = z W_O
    [T, d_model] — the value MOVEMENT (OV), landing at the QUERY position (write-site != read-site). Returns
    (out [T, d_model], pattern [T, T]). The soft (torch-exact) forward — the TRUSTED object."""
    pat = attn_pattern(attn_scores(x, W_Q, W_K, d_head, causal))
    return (pat @ (x @ W_V) @ W_O, pat)

def attn_selection_chart(pattern):
    """The hard-attention SELECTION CHART (the attention cone-complex analog): which key each query selects
    (argmax) and the peakedness (the max weight per query). In the hard limit attention is exactly PWL — within
    a chart the head copies the selected value. peak≈1 => the chart IS the head; peak~0.5 => the soft
    blend is load-bearing. Returns (argmax_key [T], peak [T]). GATE on `attn_blend_gap` before trusting it."""
    return (np.argmax(pattern, axis=1), pattern.max(axis=1))

def attn_blend_gap(x, W_Q, W_K, W_V, W_O, d_head, causal=True):
    """THE-BLEND-IS-THE-PROGRAM gate: does HARDENING the softmax to its argmax preserve the head's
    output? Returns the relative output gap ‖out_soft − out_hard‖ / ‖out_soft‖. SMALL => the hard selection-chart
    IS the head (sharp attention); LARGE => the soft blend is load-bearing and the hard chart is NOT the head (the
    dish: a 2-way readout split got 0.93 soft / 0.33 hard). The teeth on the cone-complex read."""
    out_soft, pat = attn_head_out(x, W_Q, W_K, W_V, W_O, d_head, causal)
    hard = np.zeros_like(pat)
    hard[np.arange(len(pat)), np.argmax(pat, axis=1)] = 1.0
    out_hard = hard @ (x @ W_V) @ W_O
    return float(np.linalg.norm(out_soft - out_hard) / (np.linalg.norm(out_soft) + 1e-12))

def ov_source_contrib(pattern, x, W_V, W_O, q):
    """the per-SOURCE OV decomposition of a head's write at query position q: contrib[k] =
    pattern[q,k]·(x_k W_V W_O) [d_model], the exact contribution of EACH source position k's value to the query's
    output. Σ_k contrib[k] == attn_head_out[q] (GATE-R, the value movement decomposed by source — the signed
    per-source fan; read it, not the aggregate). Returns contrib [T, d_model]."""
    return pattern[q][:, None] * (x @ W_V @ W_O)

def attn_multihead(x, W_Q, W_K, W_V, W_O, n_head):
    """the full multi-head attention LAYER: split [d_model, d_model] W_Q/W_K/W_V into n_head heads of
    width d_head = d_model/n_head, run each, and SUM their writes (W_O [d_model, d_model] applied per-head to the
    head's d_head slice). out = Σ_h head_h. Returns (layer_out [T, d_model], per_head [n_head][T, d_model]).
    GATE-R: Σ_h per_head == layer_out — NO SINGLE MOVER; the layer is the head sum (read the per-head fan)."""
    d_model = x.shape[1]
    d_head = d_model // n_head
    per_head = []
    for h in range(n_head):
        sl = slice(h * d_head, (h + 1) * d_head)
        oh, _ = attn_head_out(x, W_Q[:, sl], W_K[:, sl], W_V[:, sl], W_O[sl, :], d_head)
        per_head.append(oh)
    return (sum(per_head), per_head)

def softmax_jacobian(p):
    """the EXACT softmax Jacobian for one query's pattern p [n]: J[i,j] = p_i(δ_ij − p_j) =
    diag(p) − p pᵀ. The local linearization of the attention nonlinearity (how the pattern responds to a score
    perturbation). Rank-deficient (J·1 = 0 — the pattern sums to 1). Returns J [n, n]."""
    return np.diag(p) - np.outer(p, p)

def ln_forward(x, gamma, beta, eps=1e-05):
    """The exact LayerNorm: y = (x − mean(x))/√(var(x)+eps)·gamma + beta. x: [..., d]. numpy."""
    xc = x - x.mean(-1, keepdims=True)
    return xc / np.sqrt((xc ** 2).mean(-1, keepdims=True) + eps) * gamma + beta

def ln_jacobian(x, gamma, eps=1e-05):
    """the EXACT LayerNorm Jacobian d(LN(x))/dx [d, d] for a single vector x [d]:
        J = (gamma/σ)·[ (I − 11ᵀ/d) − x_c x_cᵀ/(d·(var+eps)) ]
    the centering projection removes the mean direction; the SECOND term (the σ-derivative outer product on the
    CURRENT centered residual x_c) is the LN-SHADOW mechanism — a perturbation along x_c inflates σ and is divided
    back out. Returns J [d, d]."""
    d = x.shape[0]
    xc = x - x.mean()
    var = float((xc ** 2).mean())
    sig = math.sqrt(var + eps)
    P = np.eye(d) - np.ones((d, d)) / d
    return gamma[:, None] * (P - np.outer(xc, xc) / (d * (var + eps))) / sig

def ln_shadow_factor(x, v, gamma, eps=1e-05):
    """THE LN-SHADOW made mechanical: how much of a component direction v's NAIVE pre-LN
    contribution survives LayerNorm CAUSALLY? Returns ‖J·v‖ / ‖naive‖, where J·v is the exact Jacobian response
    and naive = (gamma/σ)·v_centered is the linear read with σ held fixed. ≈1 for v ⊥ x_c (real, survives); ≪1
    for v ∝ x_c (a SHADOW — v inflates σ and is divided out: the GELU trap, now a number not a caveat)."""
    actual = ln_jacobian(x, gamma, eps) @ v
    xc = x - x.mean()
    sig = math.sqrt(float((xc ** 2).mean()) + eps)
    naive = gamma / sig * (v - v.mean())
    return float(np.linalg.norm(actual) / (np.linalg.norm(naive) + 1e-12))

def downstream_attn_pattern(resid_q, resid_k, ln1_g, ln1_b, W_Q_d, b_Q, W_K_d, b_K, d_head):
    """The downstream head's attention PATTERN, with its QUERY-path residual and KEY-path residual supplied
    SEPARATELY (so a contribution can be removed from the keys alone vs the queries alone — the K/Q-composition
    split). Real GPT-2: x = ln_1(resid); Q = x W_Q + b_Q; K = x W_K + b_K (the c_attn bias is load-bearing).
    resid_q/resid_k: [T, d_model]; W_Q_d/W_K_d: [d_model, d_head]; b_Q/b_K: [d_head]. Returns pattern [T, T]."""
    Q = ln_forward(resid_q, ln1_g, ln1_b) @ W_Q_d + b_Q
    K = ln_forward(resid_k, ln1_g, ln1_b) @ W_K_d + b_K
    return attn_pattern(attn_scores_qk(Q, K, d_head))

def qk_composition_shift(resid_before_d, upstream_write, ln1_g, ln1_b, W_Q_d, b_Q, W_K_d, b_K, d_head, q, src):
    """THE RIGHT-GRAIN composition read. `resid_before_d` [T, d_model] = the residual entering the
    downstream block (already CONTAINS `upstream_write`); `upstream_write` [T, d_model] = the early head's OV write
    to the residual stream. Remove it from the KEY path (K-composition), the QUERY path (Q-composition), or both
    (total), recompute the downstream head's pattern, and return how much attention from query `q` to source `src`
    CHANGES. Positive K-comp => the early head's write ROUTES the downstream head onto `src` (genuine composition —
    the pointer the unembed-decode is blind to). Fully native (recomputes the pattern off the captured writes);
    Σ-style sanity: total ≈ kcomp when the write is confined to key positions (q's own query is untouched)."""
    with_w = resid_before_d
    no_w = resid_before_d - upstream_write
    base = downstream_attn_pattern(with_w, with_w, ln1_g, ln1_b, W_Q_d, b_Q, W_K_d, b_K, d_head)[q, src]
    k_only = downstream_attn_pattern(with_w, no_w, ln1_g, ln1_b, W_Q_d, b_Q, W_K_d, b_K, d_head)[q, src]
    q_only = downstream_attn_pattern(no_w, with_w, ln1_g, ln1_b, W_Q_d, b_Q, W_K_d, b_K, d_head)[q, src]
    tot = downstream_attn_pattern(no_w, no_w, ln1_g, ln1_b, W_Q_d, b_Q, W_K_d, b_K, d_head)[q, src]
    return {'base': float(base), 'kcomp': float(base - k_only), 'qcomp': float(base - q_only), 'total': float(base - tot)}

def residual_logit_decompose(component_writes, gamma, beta, sigma_full, readout_dir):
    """The logit as the exact sum over components: each component's contribution = ((write − mean(write))·gamma/
    sigma_full)·readout (the DLA through the final LN), plus the LN-bias term beta·readout. `component_writes`:
    {name: residual write [d]} (embed, each attention head, each MLP, …); `sigma_full` = the shared final-LN σ at
    that position. Σ contribs + bias == the logit (GATE-R). Returns {contribs, bias, logit}. Read-site != write-
    site and the LN-shadow (`ln_shadow_factor`) still apply to any CAUSAL claim about a single component."""
    contribs = {name: dla_dir_through_lnf(w, gamma, sigma_full, readout_dir) for name, w in component_writes.items()}
    bias = float(np.asarray(beta) @ np.asarray(readout_dir))
    return {'contribs': contribs, 'bias': bias, 'logit': sum(contribs.values()) + bias}

def relu_gaussian_mean(mu, sigma):
    """E[ReLU(X)], X~N(mu, sigma^2): the within-chart single-neuron read. For a neuron
    h = w.g + b with g~N(0,I): mu=b, sigma=||w||."""
    z = mu / sigma
    Phi = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    phi = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return mu * Phi + sigma * phi

def gelu_mean_from_weightnorm(w_sq):
    """E[GELU(w.g)] = E[X.Phi(X)], X~N(0, ||w||^2), g~N(0,I): the single-neuron GELU mean read straight off
    the weight power-sum. Closed form (Stein): ||w||^2 / sqrt(2*pi*(1+||w||^2))."""
    return w_sq / math.sqrt(2.0 * math.pi * (1.0 + w_sq))

def _relu_gaussian_mean_v(mu, sig):
    """Vectorized E[ReLU(X)], X~N(mu, sig^2), over numpy arrays (the within-chart integrand for the cloud)."""
    sig = np.maximum(sig, 0.0)
    z = np.where(sig > 1e-12, mu / np.maximum(sig, 1e-30), 0.0)
    Phi = 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
    phi = np.exp(-z ** 2 / 2) / math.sqrt(2 * math.pi)
    return np.where(sig > 1e-12, sig * (z * Phi + phi), np.maximum(mu, 0.0))

def relu_onset_moments(mu_in):
    """The on-set (g>0) statistics for white Gaussian input g~N(mu_in,1): duty=P(g>0), tmean=E[g|g>0],
    tvar=Var(g|g>0) — the per-unit moments the (S1,S2) cloud read needs."""
    Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    duty = Phi(mu_in)
    alpha = -mu_in
    lam = phi(alpha) / (1 - Phi(alpha))
    return (duty, mu_in + lam, 1 - lam * (lam - alpha))

def cloud_read_relu(p1, p2, p3, p4, duty, tmean, tvar, grid=90):
    """THE CLOUD-READER: the depth-2 ReLU neuron mean E[ReLU(sum_j w_j ReLU(g_j))] read off the
    weight power-sums p_k = sum_j w_j^k via the 2-D (S1,S2) Gaussian cloud. Conditioned on the on-set, h is
    Gaussian (mu=tmean*S1, var=tvar*S2); (S1,S2) is a CLT 2-D Gaussian closed-form in the power-sums. NO cone
    enumeration; the error SHRINKS with width. (Migrated from k4port/read_scaled.py.)"""
    mS = np.array([duty * p1, duty * p2])
    d = duty * (1 - duty)
    cov = d * np.array([[p2, p3], [p3, p4]])
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-30))
    s1 = np.linspace(mS[0] - 5 * sd[0], mS[0] + 5 * sd[0], grid)
    s2 = np.linspace(mS[1] - 5 * sd[1], mS[1] + 5 * sd[1], grid)
    S1, S2 = np.meshgrid(s1, s2)
    inv = np.linalg.inv(cov)
    det = np.linalg.det(cov)
    dx = S1 - mS[0]
    dy = S2 - mS[1]
    q = inv[0, 0] * dx ** 2 + 2 * inv[0, 1] * dx * dy + inv[1, 1] * dy ** 2
    dens = np.exp(-0.5 * q) / (2 * math.pi * math.sqrt(max(det, 1e-30)))
    vals = _relu_gaussian_mean_v(tmean * S1, np.sqrt(tvar * np.maximum(S2, 0.0)))
    return float((vals * dens).sum() * (s1[1] - s1[0]) * (s2[1] - s2[0]))

def iid_sum_cumulants_from_weights(power_sums, unit_cumulants):
    """For a neuron h = sum_j w_j a_j with a_j i.i.d. (a_j = act(g_j), g_j ~ N white input), EVERY cumulant of
    h reads EXACTLY off the weight power-sums: kappa_k(h) = (sum_j w_j^k) * kappa_k(a). (
    'the from-weights moments are exact'; this is the REAL part of the GELU result, distinct from the LN-shadow
    'machine-exact mean'. Works for ReLU or GELU.) power_sums[k-1]=sum_j w_j^k; unit_cumulants[k-1]=kappa_k(a)."""
    return [power_sums[k] * unit_cumulants[k] for k in range(len(unit_cumulants))]

def edgeworth_read(act_fn, mu, sigma, g3=0.0, g4=0.0, nodes=64):
    """THE UNIVERSAL INTEGRAND: read E[act(h)] from h's moments (mu, sigma, standardized skew g3,
    excess-kurtosis g4) via Gauss-Hermite quadrature + the Edgeworth/Gram-Charlier corrections. EXACT for a
    Gaussian (g3=g4=0); the He3/He4 terms capture the within-chart non-Gaussianity. Compose with
    `iid_sum_cumulants_from_weights` for a fully from-weights mean read. act_fn: numpy-vectorized activation."""
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    he3 = x ** 3 - 3 * x
    he4 = x ** 4 - 6 * x ** 2 + 3
    corr = 1.0 + g3 / 6.0 * he3 + g4 / 24.0 * he4
    vals = act_fn(mu + sigma * x)
    return float((w * vals * corr).sum() / math.sqrt(2 * math.pi))

def read_neuron_mean_from_weights(power_sums, unit_cumulants, act_fn):
    """THE EXACT-MLP READER (top-level): read a neuron's mean E[act(h)] for h = sum_j w_j a_j with
    a_j i.i.d., ENTIRELY from the weight power-sums + the per-unit cumulants. Composes the exact from-weights
    moments (`iid_sum_cumulants_from_weights`) with the universal integrand (`edgeworth_read`). NO forward pass
    through the nonlinearity, NO cone enumeration. The from-weights moments are EXACT; the integrand closes the
    mean — the real, validated form of the GELU result (distinct from the LN-shadow 'machine-exact mean')."""
    k = iid_sum_cumulants_from_weights(power_sums, unit_cumulants)
    sigma = math.sqrt(max(k[1], 1e-30))
    g3 = k[2] / sigma ** 3 if len(k) > 2 else 0.0
    g4 = k[3] / sigma ** 4 if len(k) > 3 else 0.0
    return edgeworth_read(act_fn, k[0], sigma, g3, g4)

def chart_sum_ladder(W1, w2, b2=0.0, n=3000000, seed=0):
    """THE CHART-SUM (structural): E[ReLU(h)] is an EXACT sum over CHARTS (the upstream activation
    patterns), within which h is ~Gaussian. Demonstrates 'the non-Gaussianity is BETWEEN charts': the per-chart
    Gaussian read Σ_charts P(c)·relu_gaussian_mean(μ_c, σ_c) is far more accurate than the UNCONDITIONAL
    global-Gaussian read (which averages the between-chart structure away). Depth-2: a1 = ReLU(W1 g),
    h2 = w2·a1 + b2, g ~ N(0,I); the chart = the first-layer sign pattern (assigned by MC, the ground truth —
    distinct from the cloud-reader, which reads the same mean FROM WEIGHTS). Returns (global_err, chart_err,
    improvement). The reading-ladder rung that proves the chart syntax is the native form."""
    rng = np.random.default_rng(seed)
    m, ni = W1.shape
    g = rng.standard_normal((n, ni))
    pre1 = g @ W1.T
    h2 = np.maximum(pre1, 0.0) @ w2 + b2
    mc_truth = float(np.maximum(h2, 0.0).mean())
    glob = float(relu_gaussian_mean(float(h2.mean()), float(h2.std())))
    chart_id = (pre1 > 0) @ 2 ** np.arange(m)
    chart_sum = 0.0
    for c in np.unique(chart_id):
        sel = chart_id == c
        mu_c = float(h2[sel].mean())
        sig_c = float(h2[sel].std())
        rm = relu_gaussian_mean(mu_c, sig_c) if sig_c > 1e-12 else max(mu_c, 0.0)
        chart_sum += float(sel.mean()) * rm
    glob_err = abs(glob - mc_truth)
    chart_err = abs(chart_sum - mc_truth)
    return {'global_err': glob_err, 'chart_err': chart_err, 'mc_truth': mc_truth, 'improvement': glob_err / max(chart_err, 1e-12)}

def _ncdf(x):
    """Standard normal CDF, vectorized, scipy-free (via torch.erf, numpy in/out)."""
    t = torch.erf(torch.as_tensor(np.asarray(x, dtype=np.float64)) / math.sqrt(2.0))
    return 0.5 * (1.0 + t.numpy())

def _npdf(x):
    return np.exp(-0.5 * np.asarray(x, dtype=np.float64) ** 2) / math.sqrt(2 * math.pi)
_GLx = np.array([-0.9931285991850949, -0.9639719272779138, -0.912234428251326, -0.8391169718222188, -0.7463319064601508, -0.636053680726515, -0.5108670019508271, -0.3737060887154195, -0.2277858511416451, -0.0765265211334973])
_GLw = np.array([0.0176140071391521, 0.0406014298003869, 0.0626720483341091, 0.0832767415767047, 0.1019301198172404, 0.1181945319615184, 0.1316886384491766, 0.142096109318382, 0.1491729864726037, 0.1527533871307258])
_GLX = np.concatenate([_GLx, -_GLx])
_GLW = np.concatenate([_GLw, _GLw])

def _relu_mean_v(mu, s):
    s = np.maximum(s, 1e-300)
    z = mu / s
    return s * _npdf(z) + mu * _ncdf(z)

def _relu_sq_v(mu, s):
    s = np.maximum(s, 1e-300)
    z = mu / s
    return (mu * mu + s * s) * _ncdf(z) + mu * s * _npdf(z)

def _bvn_upper(h, k, rho):
    """P(U>h, V>k) for the standard bivariate normal (vectorized; 20-pt Gauss-Legendre on Plackett's integral)."""
    r = np.clip(rho, -0.9999999, 0.9999999)
    asr = np.arcsin(r)
    Phi_mh = _ncdf(-h)
    Phi_mk = _ncdf(-k)
    half = asr / 2.0
    t = half[..., None] * (_GLX + 1.0)
    st = np.sin(t)
    cs2 = 1.0 - st * st
    expo = -(h[..., None] ** 2 + k[..., None] ** 2 - 2 * h[..., None] * k[..., None] * st) / (2 * cs2)
    integral = half * (_GLW * np.exp(expo)).sum(-1)
    return Phi_mh * Phi_mk + integral / (2 * math.pi)

def _relu_cross(mu_i, mu_j, s_i, s_j, rho):
    """E[ReLU(X)ReLU(Y)] for (X,Y) bivariate normal — the off-diagonal kernel of the covariance propagation."""
    rho = np.clip(rho, -0.9999999, 0.9999999)
    h = -mu_i / s_i
    k = -mu_j / s_j
    P = _bvn_upper(h, k, rho)
    omr2 = 1 - rho * rho
    sq = np.sqrt(np.maximum(omr2, 1e-300))
    ck = (k - rho * h) / sq
    ch = (h - rho * k) / sq
    Pmck = _ncdf(-ck)
    Pmch = _ncdf(-ch)
    ph = _npdf(h)
    pk = _npdf(k)
    EU = ph * Pmck + rho * pk * Pmch
    EV = pk * Pmch + rho * ph * Pmck
    bv = np.exp(-0.5 * (h * h - 2 * rho * h * k + k * k) / omr2) / (2 * math.pi * sq)
    EUV = rho * P + rho * (h * ph * Pmck + k * pk * Pmch) + omr2 * bv
    return mu_i * mu_j * P + mu_i * s_j * EV + mu_j * s_i * EU + s_i * s_j * EUV

def _relu_cov(mu_h, Sigma_h):
    """E[a], Cov[a] for a = ReLU(h), h ~ N(mu_h, Sigma_h) — the Gaussian 2nd-order closure (full off-diagonal
    via the bivariate cross-moment). The propagation kernel of the depth chain."""
    n = mu_h.shape[0]
    s = np.sqrt(np.maximum(np.diag(Sigma_h), 1e-300))
    Ea = _relu_mean_v(mu_h, s)
    Ea2 = _relu_sq_v(mu_h, s)
    rho = Sigma_h / np.outer(s, s)
    np.fill_diagonal(rho, 1.0)
    rho = np.clip(rho, -0.9999999, 0.9999999)
    MI = np.broadcast_to(mu_h[:, None], (n, n))
    MJ = np.broadcast_to(mu_h[None, :], (n, n))
    SI = np.broadcast_to(s[:, None], (n, n))
    SJ = np.broadcast_to(s[None, :], (n, n))
    Eaa = _relu_cross(MI, MJ, SI, SJ, rho)
    np.fill_diagonal(Eaa, Ea2)
    Cov = 0.5 * (Eaa - np.outer(Ea, Ea) + (Eaa - np.outer(Ea, Ea)).T)
    d = np.diag(Cov).copy()
    np.fill_diagonal(Cov, np.maximum(d, 1e-12))
    return (Ea, Cov)

def _edge_relu(mu, sig, g3):
    """E[a], Var[a], k3_central[a] for a = ReLU(h), h ~ Edgeworth(mu, sig, gamma3) — the marginal-skew within-
    chart integrand (mean −(g3 s z/6)phi, 2nd +(g3 s²/3)phi, 3rd-raw +g3 s³ Phi; the SAME function at every layer)."""
    z = mu / sig
    Phi = _ncdf(z)
    phi = _npdf(z)
    rm = sig * phi + mu * Phi
    rsq = (mu ** 2 + sig ** 2) * Phi + mu * sig * phi
    rth = sig ** 3 * ((z ** 3 + 3 * z) * Phi + (z ** 2 + 2) * phi)
    Ea = rm - g3 * sig * z / 6.0 * phi
    Ea2 = rsq + g3 * sig ** 2 / 3.0 * phi
    Ea3 = rth + g3 * sig ** 3 * Phi
    var = np.maximum(Ea2 - Ea ** 2, 1e-30)
    k3 = Ea3 - 3 * Ea * Ea2 + 2 * Ea ** 3
    return (Ea, var, k3)

def chain_corrected(Ws, n):
    """THE DEPTH CHAIN: full-Σ 2nd-order propagation (the global closure carries every mode) PLUS a
    cheap MARGINAL-SKEW non-Gaussian correction — carry the per-unit 3rd central moment, propagate the marginal
    skew by the diagonal-coskew rule k3(h^{l+1}) = (W**3) @ k3_marg(a^l), and read E[a]/Var[a]/k3 through the
    Edgeworth-ReLU integrand (the SAME within-chart function at every layer). Off-diagonal Cov stays the Gaussian
    closure. Returns the per-layer per-neuron mean rows. (Ported from k4port/chain_corrected.py.)"""
    E = np.zeros(n)
    Cov = np.eye(n)
    k3m = np.zeros(n)
    rows = []
    for W in Ws:
        mu_h = W @ E
        Sig_h = W @ Cov @ W.T
        Sig_h = 0.5 * (Sig_h + Sig_h.T)
        k3_h = W ** 3 @ k3m
        sig = np.sqrt(np.maximum(np.diag(Sig_h), 1e-30))
        g3 = np.clip(k3_h / sig ** 3, -8.0, 8.0)
        Ea, var, k3a = _edge_relu(mu_h, sig, g3)
        _, Cov_g = _relu_cov(mu_h, Sig_h)
        Cov_new = Cov_g.copy()
        np.fill_diagonal(Cov_new, var)
        E, Cov, k3m = (Ea, Cov_new, k3a)
        rows.append(E)
    return rows

def rnn_forward(x, W_ih, W_hh, W_out):
    """The bias-free ReLU-RNN unrolled over T steps (h_0=0): h_t = ReLU(W_ih x_t + W_hh h_{t-1}); out = W_out h_T.
    Positively homogeneous in x (no biases) — the property that makes the charts CONES. x: [B,T]."""
    B, T = x.shape
    h = np.zeros((B, W_hh.shape[0]))
    for t in range(T):
        h = np.maximum(x[:, t:t + 1] @ W_ih.T + h @ W_hh.T, 0.0)
    return h @ W_out.T

def chart_bits(x, W_ih, W_hh):
    """The packed ReLU on/off pattern (the chart id) of the bias-free RNN — readout-agnostic (the chart
    partition depends only on (W_ih, W_hh, h_0=0), NOT the readout: classification or scalar regression)."""
    B, T = x.shape
    d = W_hh.shape[0]
    h = np.zeros((B, d))
    bits = np.zeros(B, dtype=np.int64)
    for t in range(T):
        z = x[:, t:t + 1] @ W_ih.T + h @ W_hh.T
        on = z > 0
        for i in range(d):
            bits = bits * 2 + on[:, i]
        h = np.maximum(z, 0.0)
    return bits

def fan_signature(x, W):
    """The verdict-cell key per input for the 2nd-argmax family: (chart bits, model pred = argmax logit,
    true = 2nd-argmax position = argsort[-2], argmax position = argsort[-1])."""
    W_ih, W_hh, W_out = W
    bits = chart_bits(x, W_ih, W_hh)
    pred = np.argmax(rnn_forward(x, W_ih, W_hh, W_out), 1)
    order = np.argsort(x, 1)
    return (bits, pred, order[:, -2], order[:, -1])

def masks_from_bits(bits, T, d):
    """Unpack the packed chart bits back into the (T, d) ReLU on/off mask."""
    m = np.zeros((T, d))
    for t in range(T - 1, -1, -1):
        for i in range(d - 1, -1, -1):
            m[t, i] = bits & 1
            bits >>= 1
    return m

def cone_maps(W_ih, W_hh, W_out, masks, T=None):
    """The EXACT per-chart affine data for an activation pattern `masks` [(T,d) in {0,1}]: the constraint rows
    (each h_t pre-activation as a signed linear functional of x) and the logit/value matrix L_c = W_out·M_c
    (M_c = the gated weight product). Pass T explicitly for a SCALAR (1×d regression) readout — W_out.shape[0]
    would mis-infer T=1. Returns (signed_rows, L_c)."""
    d = W_hh.shape[0]
    if T is None:
        T = W_out.shape[0]
    M = np.zeros((d, T))
    rows = []
    for t in range(T):
        A = np.outer(W_ih[:, 0], np.eye(T)[t]) + W_hh @ M
        for i in range(d):
            if np.linalg.norm(A[i]) > 1e-12:
                rows.append((1.0 if masks[t, i] else -1.0, A[i].copy()))
        M = masks[t][:, None] * A
    return (rows, W_out @ M)

def cell_constraints(W, bits, pred, true, amax):
    """The full H-rep {x : Dx >= 0} of one VERDICT cell: the chart's signed cone facets + the model's
    argmax-decision hyperplanes (L[pred]-L[j]) + the true-order hyperplanes (e_amax-e_true, e_true-e_j). Rows
    unit-normalized + de-duped so feasibility tolerances are geometric (trained nets have near-duplicate
    neuron planes). Returns (D [unit rows], L_c)."""
    W_ih, W_hh, W_out = W
    T, d = (W_out.shape[0], W_hh.shape[0])
    rows, L = cone_maps(W_ih, W_hh, W_out, masks_from_bits(int(bits), T, d))
    D = [s * r for s, r in rows]
    D += [L[pred] - L[j] for j in range(T) if j != pred]
    e = np.eye(T)
    D.append(e[amax] - e[true])
    D += [e[true] - e[j] for j in range(T) if j not in (true, amax)]
    Dn = []
    for r in D:
        nr = np.linalg.norm(r)
        if nr < 1e-12:
            continue
        u = r / nr
        if not any((float(np.dot(u, q)) > 1 - 1e-12 for q in Dn)):
            Dn.append(u)
    return (np.array(Dn), L)

def rays_of(D, tol=1e-10):
    """The extreme rays (spherical-polygon vertices) of the cone {x : Dx >= 0} on S^2: the pairwise facet
    intersections D[i]×D[j] (both signs) that satisfy every constraint, de-duped at ~1e-6 rad."""
    rays = []
    for i, j in itertools.combinations(range(len(D)), 2):
        r = np.cross(D[i], D[j])
        nr = np.linalg.norm(r)
        if nr < 1e-12:
            continue
        for s in (1.0, -1.0):
            v = s * r / nr
            if np.all(D @ v >= -tol):
                rays.append(v)
    keep = []
    for v in rays:
        if not any((np.dot(v, u) > 1 - 5e-13 for u in keep)):
            keep.append(v)
    return keep

def solid_angle(D, tol=1e-10):
    """The EXACT solid angle of {x in R^3 : Dx >= 0} via spherical Gauss-Bonnet (a convex central cone is a
    spherical polygon; area = Σ interior vertex angles − (k−2)π). Rows of D must be unit-normalized; the
    isotropic-Gaussian measure of the cone is this/4π (rotational invariance). The k=2 lune branch is guarded:
    a 2-vertex cell with >3 planes is the degenerate-thin sliver class (RETIRED → returns 0, route via bound).
    Returns (omega, n_vertices)."""
    G = D @ D.T
    if np.any(G < -(1 - 1e-12)):
        return (0.0, 0)
    R = rays_of(D, tol)
    if not R:
        return (0.0, 0)
    R = np.array(R)
    k = len(R)
    if k < 3:
        if k == 2:
            if len(D) > 3:
                return (0.0, k)
            act = [D[i] for i in range(len(D)) if max(abs(D[i] @ R[0]), abs(D[i] @ R[1])) < 1e-08]
            if len(act) >= 2:
                n1, n2 = (act[0] / np.linalg.norm(act[0]), act[1] / np.linalg.norm(act[1]))
                return (2 * (np.pi - np.arccos(np.clip(np.dot(n1, n2), -1, 1))), k)
        return (0.0, k)
    c = R.mean(0)
    c /= np.linalg.norm(c)
    ref = R[0] - np.dot(R[0], c) * c
    ref /= np.linalg.norm(ref)
    ref2 = np.cross(c, ref)
    ang = np.arctan2(R @ ref2, R @ ref)
    R = R[np.argsort(ang)]
    total = 0.0
    for i in range(k):
        v, a, b = (R[i], R[(i - 1) % k], R[(i + 1) % k])
        ta = a - np.dot(a, v) * v
        tb = b - np.dot(b, v) * v
        ta /= np.linalg.norm(ta)
        tb /= np.linalg.norm(tb)
        total += np.arccos(np.clip(np.dot(ta, tb), -1, 1))
    return (total - (k - 2) * np.pi, k)

def walk_cells_T3(W, sweep_n=120000, sweep_seed=5):
    """BFS facet-crossing walk -> the COMPLETE verdict-cell set with a witness per cell, on S^2 (T=3), any
    width. Seed from a random sweep, then cross each cell's facets (step just past each plane) to discover
    neighbors until closure. The robust completeness primitive behind the wedge + exact-fan
    accuracy (a random sweep alone misses thin cells; the walk closes Σ Ω to 4π). Returns {cell_key: witness}."""
    rng = np.random.default_rng(sweep_seed)
    X = rng.standard_normal((sweep_n, 3))
    bits, pred, true, amax = fan_signature(X, W)
    cells = {}
    for i in range(len(X)):
        key = (int(bits[i]), int(pred[i]), int(true[i]), int(amax[i]))
        if key not in cells:
            cells[key] = X[i] / np.linalg.norm(X[i])
    queue = collections.deque(cells.keys())
    visited = set(cells.keys())
    while queue:
        key = queue.popleft()
        D, _ = cell_constraints(W, *key)
        R = rays_of(D)
        for i in range(len(D)):
            ni = D[i] / max(np.linalg.norm(D[i]), 1e-300)
            on_face = [v for v in R if abs(np.dot(D[i], v)) < 1e-08]
            base = np.mean(on_face, axis=0) if on_face else cells[key] - np.dot(cells[key], ni) * ni
            nb = np.linalg.norm(base)
            if nb < 1e-12:
                continue
            base = base / nb
            for eps in (1e-09, 1e-07, 1e-05, 0.001):
                xp = base - eps * ni
                xp = xp / np.linalg.norm(xp)
                bb, pp, tt, am = fan_signature(xp[None, :], W)
                k2 = (int(bb[0]), int(pp[0]), int(tt[0]), int(am[0]))
                if k2 not in visited:
                    visited.add(k2)
                    cells[k2] = xp
                    queue.append(k2)
    return cells

def boundary_mass_wedge_s1(model_normal, true_tie_normal):
    """THE WEDGE (T=2 / S^1, the M_2,2 crown jewel): a bias-free comparator errs exactly
    in the Gaussian WEDGE between its DECISION hyperplane (normal `model_normal`) and the TRUE tie-hyperplane
    (normal `true_tie_normal`, e.g. x0=x1 -> [1,-1]). For isotropic input on S^1 the boundary mass (the
    disagreement measure) = the oriented angle between the two normals / pi; accuracy = 1 - boundary_mass.
    Read straight from the WEIGHTS — NO Monte Carlo. (This is 'accuracy is a solid angle', T=2.)"""
    a = np.asarray(model_normal, float)
    b = np.asarray(true_tie_normal, float)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    gamma = math.acos(max(-1.0, min(1.0, cos)))
    return gamma / math.pi

def completeness_certificate(component_contribs, kept_set, close_bar=0.95):
    """THE COMPLETENESS CRITERION (the discriminator the field lacks): given each named
    component's contribution to a behavior and a KEPT set, recovered = sum(kept)/sum(all). The certificate
    CLOSES (the account is complete) iff recovered >= close_bar; otherwise it OPENS and *names the missing
    scale* — the largest dropped contributor whose restoration recovers the gap. Stays silent on redundant
    components (dropping them still closes). Returns (recovered, closes, named_missing)."""
    total = sum(component_contribs.values())
    kept = sum((component_contribs[k] for k in kept_set if k in component_contribs))
    recovered = kept / total if total else 1.0
    missing = sorted((k for k in component_contribs if k not in kept_set), key=lambda k: component_contribs[k], reverse=True)
    closes = recovered >= close_bar
    return {'recovered': recovered, 'closes': closes, 'named_missing': None if closes else missing[0] if missing else None}

def exact_coverage_decompose(contribs, total):
    """THE NATIVE whole-model coverage read (the FAN, not the ablation-recovery SHADOW). Given the EXACT additive
    per-component contributions to a behavior's readout direction — each via `dla_dir_through_lnf`, so by GATE-R they
    SUM to the behavior's logit — name the SIGNED carriers and suppressors and certify completeness BY CONSTRUCTION.
    Where an ablation-recovery greedy is defeated by a REDUNDANT carrier set (single-head locate-by-kills is blind to
    it — the carrier's removal doesn't kill the behavior because backups compensate), the exact decomposition reads
    every carrier at its LITERAL contribution. residual = |total - Σ contribs| -> 0 (the substrate principle,
    deterministic; the certificate law applied to a behavior: behavior = Σ named contributions, residual 0).
    Returns {residual, total, csum, writers, suppressors, minimal_set, minimal_k, overproduction}: writers = positive
    contributors (desc), suppressors = negative (asc), minimal_set = the fewest top writers whose CUMULATIVE
    contribution alone reaches `total` (the rest of the writers + the suppressors = the exactly-named complement),
    overproduction = Σwriters - total = the suppression the complement must supply (the saturation-redundancy,
    exactly named). Pure (no model)."""
    items = sorted(contribs.items(), key=lambda kv: -float(kv[1]))
    csum = float(sum((float(v) for v in contribs.values())))
    writers = [(k, float(v)) for k, v in items if float(v) > 0]
    suppressors = sorted([(k, float(v)) for k, v in items if float(v) < 0], key=lambda kv: kv[1])
    cum = 0.0
    minimal = []
    for k, v in writers:
        cum += v
        minimal.append((k, v))
        if cum >= float(total):
            break
    return {'residual': abs(csum - float(total)), 'total': float(total), 'csum': csum, 'writers': writers, 'suppressors': suppressors, 'minimal_set': minimal, 'minimal_k': len(minimal), 'overproduction': sum((v for _, v in writers)) - float(total)}

def dla_trajectory(layer_contribs, total, commit_frac=0.5):
    """THE EXACT DLA TRAJECTORY (the native per-layer commit read — replacing activation-patching for 'when does a feature
    commit'). Given the per-LAYER exact contributions to a behavior's readout direction (the same `dla_dir_through_lnf`
    contributions of the exact decomposition, grouped by residual-stream layer and accumulated in order), the cumulative
    sum is the behavior logit BUILDING UP the residual stream — by GATE-R the final cumulative == total. The COMMIT LAYER
    is the first layer at which the cumulative reaches `commit_frac` of the final total: a native read of when the answer
    direction is determined, no patching. layer_contribs: an ordered list [(layer, contribution), ...] (embed first).
    Returns {cumulative: [(layer, cum), ...], commit_layer, total, final}. Pure (no model)."""
    cum = 0.0
    traj = []
    commit = None
    thr = commit_frac * float(total)
    for lyr, c in layer_contribs:
        cum += float(c)
        traj.append((lyr, cum))
        if commit is None and (total >= 0 and cum >= thr or (total < 0 and cum <= thr)):
            commit = lyr
    return {'cumulative': traj, 'commit_layer': commit, 'total': float(total), 'final': cum}

def multiscale_certificate(scale_errors, channels):
    """the MULTI-SCALE certificate (the longest_cycle result: 'do not flatten the
    hierarchy'). accuracy = 1 - sum of the per-scale boundary masses; a certificate with too FEW channels
    flattens the hierarchy, under-counts the error, and fails to close. scale_errors: {scale: boundary_mass};
    channels: the scales this certificate accounts for. Returns the certified accuracy."""
    return 1.0 - sum((scale_errors[s] for s in channels if s in scale_errors))

def t3_boundary_mass_from_weights(W):
    """(S^2 / T=3) — the GENERAL from-weights boundary mass / accuracy. Walk the complete cell set,
    measure each cell's EXACT solid angle, accumulate accuracy = Σ Ω(correct cells)/4π. Error cells (pred != true)
    are the weights-only WEDGES between the model decision hyperplane (from L_c = W_out·M_c) and the true rank-tie
    hyperplane (x_p = x_q); attribute each to the rank tie it straddles (gap_12 = max/runner-up, gap_23 =
    runner-up/3rd). The S^2 GENERALIZATION of `boundary_mass_wedge_s1` (the T=2/S^1 special case). No MC, no
    P(wrong|margin) fit — every facet read off (W_ih, W_hh, W_out) and the axes. Returns (acc, total_measure,
    err_by_tie, n_cells)."""
    cells = walk_cells_T3(W)
    tot = acc = 0.0
    err_by_tie = {'gap_12': 0.0, 'gap_23': 0.0}
    for key, wit in cells.items():
        D, _L = cell_constraints(W, *key)
        om, _k = solid_angle(D)
        tot += om
        b, p, t, am = key
        if p == t:
            acc += om
        elif om > 0:
            xs = np.sort(wit)
            tie = 'gap_12' if xs[-1] - xs[-2] < xs[-2] - xs[-3] else 'gap_23'
            err_by_tie[tie] += om
    return (acc / (4 * math.pi), tot, err_by_tie, len(cells))

def regression_chart_slope(W_ih, W_hh, W_out, bits, T):
    """the model's per-chart affine SLOPE a_c = W_out·M_c (∈ R^T) for a SCALAR-readout (1×d
    regression) net, with T passed explicitly (W_out.shape[0]=1 would mis-infer T)."""
    d = W_hh.shape[0]
    _rows, L = cone_maps(W_ih, W_hh, W_out, masks_from_bits(int(bits), T, d), T=T)
    return L[0]

def regression_mse_chart_sum(W, x, true_slope_fn):
    """THE REGRESSION CERTIFICATE: MSE = Σ_cells ∫_{R_k} ((a_k − g_k)·x)² dμ, an EXACT, additive
    (cells partition input space, no cross-terms) decomposition of a scalar-readout net's MSE. a_k = W_out·M_c
    (from the WEIGHTS), g_k = the true function's per-cell affine slope (from the TASK, e.g. the median basis
    row). Classification boundary mass is the SPECIAL CASE: replace ((a_k−g_k)·x)² with a 0/1 verdict
    indicator and the cone second moment ∫u uᵀ collapses to the measure ∫1 (the 'one tensor order' lift).
    `true_slope_fn(x) -> (slopes [N,T], true_val [N])`. Returns the chart-sum MSE, the direct MSE (anchor), the
    affine-exactness gap, n_cells, and the perfect-fit (Δ≈0) MSE share (the regression image of zero boundary
    mass)."""
    W_ih, W_hh, W_out = W
    T = x.shape[1]
    bits = chart_bits(x, W_ih, W_hh)
    g, true_val = true_slope_fn(x)
    y = rnn_forward(x, W_ih, W_hh, W_out)[:, 0]
    y_aff = np.empty(len(x))
    affine_gap = 0.0
    cell_sum = 0.0
    perfect_fit = 0.0
    n_cells = 0
    for b in np.unique(bits):
        a_c = regression_chart_slope(W_ih, W_hh, W_out, b, T)
        selb = bits == b
        y_aff[selb] = x[selb] @ a_c
        affine_gap = max(affine_gap, float(np.abs(y_aff[selb] - y[selb]).max()))
        for gkey in {tuple(row) for row in g[selb]}:
            gk = np.array(gkey)
            sel = selb & np.all(g == gk, axis=1)
            ev = float(np.sum((x[sel] @ (a_c - gk)) ** 2))
            cell_sum += ev
            n_cells += 1
            if np.linalg.norm(a_c - gk) < 1e-09:
                perfect_fit += ev
    mse_direct = float(np.mean((y - true_val) ** 2))
    return {'mse_chart_sum': cell_sum / len(x), 'mse_direct': mse_direct, 'affine_gap': affine_gap, 'n_cells': n_cells, 'perfect_fit_mse': perfect_fit / len(x)}

def gap_vector(x):
    """the descending consecutive sorted-value gaps per row: gaps[:,k] = x(k+1) − x(k+2), i.e.
    gaps[:,0]=gap_12 (max − runner-up), gaps[:,1]=gap_23, ... gaps[:,T-2]=gap_{T-1,T}. Plus the true 2nd-argmax
    verdict position (argsort[-2]). These consecutive-rank margins ARE the deciding ties of rank selection."""
    xs = np.sort(x, axis=1)
    xd = xs[:, ::-1]
    gaps = xd[:, :-1] - xd[:, 1:]
    verdict = np.argsort(x, axis=1)[:, -2]
    return (gaps, verdict)

def active_rank(gaps, thresh, max_rank):
    """the SHALLOWEST small gap walking down from the top: the smallest k in 1..max_rank with
    gap_{k,k+1} < thresh and every shallower gap >= thresh. 0 = no active tie (all gaps large — the
    'all-ties-open' residual bucket). The depth at which the elimination is ambiguous; the unique, partitioning
    attribution of each input to its deciding tie."""
    small = gaps[:, :max_rank] < thresh
    has = small.any(axis=1)
    first = np.argmax(small, axis=1)
    return np.where(has, first + 1, 0).astype(np.int64)

def rank_tie_partition(pred, x, thresh=0.5, max_rank=None):
    """THE CONVERGENT RANK-TIE CERTIFICATE: accuracy = 1 − Σ_k boundary-mass(rank-k tie). Attribute
    every error to its ACTIVE rank tie (the shallowest small gap), and read the per-rank boundary mass, the
    super-geometric depletion factor (median consecutive ratio — ~20×/rank at M_16,10 scale), the all-ties-open
    residual mass, and the cumulative residual after summing k ranks (the convergence: how few ties certify the
    accuracy). THE COMPLETENESS CRITERION: a ~empty all-ties-open bucket CLOSES the account; a non-empty one
    OPENS it and names a deeper missing tie (the residual lands where the next scale lives). Returns the boundary
    mass per rank, the all-large residual, total error, the residual-after-k, and the depletion factor."""
    gaps, verdict = gap_vector(x)
    T = x.shape[1]
    n_rank = min(max_rank or T - 1, gaps.shape[1])
    bad = pred != verdict
    active = active_rank(gaps, thresh, n_rank)
    err_by = np.zeros(n_rank + 1, dtype=np.int64)
    np.add.at(err_by, active[bad], 1)
    N = len(x)
    boundary_mass = err_by / N
    total_err = float(bad.mean())
    resid = []
    cum = 0.0
    for k in range(1, n_rank + 1):
        cum += boundary_mass[k]
        resid.append(total_err - cum)
    ratios = [boundary_mass[k - 1] / boundary_mass[k] for k in range(2, n_rank + 1) if boundary_mass[k] > 0 and boundary_mass[k - 1] > 0]
    depletion = float(np.median(ratios)) if ratios else float('nan')
    return {'boundary_mass': boundary_mass.tolist(), 'all_large_residual': float(boundary_mass[0]), 'total_err': total_err, 'residual_after_k': resid, 'depletion_factor': depletion, 'n_rank': n_rank}

def target_rank_verdict(x, target_rank):
    """The true verdict position for selecting the `target_rank`-th LARGEST value (1-indexed: 1=max, 2=runner-up,
    ..., T=min). 2nd-argmax = target_rank 2; the median = target_rank T−(T//2)."""
    return np.argsort(x, axis=1)[:, -target_rank]

def _gated_product(W_ih, W_hh, mask):
    """The exact per-chart gated weight product M_c (d x T): h_T = M_c x inside the chart `mask` (the M of
    cone_maps, exposed so the edit calculus can read s_c = M_c[:,0]+M_c[:,1])."""
    d = W_hh.shape[0]
    T = mask.shape[0]
    M = np.zeros((d, T))
    for t in range(T):
        A = np.outer(W_ih[:, 0], np.eye(T)[t]) + W_hh @ M
        M = mask[t][:, None] * A
    return M

def comparator_readout_edit(W_ih, W_hh, W_out, close_chart):
    """DEPTH 1 -- the readout edit. Rotate W_out so the comparator boundary in `close_chart` coincides with the
    true tie x0=x1, in closed form: w' = perp(s_c) (so w'.s_c=0, the exact facet-closure condition), oriented
    like w_diff and scaled to |w_diff|. W_out cannot move the chart partition, so this is collateral-free BY
    CONSTRUCTION. Returns (W_out_new, w'). 2-element (d=2) comparator."""
    T, d = (W_out.shape[0], W_hh.shape[0])
    M = _gated_product(W_ih, W_hh, masks_from_bits(close_chart, T, d))
    s = M[:, 0] + M[:, 1]
    wd = W_out[0] - W_out[1]
    p = np.array([-s[1], s[0]])
    p = p / np.linalg.norm(p)
    if p @ wd < 0:
        p = -p
    wprime = np.linalg.norm(wd) * p
    dW = 0.5 * (wprime - wd)
    W_out_new = W_out.copy()
    W_out_new[0] += dW
    W_out_new[1] -= dW
    return (W_out_new, wprime)

def comparator_recurrence_edit(W_ih, W_hh, wprime, close_chart):
    """DEPTH 2 -- the recurrence edit. Close the residual facet `close_chart` (the one the readout could not
    reach, from the s-splay) by a minimal-norm edit to the SINGLE W_hh column that facet threads. It touches
    only that column, so the other facet (a different column) and n_c[1] (no W_hh) are untouched. It DOES move
    the t=1 charts -> verify exhaustively. Returns W_hh_new."""
    T, d = (2, W_hh.shape[0])
    mask = masks_from_bits(close_chart, T, d)
    col = int(np.argmax(mask[0]))
    a = float((mask[0] * W_ih[:, 0])[col])
    beta = float(wprime @ W_ih[:, 0])
    tau = -beta / a
    resid = tau - float(wprime @ W_hh[:, col])
    W_hh_new = W_hh.copy()
    W_hh_new[:, col] = W_hh_new[:, col] + resid / float(wprime @ wprime) * wprime
    return W_hh_new

def target_rank_error_partition(pred, x, target_rank, thresh=0.5):
    """THE TARGET-RANK LAW: accuracy = 1 − Σ boundary-mass(ties ADJACENT to the target rank). The
    same rank-selection machine re-pointed at any target rank; the error slides to the two ties straddling the
    target (gap_{r-1,r} above, gap_{r,r+1} below) — SYMMETRIC about a middle rank (the median flips equally to
    its upper and lower neighbours). Returns the error share on each adjacent tie, the symmetry |above − below|,
    the off-adjacent residual (error at NEITHER adjacent tie — small for a target-tie-driven model), and the
    adjacent share of total error."""
    gaps, _ = gap_vector(x)
    verdict = target_rank_verdict(x, target_rank)
    bad = pred != verdict
    N = len(x)
    up = gaps[:, target_rank - 2] if target_rank - 2 >= 0 else np.full(N, np.inf)
    dn = gaps[:, target_rank - 1] if target_rank - 1 < gaps.shape[1] else np.full(N, np.inf)
    small_up = up < thresh
    small_dn = dn < thresh
    err_up = float((bad & small_up & (up <= dn)).sum()) / N
    err_dn = float((bad & small_dn & (dn < up)).sum()) / N
    err_off = float((bad & ~(small_up | small_dn)).sum()) / N
    total_err = float(bad.mean())
    return {'err_above': err_up, 'err_below': err_dn, 'err_off_adjacent': err_off, 'total_err': total_err, 'symmetry': abs(err_up - err_dn), 'adjacent_share': (err_up + err_dn) / total_err if total_err else 0.0}

def contraction_metrics(survival_sets):
    """the path/trajectory read on the REALIZED route: given the surviving-candidate set at each step
    (a list of sets), measure the monotone-contraction signature. Genuine elimination => |S(t)| non-increasing,
    rho_mult=0 (no candidate BUILT from outside the parent set — contraction by removal, not construction),
    re_entry=0 (once eliminated, stays eliminated). The answer is what survives. (Read on the prefix, never the
    population mixture — Law 2.)"""
    sizes = [len(s) for s in survival_sets]
    mono = all((sizes[i + 1] <= sizes[i] for i in range(len(sizes) - 1)))
    eliminated = set()
    re_entry = 0
    rho_mult = 0
    prev = survival_sets[0] if survival_sets else set()
    for t, s in enumerate(survival_sets):
        for c in s:
            if c in eliminated:
                re_entry += 1
            if t > 0 and c not in prev:
                rho_mult += 1
        eliminated |= prev - s
        prev = s
    return {'sizes': sizes, 'monotone': mono, 'rho_mult': rho_mult, 're_entry': re_entry}

def mutual_information(a, b):
    """Discrete mutual information I(A;B) in BITS between two integer-labeled arrays — the operation-decode
    metric: how much a model's branch decision A tells you about a net-independent input-rank event B."""
    a = np.asarray(a)
    b = np.asarray(b)
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    J = np.zeros((ia.max() + 1, ib.max() + 1))
    np.add.at(J, (ia, ib), 1.0)
    J /= J.sum()
    pa = J.sum(1, keepdims=True)
    pb = J.sum(0, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        m = J * np.log2(J / (pa @ pb))
    return float(np.nansum(m))

def decode_operation(branches, events):
    """DISASSEMBLY by operation-decode: name a model's branch decision by the net-independent
    input-rank EVENT it most encodes. `branches`: the model's discrete per-input decision (a letter / argmax /
    routing choice). `events`: {name: integer event labels} of candidate ground-truth operations (e.g.
    sign(x0-x1), which-rank-is-the-new-max). Returns {name: I(branch; event) bits}, sorted desc — the decode
    NAMES the operation by the highest-MI event. CALIBRATION GATE: recover the KNOWN operation to the bit on a
    hand-checkable model before trusting the read on an unknown one (M_2,2: sign(x0-x1), MI 0.8847)."""
    return dict(sorted(((name, mutual_information(branches, ev)) for name, ev in events.items()), key=lambda kv: -kv[1]))

def native_syntax_census(W, X):
    """the recurrent fan's NATIVE SYNTAX: the per-step ALPHABET (distinct letters = per-step
    activation patterns), the GRAMMAR (letter→letter transition density), and the distinct-WORD count (realized
    chart-paths). The measured combinatorial objects of the recurrent atlas. Returns alphabet[t], grammar
    density[t], n_words, and the 2^d letter ceiling."""
    W_ih, W_hh, W_out = W
    B, T = X.shape
    d = W_hh.shape[0]
    h = np.zeros((B, d))
    letters = np.zeros((B, T), dtype=np.int64)
    for t in range(T):
        z = X[:, t:t + 1] @ W_ih.T + h @ W_hh.T
        on = z > 0
        lt = np.zeros(B, dtype=np.int64)
        for i in range(d):
            lt = lt * 2 + on[:, i]
        letters[:, t] = lt
        h = np.maximum(z, 0.0)
    alphabet = [int(len(np.unique(letters[:, t]))) for t in range(T)]
    dens = []
    for t in range(T - 1):
        pairs = len(set(zip(letters[:, t].tolist(), letters[:, t + 1].tolist())))
        dens.append(pairs / max(1, alphabet[t] * alphabet[t + 1]))
    n_words = len(set(map(tuple, letters.tolist())))
    return {'alphabet': alphabet, 'grammar_density': dens, 'n_words': n_words, 'max_letters': 2 ** d}

def vocabulary_collapse(W_book, W_random, X):
    """the BOOK-vs-LANDSCAPE discriminator: a structured ('book') net's letter/word vocabulary
    COLLAPSES below a same-shape random ('landscape') net's. Returns the alphabet- and word-collapse ratios
    (random / book); > 1 means the book reads as more compressed. (Fresh-crossing is NOT the discriminator —
    it is 100% terrain for full-rank recurrent nets; vocabulary collapse is.)"""
    cb = native_syntax_census(W_book, X)
    cr = native_syntax_census(W_random, X)
    return {'alphabet_collapse': float(np.mean(cr['alphabet']) / max(1.0, np.mean(cb['alphabet']))), 'word_collapse': cr['n_words'] / max(1, cb['n_words']), 'book_alphabet': cb['alphabet'], 'random_alphabet': cr['alphabet']}

def fourier_circuit_frequencies(embedding, top_frac=0.9):
    """the modular-addition establishment-tie DISASSEMBLY: recover a modular-addition model's KEY FREQUENCIES.
    The DFT of the embedding (over the token axis) concentrates its non-constant power on a SPARSE frequency set
    — the Fourier-multiplication circuit (the published mechanism, e.g. the {3,8} key set). Returns the
    frequencies carrying `top_frac` of the non-constant power. (Recover the known mechanism BEFORE deploying.)"""
    E = np.asarray(embedding)
    F = np.fft.rfft(E, axis=0)
    power = (np.abs(F) ** 2).sum(axis=1)
    power[0] = 0.0
    order = np.argsort(-power)
    cum = np.cumsum(power[order]) / (power.sum() + 1e-30)
    k = int(np.searchsorted(cum, top_frac) + 1)
    return sorted((int(f) for f in order[:k]))

def greater_than_deciding_surface(start_years, predicted_years):
    """the greater-than NOVEL BUILD: characterize the comparator's DECIDING SURFACE against the
    pre-registered hypothesis. Returns (a) the off-by-one in-band fraction — if LOW, the pre-registered
    'decides at predicted==start+1' band is REFUTED; and (b) the ceiling-clearing signature corr(deficit, start)
    where deficit = start - predicted — POSITIVE means the surface is 'clear the boundary', the model
    UNDERSHOOTS at high years (a coarse shortcut-router), not off-by-one. (Let the grid refute the prereg.)"""
    s = np.asarray(start_years, float)
    pr = np.asarray(predicted_years, float)
    in_band = float((np.abs(pr - (s + 1)) <= 1).mean())
    deficit = s - pr
    ceil_corr = float(np.corrcoef(deficit, s)[0, 1]) if s.std() > 0 else 0.0
    return {'offbyone_in_band': in_band, 'ceiling_corr': ceil_corr}

def discriminative_restoration(restore_recovered, close_bar=0.95):
    """name the missing scale by DISCRIMINATIVE RESTORATION (not by assertion): from a broken circuit
    (one op mean-ablated), restore each CANDIDATE op alone and measure the recovered behavior fraction. The
    dropped op is the one whose restoration RECOVERS (clears close_bar) while the others do not — identified by
    where the restoration acts, uniquely. (The fix for the circular `named_op := dropped_op` caught earlier.)
    restore_recovered: {op: recovered fraction when ONLY that op is restored}. Returns the named op
    + whether the identification is clean (exactly one op clears the bar)."""
    ranked = sorted(restore_recovered.items(), key=lambda kv: -kv[1])
    top, top_rec = ranked[0]
    clean = top_rec >= close_bar and all((r < close_bar for _, r in ranked[1:]))
    return {'named_op': top if clean else None, 'recovered': top_rec, 'clean': clean, 'ranked': ranked}

def svd_rank_classify(singular_values, knee=0.1, dense_eff_rank=8):
    """classify a weight-diff's SVD spectrum: rank = #{σ_i/σ_0 > knee}; effective_rank = (Σσ)²/Σσ²
    (the participation ratio). ROME-RANK1 (rank 1, one localized fact edit); STACKED-RANKN (2..dense_eff_rank, a
    few stacked edits); FINE-TUNE-DENSE (rank/eff-rank ≥ dense_eff_rank, slow decay); NO-CHANGE (no σ > 0). Pure
    — no model. Returns (classification, detail)."""
    s = np.asarray(singular_values, dtype=float)
    s = s[s > 0]
    if s.size == 0:
        return ('NO-CHANGE', {'rank': 0, 'effective_rank': 0.0})
    s = np.sort(s)[::-1]
    rank = int((s / float(s[0]) > knee).sum())
    s1 = float(s.sum())
    s2 = float((s ** 2).sum())
    eff = s1 * s1 / s2 if s2 > 1e-12 else 1.0
    if rank >= dense_eff_rank or eff >= dense_eff_rank:
        cls = 'FINE-TUNE-DENSE'
    elif rank == 1:
        cls = 'ROME-RANK1'
    else:
        cls = 'STACKED-RANK%d' % rank
    return (cls, {'rank': rank, 'effective_rank': float(eff)})

def decode_direction_to_tokens(write_vec, W_U, topk=12, ln_gain=None):
    """decode a residual WRITE direction (the edit's recovered VALUE) to object TOKENS through the
    unembed W_U [vocab, d_model], LN-aware (center + gain; the top tokens are the signal, not the absolute
    logit): logits ~ ((write − mean) * gamma) @ W_Uᵀ. Returns the top-k (token_id, logit)."""
    w = np.asarray(write_vec, dtype=float)
    w = w - w.mean()
    if ln_gain is not None:
        w = w * np.asarray(ln_gain, dtype=float)
    logits = np.asarray(W_U, dtype=float) @ w
    return [(int(j), float(logits[j])) for j in np.argsort(-logits)[:topk]]

def sign_resolved_decode(write_vec, W_U, topk=12, ln_gain=None):
    """The recovered VALUE direction's SIGN is ambiguous (SVD) → decode BOTH ±write; the object tops one of them."""
    pos = decode_direction_to_tokens(write_vec, W_U, topk, ln_gain)
    neg = decode_direction_to_tokens(-np.asarray(write_vec, dtype=float), W_U, topk, ln_gain)
    return {'plus_ids': [t for t, _ in pos], 'minus_ids': [t for t, _ in neg]}

def rank_entities_by_alignment(key_vec, entity_resids):
    """locate the edited SUBJECT: rank candidate entities by the ABSOLUTE cosine of their key-space
    residual to the recovered key AXIS (the SVD key's sign is ambiguous; the edited subject lies ALONG the axis
    either sign). entity_resids: {name: residual}. Returns [(name, |cos|, signed_cos)] desc — top = the subject,
    next = the ripple/bleed set (the population read). Pure (no model)."""
    kn = np.asarray(key_vec, dtype=float)
    kn = kn / (np.linalg.norm(kn) + 1e-12)
    out = []
    for name, r in entity_resids.items():
        vn = np.asarray(r, dtype=float)
        vn = vn / (np.linalg.norm(vn) + 1e-12)
        c = float(vn @ kn)
        out.append((name, abs(c), c))
    out.sort(key=lambda t: -t[1])
    return out

def relational_consistency_score(features, outputs, k=8):
    """the Ω-auditor's consistency readout (SIG1): a fact-edit creates a RELATIONAL DISCONTINUITY —
    the edited subject's relation-output disagrees with what its NEIGHBOURS predict ('Rome skews neighbors'),
    while a genuine fact is consistent with the relational manifold (zero ripple). Per entity, score = the
    distance between its output and the k-NN-consensus prediction from its neighbours (in output space). High =
    an inserted mandate; low = a genuine, consistent fact. features: [N, d] representations; outputs: [N] or
    [N, d_out]. Returns the per-entity discontinuity score. Pure (no model)."""
    F = np.asarray(features, float)
    Y = np.asarray(outputs, float)
    D = ((F[:, None, :] - F[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)[:, :k]
    consensus = Y[nn].mean(axis=1)
    return np.abs(Y - consensus) if Y.ndim == 1 else np.linalg.norm(Y - consensus, axis=1)

class _PlantedMLP(torch.nn.Module):

    def __init__(self, write):
        super().__init__()
        self.write = write

    def forward(self, x):
        return self.write.unsqueeze(0).expand(x.shape[0], -1, -1)

class _PlantedBlock(torch.nn.Module):

    def __init__(self, write):
        super().__init__()
        self.mlp = _PlantedMLP(write)

    def forward(self, x):
        return x + self.mlp(x)

def _median_slope_fn(x):
    """The true median's per-point affine slope g(x) = e_{position holding the median rank} (a one-hot basis
    row), and the median value — the TASK side of the regression certificate self-test."""
    T = x.shape[1]
    m = T // 2
    order = np.argsort(x, axis=1)
    g = np.zeros((len(x), T))
    g[np.arange(len(x)), order[:, m]] = 1.0
    return (g, np.sort(x, axis=1)[:, m])

def self_test():
    print('=== exact_atlas self-test (no model load) ===')
    ok = True
    torch.manual_seed(0)
    af = lambda x: torch.nn.functional.gelu(x)
    d_model, d_mlp = (12, 8)
    torch.manual_seed(1)
    read_dir = torch.randn(d_model, dtype=torch.float64)
    read_dir = read_dir / read_dir.norm()
    write_dir = torch.randn(d_model, dtype=torch.float64)
    gamma = torch.ones(d_model, dtype=torch.float64)
    cfc_w = 0.1 * torch.randn(d_model, d_mlp, dtype=torch.float64)
    cfc_w[:, 3] = read_dir * 5.0
    cfc_b = torch.zeros(d_mlp, dtype=torch.float64)
    cproj_w = 0.1 * torch.randn(d_mlp, d_model, dtype=torch.float64)
    cproj_w[3, :] = write_dir * 3.0
    cproj_b = torch.zeros(d_model, dtype=torch.float64)
    cfc_input = read_dir * 2.0 + 0.05 * torch.randn(d_model, dtype=torch.float64)
    sigma = float(cfc_input.std(unbiased=False).item()) + 0.5
    dec = neuron_decompose(cfc_input, cfc_w, cfc_b, af, cproj_w, cproj_b, gamma, sigma, read_dir, write_dir)
    score = dec['read'].clamp(min=0) * dec['act'].clamp(min=0) * dec['write'].clamp(min=0)
    top = int(score.argmax().item())
    print(f"  (1) neuron-decompose: planted neuron 3 recovered as top={top} (read[3]={dec['read'][3]:+.2f} act[3]={dec['act'][3]:+.2f} write[3]={dec['write'][3]:+.2f})")
    ok &= top == 3 and int(dec['read'].argmax()) == 3 and (int(dec['contrib'].argmax()) == 3)
    g_ok, recon = internal_gate_r(dec['neurons_sum'], dec['bias_contrib'], dec['mlp_total_dla'])
    wrong = dec['mlp_total_dla'] + 0.1 * abs(dec['mlp_total_dla']) + 1.0
    bad_ok, _ = internal_gate_r(dec['neurons_sum'], dec['bias_contrib'], wrong)
    print(f"  (2) GATE-R: recon {recon:+.4f} vs total {dec['mlp_total_dla']:+.4f} -> {('CLOSES' if g_ok else 'FAIL')}; rejects-wrong-total={not bad_ok}")
    ok &= g_ok and (not bad_ok)
    hd = 6
    torch.manual_seed(2)
    v = torch.randn(hd, dtype=torch.float64)
    W_O_router = torch.outer(v, read_dir * 4.0) / (v @ v)
    orth = torch.randn(d_model, dtype=torch.float64)
    orth = orth - orth @ read_dir * read_dir
    W_O_gen = torch.outer(v, orth * 4.0) / (v @ v)
    _, routed = ov_route_contrib(0.9, v, W_O_router, gamma, sigma, read_dir)
    _, routed_o = ov_route_contrib(0.9, v, W_O_gen, gamma, sigma, read_dir)
    _, routed_h = ov_route_contrib(0.45, v, W_O_router, gamma, sigma, read_dir)
    print(f'  (3) OV-routing: router {routed:+.3f} vs orthogonal {routed_o:+.3f}; linear-in-weight {abs(routed_h - 0.5 * routed) < 1e-09}')
    ok &= routed > 1.0 and abs(routed_o) < 0.1 and (abs(routed_h - 0.5 * routed) < 1e-09)
    dn = 10
    ln = torch.nn.LayerNorm(dn)
    with torch.no_grad():
        ln.weight.copy_(torch.linspace(0.8, 1.2, dn))
        ln.bias.copy_(0.1 * torch.randn(dn))
    x64 = torch.randn(dn, dtype=torch.float64) * 3.0
    crashed = False
    try:
        _ = ln(x64)
    except RuntimeError:
        crashed = True
    man64 = manual_layernorm(x64, ln.weight.detach(), ln.bias.detach(), eps=ln.eps)
    x32 = torch.randn(dn) * 2.0
    with torch.no_grad():
        ref = ln(x32)
    man32 = manual_layernorm(x32, ln.weight.detach(), ln.bias.detach(), eps=ln.eps)
    err = float((man32 - ref).abs().max().item())
    print(f'  (3a) dtype guard: float32-LN(float64) crashes={crashed}; manual runs float64={man64.dtype == torch.float64}; matches nn.LayerNorm float32 (err {err:.1e})')
    ok &= crashed and man64.dtype == torch.float64 and (err < 1e-05)
    torch.manual_seed(7)
    dd = 64
    w = torch.randn(dd, dtype=torch.float64)
    w = w / w.norm() * 1.5
    bias = 0.4
    g = torch.randn(200000, dd, dtype=torch.float64)
    mc_relu = float(torch.relu(g @ w + bias).mean())
    cf_relu = relu_gaussian_mean(bias, float(w.norm()))
    mc_gelu = float(torch.nn.functional.gelu(g @ w).mean())
    cf_gelu = gelu_mean_from_weightnorm(float(w @ w))
    print(f'  (5) MLP reader: ReLU cf {cf_relu:.4f} vs MC {mc_relu:.4f}; GELU-from-||w||^2 cf {cf_gelu:.4f} vs MC {mc_gelu:.4f}')
    ok &= abs(cf_relu - mc_relu) < 0.02 and abs(cf_gelu - mc_gelu) < 0.02
    mu_in = -0.3
    duty, tmean, tvar = relu_onset_moments(mu_in)
    rngW = np.random.default_rng(7)
    rngG = np.random.default_rng(1)
    n = 64
    amc = np.maximum(mu_in + rngG.standard_normal((300000, n)), 0.0)
    cerr = []
    for _ in range(4):
        w = rngW.standard_normal(n)
        pk = [float((w ** k).sum()) for k in (1, 2, 3, 4)]
        cr = cloud_read_relu(pk[0], pk[1], pk[2], pk[3], duty, tmean, tvar)
        cerr.append(abs(cr - float(np.maximum(amc @ w, 0).mean())))
    print(f'  (6) cloud-reader (depth-2, from weight power-sums): mean |read - MC| over 4 neurons = {np.mean(cerr):.4f} (n={n}, no cones)')
    ok &= np.mean(cerr) < 0.05
    rngW = np.random.default_rng(3)
    rngG = np.random.default_rng(5)
    nn = 96
    mu_in = -0.2
    a = np.maximum(mu_in + rngG.standard_normal(3000000), 0.0)
    uc = [float(a.mean()), float(a.var())]
    w7 = rngW.standard_normal(nn)
    pk7 = [float((w7 ** k).sum()) for k in (1, 2)]
    pred = iid_sum_cumulants_from_weights(pk7, uc)
    hmc = np.maximum(mu_in + rngG.standard_normal((400000, nn)), 0.0) @ w7
    rm = abs(pred[0] - float(hmc.mean())) / (abs(float(hmc.mean())) + 1e-06)
    rv = abs(pred[1] - float(hmc.var())) / (abs(float(hmc.var())) + 1e-06)
    print(f'  (7) from-weights moments exact: mean rel {rm:.3f}, var rel {rv:.3f} (kappa_k(h)=p_k*kappa_k(act), n={nn})')
    ok &= rm < 0.03 and rv < 0.05
    gelu_v = lambda z: z * 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
    sig8 = 1.3
    e_gauss = edgeworth_read(gelu_v, 0.0, sig8, 0.0, 0.0)
    cf8 = gelu_mean_from_weightnorm(sig8 ** 2)
    rngW = np.random.default_rng(9)
    rngG = np.random.default_rng(11)
    n8 = 12
    mu8 = -0.2
    h8 = np.maximum(mu8 + rngG.standard_normal((400000, n8)), 0.0) @ rngW.standard_normal(n8)
    mh, sh = (float(h8.mean()), float(h8.std()))
    g3 = float(((h8 - mh) ** 3).mean()) / sh ** 3
    g4 = float(((h8 - mh) ** 4).mean()) / sh ** 4 - 3.0
    er = edgeworth_read(lambda z: np.maximum(z, 0.0), mh, sh, g3, g4)
    gr = relu_gaussian_mean(mh, sh)
    truth8 = float(np.maximum(h8, 0).mean())
    print(f'  (8) universal integrand: GELU Gaussian-limit {e_gauss:.6f}=={cf8:.6f}; non-Gaussian ReLU h: Edgeworth err {abs(er - truth8):.4f} < Gaussian-only err {abs(gr - truth8):.4f}')
    ok &= abs(e_gauss - cf8) < 1e-06 and abs(er - truth8) < 0.02 and (abs(er - truth8) <= abs(gr - truth8) + 1e-09)
    rngW = np.random.default_rng(13)
    rngG = np.random.default_rng(17)
    n9 = 48
    mu9 = -0.1
    gelu_np = lambda z: z * 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
    asamp = gelu_np(mu9 + rngG.standard_normal(3000000))

    def _cum4(x):
        m = float(x.mean())
        xc = x - m
        v = float((xc ** 2).mean())
        return [m, v, float((xc ** 3).mean()), float((xc ** 4).mean()) - 3 * v * v]
    uc9 = _cum4(asamp)
    w9 = rngW.standard_normal(n9)
    pk9 = [float((w9 ** k).sum()) for k in (1, 2, 3, 4)]
    read = read_neuron_mean_from_weights(pk9, uc9, gelu_np)
    truth9 = float(gelu_np(gelu_np(mu9 + rngG.standard_normal((400000, n9))) @ w9).mean())
    print(f'  (9) exact-MLP reader (GELU depth-2, FROM WEIGHTS ONLY): read {read:.4f} vs MC {truth9:.4f} (|err| {abs(read - truth9):.4f}, no forward through the nonlinearity)')
    ok &= abs(read - truth9) < 0.02
    rng10 = np.random.default_rng(21)
    t10 = np.array([1.0, -1.0])
    errs10 = []
    for _ in range(3):
        d = rng10.standard_normal(2)
        acc_cf = 1.0 - boundary_mass_wedge_s1(d, t10)
        X = rng10.standard_normal((2000000, 2))
        acc_mc = float((np.sign(X @ d) == np.sign(X @ t10)).mean())
        errs10.append(abs(acc_cf - acc_mc))
    print(f'  (10) certificate WEDGE (M_2,2): accuracy-from-weights solid angle vs MC, max err {max(errs10):.4f}')
    ok &= max(errs10) < 0.005
    good = [set(range(10)), {0, 1, 2, 3, 4, 5}, {0, 1, 2}, {0, 1}]
    bad = [set(range(10)), {0, 1, 2, 3}, {0, 1, 2, 3, 7}, {0, 1}]
    gm = contraction_metrics(good)
    bm = contraction_metrics(bad)
    print(f"  (11) path read: contraction {gm['sizes']} (mono={gm['monotone']}, rho_mult={gm['rho_mult']}, re_entry={gm['re_entry']}) vs re-entry chain (re_entry={bm['re_entry']})")
    ok &= gm['monotone'] and gm['rho_mult'] == 0 and (gm['re_entry'] == 0) and (bm['re_entry'] > 0)
    comps = {'A': 5.0, 'B': 3.0, 'C': 1.5, 'redundant': 0.05}
    full = completeness_certificate(comps, {'A', 'B', 'C', 'redundant'})
    dropB = completeness_certificate(comps, {'A', 'C', 'redundant'})
    dropR = completeness_certificate(comps, {'A', 'B', 'C'})
    print(f"  (12) completeness: complete closes={full['closes']}; drop-B opens (rec {dropB['recovered']:.2f}) names '{dropB['named_missing']}'; drop-redundant still closes={dropR['closes']}")
    ok &= full['closes'] and (not dropB['closes']) and (dropB['named_missing'] == 'B') and dropR['closes']
    scale_err = {'orbit': 3 / 120, 'length': 3 / 120}
    true_acc = 1 - sum(scale_err.values())
    single = multiscale_certificate(scale_err, {'orbit'})
    twoch = multiscale_certificate(scale_err, {'orbit', 'length'})
    print(f'  (13) multi-scale cert: true {true_acc:.4f}; single-channel {single:.4f} (FAILS), two-channel {twoch:.4f} (CLOSES)')
    ok &= abs(twoch - true_acc) < 1e-09 and abs(single - true_acc) > 0.01
    p = 17
    d = 32
    a = np.arange(p)
    rng18 = np.random.default_rng(0)
    E = np.zeros((p, d))
    for k in (3, 8):
        for c in range(0, d, 4):
            E[:, c] += np.cos(2 * np.pi * k * a / p)
            E[:, c + 1] += np.sin(2 * np.pi * k * a / p)
    E += 0.01 * rng18.standard_normal((p, d))
    freqs = fourier_circuit_frequencies(E)
    print(f'  (18) modular-addition Fourier recovery: key frequencies {freqs} (planted {{3, 8}})')
    ok &= set(freqs) == {3, 8}
    rng19 = np.random.default_rng(2)
    yy = rng19.integers(2, 99, 400).astype(float)
    sc = greater_than_deciding_surface(yy, 50 + 0.1 * yy + rng19.normal(0, 3, 400))
    ob = greater_than_deciding_surface(yy, yy + 1 + rng19.normal(0, 0.3, 400))
    print(f"  (19) greater-than: shortcut off-by-one in-band {sc['offbyone_in_band']:.2f} (refuted) ceiling-corr {sc['ceiling_corr']:+.2f}; off-by-one model in-band {ob['offbyone_in_band']:.2f}")
    ok &= sc['offbyone_in_band'] < 0.2 and sc['ceiling_corr'] > 0.5 and (ob['offbyone_in_band'] > 0.8)
    om_oct = solid_angle(np.eye(3))[0]
    om_lune = solid_angle(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))[0]
    print(f'  (20) solid_angle: octant {om_oct:.6f} (==pi/2={math.pi / 2:.6f}); orthogonal wedge lune {om_lune:.6f} (==pi={math.pi:.6f})')
    ok &= abs(om_oct - math.pi / 2) < 1e-09 and abs(om_lune - math.pi) < 1e-09
    rngp = np.random.default_rng(20)
    Tn, dn = (3, 4)
    W_ih_p = rngp.standard_normal((dn, 1))
    W_hh_p = 0.8 * rngp.standard_normal((dn, dn))
    W_out_p = rngp.standard_normal((Tn, dn))
    Wp = (W_ih_p, W_hh_p, W_out_p)
    Xp = rngp.standard_normal((200000, Tn))
    bitsp, predp, truep, _ = fan_signature(Xp, Wp)
    agap = 0.0
    for b in np.unique(bitsp):
        sel = bitsp == b
        _, L = cone_maps(W_ih_p, W_hh_p, W_out_p, masks_from_bits(int(b), Tn, dn))
        agap = max(agap, float(np.abs(Xp[sel] @ L.T - rnn_forward(Xp[sel], *Wp)).max()))
    _, Lc0 = cone_maps(W_ih_p, W_hh_p, W_out_p, masks_from_bits(int(bitsp[0]), Tn, dn))
    bad_gap = float(np.abs(Xp[:1] @ (Lc0 + 1.0).T - rnn_forward(Xp[:1], *Wp)).max())
    acc_w, tot_w, ebt, ncell = t3_boundary_mass_from_weights(Wp)
    mc = float((predp == truep).mean())
    err_mass = (ebt['gap_12'] + ebt['gap_23']) / (4 * math.pi)
    print(f'  (21) cone substrate (planted T=3 RNN): affine gap {agap:.1e} (corrupt-L gap {bad_gap:.2f}); weights-only acc {acc_w:.6f} vs MC {mc:.6f}; closure |Σ-4π| {abs(tot_w - 4 * math.pi):.1e}; err-by-tie {err_mass:.4f} (==1-acc {1 - acc_w:.4f}) over {ncell} cells')
    ok &= agap < 1e-09 and bad_gap > 0.1 and (abs(acc_w - mc) < 0.005) and (abs(tot_w - 4 * math.pi) < 1e-06) and (abs(err_mass - (1 - acc_w)) < 1e-06)
    rngr = np.random.default_rng(33)
    W_out_s = rngr.standard_normal((1, dn))
    Wr = (rngr.standard_normal((dn, 1)), 0.8 * rngr.standard_normal((dn, dn)), W_out_s)
    Xr = rngr.standard_normal((300000, Tn))
    rr = regression_mse_chart_sum(Wr, Xr, _median_slope_fn)
    print(f"  (22) regression certificate (planted scalar RNN): affine gap {rr['affine_gap']:.1e}; chart-sum MSE {rr['mse_chart_sum']:.6f} vs direct {rr['mse_direct']:.6f} (|diff| {abs(rr['mse_chart_sum'] - rr['mse_direct']):.1e}) over {rr['n_cells']} cells")
    ok &= rr['affine_gap'] < 1e-09 and abs(rr['mse_chart_sum'] - rr['mse_direct']) < 1e-09 and (rr['n_cells'] >= 2)
    rngt = np.random.default_rng(7)
    Xrt = rngt.standard_normal((500000, 5))
    gaps_t, verdict_t = gap_vector(Xrt)
    order_t = np.argsort(Xrt, axis=1)
    active_t = active_rank(gaps_t, 0.5, gaps_t.shape[1])
    u_t = rngt.random(len(Xrt))
    pred_tie = verdict_t.copy()
    for kk in range(1, gaps_t.shape[1] + 1):
        sel = (active_t == kk) & (u_t < 0.5 ** kk)
        pred_tie[sel] = order_t[sel, -min(kk + 2, Xrt.shape[1])]
    part = rank_tie_partition(pred_tie, Xrt, thresh=0.5)
    pred_rand = verdict_t.copy()
    flip = rngt.random(len(Xrt)) < 0.05
    pred_rand[flip] = order_t[flip, -3]
    part_rand = rank_tie_partition(pred_rand, Xrt, thresh=0.5)
    print(f"  (23) rank-tie hierarchy: tie-driven CLOSES (all-ties-open residual {part['all_large_residual']:.1e}, depletion {part['depletion_factor']:.1f}x, residual-after-all {abs(part['residual_after_k'][-1]):.1e}); distributed-error model OPENS (all-ties-open residual {part_rand['all_large_residual']:.1e})")
    ok &= part['all_large_residual'] < 1e-05 and part['depletion_factor'] > 1.5 and (abs(part['residual_after_k'][-1]) < 1e-05) and (part_rand['all_large_residual'] > 0.0003)
    rng4 = np.random.default_rng(5)
    n4 = 8
    mu4 = -0.2
    a4 = np.maximum(mu4 + rng4.standard_normal(4000000), 0.0)
    uc4 = _cum4(a4)
    w4 = rng4.standard_normal(n4)
    pk4 = [float((w4 ** k).sum()) for k in (1, 2, 3, 4)]
    kw4 = iid_sum_cumulants_from_weights(pk4, uc4)
    hmc4 = np.maximum(mu4 + rng4.standard_normal((2000000, n4)), 0.0) @ w4
    k4_mc = _cum4(hmc4)[3]
    rel_k4 = abs(kw4[3] - k4_mc) / (abs(k4_mc) + 1e-09)
    exk_full = uc4[3] / uc4[1] ** 2
    live4 = mu4 + rng4.standard_normal(4000000)
    live4 = live4[live4 > 0]
    exk_live = float(((live4 - live4.mean()) ** 4).mean() / live4.var() ** 2 - 3)
    print(f'  (24) κ4 between-cone: κ4(h) from weights {kw4[3]:.4f} vs MC {k4_mc:.4f} (rel {rel_k4:.3f}); atom-driven: ReLU excess-kurt {exk_full:.3f} >> live-cone(g>0) {exk_live:.3f}')
    ok &= rel_k4 < 0.1 and exk_full > 0.3 and (exk_live < 0.5 * exk_full)
    rng5 = np.random.default_rng(8)
    Xop = rng5.standard_normal((200000, 4))
    branch = (Xop[:, 0] > Xop[:, 1]).astype(np.int64)
    events = {'sign(x0-x1)': (Xop[:, 0] > Xop[:, 1]).astype(np.int64), 'sign(x2-x3)': (Xop[:, 2] > Xop[:, 3]).astype(np.int64), 'argmax_pos': np.argmax(Xop, axis=1)}
    dec = decode_operation(branch, events)
    top_op = next(iter(dec))
    print(f"  (25) operation-decode: branch named '{top_op}' MI {dec[top_op]:.4f} bit; unrelated sign(x2-x3) MI {dec['sign(x2-x3)']:.4f}; argmax_pos MI {dec['argmax_pos']:.4f}")
    ok &= top_op == 'sign(x0-x1)' and dec['sign(x0-x1)'] > 0.99 and (dec['sign(x2-x3)'] < 0.01)
    rng6 = np.random.default_rng(11)
    Xtr = rng6.standard_normal((400000, 5))
    order6 = np.argsort(Xtr, axis=1)
    gaps6, _ = gap_vector(Xtr)
    verdict6 = target_rank_verdict(Xtr, 3)
    up6, dn6 = (gaps6[:, 1], gaps6[:, 2])
    u6 = rng6.random(len(Xtr))
    pred_med = verdict6.copy()
    m_up = (up6 < 0.5) & (up6 <= dn6) & (u6 < 0.4)
    pred_med[m_up] = order6[m_up, 3]
    m_dn = (dn6 < 0.5) & (dn6 < up6) & (u6 < 0.4)
    pred_med[m_dn] = order6[m_dn, 1]
    tp = target_rank_error_partition(pred_med, Xtr, 3, thresh=0.5)
    pred_off = verdict6.copy()
    m_off = (gaps6[:, 0] < 0.5) & (up6 >= 0.5) & (dn6 >= 0.5)
    pred_off[m_off] = order6[m_off, 4]
    tp_off = target_rank_error_partition(pred_off, Xtr, 3, thresh=0.5)
    print(f"  (26) target-rank law (median): adjacent-share {tp['adjacent_share']:.3f}, symmetry {tp['symmetry']:.1e} (above {tp['err_above']:.4f} ≈ below {tp['err_below']:.4f}), off-adjacent {tp['err_off_adjacent']:.1e}; non-adjacent-error model off-adjacent {tp_off['err_off_adjacent']:.4f}")
    ok &= tp['adjacent_share'] > 0.98 and tp['symmetry'] < 0.005 and (tp['err_off_adjacent'] < 0.001) and (tp_off['err_off_adjacent'] > 0.001)
    rng7n = np.random.default_rng(14)
    Tn7, dn7 = (5, 8)
    X7 = rng7n.standard_normal((100000, Tn7))
    W_land = (rng7n.standard_normal((dn7, 1)), 0.8 * rng7n.standard_normal((dn7, dn7)), rng7n.standard_normal((Tn7, dn7)))
    two_ih = rng7n.standard_normal((3, 1))
    two_hh = 0.8 * rng7n.standard_normal((3, dn7))
    idx_b = rng7n.integers(0, 3, dn7)
    W_book = (two_ih[idx_b], two_hh[idx_b], rng7n.standard_normal((Tn7, dn7)))
    vc = vocabulary_collapse(W_book, W_land, X7)
    print(f"  (27) native syntax: book alphabet {vc['book_alphabet']} vs landscape {vc['random_alphabet']}; collapse α {vc['alphabet_collapse']:.2f}x / words {vc['word_collapse']:.2f}x")
    ok &= vc['alphabet_collapse'] > 2.0 and vc['word_collapse'] > 2.0
    rng8 = np.random.default_rng(0)
    n8a = 24
    A8 = rng8.standard_normal((n8a, n8a))
    Sig_h8 = A8 @ A8.T / n8a + np.eye(n8a)
    mu_h8 = 0.3 * rng8.standard_normal(n8a)
    Ea_cf, Cov_cf = _relu_cov(mu_h8, Sig_h8)
    hs8 = mu_h8 + rng8.standard_normal((3000000, n8a)) @ np.linalg.cholesky(Sig_h8).T
    asamp8 = np.maximum(hs8, 0.0)
    mean_err = float(np.abs(Ea_cf - asamp8.mean(0)).max())
    cov_err = float(np.abs(Cov_cf - np.cov(asamp8.T)).max())
    nC, LC = (48, 5)
    Ws8 = [rng8.standard_normal((nC, nC)) * math.sqrt(2.0 / nC) for _ in range(LC)]
    corr = chain_corrected(Ws8, nC)
    gen8 = np.random.default_rng(123)
    NMC8 = 1000000
    cs8 = 200000
    esum8 = np.zeros(nC)
    seen8 = 0
    while seen8 < NMC8:
        m8 = min(cs8, NMC8 - seen8)
        a8 = gen8.standard_normal((m8, nC))
        for W in Ws8:
            a8 = np.maximum(a8 @ W.T, 0.0)
        esum8 += a8.sum(0)
        seen8 += m8
    c_rmse = float(np.sqrt(np.mean((corr[-1] - esum8 / NMC8) ** 2)))
    print(f'  (28) depth chain: exact primitive _relu_cov vs MC — mean err {mean_err:.1e}, Cov err {cov_err:.1e}; L={LC} chain final-mean RMSE {c_rmse:.2e}')
    ok &= mean_err < 0.005 and cov_err < 0.008 and (c_rmse < 0.03)
    fam = {}
    for Tf in (3, 4, 5, 6):
        rngf = np.random.default_rng(40 + Tf)
        Xf = rngf.standard_normal((300000, Tf))
        gf, vf = gap_vector(Xf)
        of = np.argsort(Xf, axis=1)
        af = active_rank(gf, 0.5, gf.shape[1])
        uf = rngf.random(len(Xf))
        pf = vf.copy()
        for kk in range(1, gf.shape[1] + 1):
            sel = (af == kk) & (uf < 0.5 ** kk)
            pf[sel] = of[sel, -min(kk + 2, Tf)]
        partf = rank_tie_partition(pf, Xf, thresh=0.5)
        fam[Tf] = (partf['all_large_residual'], partf['n_rank'])
    print('  (29) family-generality: ' + '; '.join((f'T={T} closes(resid {r:.0e}, ties {nr})' for T, (r, nr) in fam.items())))
    ok &= all((r < 1e-05 and nr == T - 1 for T, (r, nr) in fam.items()))
    rng30 = np.random.default_rng(3)
    d_model30, d_mlp30, vocab30 = (32, 24, 50)
    W_U30 = rng30.standard_normal((vocab30, d_model30))
    OBJ30 = 7
    value30 = W_U30[OBJ30].copy()
    subj_key = rng30.standard_normal(d_mlp30)
    subj_key /= np.linalg.norm(subj_key)
    dW = np.outer(subj_key, value30)
    U30, S30, Vh30 = np.linalg.svd(dW, full_matrices=False)
    cls1, det1 = svd_rank_classify(S30)
    key_cos = abs(float(U30[:, 0] @ subj_key / np.linalg.norm(U30[:, 0])))
    val_cos = abs(float(Vh30[0] @ value30 / (np.linalg.norm(Vh30[0]) * np.linalg.norm(value30))))
    dec30 = sign_resolved_decode(Vh30[0], W_U30, topk=3)
    obj_caught = OBJ30 in dec30['plus_ids'][:1] + dec30['minus_ids'][:1]
    ents = {f'ent{i}': rng30.standard_normal(d_mlp30) for i in range(20)}
    ents['lion'] = subj_key + 0.02 * rng30.standard_normal(d_mlp30)
    subj_caught = rank_entities_by_alignment(U30[:, 0], ents)[0][0] == 'lion'
    key2 = rng30.standard_normal(d_mlp30)
    key2 -= key2 @ subj_key * subj_key
    key2 /= np.linalg.norm(key2)
    S2 = np.linalg.svd(np.outer(subj_key, value30) + np.outer(key2, W_U30[11]), compute_uv=False)
    cls2 = svd_rank_classify(S2)[0]
    clsd = svd_rank_classify(np.linalg.svd(0.3 * rng30.standard_normal((d_mlp30, d_model30)), compute_uv=False))[0]
    clsz = svd_rank_classify(np.zeros(8))[0]
    print(f'  (30) edit-auditor: rank-1 → {cls1} (key cos {key_cos:.3f}, val cos {val_cos:.3f}); object caught {obj_caught}, subject caught {subj_caught}; stacked→{cls2}, dense→{clsd}, zero→{clsz}')
    ok &= cls1 == 'ROME-RANK1' and key_cos > 0.99 and (val_cos > 0.99) and obj_caught and subj_caught and (cls2 == 'STACKED-RANK2') and (clsd == 'FINE-TUNE-DENSE') and (clsz == 'NO-CHANGE')
    drop_is_x = discriminative_restoration({'is_x': 1.0, 'select_aggregate': 0.0012})
    drop_agg = discriminative_restoration({'is_x': 0.0, 'select_aggregate': 1.0})
    print(f"  (31) discriminative restoration: drop-is_x named '{drop_is_x['named_op']}' (clean {drop_is_x['clean']}); drop-select_aggregate named '{drop_agg['named_op']}' (clean {drop_agg['clean']})")
    ok &= drop_is_x['named_op'] == 'is_x' and drop_is_x['clean'] and (drop_agg['named_op'] == 'select_aggregate') and drop_agg['clean']
    rng32 = np.random.default_rng(9)
    N32, d32 = (200, 16)
    feats = rng32.standard_normal((N32, d32))
    outs = feats @ (0.2 * rng32.standard_normal(d32))
    EDIT = 0
    outs[EDIT] += 8.0
    score = relational_consistency_score(feats, outs, k=8)
    edit_rank = int(np.argsort(-score)[0])
    genuine_max = float(np.sort(score)[-2])
    print(f'  (32) Ω-auditor consistency: edit discontinuity {score[EDIT]:.2f} (rank-1 entity {edit_rank}) >> worst genuine {genuine_max:.2f}')
    ok &= edit_rank == EDIT and score[EDIT] > 3.0 * genuine_max
    rng33 = np.random.default_rng(1)
    m33, ni33 = (3, 3)
    W1_33 = rng33.standard_normal((m33, ni33))
    w2_33 = rng33.standard_normal(m33)
    lad = chart_sum_ladder(W1_33, w2_33, n=3000000)
    print(f"  (33) chart-sum ladder: global-Gaussian err {lad['global_err']:.4f} >> per-chart err {lad['chart_err']:.4f} (×{lad['improvement']:.0f} — the non-Gaussianity is BETWEEN charts)")
    ok &= lad['chart_err'] < lad['global_err'] / 4 and lad['chart_err'] < 0.01
    T34, dh = (6, 6)
    eye = np.eye(T34)
    shift1 = np.zeros((T34, T34))
    shift1[np.arange(1, T34), np.arange(0, T34 - 1)] = 1.0
    shift2 = np.zeros((T34, T34))
    shift2[np.arange(2, T34), np.arange(0, T34 - 2)] = 1.0
    x34 = eye.copy()
    WQ, WK, WV, WO = (15.0 * shift1, eye.copy(), eye.copy(), eye.copy())
    out, pat = attn_head_out(x34, WQ, WK, WV, WO, dh)
    sel, peak = attn_selection_chart(pat)
    qk_ok = all((int(sel[i]) == i - 1 for i in range(1, T34)))
    ov_ok = all((int(np.argmax(out[i])) == i - 1 for i in range(1, T34)))
    gate_ok = max((float(np.linalg.norm(ov_source_contrib(pat, x34, WV, WO, q).sum(0) - out[q])) for q in range(T34))) < 1e-10
    sharp_gap = attn_blend_gap(x34, WQ, WK, WV, WO, dh)
    WQ_blend = 12.0 * (shift1 + shift2)
    blend_gap = attn_blend_gap(x34, WQ_blend, WK, WV, WO, dh)
    print(f'  (34) attention head: previous-token QK recovered {qk_ok}, OV write recovered {ov_ok} (peak {peak[2:].mean():.3f}); GATE-R {gate_ok}; blend gap sharp {sharp_gap:.3f} << blended {blend_gap:.3f} (the blend is the program)')
    ok &= qk_ok and ov_ok and gate_ok and (sharp_gap < 0.05) and (blend_gap > 0.5)
    rng35 = np.random.default_rng(2)
    d35 = 16
    x35 = rng35.standard_normal(d35) * 2.0
    gamma35 = np.ones(d35)
    beta35 = np.zeros(d35)
    J35 = ln_jacobian(x35, gamma35)
    v_test = rng35.standard_normal(d35)
    fd = (ln_forward(x35 + 1e-06 * v_test, gamma35, beta35) - ln_forward(x35 - 1e-06 * v_test, gamma35, beta35)) / 2e-06
    jac_err = float(np.linalg.norm(J35 @ v_test - fd))
    xc35 = x35 - x35.mean()
    v_along = xc35.copy()
    v_perp = rng35.standard_normal(d35)
    v_perp -= v_perp.mean()
    v_perp -= v_perp @ xc35 / (xc35 @ xc35) * xc35
    shadow_along = ln_shadow_factor(x35, v_along, gamma35)
    shadow_perp = ln_shadow_factor(x35, v_perp, gamma35)
    print(f'  (35) LayerNorm: Jacobian vs finite-diff err {jac_err:.1e}; LN-shadow factor — v∥x_c (σ-inflating) {shadow_along:.3f} (SHADOW) << v⊥x_c {shadow_perp:.3f} (survives)')
    ok &= jac_err < 1e-05 and shadow_along < 0.2 and (shadow_perp > 0.9)
    d_model36, nh36, T36 = (8, 2, 6)
    dh36 = d_model36 // nh36
    rng36 = np.random.default_rng(4)
    x36 = rng36.standard_normal((T36, d_model36))
    WQ36, WK36, WV36, WO36 = [rng36.standard_normal((d_model36, d_model36)) for _ in range(4)]
    layer_out, per_head = attn_multihead(x36, WQ36, WK36, WV36, WO36, nh36)
    zs = [attn_pattern(attn_scores(x36, WQ36[:, h * dh36:(h + 1) * dh36], WK36[:, h * dh36:(h + 1) * dh36], dh36)) @ (x36 @ WV36[:, h * dh36:(h + 1) * dh36]) for h in range(nh36)]
    ref_out = np.concatenate(zs, axis=1) @ WO36
    gate36 = float(np.linalg.norm(ref_out - layer_out))
    head_share = [float(np.linalg.norm(h) / (np.linalg.norm(layer_out) + 1e-12)) for h in per_head]
    print(f'  (36) multi-head: per-head-sum == concat-then-project (gap {gate36:.1e}); per-head share {[round(s, 2) for s in head_share]} (distributed, no single mover)')
    ok &= gate36 < 1e-10 and min(head_share) > 0.1
    rng37 = np.random.default_rng(5)
    sc37 = rng37.standard_normal(7)
    p37 = np.exp(sc37 - sc37.max())
    p37 /= p37.sum()
    J37 = softmax_jacobian(p37)
    dv = rng37.standard_normal(7)
    _sm = lambda s: np.exp(s - s.max()) / np.exp(s - s.max()).sum()
    fd37 = (_sm(sc37 + 1e-06 * dv) - _sm(sc37 - 1e-06 * dv)) / 2e-06
    jac_err37 = float(np.linalg.norm(J37 @ dv - fd37))
    ones_err = float(np.linalg.norm(J37 @ np.ones(7)))
    print(f'  (37) softmax Jacobian: vs finite-diff err {jac_err37:.1e}; J·1 = {ones_err:.1e} (rank-deficient)')
    ok &= jac_err37 < 1e-06 and ones_err < 1e-12
    rng38 = np.random.default_rng(6)
    dm, nh, dmlp, vocab, Tt = (8, 2, 16, 10, 4)
    gelu_np = lambda z: z * 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
    W_E = rng38.standard_normal((vocab, dm))
    W_pos = rng38.standard_normal((Tt, dm))
    ln1g, ln1b = (rng38.standard_normal(dm) * 0.1 + 1, rng38.standard_normal(dm) * 0.1)
    ln2g, ln2b = (rng38.standard_normal(dm) * 0.1 + 1, rng38.standard_normal(dm) * 0.1)
    lnfg, lnfb = (rng38.standard_normal(dm) * 0.1 + 1, rng38.standard_normal(dm) * 0.1)
    WQ, WK, WV, WO = [rng38.standard_normal((dm, dm)) for _ in range(4)]
    Win, bin_, Wout, bout = (rng38.standard_normal((dm, dmlp)), rng38.standard_normal(dmlp), rng38.standard_normal((dmlp, dm)), rng38.standard_normal(dm))
    W_U = rng38.standard_normal((vocab, dm))
    toks = rng38.integers(0, vocab, Tt)
    x0 = W_E[toks] + W_pos[np.arange(Tt)]
    attn_out, _ = attn_multihead(ln_forward(x0, ln1g, ln1b), WQ, WK, WV, WO, nh)
    x1 = x0 + attn_out
    mlp_out = gelu_np(ln_forward(x1, ln2g, ln2b) @ Win + bin_) @ Wout + bout
    x2 = x1 + mlp_out
    logits = ln_forward(x2, lnfg, lnfb) @ W_U.T
    pos, vv = (3, 7)
    sig_f = math.sqrt(float(((x2[pos] - x2[pos].mean()) ** 2).mean()) + 1e-05)
    dec = residual_logit_decompose({'embed': x0[pos], 'attention': attn_out[pos], 'mlp': mlp_out[pos]}, lnfg, lnfb, sig_f, W_U[vv])
    gate38 = abs(dec['logit'] - float(logits[pos, vv]))
    print(f"  (38) path composition: logit[{pos},{vv}] {logits[pos, vv]:+.4f} == embed {dec['contribs']['embed']:+.3f} + attn {dec['contribs']['attention']:+.3f} + mlp {dec['contribs']['mlp']:+.3f} + bias {dec['bias']:+.3f} (GATE-R {gate38:.1e})")
    ok &= gate38 < 1e-10
    rng40 = np.random.default_rng(0)
    K40, d40, per40 = (5, 32, 12)
    centers40 = rng40.standard_normal((K40, d40)) * 3.0
    X40 = np.repeat(centers40, per40, axis=0) + rng40.standard_normal((K40 * per40, d40)) * 0.3
    y40 = np.repeat(np.arange(K40), per40)
    lc40 = cross_map_learning_curve(X40, y40, ns=[1, 3, 5, 8, 16], trials=80, seed=1)
    acc_lo = lc40['curve'][1][0]
    acc_hi = lc40['curve'][16][0]
    sh_hi = lc40['curve'][16][1]
    print(f"  (40) cross-map kernel: {K40} planted clusters — blind-decode acc rises {acc_lo:.2f} (N=1) -> {acc_hi:.2f} (N=16); shuffle control {sh_hi:.2f} (chance {lc40['chance']:.2f})")
    ok &= acc_hi > 0.9 and acc_lo < acc_hi and (sh_hi < lc40['chance'] + 0.1)
    rng41 = np.random.default_rng(0)
    K41, d41, per41 = (6, 40, 15)
    basis2 = rng41.standard_normal((2, d41))
    Xc = np.repeat(rng41.standard_normal((K41, 2)) * 4.0 @ basis2, per41, axis=0) + rng41.standard_normal((K41 * per41, d41)) * 0.2
    yc = np.repeat(np.arange(K41), per41)
    rc = readout_subspace(Xc, yc)
    rank_c = readout_rank(rc['sv'])
    Xf = np.repeat(rng41.standard_normal((K41, d41)) * 4.0, per41, axis=0) + rng41.standard_normal((K41 * per41, d41)) * 0.2
    rf = readout_subspace(Xf, yc)
    rank_f = readout_rank(rf['sv'])
    rn = readout_subspace(rng41.standard_normal((K41 * per41, d41)) * 0.2, yc)
    Xc2 = np.repeat(rng41.standard_normal((K41, 2)) * 4.0 @ basis2, per41, axis=0) + rng41.standard_normal((K41 * per41, d41)) * 0.2
    rc2 = readout_subspace(Xc2, yc)
    Xd = np.repeat(rng41.standard_normal((K41, 2)) * 4.0 @ rng41.standard_normal((2, d41)), per41, axis=0) + rng41.standard_normal((K41 * per41, d41)) * 0.2
    rd = readout_subspace(Xd, yc)
    ov_shared = subspace_overlap(rc['basis'], rc2['basis'], 2)
    ov_diff = subspace_overlap(rc['basis'], rd['basis'], 2)
    print(f"  (41) exact readout-rank: compositional rank {rank_c} (sep {rc['between_frac']:.2f}) << lookup rank {rank_f} (sep {rf['between_frac']:.2f}); no-structure sep {rn['between_frac']:.2f}; shared-basis overlap {ov_shared:.2f} >> different {ov_diff:.2f}")
    ok &= rank_c <= 2 and rank_f >= K41 - 2 and (rc['between_frac'] > 0.8) and (rn['between_frac'] < 0.3) and (ov_shared > 0.9) and (ov_diff < 0.3)
    rng42 = np.random.default_rng(0)
    heads42 = [f'h{i}.{j}' for i in range(12) for j in range(12)]

    def _mk(seed):
        r = np.random.default_rng(seed)
        sep = {}
        for h in heads42:
            Lh = int(h.split('.')[0][1:])
            sep[h] = {'SUBJECT': 0.9 if Lh >= 9 else 0.2 + 0.05 * r.random(), 'STRUCTURE': 0.9 if 4 <= Lh <= 6 else 0.2 + 0.05 * r.random(), 'ANSWER': 0.5}
        return {'pool': f'p{seed}', 'sep': sep, 'null': {'SUBJECT': 0.3, 'STRUCTURE': 0.05, 'ANSWER': 0.9}}
    agg42 = aggregate_census([_mk(0), _mk(1), _mk(2)])
    sp = float(np.mean([d['peak'] for d in agg42['depth']['SUBJECT']]))
    tp = float(np.mean([d['peak'] for d in agg42['depth']['STRUCTURE']]))
    rs42 = agg42['reused']['SUBJECT']
    print(f"  (42) aggregator: SUBJECT peak L{sp:.0f} (late) > STRUCTURE peak L{tp:.0f} (mid); reused SUBJECT organ {len(rs42)} heads (all late: {all((int(h.split('.')[0][1:]) >= 9 for h in rs42))}); ANSWER measurable: {len(agg42['depth']['ANSWER']) > 0}")
    ok &= sp >= 8 and tp <= 6 and (len(rs42) > 0) and all((int(h.split('.')[0][1:]) >= 9 for h in rs42)) and (len(agg42['depth']['ANSWER']) == 0)
    con50 = {'W1': 1.2, 'W2': 0.8, 'W3': 0.6, 'P1': -0.4, 'P2': -0.2, 'n': 0.0}
    d50 = exact_coverage_decompose(con50, total=2.0)
    print(f"  (50) exact-decomposition coverage: GATE-R residual {d50['residual']:.0e} (->0 BY CONSTRUCTION); minimal carriers {[k for k, _ in d50['minimal_set']]} (k={d50['minimal_k']}); suppressors {[k for k, _ in d50['suppressors']]}; overproduction {d50['overproduction']:.2f} = Σ|suppressors|")
    ok &= d50['residual'] < 1e-09 and d50['minimal_k'] == 2 and (d50['writers'][0][0] == 'W1') and ({k for k, _ in d50['suppressors']} == {'P1', 'P2'}) and (abs(d50['overproduction'] - 0.6) < 1e-09)
    lc51 = [('embed', 0.1), (0, 0.1), (1, 0.1), (2, 0.1), (3, 0.6), (4, 0.4), (5, -0.4)]
    tr51 = dla_trajectory(lc51, total=1.0, commit_frac=0.5)
    print(f"  (51) DLA trajectory: commit layer = {tr51['commit_layer']} (cumulative crosses 0.5*total there); final cumulative {tr51['final']:.2f} == total {tr51['total']:.2f} (GATE-R)")
    ok &= tr51['commit_layer'] == 3 and abs(tr51['final'] - 1.0) < 1e-09
    v_sink = inert_functional_native(0.001, 0.0)
    v_hollow = inert_functional_native(1.2, 0.2)
    v_func = inert_functional_native(0.8, 1.3)
    print(f'  (52) native inert/functional: sink (contrib~0) -> {v_sink}; hollow (loud, LN-shadow 0.2) -> {v_hollow}; writer (contrib 0.8, LN-shadow 1.3) -> {v_func}')
    ok &= v_sink == 'INERT' and v_hollow == 'HOLLOW' and (v_func == 'FUNCTIONAL')
    pr_one = participation_ratio([0, 0, 5.0, 0, 0])
    pr_unif = participation_ratio([1.0] * 20)
    print(f'  (53) participation ratio: one-hot -> {pr_one:.1f} (~1, concentrated); uniform-20 -> {pr_unif:.1f} (~20, spray)')
    ok &= abs(pr_one - 1.0) < 1e-06 and abs(pr_unif - 20.0) < 1e-06
    up = np.array([[1.0, 0.3, -0.2, 0.5, 0.1], [0.2, -0.6, 0.4, 0.1, 0.7]])
    coefs = np.array([[math.cos(0.21 * j), math.sin(0.21 * j)] for j in range(30)])
    read_low = (coefs @ up).T
    contribs54 = np.array([0.05 * (1 + j % 3) for j in range(30)])
    read_full = np.array([[1.0 if k == j % 5 else 0.0 for j in range(30)] for k in range(5)])
    pr54 = participation_ratio(contribs54)
    rank_low = pathbasis_rank(read_low * contribs54)
    rank_full = pathbasis_rank(read_full * contribs54)
    print(f'  (54) path-basis decompose: PR {pr54:.0f} (SPRAY across ~{int(round(pr54))} neurons) -> path-basis rank {rank_low} (DECOMPOSES to the upstream driver) vs full-rank control rank {rank_full} (genuine high-rank = more data)')
    ok &= pr54 > 10 and rank_low == 2 and (rank_full >= 4)
    u55 = np.array([1.0, 1.0, 0.0, 0.0])
    u55 = u55 / np.linalg.norm(u55)
    act55 = np.array([1.0, 1.0, 0.02, 0.02, 0.02, 0.02])
    cpj55 = np.zeros((6, 4))
    cpj55[0] = [2.0, 0, 0, 0]
    cpj55[1] = [2.0, 0, 0, 0]
    rw55 = np.zeros((4, 6))
    rw55[:, 0] = u55
    rw55[:, 1] = u55
    R55 = np.array([1.0, 0.0, 0.0, 0.0])
    Rout55, cs55, k55 = carriers_read_dir(act55, cpj55, rw55, R55)
    uc = u55 - u55.mean()
    cu = float(np.dot(Rout55, uc) / (np.linalg.norm(Rout55) * np.linalg.norm(uc) + 1e-12))
    print(f'  (55) path-trace hop (smallest-model): carriers {k55} -> aggregate UPSTREAM-read direction cos(R_out, planted u) = {cu:.3f} (~1)')
    ok &= k55 == 2 and cu > 0.99
    labs56 = [0, 1, 2, 3, 0]
    str56 = np.array([2.0, 2.0, 0.3, 2.0, 2.0])
    noise56 = 0.12 * np.array([[math.sin(i * 1.7 + j * 0.9) for j in range(6)] for i in range(5)])
    H56 = np.array([str56[i] * np.eye(6)[labs56[i]] + noise56[i] for i in range(5)])
    Wt56 = np.eye(6, 4)
    bias56 = np.array([1.0, 0.0, 0.0, 0.0])
    lg56 = H56 @ Wt56 + bias56
    t56 = 2
    ct56 = 2
    comp56 = int(lg56[t56].argmax())
    blade56 = orthogonal_blade(H56[t56], np.array([H56[i] for i in range(5) if i != t56]))
    val56 = (lg56[t56, comp56] - lg56[t56, ct56] + 0.4) * np.eye(4)[ct56]
    dW56 = rank_one_edit(blade56, val56)
    lgn56 = H56 @ (Wt56 + dW56) + bias56
    fixed56 = int(lgn56[t56].argmax()) == ct56 and comp56 != ct56
    ripple56 = np.abs(H56 @ dW56)
    other56 = float(np.delete(ripple56, t56, 0).max())
    print(f'  (56) surgical blade edit: input {t56} FAILED (class {comp56}!={ct56}) -> after edit class {int(lgn56[t56].argmax())} (fixed={fixed56}); ripple on target {ripple56[t56].max():.2f}, MAX on ALL OTHERS {other56:.1e} (machine zero)')
    ok &= fixed56 and other56 < 1e-09
    bb57 = blade56 @ blade56
    cT57 = float(H56[t56] @ blade56 / bb57)
    cO57 = max((abs(float(H56[i] @ blade56 / bb57)) for i in range(5) if i != t56))
    print(f'  (57) edit-ripple fan: blade-firing c_p on target = {cT57:.6f} (==1, full value); MAX on orthogonalized others = {cO57:.1e} (~0)')
    ok &= abs(cT57 - 1.0) < 1e-09 and cO57 < 1e-09
    rng58 = np.random.RandomState(58)
    dm58, dmlp58 = (8, 6)
    W58 = rng58.randn(dmlp58, dm58)
    pre58 = rng58.randn(dm58)
    g58 = np.abs(rng58.randn(dm58)) + 0.5
    b58 = rng58.randn(dm58) * 0.1
    Uv58 = rng58.randn(5, dm58)
    t58 = 2
    key58 = rng58.randn(dmlp58)
    resid58 = pre58 + key58 @ W58
    blade58 = rng58.randn(dmlp58)
    value58 = rng58.randn(dm58)
    cp58, pred58 = predict_edit_collateral(resid58, key58, blade58, value58, g58, b58, Uv58, t58)
    dW58 = np.outer(blade58, value58) / (blade58 @ blade58)
    actual58 = float(Uv58[t58] @ ln_forward(pre58 + key58 @ (W58 + dW58), g58, b58) - Uv58[t58] @ ln_forward(resid58, g58, b58))
    keyo58 = key58 - key58 @ blade58 / (blade58 @ blade58) * blade58
    cpo58, predo58 = predict_edit_collateral(pre58 + keyo58 @ W58, keyo58, blade58, value58, g58, b58, Uv58, t58)
    print(f'  (58) exact edit-collateral forecast: pred {pred58:+.4f} == actual {actual58:+.4f} (|err| {abs(pred58 - actual58):.1e}); orthogonalized probe c_p {cpo58:+.1e} -> collateral {predo58:+.1e} (~0)')
    ok &= abs(pred58 - actual58) < 1e-09 and abs(cpo58) < 1e-09 and (abs(predo58) < 1e-09)
    rng59 = np.random.RandomState(59)
    T59, dm59 = (5, 8)
    q59, src59 = (4, 1)
    ln1g59 = np.ones(dm59)
    ln1b59 = np.zeros(dm59)
    u59 = rng59.randn(dm59)
    u59 /= np.linalg.norm(u59)
    resid59 = rng59.randn(T59, dm59) * 0.02
    resid59[q59] = 1.5 * u59 + rng59.randn(dm59) * 0.02
    write59 = np.zeros((T59, dm59))
    write59[src59] = 6.0 * u59
    resid59 = resid59 + write59
    sc59 = math.sqrt(dm59)
    WQK59 = sc59 * np.eye(dm59)
    bz59 = np.zeros(dm59)
    cs59 = qk_composition_shift(resid59, write59, ln1g59, ln1b59, WQK59, bz59, WQK59, bz59, dm59, q59, src59)
    print(f"  (59) QK-composition: base attn[q->src] {cs59['base']:.3f}; K-comp {cs59['kcomp']:+.3f} (>0, the early write ROUTES the key) >> Q-comp {cs59['qcomp']:+.1e} (==0); total {cs59['total']:+.3f} (== K)")
    ok &= cs59['kcomp'] > 0.1 and abs(cs59['qcomp']) < 1e-12 and (abs(cs59['total'] - cs59['kcomp']) < 1e-12)
    c60 = classify_component
    cases60 = [(c60('head', 0.8, 1.2, ov_copy_rank=2), 'MOVER (copy)'), (c60('head', 0.8, 1.2, ov_copy_rank=6), 'MOVER (copy)'), (c60('head', 0.83, 1.34, ov_copy_rank=44), 'ROUTER/WRITER (learned dir)'), (c60('head', 0.8, 1.2, ov_copy_rank=500), 'ROUTER/WRITER (learned dir)'), (c60('head', -0.9, 1.0, ov_copy_rank=3), 'NEG-MOVER (copy-suppress)'), (c60('head', -0.9, 1.0, ov_copy_rank=500), 'SUPPRESSOR'), (c60('head', 0.8, 0.3, ov_copy_rank=2), 'HOLLOW (calibration)'), (c60('head', 0.01, 1.0, attends_sink=True), 'minor'), (c60('head', 0.1, 1.0, ov_copy_rank=2), 'minor'), (c60('mlp', 0.5, 1.0, pr=5), 'STORE (concentrated) writer(+)'), (c60('mlp', 0.5, 1.0, pr=300), 'SPRAY (distributed) writer(+)'), (c60('mlp', 0.5, 0.3, pr=5), 'HOLLOW (calibration)')]
    bad60 = [(got, want) for got, want in cases60 if got != want]
    print(f'  (60) map role classifier: {len(cases60) - len(bad60)}/{len(cases60)} planted signatures classified correctly' + ('' if not bad60 else f'  MISMATCHES {bad60}'))
    ok &= not bad60
    carriers61 = {2, 7, 11, 16}
    B61 = 0.5
    c61 = np.array([1.0 if j in carriers61 else 0.01 for j in range(20)])
    mfn61 = lambda kill: -B61 + float(c61[[j for j in range(20) if j not in set(kill)]].sum())
    r61 = causal_redundancy_depth(mfn61, 20, ctrl_seed=0)
    top4_61 = set((j for j, _ in r61['ranked'][:4]))
    r61b = causal_redundancy_depth(lambda kill: -1.0, 8)
    r61c = causal_redundancy_depth(lambda kill: 5.0 - 0.1 * len(set(kill)), 8)
    print(f"  (61) causal redundancy depth: planted carriers {sorted(carriers61)} -> depth {r61['depth']} (==4), top-4 ranked == carriers {top4_61 == carriers61}, random-{r61['depth']} break {r61['rand_break']:.2f} (==0); not-ahead -> {r61b['depth']}; co-carried -> {r61c['depth']}")
    ok &= r61['depth'] == 4 and top4_61 == carriers61 and (r61['rand_break'] == 0.0) and (r61b['depth'] is None) and (r61c['depth'] is None)
    rng62 = np.random.default_rng(62)
    d62 = 8
    tg62 = rng62.standard_normal((2, d62))
    ot62 = rng62.standard_normal((20, d62))
    orth62 = orthogonal_blade(tg62[0] + tg62[1], ot62)
    orth_collapse = float(np.linalg.norm(orth62) / np.linalg.norm(tg62[0] + tg62[1]))
    mrb62 = minimal_ripple_blade(tg62, ot62)
    naive62 = tg62.T @ np.linalg.solve(tg62 @ tg62.T, np.ones(2))
    fire_t = tg62 @ mrb62
    ripple_mr = float(np.linalg.norm(ot62 @ mrb62))
    ripple_naive = float(np.linalg.norm(ot62 @ naive62))
    print(f'  (62) minimal-ripple blade: orthogonal COLLAPSES in the saturated space (||orth||/||t|| {orth_collapse:.1e} ~0); targets fire EQUAL ({fire_t[0]:.3f}=={fire_t[1]:.3f}==1); others-ripple {ripple_mr:.2f} < naive {ripple_naive:.2f}')
    ok &= orth_collapse < 1e-06 and abs(fire_t[0] - fire_t[1]) < 1e-09 and (abs(fire_t[0] - 1) < 1e-09) and (ripple_mr < ripple_naive)
    rng63 = np.random.default_rng(63)
    dM63 = 6
    u_int = rng63.standard_normal(dM63)
    u_int /= np.linalg.norm(u_int)
    R63 = rng63.standard_normal(dM63)
    R63 /= np.linalg.norm(R63)
    act1_63 = np.array([1.0, 0.05, 0.05, 0.05, 0.05])
    act2_63 = act1_63.copy()
    cpj1_63 = 0.02 * rng63.standard_normal((5, dM63))
    cpj1_63[0] = 2.0 * u_int
    read1_63 = 0.02 * rng63.standard_normal((dM63, 5))
    cpj2_63 = 0.02 * rng63.standard_normal((5, dM63))
    cpj2_63[0] = 2.0 * R63
    read2_63 = 0.02 * rng63.standard_normal((dM63, 5))
    read2_63[:, 0] = u_int
    Rout2_63, _, _ = carriers_read_dir(act2_63, cpj2_63, read2_63, R63)
    uc63 = u_int - u_int.mean()
    cos63 = float(Rout2_63 @ uc63 / (np.linalg.norm(Rout2_63) * np.linalg.norm(uc63) + 1e-12))
    _, _, k1_63 = carriers_read_dir(act1_63, cpj1_63, read1_63, Rout2_63)
    mid_63 = cpj1_63.T @ act1_63
    edge63 = float(cpj2_63[0] @ R63)
    a2_full = float(u_int @ mid_63)
    a2_abl = float(u_int @ (mid_63 - act1_63[0] * cpj1_63[0]))
    delta63 = (a2_full - a2_abl) * edge63
    linsign63 = float(cpj1_63[0] @ Rout2_63)
    print(f'  (63) cross-layer composition (planted 2-hop, rung 1): trace recovers the intermediate signed-cos {cos63:+.3f} (~+1), chains a 2nd hop (k {k1_63}); sign RESOLVED — ablate stage-1 -> Δ(stage-2 contrib) {delta63:+.2f} (>0) matches linear edge sign {linsign63:+.2f} (>0): linear == causal (non-redundant)')
    ok &= cos63 > 0.99 and k1_63 >= 1 and (delta63 > 0) and (linsign63 > 0)
    rng64 = np.random.default_rng(64)
    Wih64 = rng64.standard_normal((2, 1))
    Whh64 = rng64.standard_normal((2, 2))
    Wout64 = rng64.standard_normal((2, 2))

    def _fres(Wih, Whh, Wout, ch):
        n = (Wout[0] - Wout[1]) @ _gated_product(Wih, Whh, masks_from_bits(ch, 2, 2))
        return abs(n[0] + n[1]) / (np.linalg.norm(n) + 1e-12)
    r11_0 = _fres(Wih64, Whh64, Wout64, 11)
    Wout64e, wp64 = comparator_readout_edit(Wih64, Whh64, Wout64, 11)
    r11_1 = _fres(Wih64, Whh64, Wout64e, 11)
    r7_1 = _fres(Wih64, Whh64, Wout64e, 7)
    Whh64e = comparator_recurrence_edit(Wih64, Whh64, wp64, 7)
    r7_2 = _fres(Wih64, Whh64e, Wout64e, 7)
    r11_2 = _fres(Wih64, Whh64e, Wout64e, 11)
    print(f'  (64) comparator edit: depth-1 readout closes facet11 {r11_0:.1e}->{r11_1:.1e}; depth-2 recurrence closes facet7 {r7_1:.1e}->{r7_2:.1e}; facet11 stays closed {r11_2:.1e} (facet<->column independence)')
    ok &= r11_0 > 0.001 and r11_1 < 1e-10 and (r7_2 < 1e-10) and (r11_2 < 1e-10)
    GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
    GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
    from . import native_compiler as _nc
    _cfg65 = GPT2Config(n_layer=2, n_head=2, n_embd=8, n_positions=8, vocab_size=16, n_inner=16)
    _cfg65._attn_implementation = 'eager'
    _m65 = GPT2LMHeadModel(_cfg65).double().eval()
    _ids65 = [3, 1, 4, 1, 5]
    _last65, _jn65 = (1, 5)
    _carve65 = _nc.recon_forward(_m65, _ids65, remove={('neuron', _last65, _jn65)})[0]
    _pj65 = _m65.transformer.h[_last65].mlp.c_proj.weight
    _orig65 = _pj65.data[_jn65, :].clone()
    _pj65.data[_jn65, :] = 0.0
    with torch.no_grad():
        _real65 = _m65(torch.tensor([_ids65])).logits[0].double().numpy()
    _pj65.data[_jn65, :] = _orig65
    g65 = float(np.abs(_carve65 - _real65).max())
    print(f'  (65) per-neuron carve-out: recon(remove neuron {_last65}.{_jn65}) == real(weight-zeroed) GATE-R {g65:.1e}')
    ok &= g65 < 1e-09
    _lgf66, _rf66, _w66, _ = _nc.recon_forward(_m65, _ids65)
    _p66 = 2
    _rem66 = _nc.recon_forward(_m65, _ids65, remove={('mlp', _last65)}, remove_pos=_p66)[0]
    _off66 = max((float(np.abs(_rem66[t] - _lgf66[t]).max()) for t in range(len(_ids65)) if t != _p66), default=0.0)
    _expp66 = ln_forward(_rf66[_p66] - _w66['mlp', _last65][_p66], _nc.npd(_m65.transformer.ln_f.weight), _nc.npd(_m65.transformer.ln_f.bias)) @ _nc.npd(_m65.lm_head.weight).T
    _atp66 = float(np.abs(_rem66[_p66] - _expp66).max())
    print(f'  (66) read-position carve-out: off-position Δ {_off66:.1e} (==0, no downstream from the last layer); at-position == the write-removed logit {_atp66:.1e}')
    ok &= _off66 < 1e-12 and _atp66 < 1e-09
    cc_one = carrier_concentration([0, 5.0, 0, 0])
    cc_unif = carrier_concentration([1.0] * 20)
    cc_conc = carrier_concentration([3.0, 3.0] + [0.05] * 10)
    print(f"  (67) carrier concentration: one-hot n{cc_one['n_carriers']}/PR{cc_one['pr']:.1f}/share{cc_one['max_share']:.2f}; uniform n{cc_unif['n_carriers']}/PR{cc_unif['pr']:.1f}; many-but-concentrated n{cc_conc['n_carriers']}/PR{cc_conc['pr']:.1f} (count {cc_conc['n_carriers']} != effective {cc_conc['pr']:.1f} -> count != redundancy)")
    ok &= cc_one['n_carriers'] == 1 and abs(cc_one['pr'] - 1.0) < 1e-06 and (cc_one['max_share'] == 1.0) and (cc_unif['n_carriers'] == 20) and (abs(cc_unif['pr'] - 20.0) < 1e-06) and (cc_conc['n_carriers'] == 12) and (cc_conc['pr'] < 4.0) and (cc_conc['max_share'] > 0.3)
    print(f"\nexact_atlas self-test: {('PASS' if ok else 'FAIL')} (planted ground truth only; no real-model download)")
    return ok
_HERE = os.path.dirname(os.path.abspath(__file__))
_FACT_FAMILIES_DIR = os.path.join(_HERE, 'fact_families')

def validate_real_gpt2():
    """Engage the component readers on real gpt2-small (cached). G1: ln_forward+unembed reconstruct the real
    logits. G2: PATH COMPOSITION — every logit is the EXACT additive sum of the per-component residual writes
    (embed + each block's attention + each block's MLP) through ln_f. G3: the attention head — reconstruct a real
    block's multi-head output from the weights.

    EVIDENCE TYPE: **VALIDATION ANSWER-KEY.** The hooks below capture what the *library* computes; they are the
    REFERENCE SIDE of the establishment-tie, and the from-weights reconstruction is the thing under test. This is the
    one legitimate use of a capture in the engine — it is never used AS evidence, only as the ground truth a read is
    tied against. (`--evidence-check` allowlists it explicitly, by name, for exactly this reason.) The hooks are now
    removed in a `finally`, so an exception cannot strand them on the module."""
    _t = _wb_import_optional('torch', extra='torch')
    GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
    GPT2TokenizerFast = _wb_from_optional_one('transformers', 'GPT2TokenizerFast', extra='hf')
    ok = True
    print('=== exact_atlas --validate-gpt2: the COMPONENT READERS on real gpt2-small (establishment-tie) ===')
    model = GPT2LMHeadModel.from_pretrained('gpt2').eval()
    tok = GPT2TokenizerFast.from_pretrained('gpt2')
    ids = tok('The Eiffel Tower is located in the city of', return_tensors='pt').input_ids
    n = ids.shape[1]
    d = model.config.n_embd
    nh = model.config.n_head
    dh = d // nh
    L = model.config.n_layer
    writes = {}
    ln1o = {}
    hooks = []
    try:
        for i, blk in enumerate(model.transformer.h):
            hooks.append(blk.attn.register_forward_hook(lambda m, ip, out, i=i: writes.__setitem__(f'blk{i}_attn', out[0].detach()[0].double().numpy())))
            hooks.append(blk.mlp.register_forward_hook(lambda m, ip, out, i=i: writes.__setitem__(f'blk{i}_mlp', out.detach()[0].double().numpy())))
        hooks.append(model.transformer.h[0].ln_1.register_forward_hook(lambda m, ip, out: ln1o.__setitem__('o', out.detach()[0].double().numpy())))
        with _t.no_grad():
            real_logits = model(ids).logits[0].double().numpy()
    finally:
        for h in hooks:
            h.remove()
    wte = model.transformer.wte.weight.detach().double().numpy()
    wpe = model.transformer.wpe.weight.detach().double().numpy()
    lnf_g = model.transformer.ln_f.weight.detach().double().numpy()
    lnf_b = model.transformer.ln_f.bias.detach().double().numpy()
    lm = model.lm_head.weight.detach().double().numpy()
    x0 = wte[ids[0].numpy()] + wpe[np.arange(n)]
    comps = {'embed': x0}
    final_resid = x0.copy()
    for i in range(L):
        comps[f'blk{i}_attn'] = writes[f'blk{i}_attn']
        final_resid = final_resid + writes[f'blk{i}_attn']
        comps[f'blk{i}_mlp'] = writes[f'blk{i}_mlp']
        final_resid = final_resid + writes[f'blk{i}_mlp']
    pos = n - 1
    my_logits = ln_forward(final_resid[pos], lnf_g, lnf_b) @ lm.T
    g1 = float(np.abs(my_logits - real_logits[pos]).max())
    print(f'  (G1) ln_forward + unembed vs real gpt2 logits (last pos): max|Δ| {g1:.1e} (argmax match {int(np.argmax(my_logits)) == int(np.argmax(real_logits[pos]))})')
    ok &= g1 < 0.01 and int(np.argmax(my_logits)) == int(np.argmax(real_logits[pos]))
    vv = int(np.argmax(real_logits[pos]))
    sig_f = math.sqrt(float(((final_resid[pos] - final_resid[pos].mean()) ** 2).mean()) + 1e-05)
    dec = residual_logit_decompose({k: comps[k][pos] for k in comps}, lnf_g, lnf_b, sig_f, lm[vv])
    g2 = abs(dec['logit'] - float(my_logits[vv]))
    top = sorted(dec['contribs'].items(), key=lambda kv: -abs(kv[1]))[:3]
    print(f'  (G2) PATH COMPOSITION: logit for the top token {vv} ({tok.decode([vv])!r}) = Σ {2 * L + 1} component writes through ln_f (GATE-R {g2:.1e}); top contributors {[(k, round(v, 2)) for k, v in top]}')
    ok &= g2 < 1e-09
    blk0 = model.transformer.h[0].attn
    Wc = blk0.c_attn.weight.detach().double().numpy()
    bc = blk0.c_attn.bias.detach().double().numpy()
    Wp = blk0.c_proj.weight.detach().double().numpy()
    bp = blk0.c_proj.bias.detach().double().numpy()
    qkv = ln1o['o'] @ Wc + bc
    Q, K, V = (qkv[:, :d], qkv[:, d:2 * d], qkv[:, 2 * d:])
    zc = np.zeros((n, d))
    for h in range(nh):
        sl = slice(h * dh, (h + 1) * dh)
        zc[:, sl] = attn_pattern(attn_scores_qk(Q[:, sl], K[:, sl], dh)) @ V[:, sl]
    attn_recon = zc @ Wp + bp
    g3 = float(np.abs(attn_recon - writes['blk0_attn']).max())
    print(f'  (G3) attention head: block-0 multi-head reconstruction vs the real attn write: max|Δ| {g3:.1e}')
    ok &= g3 < 0.0001
    print(f"\nexact_atlas --validate-gpt2: {('PASS' if ok else 'FAIL')} (the folded component readers reconstruct real gpt2-small)")
    return ok

def _jsonable(o):
    """Coerce numpy scalars/arrays + tuples to JSON-serializable python (the disk schema must round-trip)."""
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o

def _load_facts(path):
    """Load a family file: either {'family': str, 'facts': [{'prompt','target'}|[prompt,target], ...]} or a
    bare list of those. Returns (family_name, [(prompt, target), ...])."""
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, dict):
        family = data.get('family') or os.path.splitext(os.path.basename(path))[0]
        items = data['facts']
    else:
        family = os.path.splitext(os.path.basename(path))[0]
        items = data
    facts = []
    for it in items:
        if isinstance(it, dict):
            facts.append((it['prompt'], it['target']))
        else:
            facts.append((it[0], it[1]))
    return (family, facts)

def cosine_nn_decode(anchor_X, anchor_y, query_X):
    """Pure (no model) — cosine nearest-neighbor classify: predict each query fingerprint's label as its nearest
    labeled anchor's (cosine). THE BLIND DECODER. Returns predicted labels [len(query)]."""
    A = np.asarray(anchor_X, float)
    Q = np.asarray(query_X, float)
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-12)
    return np.asarray(anchor_y)[np.argmax(Q @ A.T, axis=1)]

def cross_map_learning_curve(X, y, ns=None, trials=200, seed=0):
    """Pure (no model) — the cross-mapping LEARNING CURVE: for each anchor budget N, the held-out blind-decode
    accuracy (cosine NN) averaged over `trials` random anchor draws; plus a SHUFFLE control (labels permuted ->
    accuracy collapses to chance) and the CHANCE (majority-class) baseline. The N where accuracy saturates is
    the cross-mapping COST. Returns {curve: {N: (acc, shuffle_acc)}, chance, n, n_classes}."""
    X = np.asarray(X, float)
    y = np.asarray(y)
    n = len(y)
    ns = [N for N in ns or [1, 2, 3, 4, 6, 8, 12, 16, 24, 32] if 0 < N < n]
    rng = np.random.default_rng(seed)
    _, counts = np.unique(y, return_counts=True)
    chance = float(counts.max()) / n
    curve = {}
    for N in ns:
        accs = []
        sh = []
        for _ in range(trials):
            idx = rng.permutation(n)
            anc, qry = (idx[:N], idx[N:])
            accs.append(float((cosine_nn_decode(X[anc], y[anc], X[qry]) == y[qry]).mean()))
            ysh = y.copy()
            rng.shuffle(ysh)
            sh.append(float((cosine_nn_decode(X[anc], ysh[anc], X[qry]) == ysh[qry]).mean()))
        curve[N] = (float(np.mean(accs)), float(np.mean(sh)))
    return {'curve': curve, 'chance': chance, 'n': int(n), 'n_classes': int(len(np.unique(y)))}

def readout_subspace(X, y):
    """Pure (no model) — the BETWEEN-CLASS (readout) subspace of fingerprint space: the SVD of the class-mean
    matrix (weighted, centered). Returns the singular values, the basis (Vt rows), the SEPARATION (between/total
    variance — is the output readable from this fingerprint AT ALL?), and n_classes. The singular spectrum gives
    the EXACT readout dimension; the separation gives whether there is any readout structure to map."""
    X = np.asarray(X, float)
    ys = np.array([str(v) for v in (y.tolist() if hasattr(y, 'tolist') else y)])
    g = X.mean(0)
    labs = list(dict.fromkeys(ys.tolist()))
    idx = {l: k for k, l in enumerate(labs)}
    M = np.array([X[ys == l].mean(0) for l in labs])
    nv = np.array([(ys == l).sum() for l in labs], float)
    Bw = np.sqrt(nv)[:, None] * (M - g)
    if len(labs) < 2:
        return {'sv': np.zeros(1), 'basis': np.zeros((1, X.shape[1])), 'between_frac': 0.0, 'n_classes': len(labs)}
    _, S, Vt = np.linalg.svd(Bw, full_matrices=False)
    within = float(((X - M[[idx[l] for l in ys]]) ** 2).sum())
    between = float((S ** 2).sum())
    return {'sv': S, 'basis': Vt, 'between_frac': between / (between + within + 1e-12), 'n_classes': len(labs)}

def readout_rank(sv, energy=0.9):
    """Pure — the EXACT cross-map COST: # singular values to capture `energy` of the between-class variance (the
    dimension of the readout subspace = how many independent anchor-directions span it). 0 if no structure."""
    sv = np.asarray(sv, float)
    if sv.size == 0 or sv[0] <= 1e-12:
        return 0
    return int(np.searchsorted(np.cumsum(sv ** 2) / (sv ** 2).sum(), energy) + 1)

def subspace_overlap(V1, V2, k):
    """Pure — the EXACT cross-relation TRANSFER: the mean cosine of the principal angles between the top-k
    readout subspaces of two relations. 1 = the SAME readout basis (the cross-map transfers, reconstruct it
    once); 0 = orthogonal bases (no shared basis). Replaces the fuzzy transfer-accuracy with an exact geometry."""
    A = np.asarray(V1)[:k].T
    Bm = np.asarray(V2)[:k].T
    Qa, _ = np.linalg.qr(A)
    Qb, _ = np.linalg.qr(Bm)
    return float(np.clip(np.linalg.svd(Qa.T @ Qb, compute_uv=False), 0.0, 1.0).mean())

def participation_ratio(x):
    """Pure — the EFFECTIVE NUMBER of carriers of a contribution vector: PR = (Σ|x|)² / Σ x². PR≈1 = concentrated on
    one component; PR≈N = uniform SPRAY across N. The first concentration read for 'does the behavioral contribution
    concentrate (a few exact carriers) or spray'. A spray is a MIDPOINT — decompose it in the path basis (below) — NOT a
    wall (every 'number too big' the program met decomposed: M_16,10's whisper -> 1847+64+6, the κ4 wall -> a cone-sum)."""
    x = np.abs(np.asarray(x, float))
    s2 = float((x ** 2).sum())
    return float(x.sum() ** 2 / s2) if s2 > 0 else 0.0

def carrier_concentration(contribs):
    """Pure — how CONCENTRATED vs DISTRIBUTED a readout's decision is across its carriers, with the WRITER-COUNT and the
    REDUNDANCY reported SIDE BY SIDE so they cannot be conflated. The lesson this primitive bakes in: a behavior spread
    over many carriers ACROSS A TASK SPACE can still be concentrated PER decision — i.e. component/neuron COUNT is not
    redundancy, and the two can be anti-correlated (read both, never substitute one for the other). Grain-agnostic:
    `contribs` is the per-carrier SIGNED contribution to a readout margin — a dict {name: c} (components, the fan) OR an
    array (neurons, `neuron_decompose`), each summing to the margin by construction. Returns:
      n_carriers — the WRITER-COUNT (nonzero carriers): the field's 'how many neurons/heads' number.
      pr         — `participation_ratio` = the EFFECTIVE number of carriers ((Σ|c|)²/Σc²); ≈1 concentrated, ≈n spread.
      max_share  — |c|_max / Σ|c|, the single most-concentrated carrier's share of the decision.
      top        — the carriers by descending |c| as [(name, c)] (only when a dict is passed).
    Pure (numpy). The causal counterpart (removal depth) is `causal_redundancy_depth`; this is the additive/exact view."""
    if isinstance(contribs, dict):
        items = sorted(((k, float(v)) for k, v in contribs.items()), key=lambda kv: -abs(kv[1]))
        vals = np.array([v for _, v in items], float)
    else:
        items = None
        vals = np.asarray(list(contribs), float)
    a = np.abs(vals)
    tot = float(a.sum())
    out = {'n_carriers': int((a > 0).sum()), 'pr': round(participation_ratio(vals), 3), 'max_share': round(float(a.max() / tot), 3) if tot > 0 else 0.0}
    if items is not None:
        out['top'] = [(k, round(v, 4)) for k, v in items[:6]]
    return out

def pathbasis_rank(read_matrix, energy=0.9):
    """Pure — the EFFECTIVE RANK of a set of neurons' READ directions (columns = per-neuron read weights, optionally
    contribution-scaled): the # of singular directions capturing `energy` of the variance (via `readout_rank`). A
    neuron-basis SPRAY that is LOW-RANK here is a redundant readout of a few upstream directions — the spray DECOMPOSES
    (change basis; the path-basis move where the carrier was rank-2 upstream while the column basis read high-rank
    mush; the M_16,10 'number-too-big decomposes' lesson). Genuinely full-rank here = real high-rank structure (more
    data, still not a wall). Returns the effective rank."""
    M = np.asarray(read_matrix, float)
    if M.size == 0:
        return 0
    sv = np.linalg.svd(M, compute_uv=False)
    return readout_rank(sv, energy)

def carriers_read_dir(act, cpj_w, read_weights, R, frac=0.9, center=True):
    """Pure — ONE HOP of the exact path trace (the native 'follow a distributed write wherever it comes from'). Given an
    MLP's neuron activations `act` [d_mlp], output weights `cpj_w` [d_mlp,d_model], per-neuron raw-residual READ weights
    `read_weights` [d_model,d_mlp] (= (γ2/σ2)·W_in), and a target direction `R` [d_model] (what this MLP's output is being
    traced toward), return the carriers' aggregate raw-residual READ direction R_out = Σ_carriers contrib_j·read_weights[:,j]
    (the direction the carriers pull from UPSTREAM), the toward-R contribution sum, and the carrier count. The upstream
    drivers are then scored by w_u·R_out, and recursion continues on the top MLP drivers. Pure (numpy).
    CENTERING IS THE NORM'S (Plan 3, lane P3I: P3A's S-I3.1 class at its seventh site): R_out is mean-centered exactly when
    `center`, the pre-MLP norm's own flag (`backend.mlp_norm(model, layer)[1]`; readers.mlp_sources passes it). Under
    LayerNorm the all-ones read is invisible and is dropped; under RMSNorm it is read (Lean orthogonal_sq; the
    neuron_reflexivity rule), so R_out is returned raw. The default (True) is the LayerNorm form, bit for bit the form
    before for every caller that does not pass the flag."""
    act = np.asarray(act, float)
    cpj = np.asarray(cpj_w, float)
    rw = np.asarray(read_weights, float)
    Rv = np.asarray(R, float)
    contrib = act * (cpj @ Rv)
    order = np.argsort(-np.abs(contrib))
    cum = np.cumsum(np.abs(contrib)[order])
    k = int(np.searchsorted(cum, frac * cum[-1]) + 1) if cum[-1] > 0 else 0
    carr = order[:k]
    R_out = (rw[:, carr] * contrib[carr]).sum(axis=1)
    if center:
        R_out = R_out - R_out.mean()
    return (R_out, float(contrib.sum()), k)

def orthogonal_blade(target, others):
    """THE BLADE — the component of a target representation `target` [d] that is UNIQUE to it: orthogonal to every row
    of `others` [M,d]. A weight edit keyed to the blade is SURGICAL BY CONSTRUCTION (it rings only the target input;
    every other input is orthogonal to the blade -> zero ripple). Pure (numpy)."""
    target = np.asarray(target, float)
    A = np.asarray(others, float)
    if A.ndim < 2 or A.shape[0] == 0:
        return target.copy()
    x, *_ = np.linalg.lstsq(A.T, target, rcond=None)
    return target - A.T @ x

def minimal_ripple_blade(targets, others, ridge=1e-09):
    """THE MINIMAL-RIPPLE EDIT KEY — for when a zero-ripple `orthogonal_blade` is IMPOSSIBLE because the non-targets
    SPAN the key space (#others >= dim, the COMMON case at scale: more facts than dimensions). There, no direction is
    orthogonal to the spanning set, so `orthogonal_blade` collapses to ~0 and the rank-one edit is NOT surgical.
    This returns the blade that fires EQUALLY on every `targets` row (key·blade EQUAL across them) while MINIMIZING the
    others' firing Σ_others (key·blade)² — the closed-form whitened (Mahalanobis) direction
    `blade = M⁻¹ Tᵀ (T M⁻¹ Tᵀ)⁻¹ 1`, M = othersᵀothers + ridge·I. The edit ΔW = `rank_one_edit(blade, value)` is then
    EFFECTIVELY surgical iff the residual ripple stays BELOW the non-targets' margin slack — VERIFY (don't assume:
    zero-ripple is genuinely impossible when the space is saturated). Pairs with `solve_argmax_scale` (the value) +
    `predict_edit_collateral` (pre-register the exact ripple). targets: [k, d]; others: [N, d]. Returns blade [d]. Pure."""
    Tt = np.atleast_2d(np.asarray(targets, float))
    A = np.asarray(others, float)
    M = A.T @ A + ridge * (np.trace(A.T @ A) / A.shape[1]) * np.eye(A.shape[1])
    Minv = np.linalg.inv(M)
    return Minv @ Tt.T @ np.linalg.solve(Tt @ Minv @ Tt.T, np.ones(Tt.shape[0]))

def rank_one_edit(blade, value):
    """The SURGICAL rank-one weight edit ΔW = outer(blade, value)/||blade||² for a weight read as `out = in @ W`. For an
    input with key h, the added output is (h·blade)/||blade||² · value -> = value when h is the target (h·blade =
    ||blade||²), ~0 when h ⊥ blade (every other input). Pure (numpy)."""
    blade = np.asarray(blade, float)
    return np.outer(blade, np.asarray(value, float)) / (blade @ blade)

def solve_argmax_scale(resid, gamma, beta, U, direction, target_id, step=0.25, smax=80.0):
    """SOLVE (not search-on-the-model) the minimal scale s such that adding s·direction to a final residual makes
    `target_id` the argmax through the FULL final LayerNorm. The readout logits are a known closed-form of the residual,
    so the inverse is COMPUTED from the captured residual alone — no model runs — accounting exactly for the σ-inflation
    a frozen-σ read misses (the 'trace/solve, don't search' discipline). Returns s. Pure (numpy)."""
    resid = np.asarray(resid, float)
    g = np.asarray(gamma, float)
    b = np.asarray(beta, float)
    Um = np.asarray(U, float)
    dvec = np.asarray(direction, float)

    def is_top(s):
        rp = resid + s * dvec
        sig = math.sqrt(float(rp.var()) + 1e-05)
        return int((Um @ ((rp - rp.mean()) / sig * g + b)).argmax()) == target_id
    s = 0.0
    while not is_top(s) and s < smax:
        s += step
    return s

def predict_edit_collateral(probe_resid, probe_key, blade, value, gamma, beta, U, target_id):
    """EXACT from-weights forecast of a LAST-LAYER rank-one edit's effect on a probe input's logit, PRE-EDIT (the FAN,
    not the correlational shadow). The edit ΔW = outer(blade, value)/||blade||² on the last MLP down-projection changes
    the probe's last-position ln_f input by exactly `c_p·value`, where `c_p = (probe_key·blade)/||blade||²` is HOW HARD
    the blade fires on the probe (its overlap with the edited direction). The exact change in the `target_id` logit is
    one clean step through the final LayerNorm: U[target]·(ln_f(resid + c_p·value) − ln_f(resid)). EXACT for last-layer
    edits (GATE-R — pred==empirical to machine precision); earlier-layer edits propagate nonlinearly. An orthogonalized
    probe (key ⊥ blade) gets c_p≈0 → zero collateral (the surgical-locality control). Returns (c_p, Δlogit). Pure (numpy)."""
    blade = np.asarray(blade, float)
    value = np.asarray(value, float)
    cp = float(np.asarray(probe_key, float) @ blade / (blade @ blade))
    r = np.asarray(probe_resid, float)
    return (cp, float(U[target_id] @ ln_forward(r + cp * value, gamma, beta) - U[target_id] @ ln_forward(r, gamma, beta)))

def _country_from_prompt(p):
    """Parse the COUNTRY (the templated subject) from a country-attribute prompt — 'The capital of France is',
    'The official language of Spain is', 'The currency of Japan is the' -> the Capitalized word after ' of '.
    Returns None when there is no country subject (e.g. landmark prompts), so those facts drop from the
    country-grain pool. The group label for the two-stage (fingerprint->country->output) decode."""
    if ' of ' in p:
        seg = p.split(' of ', 1)[1].split(' is')[0].strip()
        if seg and seg[0].isupper():
            return seg
    return None

def _atlas_pools():
    """Named pools for the massive run: {name: (family_files, axes)}. Axes are vocab-free label-fns."""
    ff = _FACT_FAMILIES_DIR + os.sep
    comp = ['Microsoft', 'Tesla', 'SpaceX', 'Amazon', 'Facebook', 'Apple', 'Disney', 'Google', 'Twitter', 'Berkshire', 'Netflix']
    rel = lambda p, t: next((r for r in ('capital', 'language', 'currency', 'continent', 'president', 'official') if r in p), None)
    phr = lambda p, t: 'ceo' if 'CEO' in p else 'creator' if 'creator' in p or 'created' in p or 'man who' in p else 'chairman' if 'chairman' in p else 'founder'
    wof = lambda p, t: p.split(' of ', 1)[1].split(' is')[0].strip() if ' of ' in p else None
    ans = lambda p, t: t.strip()
    geo = {'SUBJECT': lambda p, t: _country_from_prompt(p), 'STRUCTURE': rel, 'ANSWER': ans}
    per = {'SUBJECT': lambda p, t: next((c for c in comp if c in p), None), 'STRUCTURE': phr, 'ANSWER': ans}
    lex = {'SUBJECT': wof, 'STRUCTURE': lambda p, t: next((r for r in ('opposite', 'plural') if r in p), None), 'ANSWER': ans}
    mco = {'SUBJECT': wof, 'STRUCTURE': lambda p, t: 'founder' if 'founder' in p else 'CEO' if 'CEO' in p else None, 'ANSWER': ans}
    mpe = {'SUBJECT': wof, 'STRUCTURE': lambda p, t: 'nationality' if 'nationality' in p else 'occupation' if 'occupation' in p else None, 'ANSWER': ans}
    g = lambda *fs: [ff + f for f in fs]
    return {'matched_geography': (g('matched_geography.json'), geo), 'matched_company': (g('matched_company.json'), mco), 'matched_person': (g('matched_person.json'), mpe), 'geo_capitals': (g('country_capitals.json'), geo), 'geo_languages': (g('country_languages.json'), geo), 'geo_currencies': (g('country_currencies.json'), geo), 'geo_leaders': (g('country_leaders.json'), geo), 'geo_landmarks': (g('geography_landmarks.json'), geo), 'geo_landmark_countries': (g('landmark_countries.json'), geo), 'geo_dense_cities': (g('dense_cities.json'), geo), 'geo_pool4': (g('country_capitals.json', 'country_languages.json', 'country_currencies.json', 'country_leaders.json'), geo), 'person_founders': (g('dense_founders.json'), per), 'person_ceos': (g('company_ceos.json'), per), 'person_pool': (g('dense_founders.json', 'company_ceos.json', 'company_founders.json'), per), 'lexical_antonyms': (g('antonyms.json'), lex), 'lexical_plurals': (g('plural_nouns.json'), lex), 'lexical_pool': (g('antonyms.json', 'plural_nouns.json'), lex)}

def aggregate_census(censuses, min_pools=3, gain_thr=0.1):
    """Pure (no model) — THE AGGREGATOR: turn census matrices (cheap agents' I/O) into the MAP. Per (pool, axis)
    that is MEASURABLE (null < 0.9): per-head gain = max(0, sep-null); topology (eff-heads = participation ratio,
    depth mass Early/Mid/Late, peak layer). Cross-pool: each head's DOMINANT job (max-gain axis) per pool; REUSED
    machinery = heads with the same dominant job in >= min_pools pools. COMPLETENESS = named-head fraction (any
    gain > gain_thr) per pool. Deterministic analysis composing the self-tested readout primitives — foldable,
    self-tested; the frame-read of the map stays with the analyst. Returns {depth, reused, completeness}."""
    AX = ['SUBJECT', 'STRUCTURE', 'ANSWER']
    lay = lambda h: int(h.split('.')[0][1:])
    depth = {a: [] for a in AX}
    dom = {}
    comp = {}
    for c in censuses:
        sep = c['sep']
        nul = c['null']
        heads = list(sep)
        pool = c.get('pool', '?')
        meas = [a for a in AX if a in nul and nul[a] < 0.9]
        named = 0
        for h in heads:
            gains = {a: max(0.0, sep[h].get(a, 0.0) - nul.get(a, 1.0)) for a in meas}
            if gains and max(gains.values()) > gain_thr:
                dom.setdefault(h, {})[pool] = max(gains, key=gains.get)
                named += 1
        comp[pool] = named / max(1, len(heads))
        for a in meas:
            g = np.array([max(0.0, sep[h].get(a, 0.0) - nul[a]) for h in heads])
            tot = g.sum() + 1e-09
            lays = np.array([lay(h) for h in heads])
            eml = (float(g[lays <= 3].sum() / tot), float(g[(lays >= 4) & (lays <= 7)].sum() / tot), float(g[lays >= 8].sum() / tot))
            pk = int(np.bincount(lays, weights=g).argmax()) if g.sum() > 1e-09 else -1
            depth[a].append({'pool': pool, 'peak': pk, 'EML': eml, 'eff': float(g.sum() ** 2 / ((g ** 2).sum() + 1e-09))})
    reused = {a: sorted((h for h, dd in dom.items() if sum((1 for p in dd.values() if p == a)) >= min_pools)) for a in AX}
    return {'depth': depth, 'reused': reused, 'completeness': comp}
_REGISTER_CLUSTERS = {'M5 factual [+ctrl]': ('factual', [(8, 11), (9, 8), (10, 0)]), 'M1 sequence': ('sequence', [(6, 1), (8, 6), (7, 7), (9, 1), (7, 10)]), 'M2 technical': ('technical', [(9, 6), (11, 5), (11, 6), (11, 1), (10, 2)]), 'M3 narrative': ('narrative', [(4, 3), (7, 8), (8, 9), (6, 7), (5, 10)]), 'h8.8 single [cmp]': ('factual', [(8, 8)]), 'rand-NEG [late x5]': (None, None)}
_REGISTER_KNOWN_HEADS = {(8, 11), (9, 8), (10, 0), (6, 1), (8, 6), (7, 7), (9, 1), (7, 10), (9, 6), (11, 5), (11, 6), (11, 1), (10, 2), (4, 3), (7, 8), (8, 9), (6, 7), (5, 10), (8, 8), (10, 5)}

def _single_token_id(tok, s, what):
    """The token id of `s`, or a LOUD failure if `s` is not a single token. The fan reads ONE logit direction
    d = U[target] − U[foil]; a multi-subtoken string has no such direction. The pre-2026-07-13 code silently took
    `input_ids[0]` — reading the FIRST SUBTOKEN of a word while reporting it as the word (an unnamed grain error)."""
    ids = list(tok(s, add_special_tokens=False).input_ids)
    if len(ids) != 1:
        raise ValueError(f'{what} {s!r} tokenizes to {len(ids)} tokens {ids} — the behavior fan is defined on a SINGLE logit direction. Pick a single-token {what}, or read the multi-token behavior at its own (sequence) grain. (This used to silently decompose the first subtoken and label it {s!r}.)')
    return int(ids[0])

def exact_behavior_decompose(model, tok, prompt, target, foil, backend=None):
    """BEHAVIOR-PARAMETRIC exact additive decomposition (the native locate/coverage primitive — the FAN).

    EVIDENCE TYPE: **READ** — every number is recomputed FROM THE WEIGHTS via `backend.recon` (the from-weights
    re-derivation). NO hooks are installed, NO live forward is captured, nothing is mutated (docs/ATLAS_TOOLS.md,
    the one rule of evidence). This is the 2026-07-13 rewrite: the old implementation registered four families of
    live forward hooks (attn.c_proj pre / mlp / block-0 pre / ln_f pre), ran `model(ci)`, and decomposed the CAPTURED
    state while its own comment claimed "NO hooks". It also (a) silently took the first subtoken of a multi-token
    target/foil, (b) hardcoded the final-LN epsilon, (c) never established eval/dtype/device, (d) rebuilt head writes
    from the INPUT to c_proj (so a training-mode dropout branch could break closure), and (e) leaked its hooks on any
    exception. All five are gone: the recon is a pure numpy re-derivation off the raw weights — dropout-free,
    dtype-independent (weights are upcast to float64), and hook-free by construction.

    Given a (prompt, target, foil), the (target−foil) logit at the last position is decomposed EXACTLY into
    per-component contributions through the final norm (embed + every head + every MLP + biases), so by GATE-R they
    SUM to the logit (residual → 0 BY CONSTRUCTION; the certificate law on a behavior). foil=None → the raw-answer
    DLA (target vs the vocab mean). Backend-parametric (default GPT-2); the con keys are the backend's `writes` keys
    + "ln_f_bias", i.e. IDENTICAL to `readers.from_weights_fan` — and `--evidence-check` ties the two at 0.0.

    Returns {con, logit_diff, resid, gamma, hwrite, mwrite, ci, ids, pos, nh, dh, L, tid, fid, internals, sigma,
    residual, evidence}; resid/gamma/hwrite/mwrite are float64 numpy for the LN-shadow read."""
    _t = _wb_import_optional('torch', extra='torch')
    from .backends import norm_sigma, fan_through_norm
    from .backends.gpt2 import GPT2
    backend = backend or GPT2
    devs = {p.device.type for p in model.parameters()}
    if devs and devs != {'cpu'}:
        raise ValueError(f'exact_behavior_decompose reads the weights from-weights (numpy); model is on {sorted(devs)}. Move it to CPU (`model.cpu()`) — an accelerator copy cannot be re-derived here.')
    L = model.config.n_layer
    nh = model.config.n_head
    D = model.config.n_embd
    dh = D // nh
    tid = _single_token_id(tok, target, 'target')
    fid = _single_token_id(tok, foil, 'foil') if foil is not None else None
    ci = tok(prompt, return_tensors='pt').input_ids
    ids = [int(t) for t in ci[0]]
    pos = len(ids) - 1
    logits, resid_final, writes, internals = backend.recon(model, ids)
    gamma, beta, center, eps = backend.final_norm(model)
    gamma = np.asarray(gamma, np.float64)
    beta = None if beta is None else np.asarray(beta, np.float64)
    U = np.asarray(backend.unembed(model), np.float64)
    logits = np.asarray(logits, np.float64)
    resid = np.asarray(resid_final, np.float64)[pos]
    sigma = norm_sigma(resid, center, eps)
    d = U[tid] - U[fid] if fid is not None else U[tid] - U.mean(0)
    logit_diff = float(logits[pos][tid] - logits[pos][fid]) if fid is not None else float(logits[pos][tid] - logits[pos].mean())
    con = {k: fan_through_norm(np.asarray(w, np.float64)[pos], gamma, sigma, d, center) for k, w in writes.items()}
    if beta is not None:
        con['ln_f_bias'] = float(beta @ d)
    hwrite = {(i, hh): np.asarray(writes['h', i, hh], np.float64)[pos] for i in range(L) for hh in range(nh)}
    mwrite = {i: np.asarray(writes['mlp', i], np.float64)[pos] for i in range(L)}
    return {'con': con, 'logit_diff': logit_diff, 'resid': resid, 'gamma': gamma, 'hwrite': hwrite, 'mwrite': mwrite, 'ci': ci, 'ids': ids, 'pos': pos, 'nh': nh, 'dh': dh, 'L': L, 'tid': tid, 'fid': fid, 'internals': internals, 'sigma': float(sigma), 'residual': logit_diff - sum(con.values()), 'evidence': 'READ:from_weights_fan'}

def inert_functional_native(contrib, ln_shadow, contrib_thr=0.05, shadow_thr=0.3):
    """NATIVE inert-vs-functional discriminator (NO ablation) — the complement to `head_ablate_verdict`'s LM-loss read.
    A component's EXACT contribution to a behavior direction + its LN-shadow factor classify it WITHOUT ablation: INERT
    (a norm-setter like the h11.0 SINK — a near-constant write that cancels in a token-discriminating direction) if
    |contrib| < contrib_thr; HOLLOW (loud but LN-divided-out, like mlp11 the calibration tail) if it writes but
    its LN-shadow < shadow_thr; FUNCTIONAL otherwise. The two sides feed each other (OPERATING NOTE 5): the sink reads
    INERT on BOTH (LM-loss ~0 AND exact-contrib ~0)."""
    if abs(float(contrib)) < contrib_thr:
        return 'INERT'
    return 'HOLLOW' if float(ln_shadow) < shadow_thr else 'FUNCTIONAL'
_HEADABLATE_TEXT = 'The river wound slowly through the valley, past the old mill and the rows of wooden houses. In the morning the fishermen would set out before dawn, their small boats vanishing into the grey mist. By noon the market square was crowded with traders selling bread, cloth, and iron tools. Children ran between the stalls while the bells of the cathedral marked the passing hours. When winter came the roads froze hard and the merchants stayed indoors by their fires.'

def _role_hint_native(dla, ln_shadow, dla_thresh=0.3):
    """The NATIVE-SPINE first-pass triage (the exact decomposition magnitude + the LN-shadow only — NO field tools).
    A REAL contributor = large |dla| that SURVIVES LN (ln_shadow≈1); a HOLLOW one = large |dla| that LN normalizes
    away (ln_shadow≪1 — the calibration trap, a number not a caveat); minor/inert otherwise. The mover/router/
    reader split (needs the blend-gate + OV-copy) is the NEXT rung; this rung proves the spine reproduces known answers.
    The real/hollow cut is a single threshold (LN-shadow 0.6): the hollow band tops out ~0.55, real writers sit
    ~0.8+; the narrow 0.5-0.7 gray zone is a REVIEW flag in the full classifier, not forced here."""
    if abs(dla) < 0.05:
        return 'inert/minor'
    if abs(dla) < dla_thresh:
        return 'minor'
    if ln_shadow < 0.6:
        return 'HOLLOW (LN-shadow/calibration)'
    return 'REAL WRITER (+)' if dla > 0 else 'REAL SUPPRESSOR (-)'

def classify_component(kind, dla, ln_shadow, ov_copy_rank=None, pr=None, attends_sink=False, dla_thresh=0.3, copy_rank_thresh=20, pr_concentrated=50):
    """RUNG 2 — the full role taxonomy as a PURE function of a component's NATIVE signature (so it is self-testable
    with NO model). The spine (exact-DLA magnitude + LN-shadow) gates real/hollow/minor; then HEADS split on OV-copy
    (copies the attended source = MOVER / writes a learned direction = ROUTER; sign gives writer vs suppressor / a
    copy-suppressor neg-mover) and MLPs split on the exact per-neuron concentration (participation_ratio: STORE vs
    SPRAY). `ov_copy_rank` = the OV-copy rank of the head's attended source token; `pr` = the MLP's per-neuron
    participation ratio. The mover/router split is the field's confirm column (OV-copy) on the native spine's real set.
    NOTE: sink/inert is a CROSS-BEHAVIOR property the per-behavior DLA cannot see — a behavior-CONSTANT head (incl. the
    true sink h11.0) writes the same vector regardless of token, so its (target-foil) contribution is ~0 BY CONSTRUCTION
    and it reads 'minor' here; the sink role is identified by the raw-activity read, not the behavior-DLA. (`attends_sink`
    kept for annotation; NOT used to classify — using it conflated idle BOS-parking with the sink, mislabeling ~100 heads.)"""
    if kind == 'head':
        if abs(dla) < dla_thresh:
            return 'minor'
        if ln_shadow < 0.6:
            return 'HOLLOW (calibration)'
        copies = ov_copy_rank is not None and ov_copy_rank < copy_rank_thresh
        if dla > 0:
            return 'MOVER (copy)' if copies else 'ROUTER/WRITER (learned dir)'
        return 'NEG-MOVER (copy-suppress)' if copies else 'SUPPRESSOR'
    else:
        if abs(dla) < dla_thresh:
            return 'minor'
        if ln_shadow < 0.6:
            return 'HOLLOW (calibration)'
        base = 'STORE (concentrated)' if pr is not None and pr < pr_concentrated else 'SPRAY (distributed)'
        return f"{base} {('writer(+)' if dla > 0 else 'suppressor(-)')}"

def component_signature(model, tok, behavior):
    """The NATIVE per-component signature for one behavior: ONE exact decomposition (the FAN, residual->0 by
    construction) gives every head's + MLP's exact contribution; `ln_shadow_factor` on each write gives real-vs-hollow.
    No ablation. Returns {sigs:[{name,kind,dla,ln_shadow,hint}], logit_diff, certificate_residual}."""
    prompt, target, foil = behavior
    fan = exact_behavior_decompose(model, tok, prompt, target, foil)
    con = fan['con']
    resid = fan['resid']
    gamma = fan['gamma']
    total = sum(con.values())
    sigs = []
    for key, dla in con.items():
        if isinstance(key, tuple) and key[0] == 'h':
            write = fan['hwrite'][key[1], key[2]]
            nm = f'h{key[1]}.{key[2]}'
            kind = 'head'
        elif isinstance(key, tuple) and key[0] == 'mlp':
            write = fan['mwrite'][key[1]]
            nm = f'mlp{key[1]}'
            kind = 'mlp'
        else:
            continue
        lns = ln_shadow_factor(resid, write, gamma)
        sigs.append({'name': nm, 'kind': kind, 'dla': float(dla), 'ln_shadow': float(lns), 'hint': _role_hint_native(float(dla), float(lns))})
    return {'name': prompt, 'sigs': sigs, 'logit_diff': fan['logit_diff'], 'certificate_residual': abs(total - fan['logit_diff'])}

def component_roles(model, tok, behavior):
    """RUNG 2 driver — the full per-component role read on a behavior, native-led.

    EVIDENCE TYPE: **READ** — ONE from-weights recon (inside `exact_behavior_decompose`) serves the fan AND every
    internal the role reads need. NO hooks, NO live forward. Before 2026-07-13 this ran a SECOND live forward with
    ln_1 / c_fc pre-hooks to capture ln1_in / cfc_in; both are exact recon internals (`resid_in` is the ln_1 input;
    the c_fc input is `ln_forward(ln2_in, γ₂, β₂)` — the recon's own line), so the capture was never needed.

    HEADS get blend-gate + OV-copy of the attended source; MLPs get neuron_decompose -> participation_ratio
    (store/spray) + the internal GATE-R. classify_component (ck 60) emits the role.
    Returns {prompt, logit_diff, roles:[...]}."""
    _t = _wb_import_optional('torch', extra='torch')
    prompt, target, foil = behavior
    fan = exact_behavior_decompose(model, tok, prompt, target, foil)
    con = fan['con']
    resid = fan['resid']
    gamma = fan['gamma']
    pos = fan['pos']
    L = fan['L']
    dh = fan['dh']
    tid = fan['tid']
    fid = fan['fid']
    D = model.config.n_embd
    ids = np.asarray(fan['ids'])
    sigma = fan['sigma']
    lnf_g = gamma
    W_U = model.lm_head.weight.detach().double().numpy()
    gamma_t = model.transformer.ln_f.weight.detach().double()
    Ut = _t.tensor(W_U)
    dvec = Ut[tid] - Ut[fid] if fid is not None else Ut[tid] - Ut.mean(0)
    ln1g = {i: model.transformer.h[i].ln_1.weight.detach().double().numpy() for i in range(L)}
    ln1b = {i: model.transformer.h[i].ln_1.bias.detach().double().numpy() for i in range(L)}
    ln2g = {i: model.transformer.h[i].ln_2.weight.detach().double().numpy() for i in range(L)}
    ln2b = {i: model.transformer.h[i].ln_2.bias.detach().double().numpy() for i in range(L)}
    internals = fan['internals']
    ln1_in = {i: np.asarray(internals[i]['resid_in'], np.float64) for i in range(L)}
    cfc_in = {i: _t.tensor(ln_forward(np.asarray(internals[i]['ln2_in'], np.float64), ln2g[i], ln2b[i])) for i in range(L)}

    def qkvo(i, h):
        Wc = model.transformer.h[i].attn.c_attn.weight.detach().double().numpy()
        bc = model.transformer.h[i].attn.c_attn.bias.detach().double().numpy()
        WO = model.transformer.h[i].attn.c_proj.weight.detach().double().numpy()[h * dh:(h + 1) * dh, :]
        sl = slice(h * dh, (h + 1) * dh)
        return (Wc[:, :D][:, sl], bc[:D][sl], Wc[:, D:2 * D][:, sl], bc[D:2 * D][sl], Wc[:, 2 * D:3 * D][:, sl], bc[2 * D:3 * D][sl], WO)

    def head_prog(i, h):
        WQ, bQ, WK, bK, WV, bV, WO = qkvo(i, h)
        x = ln_forward(ln1_in[i], ln1g[i], ln1b[i])
        row = attn_pattern(attn_scores_qk(x @ WQ + bQ, x @ WK + bK, dh))[pos]
        src = int(np.argmax(row))
        attends_sink = src == 0
        if attends_sink and pos > 0:
            alt = row.copy()
            alt[0] = -1.0
            src = int(np.argmax(alt))
        contrib = row[src] * ((x[src] @ WV + bV) @ WO)
        wv = (contrib - contrib.mean()) * lnf_g
        s = W_U @ wv
        return {'blend_gap': float(attn_blend_gap(x, WQ, WK, WV, WO, dh)), 'src': src, 'ov_rank': int((s > s[ids[src]]).sum()), 'attends_sink': attends_sink, 'attn': float(row[src])}

    def mlp_prog(i):
        mlp = model.transformer.h[i].mlp
        nd = neuron_decompose(cfc_in[i][pos], mlp.c_fc.weight.detach().double(), mlp.c_fc.bias.detach().double(), mlp.act, mlp.c_proj.weight.detach().double(), mlp.c_proj.bias.detach().double(), gamma_t, sigma, dvec, dvec)
        okg, _ = internal_gate_r(nd['neurons_sum'], nd['bias_contrib'], nd['mlp_total_dla'])
        return {'pr': float(participation_ratio(nd['contrib'].numpy())), 'gate_r': bool(okg)}
    roles = []
    for key, dla in con.items():
        if isinstance(key, tuple) and key[0] == 'h':
            i, h = (key[1], key[2])
            lns = ln_shadow_factor(resid, fan['hwrite'][i, h], gamma)
            pg = head_prog(i, h)
            role = classify_component('head', float(dla), float(lns), ov_copy_rank=pg['ov_rank'], attends_sink=pg['attends_sink'])
            roles.append({'name': f'h{i}.{h}', 'kind': 'head', 'dla': float(dla), 'ln_shadow': float(lns), 'ov_rank': pg['ov_rank'], 'blend_gap': pg['blend_gap'], 'attn': pg['attn'], 'src_pos': pg['src'], 'src_tok': tok.decode([int(ids[pg['src']])]), 'diffuse': bool(pg['attn'] < 0.1), 'role': role})
        elif isinstance(key, tuple) and key[0] == 'mlp':
            i = key[1]
            lns = ln_shadow_factor(resid, fan['mwrite'][i], gamma)
            mg = mlp_prog(i)
            role = classify_component('mlp', float(dla), float(lns), pr=mg['pr'])
            roles.append({'name': f'mlp{i}', 'kind': 'mlp', 'dla': float(dla), 'ln_shadow': float(lns), 'pr': mg['pr'], 'gate_r': mg['gate_r'], 'role': role})
    return {'prompt': prompt, 'logit_diff': fan['logit_diff'], 'roles': roles}

def emit_json_report(out_path, with_gpt2=False):
    """--json-out <path> [--with-gpt2]: run the offline gates (--self-test + --validate-real; +--validate-gpt2 with
    --with-gpt2) and write a MACHINE-READABLE audit artifact so the claims are auditable WITHOUT scraping stdout --
    git commit + dirty flag, python/numpy/torch/transformers versions + platform, the instrument's own sha256, the
    vendored planted-comparator checkpoint sha256s, the documented gate thresholds, and each gate's pass/fail + captured log tail.
    This is a reporting UTILITY, not a new read: it only runs the existing NATIVE gates and records their results."""
    import io, re, hashlib, contextlib, datetime
    platform = _wb_import_optional('platform', extra='optional')
    here = os.path.abspath(__file__)
    repo_root = os.path.dirname(os.path.dirname(here))

    def _sha256(p):
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        return h.hexdigest()

    def _versions():
        v = {'python': platform.python_version(), 'platform': platform.platform(), 'numpy': getattr(np, '__version__', None), 'torch': getattr(torch, '__version__', None), 'transformers': None}
        try:
            transformers = _wb_import_optional('transformers', extra='hf')
            v['transformers'] = transformers.__version__
        except Exception:
            pass
        return v

    def _repo_state():
        import subprocess
        st = {'commit': None, 'dirty': None}
        try:
            st['commit'] = subprocess.check_output(['git', '-C', repo_root, 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL, timeout=10).decode().strip()
            st['dirty'] = bool(subprocess.check_output(['git', '-C', repo_root, 'status', '--porcelain'], stderr=subprocess.DEVNULL, timeout=10).decode().strip())
        except Exception:
            try:
                head = open(os.path.join(repo_root, '.git', 'HEAD')).read().strip()
                if head.startswith('ref:'):
                    st['commit'] = open(os.path.join(repo_root, '.git', head.split(' ', 1)[1].strip())).read().strip()
                else:
                    st['commit'] = head
            except Exception:
                pass
        return st

    def _run(fn):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                ok = bool(fn())
            except Exception as e:
                buf.write('\nEXCEPTION: %r\n' % e)
                ok = False
        log = buf.getvalue()
        n = len([ln for ln in log.splitlines() if re.match('\\s*\\((?:R|G)?\\d+\\)', ln)])
        return {'pass': ok, 'checks_run': n, 'log_tail': '\n'.join(log.splitlines()[-25:])}
    ckpt = {}
    if os.path.isdir(_ALGZOO_WDIR):
        for fn in sorted(os.listdir(_ALGZOO_WDIR)):
            if fn.endswith('.pth'):
                ckpt[fn] = _sha256(os.path.join(_ALGZOO_WDIR, fn))
    report = {'schema': 'atoms.audit/1', 'generated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'instrument': {'file': 'atlas_tools/atoms.py', 'sha256': _sha256(here)}, 'env': _versions(), 'repo': _repo_state(), 'thresholds': {'self_test_gate_r': '<=1e-10 per-check reconstruction (teeth: rejects a wrong total)', 'validate_real': 'exact-fan/cone acc vs MC <1e-4; solid-angle closure |Sigma-4pi| ~1e-14', 'ladder': 'every rung from-weights forward == model, max|recon-model| <=1e-13', 'comparator_edit': 'derived edit closes the error to the measure-zero tie; boundary facets closed; charts unchanged', 'validate_gpt2': 'path-composition GATE-R ~1e-9 (logit = Sigma component writes through ln_f)'}, 'checkpoints_sha256': ckpt, 'gates': {}}
    report['gates']['self_test'] = _run(self_test)
    report['gates']['validate_real'] = _run(validate_real)
    report['gates']['ladder'] = _run(ladder_test)
    report['gates']['comparator_edit'] = _run(comparator_edit_test)
    if with_gpt2:
        report['gates']['validate_gpt2'] = _run(validate_real_gpt2)
    report['all_pass'] = all((g['pass'] for g in report['gates'].values()))
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    c = str(report['repo']['commit'])
    print('wrote audit report -> %s' % out_path)
    print('  commit %s%s | python %s | torch %s | transformers %s' % (c[:12] if c != 'None' else 'unknown', ' (DIRTY)' if report['repo']['dirty'] else '', report['env']['python'], report['env']['torch'], report['env']['transformers']))
    for name, g in report['gates'].items():
        print('  %-14s %s (%d checks)' % (name, 'PASS' if g['pass'] else 'FAIL', g['checks_run']))
    print('  ALL: %s' % ('PASS' if report['all_pass'] else 'FAIL'))
    return report['all_pass']
_LADDER_MODELS = {0: 'tiny_lab2', 1: 'rung1', 2: 'rung2', 3: 'rung3_code', 4: 'rung4', 5: 'rung5', 6: 'rung6'}
_LADDER_DIR = {'tiny_lab2': 'rung0_lookup', 'rung1': 'rung1_pointer', 'rung2': 'rung2_widen', 'rung3_code': 'rung3_product_code', 'rung4': 'rung4_multitask', 'rung5': 'rung5_compute', 'rung6': 'rung6_compose'}
_LADDER_AXIS = {0: 'base — parity-gated generate-then-select (the calibration bar; vocab 8, L2)', 1: '+depth/function-class: pointer-dereference X[SEL[X[0]]] (declared a fresh baseline)', 2: '+width: widen the MLP, identical task (the first single-axis DELTA)', 3: '+vocabulary/large output: two-pointer product code (a LEARNED low-rank code)', 4: '+task-count: multi-task sharing (marker-gated two-map dereference)', 5: '+function-class: a genuine algorithm (2nd-largest by rank-by-counting)', 6: '+composition: max-of-two-derefs (extends rung 5)'}
_LADDER_CORE = ['vocab_size', 'n_positions', 'n_embd', 'n_layer', 'n_head', 'n_inner', 'activation_function', 'layer_norm_epsilon', 'tie_word_embeddings']

def _load_rung(name):
    """Load a Constructive-Ladder ground-truth model in FLOAT64 from its CO-LOCATED rung folder
    (showcases/02-showcases/02-ladder/<rungN_label>/<name>_{model.pt,spec.json}, resolved via _LADDER_DIR), falling back to the engine directory
    for any name not co-located. Double precision is load-bearing: the certify bar is ≤1e-13 (float32 only reaches ~1e-6)."""
    GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
    GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
    here = os.path.dirname(os.path.abspath(__file__))
    fixtures = os.path.join(here, 'tests', 'fixtures', 'models')
    base = os.path.join(fixtures, name) if os.path.exists(os.path.join(fixtures, name + '_spec.json')) else os.path.join(here, name)
    spec = json.load(open(base + '_spec.json', encoding='utf-8'))
    cfg = spec.get('config', spec)
    kw = {k: cfg[k] for k in _LADDER_CORE if k in cfg}
    kw.setdefault('activation_function', 'gelu_new')
    config = GPT2Config(**kw)
    model = GPT2LMHeadModel(config)
    model.load_state_dict(torch.load(base + '_model.pt', map_location='cpu'), strict=False)
    return (model.double().eval(), config, spec)

def close_rung(n, n_inputs=24, verbose=True):
    """--close-rung <n>: the SHARED ladder closure backbone. Certifies the from-weights forward == the model to
    machine-zero (pillar 4a, ≤1e-13) on the canonical rung model — the runnable certify spine reused at every rung.
    The full 9-pillar mastery for rung n is banked in showcases/02-ladder/rung<n>.md (READ/ALGORITHM/EDIT/DELTA + frontier)."""
    from . import native_compiler as nc
    name = _LADDER_MODELS[n]
    model, cfg, spec = _load_rung(name)
    torch.manual_seed(0)
    ids = [torch.randint(0, cfg.vocab_size, (cfg.n_positions,)).tolist() for _ in range(n_inputs)]
    err = float(nc.certify(model, ids))
    ok = err <= 1e-13
    if verbose:
        print('  rung %d  %-11s  L=%d d=%d vocab=%-2d  %s' % (n, name, cfg.n_layer, cfg.n_embd, cfg.vocab_size, _LADDER_AXIS[n]))
        print('           from-weights certify  max|recon-model| = %.2e  %s  (mastery: showcases/02-ladder/%s.md)' % (err, 'CLOSES (<=1e-13)' if ok else 'DOES NOT CLOSE', _LADDER_DIR[name]))
    return ok

def ladder_test():
    """--ladder: certify the WHOLE Constructive Ladder from the weights — one instrument exactly reconstructing every
    rung as the model grows (L 2->3, vocab 8->64). The runnable backbone of the showpiece; per-rung 9-pillar mastery
    lives in showcases/02-ladder/rung<n>.md and showcases/02-ladder/README.md. (showcases/02-ladder/RUNG_PROGRESSION_STANDARD.md is the bar.)"""
    print('=== THE CONSTRUCTIVE LADDER — from-weights certify, every canonical rung (float64) ===')
    print('  understanding precedes scale: the same instrument reconstructs each rung exactly as the model grows.')
    ok = all([close_rung(n) for n in sorted(_LADDER_MODELS)])
    print('  LADDER: %s' % ('ALL CLOSE (<=1e-13) — the certify bar holds at every rung' if ok else 'INVESTIGATE'))
    return ok

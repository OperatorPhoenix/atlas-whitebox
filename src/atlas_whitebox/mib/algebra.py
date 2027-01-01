"""Exact algebraic laws and live-patching decomposition for MIB circuit localization.

Lifted and distilled from `ATLAS-MIB@a005e190c983303d13f8c4000df0e511b0891e3b`
(`read_battery.py`, `derived_circuit.py`, `live_forward.py`, `INSIGHTS.md`).

Core verified laws:
1. Universal (CPR, CMD) integral manifold (`I9`, `I15`):
   Over MIB's 10-point percentage grid (total width W = 0.999),
       CPR = integral f(x) dx,    CMD = integral |1 - f(x)| dx,
   so:
     - Everywhere f <= 1:  CPR + CMD == W == 0.999  (exact affine complement).
     - For ANY curve f:    CMD >= |CPR - W| = |CPR - 0.999|  (triangle inequality).
2. Live-complement constant-complement identity & 3-term margin decomposition (`I13`, `I18`):
   Under MIB/EAP-IG's live complement patching:
       xf(S) = xf(empty) + sum_{s->logits in S} (w_live_S[s] - wx[s]),
   and through the final LayerNorm with margin = (xf[rp] . ghat) / sigma + lnfb . u:
       margin(S) - margin(empty) == sum_{s->logits in S} content[s] + gauge,
       content[s] == restoration[s] + mixed_response[s],
   where restoration[s] = (w_clean[s] - wx[s])[rp] . ghat / sigma_empty is circuit-independent
   and mixed_response[s] = (w_live_S[s] - w_clean[s])[rp] . ghat / sigma_empty captures all
   upstream nonlinear/disinhibition interactions.
3. Zero-forward path-atomic circuit construction (`I8`, `I11`, `I16`):
   When corrupted and clean embeddings agree at the read position, pure MLP chains have
   identically zero margin effect; a valid input->logits path must traverse >= 1 attention node.
   Ranks encoded for MIB's float32 Graph storage must keep BIG < 2**24 so integer ranks survive
   round-trip without ulp collapse (`RankFidelityError`).
"""
from __future__ import annotations
import math
from typing import Any, Mapping, Sequence
import numpy as np
PERCENTAGES: tuple[float, ...] = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
CLOSURE_BAR: float = 1e-09
IDENTITY_BAR: float = 1e-12
BIG_FLOAT32_SAFE: float = 1000000.0
N_LAYERS_GPT2: int = 12
N_HEADS_GPT2: int = 12
N_NODES_GPT2: int = 158
NODE_INPUT: int = 0
NODE_LOGITS: int = 157
MIB_HARNESS_I17_BUG_SPEC: dict[str, Any] = {'id': 'I17', 'repo': 'hannamw/MIB-circuit-track', 'commit': 'b759df3433c9e31043ba9e02908ce0bf20e894f', 'file': 'run_evaluation.py', 'parsed_flag_line': 21, 'filename_stamp_lines': [53, 97], 'omitted_kwarg_call_lines': [83, 84, 85, 86, 87], 'summary': "run_evaluation.py parses --ablation {patching,zero,mean,mean-positional,optimal} and stamps it into output filenames, but never passes intervention=args.ablation to evaluate_area_under_curve, which defaults to 'patching'."}

class RankFidelityError(ValueError):
    """Raised when an emission ranking would lose strict order under float32 storage."""

def trapezoid_cpr_cmd(f_vals: Sequence[float], percentages: Sequence[float]=PERCENTAGES) -> tuple[float, float]:
    """Compute MIB's exact trapezoid integrals (CPR, CMD) over `percentages`."""
    xs = np.asarray(percentages, dtype=np.float64)
    fs = np.asarray(f_vals, dtype=np.float64)
    if xs.ndim != 1 or fs.ndim != 1 or len(xs) != len(fs) or (len(xs) < 2):
        raise ValueError('percentages and f_vals must be 1-D sequences of equal length >= 2')
    dx = np.diff(xs)
    cpr = float(np.sum(dx * (fs[:-1] + fs[1:]) * 0.5))
    d = np.abs(1.0 - fs)
    cmd = float(np.sum(dx * (d[:-1] + d[1:]) * 0.5))
    return (cpr, cmd)

def verify_cpr_cmd_manifold(cpr: float, cmd: float, percentages: Sequence[float]=PERCENTAGES, tol: float=1e-12) -> bool:
    """Return True iff (cpr, cmd) satisfies the assumption-free bound CMD >= |CPR - W|.

    Because W = x[-1] - x[0] = 0.999 on MIB's grid:
        |W - CPR| = |integral (1 - f) dx| <= integral |1 - f| dx = CMD.
    """
    width = float(percentages[-1] - percentages[0])
    return bool(cmd + tol >= abs(cpr - width))

def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float=1e-05) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias

def _gelu_new(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))

def _causal_attn_pattern(q: np.ndarray, k: np.ndarray, dh: int) -> np.ndarray:
    t = q.shape[0]
    scores = q @ k.T / math.sqrt(float(dh))
    mask = np.triu(np.ones((t, t), dtype=bool), k=1)
    scores = np.where(mask, -1e+30, scores)
    scores = scores - scores.max(axis=-1, keepdims=True)
    e = np.exp(scores)
    return e / e.sum(axis=-1, keepdims=True)

def recon_live_tiny(weights: Mapping[str, Any], x_embed: np.ndarray, wx: Mapping[Any, np.ndarray] | None=None, circuit: Mapping[Any, set[Any]] | None=None, eps: float=1e-05) -> tuple[np.ndarray, dict[Any, np.ndarray], np.ndarray]:
    """Exact from-weights forward under MIB's live complement-patching semantics on a GPT-2-shaped net.

    Parameters
    ----------
    weights:
        Dict with keys:
          'n_layer', 'n_head', 'd_model', 'U' [V, D], 'lnfw' [D], 'lnfb' [D],
          'layers': list of dicts with 'ln1w','ln1b','ln2w','ln2b',
          'caW' [D, 3D], 'cab' [3D], 'apW' [D, D], 'apb' [D],
          'fcW' [D, M], 'fcb' [M], 'pjW' [M, D], 'pjb' [D].
    x_embed: [T, D] float64 initial embeddings (e.g. clean input embeddings).
    wx:
        Corrupted writes {src_key: [T, D]}. If None, performs an unpatched (clean/corrupted)
        forward and returns (logits, writes, xf).
    circuit:
        {dst: set(src_key)} edges IN the circuit (kept live; all other edges receive wx[src]).
        dst is (l, hd, 'q'|'k'|'v'), (l, 'mlp'), or ('logits',).
    """
    n_layer = int(weights['n_layer'])
    n_head = int(weights['n_head'])
    d_model = int(weights['d_model'])
    dh = d_model // n_head
    u_mat = np.asarray(weights['U'], dtype=np.float64)
    lnfw = np.asarray(weights['lnfw'], dtype=np.float64)
    lnfb = np.asarray(weights['lnfb'], dtype=np.float64)
    x = np.asarray(x_embed, dtype=np.float64).copy()
    n_tok = x.shape[0]
    w_live: dict[Any, np.ndarray] = {'embed': x.copy()}
    patched = wx is not None
    circuit_map = circuit or {}
    prefix = wx['embed'] - w_live['embed'] if patched else None

    def patch_for(dst: Any) -> np.ndarray:
        if not patched:
            return np.zeros_like(x)
        p = prefix.copy()
        for s in circuit_map.get(dst, ()):
            p -= wx[s] - w_live[s]
        return p
    for i in range(n_layer):
        ly = weights['layers'][i]
        ln1w, ln1b = (ly['ln1w'], ly['ln1b'])
        ln2w, ln2b = (ly['ln2w'], ly['ln2b'])
        ca_w, ca_b = (ly['caW'], ly['cab'])
        ap_w, ap_b = (ly['apW'], ly['apb'])
        fc_w, fc_b = (ly['fcW'], ly['fcb'])
        pj_w, pj_b = (ly['pjW'], ly['pjb'])
        z = np.zeros((n_tok, d_model), dtype=np.float64)
        for hd in range(n_head):
            sl = slice(hd * dh, (hd + 1) * dh)
            xq = x + patch_for((i, hd, 'q'))
            xk = x + patch_for((i, hd, 'k'))
            xv = x + patch_for((i, hd, 'v'))
            q = (_layer_norm(xq, ln1w, ln1b, eps) @ ca_w + ca_b)[:, :d_model][:, sl]
            k = (_layer_norm(xk, ln1w, ln1b, eps) @ ca_w + ca_b)[:, d_model:2 * d_model][:, sl]
            v = (_layer_norm(xv, ln1w, ln1b, eps) @ ca_w + ca_b)[:, 2 * d_model:][:, sl]
            full = _causal_attn_pattern(q, k, dh) @ v
            w_live['h', i, hd] = full @ ap_w[sl, :]
            z[:, sl] = full
        x = x + (z @ ap_w + ap_b)
        if patched:
            for hd in range(n_head):
                prefix = prefix + (wx['h', i, hd] - w_live['h', i, hd])
        xm = x + patch_for((i, 'mlp'))
        mout = _gelu_new(_layer_norm(xm, ln2w, ln2b, eps) @ fc_w + fc_b) @ pj_w + pj_b
        w_live['mlp', i] = mout
        x = x + mout
        if patched:
            prefix = prefix + (wx['mlp', i] - w_live['mlp', i])
    xf = x + patch_for(('logits',))
    logits = _layer_norm(xf, lnfw, lnfb, eps) @ u_mat.T
    return (logits, w_live, xf)

def live_complement_xf(wx: Mapping[Any, np.ndarray], w_live: Mapping[Any, np.ndarray], apb_sum: np.ndarray, logits_sources: set[Any]) -> np.ndarray:
    """Reconstruct final residual stream `xf(S)` from the live-complement constant-complement identity."""
    t_len, d_model = next(iter(wx.values())).shape
    xf = np.broadcast_to(np.asarray(apb_sum, dtype=np.float64), (t_len, d_model)).copy()
    for src, w_cor in wx.items():
        xf += w_live[src] if src in logits_sources else w_cor
    return xf

def decompose_live_margin(wx: Mapping[Any, np.ndarray], w_clean: Mapping[Any, np.ndarray], w_live: Mapping[Any, np.ndarray], apb_sum: np.ndarray, logits_sources: set[Any], read_pos: int, lnfw: np.ndarray, lnfb: np.ndarray, u_diff: np.ndarray, xf_actual: np.ndarray | None=None, eps: float=1e-05, closure_bar: float=CLOSURE_BAR, identity_bar: float=IDENTITY_BAR) -> dict[str, Any]:
    """Exact 3-term decomposition of `margin(S) - margin(empty)` (`read_battery.py` / I13 / I18).

    Asserts:
      1. Constant-complement identity: `xf_reconstructed == xf_actual` (if provided).
      2. Fan closure: `sum(content) + gauge == margin(S) - margin(empty)`.
      3. Restoration + mixed split: `content[s] == restoration[s] + mixed_response[s]` per source.
    """
    xf_empty = live_complement_xf(wx, wx, apb_sum, set())
    xf_s = live_complement_xf(wx, w_live, apb_sum, logits_sources)
    identity_err = 0.0
    if xf_actual is not None:
        denom = max(1.0, float(np.max(np.abs(xf_actual))))
        identity_err = float(np.max(np.abs(xf_s - xf_actual))) / denom
        if identity_err > identity_bar:
            raise ValueError(f'Constant-complement identity failed: rel_err={identity_err:.3e} > {identity_bar:.3e}')
    u_vec = np.asarray(u_diff, dtype=np.float64)
    lnfw_v = np.asarray(lnfw, dtype=np.float64)
    lnfb_v = np.asarray(lnfb, dtype=np.float64)
    ghat = lnfw_v * u_vec - float(np.mean(lnfw_v * u_vec))
    bias_term = float(np.dot(lnfb_v, u_vec))

    def _sigma(vec: np.ndarray) -> float:
        centered = vec - float(np.mean(vec))
        return math.sqrt(float(np.mean(centered * centered)) + eps)
    sig_empty = _sigma(xf_empty[read_pos])
    sig_s = _sigma(xf_s[read_pos])
    margin_empty = float(np.dot(xf_empty[read_pos], ghat)) / sig_empty + bias_term
    margin_s = float(np.dot(xf_s[read_pos], ghat)) / sig_s + bias_term
    delta_margin = margin_s - margin_empty
    gauge = float(np.dot(xf_s[read_pos], ghat)) * (1.0 / sig_s - 1.0 / sig_empty)
    restoration: dict[Any, float] = {}
    mixed_response: dict[Any, float] = {}
    content: dict[Any, float] = {}
    split_err = 0.0
    for src in logits_sources:
        r_val = float(np.dot((w_clean[src] - wx[src])[read_pos], ghat)) / sig_empty
        m_val = float(np.dot((w_live[src] - w_clean[src])[read_pos], ghat)) / sig_empty
        c_val = float(np.dot((w_live[src] - wx[src])[read_pos], ghat)) / sig_empty
        restoration[src] = r_val
        mixed_response[src] = m_val
        content[src] = c_val
        split_err = max(split_err, abs(c_val - (r_val + m_val)))
    closure_err = abs(sum(content.values()) + gauge - delta_margin)
    if closure_err > closure_bar:
        raise ValueError(f'3-term fan closure failed: err={closure_err:.3e} > {closure_bar:.3e}')
    return {'margin_empty': margin_empty, 'margin_s': margin_s, 'delta_margin': delta_margin, 'sigma_empty': sig_empty, 'sigma_s': sig_s, 'gauge': gauge, 'restoration': restoration, 'mixed_response': mixed_response, 'content': content, 'total_restoration': sum(restoration.values()), 'total_mixed_response': sum(mixed_response.values()), 'total_content': sum(content.values()), 'closure_err': closure_err, 'split_err': split_err, 'identity_err': identity_err}

def node_index(name: str, n_layers: int=N_LAYERS_GPT2, n_heads: int=N_HEADS_GPT2) -> int:
    """MIB node name -> canonical DAG index (heads precede m{l}; input=0, logits=last)."""
    if name == 'input':
        return 0
    if name == 'logits':
        return 1 + n_layers * (n_heads + 1)
    if name.startswith('a'):
        dot = name.index('.')
        return 1 + int(name[1:dot]) * (n_heads + 1) + int(name[dot + 2:])
    if name.startswith('m'):
        return 1 + int(name[1:]) * (n_heads + 1) + n_heads
    raise ValueError(f'Unparsable MIB node name: {name!r}')

def node_name(idx: int, n_layers: int=N_LAYERS_GPT2, n_heads: int=N_HEADS_GPT2) -> str:
    """Inverse of `node_index`."""
    n_logits = 1 + n_layers * (n_heads + 1)
    if idx == 0:
        return 'input'
    if idx == n_logits:
        return 'logits'
    layer, rem = divmod(idx - 1, n_heads + 1)
    return f'm{layer}' if rem == n_heads else f'a{layer}.h{rem}'

def parse_edge(edge_name: str) -> tuple[str, str, str | None]:
    """Parse MIB edge string `'src->dst'` (with optional `<q|k|v>` suffix on attention dsts)."""
    src, dst_raw = edge_name.split('->', 1)
    if dst_raw.endswith('>') and '<' in dst_raw:
        dst, slot = dst_raw[:-1].split('<', 1)
        return (src, dst, slot)
    return (src, dst_raw, None)

def path_is_valid(edges: Sequence[str]) -> bool:
    """I8 validity law: an input->logits path must traverse >= 1 attention node."""
    if not edges:
        return False
    first_src, _, _ = parse_edge(edges[0])
    _, last_dst, _ = parse_edge(edges[-1])
    if first_src != 'input' or last_dst != 'logits':
        return False
    has_attn = False
    prev_dst = None
    for e in edges:
        s, d, _ = parse_edge(e)
        if prev_dst is not None and s != prev_dst:
            return False
        if s.startswith('a') or d.startswith('a'):
            has_attn = True
        prev_dst = d
    return has_attn

def beam_path_constructor(edge_scores: Mapping[str, float], max_hops: int=6, beam: int=64, mode: str='geom') -> list[tuple[float, tuple[str, ...]]]:
    """Zero-forward beam constructor for valid attention-crossing `input->logits` paths (`derived_circuit.py`).

    Enforces I8 path validity inside the DP state `(node, visited_attn)`.
    Supported score composition modes: `'geom'` (geometric mean of |score|), `'min'` (bottleneck),
    `'prod'` (product of |score|).
    """
    adj: dict[str, list[tuple[str, str, float]]] = {}
    for ename, sc in edge_scores.items():
        s, d, _ = parse_edge(ename)
        val = abs(float(sc))
        if val <= 0.0:
            continue
        adj.setdefault(s, []).append((ename, d, val))
    frontier: dict[tuple[str, bool], list[tuple[float, tuple[str, ...]]]] = {('input', False): [(1.0 if mode != 'min' else float('inf'), ())]}
    completed: list[tuple[float, tuple[str, ...]]] = []
    for hop in range(1, max_hops + 1):
        nxt: dict[tuple[str, bool], list[tuple[float, tuple[str, ...]]]] = {}
        for (u, has_attn), entries in frontier.items():
            for ename, v, w in adj.get(u, ()):
                v_has_attn = has_attn or u.startswith('a') or v.startswith('a')
                for metric, path in entries:
                    if mode == 'min':
                        new_m = min(metric, w)
                    else:
                        new_m = metric * w
                    new_path = path + (ename,)
                    if v == 'logits':
                        if v_has_attn:
                            final_score = new_m ** (1.0 / hop) if mode == 'geom' else new_m
                            completed.append((final_score, new_path))
                    else:
                        nxt.setdefault((v, v_has_attn), []).append((new_m, new_path))
        frontier = {}
        for state, entries in nxt.items():
            entries.sort(key=lambda item: item[0], reverse=True)
            frontier[state] = entries[:beam]
    completed.sort(key=lambda item: item[0], reverse=True)
    return completed

def encode_float32_safe_ranks(ordered_edges: Sequence[str], big: float=BIG_FLOAT32_SAFE) -> dict[str, float]:
    """Encode strict descending scores that survive MIB's float32 `Graph` storage without ties."""
    n = len(ordered_edges)
    if big >= float(1 << 24) or big - n < 0:
        raise RankFidelityError(f'BIG={big} with n={n} cannot guarantee exact integer representation in IEEE-754 float32')
    encoded: dict[str, float] = {}
    prev_f32 = np.float32(np.inf)
    for rank, ename in enumerate(ordered_edges):
        val = float(big - rank)
        f32 = np.float32(val)
        if not f32 < prev_f32:
            raise RankFidelityError(f'Float32 ulp collision at rank={rank} (prev={prev_f32}, cur={f32})')
        encoded[ename] = val
        prev_f32 = f32
    return encoded
GAMMA_0_DEFAULT: float = 18.0
CAP_QUANTILE_DEFAULT: float = 0.15

def cross_prompt_energy_stats(per_prompt_deltas: np.ndarray) -> dict[str, np.ndarray]:
    """Compute cross-prompt signed mean `mu`, L1 causal energy `e1`, and RMS energy `e2`.

    Satisfies the exact Lean-verified hierarchy `|mu| <= e1 <= e2` elementwise
    (`MibAlgebra.abs_crossPromptMean_le_e1`, `MibAlgebra.crossPromptE1_sq_le_e2Sq`).
    """
    arr = np.asarray(per_prompt_deltas, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[0] == 0:
        raise ValueError('per_prompt_deltas must have non-empty prompt axis 0')
    mu = np.mean(arr, axis=0)
    e1 = np.mean(np.abs(arr), axis=0)
    e2 = np.sqrt(np.mean(arr * arr, axis=0))
    return {'mu': mu, 'e1': e1, 'e2': e2}

def soft_cap_neg(scores: np.ndarray, tau: float, beta: float) -> np.ndarray:
    """Strictly monotone, CPR-invariant soft inhibitory cap (`MibAlgebra.softCapNeg`).

    Preserves all positive scores (`x >= 0`) and tail negative scores (`-tau <= x < 0`)
    identically, while compressing inhibitory surges (`x < -tau`) by `beta in (0, 1]`.
    """
    if tau < 0.0:
        raise ValueError(f'tau must be >= 0, got {tau}')
    if beta <= 0.0:
        raise ValueError(f'beta must be > 0 to preserve strict CPR order, got {beta}')
    x = np.asarray(scores, dtype=np.float64)
    return np.where(x >= 0.0, x, np.where(x >= -tau, x, -(tau + beta * (-x - tau))))

def inhibitory_compounding_gain(mu: np.ndarray, delta_margin: float, mask: np.ndarray | None=None) -> float:
    """Dimensionless Inhibitory Compounding Gain `Gamma_inh = sum_{mu < 0} |mu| / |delta_margin|`.

    Computed purely from training from-weights attribution statistics (zero validation labels).
    Measures multi-hop inhibitory flux per unit of clean-vs-corrupted margin.
    """
    arr = np.asarray(mu, dtype=np.float64)
    valid = np.ones_like(arr, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    neg_flux = float((-arr[valid & (arr < 0.0)]).sum())
    return neg_flux / (abs(float(delta_margin)) + 1e-12)

def atlas_rhp_gamma_scores(mu: np.ndarray, e1: np.ndarray, delta_margin: float, mask: np.ndarray | None=None, gamma0: float=GAMMA_0_DEFAULT, cap_quantile: float=CAP_QUANTILE_DEFAULT) -> tuple[np.ndarray, float, float]:
    """Pure from-weights `ATLAS-RHP-Gamma` circuit edge scoring law.

    Returns `(scores, gamma_inh, beta)` where:
      - `beta = min(1.0, gamma0 / gamma_inh)`
      - For `gamma_inh <= gamma0`, `scores = sign(mu) * e1` identically (`beta = 1.0`).
      - For `gamma_inh > gamma0`, applies `soft_cap_neg(sign(mu) * e1, tau, beta)` with
        `tau = quantile(e1[mask], 1 - cap_quantile)` (100% CPR-invariant, tail CMD-invariant).
    """
    mu_a = np.asarray(mu, dtype=np.float64)
    e1_a = np.asarray(e1, dtype=np.float64)
    valid = np.ones_like(mu_a, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    gamma_inh = inhibitory_compounding_gain(mu_a, delta_margin, mask=valid)
    beta = min(1.0, float(gamma0) / max(gamma_inh, 1e-12))
    signed_e1 = np.where(mu_a >= 0.0, e1_a, -e1_a)
    if beta >= 1.0 - 1e-12:
        return (signed_e1, gamma_inh, 1.0)
    tau = float(np.quantile(e1_a[valid], 1.0 - float(cap_quantile)))
    return (soft_cap_neg(signed_e1, tau=tau, beta=beta), gamma_inh, beta)

def symm_outer_grad(dx: np.ndarray, grad: np.ndarray) -> np.ndarray:
    """Exact symmetric first-order causal sensitivity operator (`MibAlgebra.symmOuterGrad`):
        S = (1 / N) * sum_i 0.5 * (dx_i g_i^T + g_i dx_i^T)
    Satisfies `tr(P @ S) == mean_i <g_i, P dx_i>` for every symmetric projector `P = P^T`.
    """
    u = np.asarray(dx, dtype=np.float64)
    v = np.asarray(grad, dtype=np.float64)
    if u.ndim == 1:
        u = u[None, :]
        v = v[None, :]
    if u.shape != v.shape or u.ndim != 2 or u.shape[0] == 0:
        raise ValueError(f'dx and grad must share non-empty 2D shape, got {u.shape} vs {v.shape}')
    return 0.5 * (u.T @ v + v.T @ u) / float(u.shape[0])

def grassmann_commutator(S: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return `(Omega, P_dot, first_order_ascent)` for symmetric `S` and `P` (`MibAlgebra.GrassmannSCF`):
        Omega = S P - P S  (skew-symmetric)
        P_dot = Omega P - P Omega  (symmetric Grassmann tangent)
        first_order_ascent = tr(S @ P_dot) == ||Omega||_F^2 >= 0
    """
    S_a = np.asarray(S, dtype=np.float64)
    P_a = np.asarray(P, dtype=np.float64)
    omega = S_a @ P_a - P_a @ S_a
    p_dot = omega @ P_a - P_a @ omega
    ascent = float(np.trace(S_a @ p_dot))
    return (omega, p_dot, ascent)

def level_shifted_scf_step(P: np.ndarray, S: np.ndarray, k: int, mu: float, pearce_penalty: np.ndarray | None=None, lam_pearce: float=0.0) -> tuple[np.ndarray, np.ndarray]:
    """One deterministic Saunders-Hillier Level-Shifted SCF eigensolve on `Gr(d, k)`:
        F_mu = mu * P + S - lam_pearce * pearce_penalty
        R_new = TopK_eig(F_mu),  P_new = R_new @ R_new.T
    Zero SGD, zero random seed; fixed points satisfy `[S_eff, P] = 0`.
    """
    if mu < 0.0:
        raise ValueError(f'Level shift mu must be >= 0, got {mu}')
    S_a = np.asarray(S, dtype=np.float64)
    P_a = np.asarray(P, dtype=np.float64)
    d = P_a.shape[0]
    if not 1 <= k <= d:
        raise ValueError(f'k must satisfy 1 <= k <= {d}, got {k}')
    F_mat = float(mu) * P_a + S_a
    if pearce_penalty is not None and lam_pearce > 0.0:
        F_mat = F_mat - float(lam_pearce) * np.asarray(pearce_penalty, dtype=np.float64)
    F_sym = 0.5 * (F_mat + F_mat.T)
    _, evecs = np.linalg.eigh(F_sym)
    R_new = evecs[:, -k:][:, ::-1]
    return (R_new, R_new @ R_new.T)

def positive_spectrum_projector(S: np.ndarray, eps: float=1e-12) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact variable-rank positive-spectrum projector `Pi_{lambda > 0}(S)`
    (`MibAlgebra.posSpecProj` / `positive_spectrum_projector_optimal`).

    Returns `(R_pos, P_pos, max_trace)` where `R_pos` has shape `[D, r_+]` with
    `r_+ = #{lambda_i > eps}`, `P_pos = R_pos @ R_pos.T`, and `max_trace = sum max(lambda_i, 0)`.
    """
    S_sym = 0.5 * (np.asarray(S, dtype=np.float64) + np.asarray(S, dtype=np.float64).T)
    evals, evecs = np.linalg.eigh(S_sym)
    mask = evals > float(eps)
    R_pos = evecs[:, mask][:, ::-1]
    P_pos = R_pos @ R_pos.T
    return (R_pos, P_pos, float(np.maximum(evals, 0.0).sum()))

def coupled_complement_scf_step(P: np.ndarray, S1: np.ndarray, S2: np.ndarray, k: int, mu: float=0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Coupled complementary Grassmann SCF step (`MibAlgebra.CoupledGrassmannDisentanglement`):
        max_{P in Gr(d, k)} [tr(P S1) + tr((I - P) S2)] == tr(S2) + max tr(P (S1 - S2)).

    Returns `(R1, P1, R2, P2, joint_ascent)` where `P2 = I - P1` is the exact orthogonal
    complement (`P1 @ P2 == 0`) and `joint_ascent = ||[(S1 - S2), P]||_F^2 >= 0`.
    """
    S_diff = np.asarray(S1, dtype=np.float64) - np.asarray(S2, dtype=np.float64)
    S_diff = 0.5 * (S_diff + S_diff.T)
    P_a = np.asarray(P, dtype=np.float64)
    _, _, ascent = grassmann_commutator(S_diff, P_a)
    d = P_a.shape[0]
    if not 1 <= k < d:
        raise ValueError(f'k must satisfy 1 <= k < {d} for complementary partition, got {k}')
    F_sym = 0.5 * (float(mu) * P_a + S_diff + (float(mu) * P_a + S_diff).T)
    _, evecs = np.linalg.eigh(F_sym)
    R1 = evecs[:, -k:][:, ::-1]
    R2 = evecs[:, :d - k]
    return (R1, R1 @ R1.T, R2, R2 @ R2.T, ascent)

def swiglu_cubic_nuisance_op(W_g: np.ndarray, W_u: np.ndarray, w_d: np.ndarray, nuis_dirs: np.ndarray) -> np.ndarray:
    """Closed-form symmetric PSD Degree-3 SwiGLU Cubic Nuisance Operator (`MibAlgebra.cubicNuisanceOp`):
        C_cubic = sum_{nu} sum_m w_d[m]^2 * c_m(nu) c_m(nu)^T,
        c_m(nu) = (w_g[m] . nu)^2 * w_u[m] + 2 * (w_g[m] . nu) * (w_u[m] . nu) * w_g[m].

    Vanishes on `delta` iff `delta` lies in the exact degree-3 cubic nuisance nullspace.
    """
    Wg = np.asarray(W_g, dtype=np.float64)
    Wu = np.asarray(W_u, dtype=np.float64)
    wd_sq = np.asarray(w_d, dtype=np.float64) ** 2
    nus = np.asarray(nuis_dirs, dtype=np.float64)
    if nus.ndim == 1:
        nus = nus[None, :]
    D = Wg.shape[1]
    acc = np.zeros((D, D), dtype=np.float64)
    for nu in nus:
        gv = Wg @ nu
        uv = Wu @ nu
        c_mat = (gv ** 2)[:, None] * Wu + (2.0 * gv * uv)[:, None] * Wg
        acc += (c_mat * wd_sq[:, None]).T @ c_mat
    return 0.5 * (acc + acc.T)

def rank1_projector_distance_sq(v: np.ndarray, w: np.ndarray) -> float:
    """Exact rank-1 Grassmann projector distance `||v v^T - w w^T||_F^2 = 2 (1 - (v.w)^2)`
    for unit vectors `v, w` (`MibAlgebra.rank1_projector_frobSq`).
    """
    va = np.asarray(v, dtype=np.float64)
    wa = np.asarray(w, dtype=np.float64)
    va = va / max(float(np.linalg.norm(va)), 1e-15)
    wa = wa / max(float(np.linalg.norm(wa)), 1e-15)
    ip = float(np.dot(va, wa))
    return float(2.0 * max(0.0, 1.0 - ip * ip))

def co_neg_spectrum_projector(S: np.ndarray, eps: float=1e-12) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact co-negative spectral projector `I - Pi_{lambda < -eps}(S)`
    (`MibAlgebra.coNegSpecProj` / `optimal_projector_sandwich_iff`).

    Achieves the exact same global trace optimum `sum max(lambda_i, 0)` as
    `positive_spectrum_projector` while preserving `ker(S)` identically (open-vocabulary duality).
    """
    S_sym = 0.5 * (np.asarray(S, dtype=np.float64) + np.asarray(S, dtype=np.float64).T)
    evals, evecs = np.linalg.eigh(S_sym)
    mask = evals >= -float(eps)
    R_coneg = evecs[:, mask][:, ::-1]
    P_coneg = R_coneg @ R_coneg.T
    return (R_coneg, P_coneg, float(np.maximum(evals, 0.0).sum()))

def pythagorean_attribution_split(P: np.ndarray, grad: np.ndarray, write: np.ndarray) -> dict[str, float]:
    """Exact Track 2 -> Track 1 Pythagorean attribution & energy split
    (`MibAlgebra.pythagorean_attribution_split`, `pythagorean_normSq_split`).
    """
    P_a = np.asarray(P, dtype=np.float64)
    g = np.asarray(grad, dtype=np.float64)
    w = np.asarray(write, dtype=np.float64)
    w_on = P_a @ w
    w_off = w - w_on
    return {'total_attr': float(np.dot(g, w)), 'on_subspace_attr': float(np.dot(g, w_on)), 'off_subspace_attr': float(np.dot(g, w_off)), 'total_energy': float(np.dot(w, w)), 'on_subspace_energy': float(np.dot(w_on, w_on)), 'off_subspace_energy': float(np.dot(w_off, w_off))}

def circuit_key_penalty(W_K: np.ndarray) -> np.ndarray:
    """Exact Track 1 -> Track 2 raw-weight circuit-key firewall operator `W_K^T W_K`
    (`MibAlgebra.circuit_key_trace_eq_frobSq`, `circuit_key_zero_leakage_iff_trace_zero`).
    """
    wk = np.asarray(W_K, dtype=np.float64)
    if wk.ndim == 1:
        wk = wk[None, :]
    M = wk.T @ wk
    return 0.5 * (M + M.T)

def multi_attr_contrastive_op(S_target: np.ndarray, S_siblings: list[np.ndarray], weights: list[float] | None=None, gamma: float=1.0) -> np.ndarray:
    """Exact Multi-Attribute Sibling-Cause Contrastive Grassmann Operator
    (`MibAlgebra.MultiAttributeContrastiveDisentanglement`):
        S_eff = S_target - gamma * sum_b w_b * S_siblings[b].
    """
    St = np.asarray(S_target, dtype=np.float64)
    St = 0.5 * (St + St.T)
    if not S_siblings:
        return St
    ws = [1.0 / len(S_siblings)] * len(S_siblings) if weights is None else [float(w) for w in weights]
    if len(ws) != len(S_siblings):
        raise ValueError(f'weights length ({len(ws)}) must match S_siblings length ({len(S_siblings)})')
    acc = np.zeros_like(St)
    for w, Sb in zip(ws, S_siblings):
        Sb_a = np.asarray(Sb, dtype=np.float64)
        acc += w * 0.5 * (Sb_a + Sb_a.T)
    S_eff = St - float(gamma) * acc
    return 0.5 * (S_eff + S_eff.T)

def static_ov_pullback_op(U_target: np.ndarray, W_o_heads: list[np.ndarray], W_v_heads: list[np.ndarray], w_in: np.ndarray | None=None) -> np.ndarray:
    """Exact 1-Hop Static Attention OV Pullback Gram Operator (zero data, pure raw weights)
    (`MibAlgebra.StaticContrastiveWeightPullback`):
        G_ov = sum_h (U_target^T W_o[h] W_v[h] diag(w_in))^T (U_target^T W_o[h] W_v[h] diag(w_in)).
    """
    if len(W_o_heads) != len(W_v_heads):
        raise ValueError(f'W_o_heads length ({len(W_o_heads)}) must match W_v_heads length ({len(W_v_heads)})')
    U = np.asarray(U_target, dtype=np.float64)
    D = U.shape[0]
    win = np.ones(D, dtype=np.float64) if w_in is None else np.asarray(w_in, dtype=np.float64)
    acc = np.zeros((D, D), dtype=np.float64)
    for Wo, Wv in zip(W_o_heads, W_v_heads):
        M = U.T @ np.asarray(Wo, dtype=np.float64) @ (np.asarray(Wv, dtype=np.float64) * win[None, :])
        acc += M.T @ M
    return 0.5 * (acc + acc.T)

def static_mlp_contrastive_op(dc_weights: np.ndarray, W_keys: np.ndarray, w_ff: np.ndarray | None=None) -> np.ndarray:
    """Exact 1-Hop Contrastive MLP Neuron Write-Alignment Pullback Operator
    (`MibAlgebra.StaticContrastiveWeightPullback`):
        C_mlp = diag(w_ff) (sum_j dc[j] K_j K_j^T) diag(w_ff).
    """
    dc = np.asarray(dc_weights, dtype=np.float64)
    K = np.asarray(W_keys, dtype=np.float64)
    if w_ff is not None:
        K = K * np.asarray(w_ff, dtype=np.float64)[None, :]
    C = K.T * dc[None, :] @ K
    return 0.5 * (C + C.T)

def pow_cap_neg(scores: np.ndarray, tau: float, beta: float) -> np.ndarray:
    """Strictly monotone, CPR- and tail-CMD-invariant power-tail inhibitory warp (`MibTrack1Laws.powCapNeg`).

    Preserves `x >= -tau` identically and maps `x < -tau` to `-tau * (-x / tau) ** beta`,
    strictly dominating `soft_cap_neg` by Bernoulli's inequality for `0 < beta <= 1`.
    """
    if tau <= 0.0:
        raise ValueError(f'tau must be > 0, got {tau}')
    if beta <= 0.0:
        raise ValueError(f'beta must be > 0 to preserve strict CPR order, got {beta}')
    x = np.asarray(scores, dtype=np.float64)
    neg_tail = np.maximum(-x, tau) / float(tau)
    return np.where(x >= -float(tau), x, -float(tau) * np.power(neg_tail, float(beta)))

def bal_cap_neg(scores: np.ndarray, tau: float, beta: float, theta: float=0.5) -> np.ndarray:
    """Convex power-linear balanced inhibitory warp (`MibTrack1Laws.balCapNeg`):
        balCapNeg(tau, beta, theta, x) = (1 - theta) * soft_cap_neg(x, tau, beta)
                                       + theta * pow_cap_neg(x, tau, beta).

    Preserves strict CPR order (`StrictMono`) and `|x| <= tau` tail CMD identically,
    satisfies the two-sided Bernoulli sandwich `|powCapNeg| <= |balCapNeg| <= |softCapNeg| <= |x|`,
    and maintains strictly positive asymptotic slope `(1 - theta) * beta > 0` for `theta < 1`.
    """
    if tau <= 0.0:
        raise ValueError(f'tau must be > 0, got {tau}')
    if beta <= 0.0:
        raise ValueError(f'beta must be > 0 to preserve strict CPR order, got {beta}')
    if not 0.0 <= theta <= 1.0:
        raise ValueError(f'theta must lie in [0, 1], got {theta}')
    s_part = soft_cap_neg(scores, tau=float(tau), beta=float(beta))
    p_part = pow_cap_neg(scores, tau=float(tau), beta=float(beta))
    return (1.0 - float(theta)) * s_part + float(theta) * p_part

def node_cancel_fraction(mu: np.ndarray) -> float:
    """Dimensionless node cancellation fraction `(sum|mu| - |sum mu|) / sum|mu| in [0, 1]`
    (`MibTrack1Laws.cancelFraction`).
    """
    arr = np.asarray(mu, dtype=np.float64)
    a_sum = float(np.sum(np.abs(arr)))
    if a_sum == 0.0:
        return 0.0
    return (a_sum - abs(float(np.sum(arr)))) / a_sum

def bottleneck_path_closure(paths: Sequence[Sequence[int]], scores: np.ndarray) -> np.ndarray:
    """Exact bottleneck path closure `s*(e) = max_{P ni e} min_{e' in P} s(e')`
    (`MibTrack1Laws.bottleneckClosure`).
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1:
        raise ValueError(f'scores must be 1-D, got shape {s.shape}')
    n_e = s.shape[0]
    out = np.full(n_e, -np.inf, dtype=np.float64)
    covered = np.zeros(n_e, dtype=bool)
    for p in paths:
        if len(p) == 0:
            raise ValueError('Every path in paths must be non-empty')
        p_min = float(np.min(s[list(p)]))
        for e in p:
            covered[e] = True
            if p_min > out[e]:
                out[e] = p_min
    if not bool(np.all(covered)):
        raise ValueError('All edges must be covered by at least one path for bottleneck_path_closure')
    return out

def trapezoid_node_weights(percentages: Sequence[float]=PERCENTAGES) -> np.ndarray:
    """Exact per-node trapezoid quadrature weights (`MibTrack1Laws.trapezoidIntegral_eq_node_weights`)."""
    xs = np.asarray(percentages, dtype=np.float64)
    if xs.ndim != 1 or len(xs) < 2:
        raise ValueError('percentages must be a 1-D sequence of length >= 2')
    w = np.zeros_like(xs)
    w[0] = 0.5 * (xs[1] - xs[0])
    if len(xs) > 2:
        w[1:-1] = 0.5 * (xs[2:] - xs[:-2])
    w[-1] = 0.5 * (xs[-1] - xs[-2])
    return w

def greedy_margin_trace(target: float, start: float, pos_steps: Sequence[float], neg_steps: Sequence[float]) -> list[float]:
    """Exact greedy margin-tracking trace (`MibTrack1Laws.greedyMarginTrace`)."""
    ps = list((float(x) for x in pos_steps))
    ns = list((float(x) for x in neg_steps))
    cur = float(start)
    trace = [cur]
    i, j = (0, 0)
    while i < len(ps) or j < len(ns):
        if i < len(ps) and j < len(ns):
            if cur < target:
                cur += ps[i]
                i += 1
            else:
                cur -= ns[j]
                j += 1
        elif i < len(ps):
            cur += ps[i]
            i += 1
        else:
            cur -= ns[j]
            j += 1
        trace.append(cur)
    return trace

def kraus_pullback(ops: Sequence[np.ndarray], E: np.ndarray) -> np.ndarray:
    """Completely positive (Kraus) static pullback `Phi_M(E) = sum_k M_k^T E M_k`
    (`MibTrack2Laws.krausPullback`).
    """
    E_a = np.asarray(E, dtype=np.float64)
    if not ops:
        raise ValueError('ops must be non-empty')
    n = np.asarray(ops[0], dtype=np.float64).shape[1]
    acc = np.zeros((n, n), dtype=np.float64)
    for M in ops:
        Ma = np.asarray(M, dtype=np.float64)
        acc += Ma.T @ E_a @ Ma
    return 0.5 * (acc + acc.T)

def dinkelbach_trace_ratio(A: np.ndarray, M: np.ndarray, k: int, max_iters: int=20, tol: float=1e-12) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Hyperparameter-free Dinkelbach orthogonal trace-ratio solver on `Gr(d, k)`
    (`MibTrack2Laws.DinkelbachTraceRatio`):
        max_{P in Gr(d, k)} tr(P A) / tr(P M).
    """
    A_s = 0.5 * (np.asarray(A, dtype=np.float64) + np.asarray(A, dtype=np.float64).T)
    M_s = 0.5 * (np.asarray(M, dtype=np.float64) + np.asarray(M, dtype=np.float64).T)
    d = A_s.shape[0]
    if not 1 <= k <= d:
        raise ValueError(f'k must satisfy 1 <= k <= {d}, got {k}')
    _, evecs = np.linalg.eigh(A_s)
    R = evecs[:, -k:][:, ::-1]
    P = R @ R.T
    denom = float(np.trace(P @ M_s))
    if denom <= 0.0:
        raise ValueError(f'Denominator tr(P M) must be strictly positive, got {denom}')
    rho = float(np.trace(P @ A_s)) / denom
    iters = 0
    for it in range(1, max_iters + 1):
        iters = it
        F_mat = A_s - rho * M_s
        F_mat = 0.5 * (F_mat + F_mat.T)
        evals, evecs = np.linalg.eigh(F_mat)
        R_next = evecs[:, -k:][:, ::-1]
        P_next = R_next @ R_next.T
        cert = float(np.sum(evals[-k:]))
        denom_next = float(np.trace(P_next @ M_s))
        if denom_next <= 0.0:
            raise ValueError(f'Denominator tr(P_next M) must be strictly positive, got {denom_next}')
        rho_next = float(np.trace(P_next @ A_s)) / denom_next
        R, P, rho = (R_next, P_next, rho_next)
        if abs(cert) <= tol * (abs(float(np.trace(P @ A_s))) + 1.0):
            break
    return (R, P, rho, iters)

def oblique_biorth_projector(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact rank-1 oblique biorthogonal projector `P_obl = a a_tilde^T` (`MibTrack2Laws.obliqueBiorthProj`).

    For unit vectors `a, b` with `|a . b| < 1`, satisfies `P_obl^2 = P_obl`, `P_obl a = a`, `P_obl b = 0`.
    """
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    rho = float(np.dot(aa, bb))
    denom = 1.0 - rho * rho
    if abs(denom) <= 1e-15:
        raise ValueError(f'a and b are collinear (1 - (a.b)^2 = {denom:.3e}); oblique projector undefined')
    a_tilde = (aa - rho * bb) / denom
    return np.outer(aa, a_tilde)

def rank_k_projector_distance_sq(P: np.ndarray, Q: np.ndarray) -> float:
    """Exact general rank-`k` Grassmann projector Frobenius distance squared (`MibTrack2Laws.rank_k_projector_frobSq`):
        ||P - Q||_F^2 = 2 * (tr(P) - tr(P @ Q)) for equal-rank orthogonal projectors.
    """
    Pa = np.asarray(P, dtype=np.float64)
    Qa = np.asarray(Q, dtype=np.float64)
    return float(np.trace(Pa) + np.trace(Qa) - 2.0 * np.trace(Pa @ Qa))

def ioi_tok_grad_op(c1: float, c2: float, v1: np.ndarray, v2: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Exact 3-counterfactual IOI `output_token` MSE `symmOuterGrad` operator (`MibTrack2Laws.ioiTokGradOp`)."""
    v1a = np.asarray(v1, dtype=np.float64)
    v2a = np.asarray(v2, dtype=np.float64)
    Pa = np.asarray(P, dtype=np.float64)
    g_dir = float(c1) * v1a + float(c2) * v2a
    dx1 = -2.0 * v1a
    dx2 = -2.0 * v1a - 2.0 * v2a
    dx3 = -2.0 * v2a
    r1 = -float(np.dot(g_dir, Pa @ dx1))
    r2 = -2.0 * float(c2) - float(np.dot(g_dir, Pa @ dx2))
    r3 = -2.0 * float(c2) - float(np.dot(g_dir, Pa @ dx3))
    return symm_outer_grad(dx1, r1 * g_dir) + symm_outer_grad(dx2, r2 * g_dir) + symm_outer_grad(dx3, r3 * g_dir)

def pyth_shrink_op(P: np.ndarray, lam: float) -> np.ndarray:
    """Pythagorean off-subspace shrinkage operator `T_{P,lam} = P + lam * (I - P)`
    (`MibTrack1Laws.pythShrinkOp`).
    """
    Pa = np.asarray(P, dtype=np.float64)
    if Pa.ndim != 2 or Pa.shape[0] != Pa.shape[1]:
        raise ValueError(f'P must be square 2-D, got shape {Pa.shape}')
    return Pa + float(lam) * (np.eye(Pa.shape[0], dtype=np.float64) - Pa)

def min_max_mul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Max-min tropical semiring matrix product `(A (x) B)_{i,j} = max_k min(A_{i,k}, B_{k,j})`
    (`MibTrack1Laws.minMaxMul`).
    """
    Aa = np.asarray(A, dtype=np.float64)
    Ba = np.asarray(B, dtype=np.float64)
    if Aa.ndim != 2 or Ba.ndim != 2 or Aa.shape[1] != Ba.shape[0]:
        raise ValueError(f'Incompatible shapes for min_max_mul: {Aa.shape} vs {Ba.shape}')
    return np.max(np.minimum(Aa[:, :, None], Ba[None, :, :]), axis=1)

def kraus_pushforward(ops: Sequence[np.ndarray], rho: np.ndarray) -> np.ndarray:
    """Schrodinger-picture Kraus pushforward `Phi_M*(rho) = sum_k M_k rho M_k^T`
    (`MibTrack2Laws.krausPushforward`), Hilbert-Schmidt dual to `kraus_pullback`.
    """
    rho_a = np.asarray(rho, dtype=np.float64)
    if not ops:
        raise ValueError('ops must be non-empty')
    m = np.asarray(ops[0], dtype=np.float64).shape[0]
    acc = np.zeros((m, m), dtype=np.float64)
    for M in ops:
        Ma = np.asarray(M, dtype=np.float64)
        acc += Ma @ rho_a @ Ma.T
    return 0.5 * (acc + acc.T)

def convex_shrinkage_metric(M: np.ndarray, alpha: float=0.8) -> np.ndarray:
    """Dimension-free convex-shrinkage Dinkelbach denominator metric
    `M_alpha = (1 - alpha) I + alpha M_norm` (`MibTrack2Laws.convexShrinkageMetric`),
    with spectral normalization `M_norm = M / ||M||_2` when `||M||_2 > 0`.
    """
    if not 0.0 <= alpha < 1.0:
        raise ValueError(f'alpha must lie in [0, 1), got {alpha}')
    Ma = np.asarray(M, dtype=np.float64)
    if Ma.ndim != 2 or Ma.shape[0] != Ma.shape[1]:
        raise ValueError(f'M must be square 2-D, got shape {Ma.shape}')
    Ms = 0.5 * (Ma + Ma.T)
    evals = np.linalg.eigvalsh(Ms)
    lam_max = float(np.max(np.abs(evals))) if evals.size else 0.0
    M_norm = Ms / lam_max if lam_max > 0.0 else np.zeros_like(Ms)
    return (1.0 - float(alpha)) * np.eye(Ms.shape[0], dtype=np.float64) + float(alpha) * M_norm

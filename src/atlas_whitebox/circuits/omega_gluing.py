"""circuits/omega_gluing.py -- THE omega(L) GLUING READER + T1.4 PER-HEAD ATTRIBUTION (s61;
TRANSITION_INVENTORY_S59 SS7.20/SS7.28; freeze DRAFT_PREREG_OMEGA_GLUING_S61.md).

THE OBJECT. For contexts x with from-weights delivery maps A_x : V -> W and measured local effects
L_x in W, stack AA : eta |-> (A_x eta)_x. The gluing obstruction is omega(L) = [L] in coker(AA) --
computed as the residual of the stacked L after orthogonal projection onto im(AA) (SVD least squares,
rcond pinned by the freeze). omega = 0: ONE global comparison eta explains every local effect through
state-dependent realization. omega != 0: no single comparison glues at the declared grain. The
construction is consumed BY CITATION from the Codex scratchpad note
FUTURE_BLINDNESS_GALOIS_AND_FIBER_SATURATION.md SS8 (scratchpad math, NO authority; the route steps
adopted as binding constraints per inventory SS7.20: A_x from weights -- never fitted from the outcome
table; L_x at the same attribution grain; typed singular strata retained).

T1.4 (the per-head attribution lift). `per_head_fan` is the copyhead extraction convention LIFTED
(napkin 5: transcribed from experiments/304-text-carrier/derive_copyhead_304.py::_fan_heads, extended
with the full component split): the exact fan components of a pairwise margin (FM.17-22, residual -> 0
ASSERTED per read), split into the ("h", L, h) head grain and the non-head remainder (("mlp", L),
("ab", L), "ln_f_bias") -- the non-head share is the COVERAGE field: a head-grain gluing verdict is
blind to non-head-carried delivery BY CONSTRUCTION (napkin 20b MONITOR clause applied to this reader),
so the head share reports on every context and the freeze's out-of-observable adversary certifies the
field fires rather than the reader silently gluing.

THE DELIVERY MODEL (the freeze's SS0 formula; a DECLARED aggregation -- the page's hypothesis, marked).
For item i with retracted-span positions S_i, query position q_i, content token c_i, margin contrast
d_i = U[target] - U[foil]:

    a_i[(L,h)] = sum_{p in S_i} pat_{L,h}[q_i, p]
                 * ((gamma_f (.) center(OV_{L,h}(LN1_L(wte[c_i] + wpe[p])))) / sigma_i) . d_i

-- the head's realized attention onto the span times its OV-path readout of the span token's
EMBEDDING-grade content onto the margin contrast through the final norm at the context's gauge.
Deliberately hop-0 (no contextual enrichment of the span): A is NOT tautologically proportional to
the measured fan. Weight arithmetic + the realized pattern from the SAME recon pass; nothing is
fitted from outcomes. Centering mirrors readers.fan_through_norm's final-LN convention.

Everything below `per_head_fan`/`delivery_coefficients` is PURE-ARRAY: no model, no backend, no
forward anywhere on those paths (gate cell 6 proves it by poison, napkin 20c).
"""
from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
FAN_IDENTITY_BAR = 1e-09
UNINFORMATIVE_REL_FLOOR = 1e-10
RCOND = 1e-12

def per_head_fan(model, ids: Sequence[int], read_pos: int, target_id: int, foil_id: int, backend: Any=None, identity_bar: float=FAN_IDENTITY_BAR) -> Dict[str, Any]:
    """The exact fan components of the pairwise margin (target - foil) at `read_pos`, split into the
    head grain and the non-head remainder. The fan identity (FM.17-22) is ASSERTED: a residual above
    `identity_bar` is a typed raise, never a silent number. Returns {heads {(L,h): float},
    nonhead {key: float}, margin, residual, head_share} -- head_share is the COVERAGE field
    (None when nothing is delivered at all: a typed nothing, not a 0/0)."""
    from ..readers import from_weights_fan
    con, ld, res = from_weights_fan(model, list(ids), int(read_pos), int(target_id), int(foil_id), backend=backend)
    if not abs(res) <= identity_bar:
        raise ValueError(f'FAN_IDENTITY_VIOLATION: |residual|={abs(res):.3e} > bar {identity_bar:.1e}')
    heads: Dict[Tuple[int, int], float] = {}
    nonhead: Dict[str, float] = {}
    for k, v in con.items():
        if isinstance(k, tuple) and k[0] == 'h':
            heads[int(k[1]), int(k[2])] = float(v)
        else:
            nonhead[str(k)] = float(v)
    tot_h = sum((abs(v) for v in heads.values()))
    tot_n = sum((abs(v) for v in nonhead.values()))
    share = tot_h / (tot_h + tot_n) if tot_h + tot_n > 0.0 else None
    return {'heads': heads, 'nonhead': nonhead, 'margin': float(ld), 'residual': float(abs(res)), 'head_share': share}

def attn_span_mass(inn, span_positions: Sequence[int], read_pos: int, n_layer: int, n_head: int) -> Dict[Tuple[int, int], float]:
    """The copyhead attention-mass convention, lifted: per (L,h), the read_pos row's attention mass
    onto the span positions. `inn` = recon internals; `pat` is a dict {head: [T,T]} (napkin 14)."""
    span = [int(p) for p in span_positions]
    mass: Dict[Tuple[int, int], float] = {}
    for L in range(n_layer):
        pat = inn[L]['pat']
        keys = pat.keys() if isinstance(pat, dict) else range(n_head)
        for h in keys:
            row = np.asarray(pat[h], np.float64)[read_pos]
            mass[L, int(h)] = float(row[span].sum()) if span else 0.0
    return mass

def delivery_coefficients(model, span_positions: Sequence[int], content_id: int, target_id: int, foil_id: int, sigma: float, inn, read_pos: int) -> Dict[Tuple[int, int], float]:
    """The frozen delivery model (module docstring): per head, the embedding-grade content route
    weighted by the realized pattern. GPT2-family HF layout (both substrates are GPT2LMHeadModel in
    fp64); Conv1D convention: out = x @ W + b, c_attn columns [Q|K|V]. Biases are excluded and the
    final-LN centering mirrors fan_through_norm, per the freeze's literal formula. `sigma` and `inn`
    come from the caller's recon pass (from-weights recomputation, NOT an outcome fit)."""
    tf = model.transformer
    wte = tf.wte.weight.detach().cpu().double().numpy()
    wpe = tf.wpe.weight.detach().cpu().double().numpy()
    U = model.lm_head.weight.detach().cpu().double().numpy()
    gamma_f = tf.ln_f.weight.detach().cpu().double().numpy()
    d = U[int(target_id)] - U[int(foil_id)]
    n_layer = int(model.config.n_layer)
    n_head = int(model.config.n_head)
    E = int(model.config.n_embd)
    dh = E // n_head
    eps = float(model.config.layer_norm_epsilon)
    out: Dict[Tuple[int, int], float] = {}
    for L in range(n_layer):
        blk = tf.h[L]
        g1 = blk.ln_1.weight.detach().cpu().double().numpy()
        b1 = blk.ln_1.bias.detach().cpu().double().numpy()
        Wattn = blk.attn.c_attn.weight.detach().cpu().double().numpy()
        Wproj = blk.attn.c_proj.weight.detach().cpu().double().numpy()
        pat = inn[L]['pat']
        for h in range(n_head):
            Wv = Wattn[:, 2 * E + h * dh:2 * E + (h + 1) * dh]
            Wo = Wproj[h * dh:(h + 1) * dh, :]
            row = np.asarray(pat[h], np.float64)[read_pos]
            a = 0.0
            for p in span_positions:
                e = wte[int(content_id)] + wpe[int(p)]
                xn = (e - e.mean()) / np.sqrt(e.var() + eps) * g1 + b1
                o = xn @ Wv @ Wo
                oc = o - o.mean()
                a += float(row[int(p)]) * float(gamma_f * oc / sigma @ d)
            out[L, h] = a
    return out

def omega_gluing(A_blocks: Sequence[np.ndarray], L_blocks: Sequence[np.ndarray], *, rcond: float=RCOND, uninformative_rel_floor: float=UNINFORMATIVE_REL_FLOOR, glue_bar: Optional[float]=None) -> Dict[str, Any]:
    """The stacked gluing solve. `A_blocks[i]`: (m_i,) or (m_i, k) delivery map for context i;
    `L_blocks[i]`: (m_i,) measured effect. Blocks with ||A||_F at/below the relative floor are typed
    UNINFORMATIVE_STRATUM -- excluded from the solve, COUNTED, and reported WITH their L_norm (an
    excluded block carrying visible effect is the caller's anomaly to flag; the [305] byte-0 members
    carry L = 0 there by construction). All blocks zero -> typed VOID; NO epsilon denominator
    manufactures a number. `glue_bar=None` returns cell 'READ' (numbers only; bars are page-owned);
    a caller-supplied bar labels GLUES/OBSTRUCTED on omega_rel."""
    if len(A_blocks) == 0 or len(A_blocks) != len(L_blocks):
        raise ValueError('SHAPE: A_blocks and L_blocks must be equal, nonzero length')
    A2: List[np.ndarray] = []
    L2: List[np.ndarray] = []
    norms: List[float] = []
    for i, (A, Lv) in enumerate(zip(A_blocks, L_blocks)):
        A = np.asarray(A, np.float64)
        Lv = np.asarray(Lv, np.float64)
        if A.ndim == 1:
            A = A[:, None]
        if A.ndim != 2 or Lv.ndim != 1 or A.shape[0] != Lv.shape[0]:
            raise ValueError(f'SHAPE: block {i}: A {A.shape} vs L {Lv.shape}')
        if not (np.isfinite(A).all() and np.isfinite(Lv).all()):
            raise ValueError(f'NONFINITE: block {i} carries a non-finite entry')
        A2.append(A)
        L2.append(Lv)
        norms.append(float(np.linalg.norm(A)))
    kdims = {a.shape[1] for a in A2}
    if len(kdims) != 1:
        raise ValueError(f'SHAPE: mixed eta dimensions across blocks: {sorted(kdims)}')
    nmax = max(norms)
    informative = [i for i, n in enumerate(norms) if nmax > 0.0 and n > uninformative_rel_floor * nmax]
    inf_set = set(informative)
    strata = [{'index': i, 'stratum': 'INFORMATIVE' if i in inf_set else 'UNINFORMATIVE_STRATUM', 'A_norm': norms[i], 'L_norm': float(np.linalg.norm(L2[i]))} for i in range(len(A2))]
    if not informative:
        return {'cell': 'VOID', 'void_reason': 'NO_INFORMATIVE_STRATA (every delivery block at/below the floor)', 'omega_rel': None, 'omega_norm': None, 'L_norm': None, 'eta_hat': None, 'residual_blocks': None, 'strata': strata, 'n_informative': 0, 'rank': None, 'singular_values': None, 'rcond': rcond, 'glue_bar': glue_bar}
    A = np.vstack([A2[i] for i in informative])
    Lv = np.concatenate([L2[i] for i in informative])
    eta, _res, rank, sv = np.linalg.lstsq(A, Lv, rcond=rcond)
    resid = Lv - A @ eta
    onorm = float(np.linalg.norm(resid))
    lnorm = float(np.linalg.norm(Lv))
    orel = onorm / lnorm if lnorm > 0.0 else 0.0
    cell = 'READ' if glue_bar is None else 'GLUES' if orel <= glue_bar else 'OBSTRUCTED'
    residual_blocks: Dict[int, float] = {}
    off = 0
    for i in informative:
        m = L2[i].shape[0]
        residual_blocks[i] = float(np.linalg.norm(resid[off:off + m]))
        off += m
    return {'cell': cell, 'void_reason': None, 'omega_rel': orel, 'omega_norm': onorm, 'L_norm': lnorm, 'eta_hat': [float(x) for x in np.atleast_1d(eta)], 'residual_blocks': residual_blocks, 'strata': strata, 'n_informative': len(informative), 'rank': int(rank), 'singular_values': [float(s) for s in np.atleast_1d(sv)], 'rcond': rcond, 'glue_bar': glue_bar}

def omega_label_permutation(labels: Sequence[Any], statistic_fn: Callable[[np.ndarray], float], n_perm: int, seed: int) -> Dict[str, Any]:
    """The exact label-permutation null (freeze SS4 C-2). `statistic_fn(label_vector) -> float` on
    any labeling (pass a one-sided/absolute statistic deliberately); the null = the same statistic
    over `n_perm` seeded permutations. p is the standard exact form (1 + #{null >= obs})/(n_perm + 1).
    The null's width ships with the result so a degenerate null is visible (napkin 20b)."""
    labels = np.asarray(labels)
    obs = float(statistic_fn(labels))
    rng = np.random.default_rng(int(seed))
    null = np.empty(int(n_perm), np.float64)
    for j in range(int(n_perm)):
        null[j] = float(statistic_fn(rng.permutation(labels)))
    p = (1.0 + float((null >= obs).sum())) / (float(n_perm) + 1.0)
    return {'observed': obs, 'p': p, 'n_perm': int(n_perm), 'seed': int(seed), 'null_p5': float(np.percentile(null, 5)), 'null_p50': float(np.percentile(null, 50)), 'null_p95': float(np.percentile(null, 95)), 'null_width': float(np.percentile(null, 95) - np.percentile(null, 5))}

"""graph/attribution.py — the EXACT ATTRIBUTION GRAPH (FRONTIER_PLAN §H / field-parity M4).

The signed final-logit fan (`readers.single_logit_fan`) attributes ONE output — the logit — to every component write,
exact + conserving through the final LayerNorm. This drawer lifts that identity OFF the final logit and onto every
INTERMEDIATE pre-activation node, so the whole computation becomes one signed graph: nodes = writes (token embeddings /
per-head OV writes / per-neuron MLP writes) + the final logit; each node's incoming edges = the exact signed
contributions of its upstream writes, conserving to the node's own pre-activation.

THE ONE RULE OF EVIDENCE (docs/ATLAS_TOOLS.md). This is a *read*, not an intervention. The from-weights forward
(`backend.recon`) computes, at the operating point, the attention PATTERNS and the MLP activation GATES. Fixing those
at exactly the values the actual forward produced is NOT a hook and NOT a clamp — it is a restatement of what the
forward did. With the pattern + gate fixed, every remaining map (residual → LN-read → value/pre-activation) is LINEAR,
so the incoming contributions are exact and CONSERVE (sum to the pre-activation). The residual→0 is the verification:
a non-zero per-node residual is an unnamed upstream write, not a fit error.

The kernel is the SAME norm-aware signed fan as the final-logit read (`backends.fan_through_norm`), generalized: a
write w's contribution to a target that READS the residual through a norm `N` (gamma, sigma at the operating point)
and a linear readout `M` is  ((center(w)·gamma)/sigma) @ M. For the final logit N=ln_f, M=U[token]; for an MLP
pre-activation N=ln_2, M=c_fc[:,j]; for a head OV write N=ln_1 summed over source positions weighted by the fixed
pattern, M=W_v(head)·W_O(head). `fan_to` with a ("logit", pos, token) target REDUCES to `single_logit_fan` exactly.

Backend surface used (the §2 contract): recon / final_norm / unembed / mlp_pre / mlp_in_proj / mlp_neuron_writes /
attn_norm / attn_value_path / head_out_proj. gpt2 is the reference; neox is GATED (`_check_graph`). The internals the
reader indexes are the BACKEND-AGNOSTIC keys every recon exposes — `act` / `pre` / `mlp_in` / `resid_in` / `pat` — so
no gpt2-only key (`ln2_in`) is read: `mlp_in` is the residual the MLP norm reads (post-attention for a SERIAL block,
block-input for a PARALLEL one), and the MLP-neuron upstream threshold is derived from `mlp_in` vs `resid_in` (serial
→ layer's own attention is upstream; parallel → it is not). gpt2/llama stay bit-identical. llama neuron-pre targets
are deferred: SwiGLU is a bilinear gate with no single linear pre-activation (its recon stores no `pre`); its head /
logit targets are already backend-ready but ungated.
"""
import numpy as np
from ..backends import norm_sigma

def _default_backend():
    from ..backends.gpt2 import GPT2
    return GPT2

def _coverage_fn():
    from ..characterize.locate import _coverage
    return _coverage

def _n_layers(model):
    c = model.config
    return int(getattr(c, 'n_layer', None) or getattr(c, 'num_hidden_layers'))

def _n_heads(model):
    c = model.config
    return int(getattr(c, 'n_head', None) or getattr(c, 'num_attention_heads'))

def _order(key):
    """The position of a write in the residual-accumulation order: embed (−1) < block-i attention writes (i.0:
    ("h",i,·)/("ab",i)) < block-i MLP writes (i.5: ("mlp",i) and its decomposition ("neuron",i,j)/("mlp_bias",i)).
    A target reading at norm-N sees exactly the writes with `_order < threshold_N` (the upstream set)."""
    if key == 'embed':
        return -1.0
    k0 = key[0]
    if k0 in ('h', 'ab'):
        return float(key[1])
    if k0 in ('mlp', 'neuron', 'mlp_bias'):
        return float(key[1]) + 0.5
    return 1e+18

def _iter_sources(writes, internals, model, backend, threshold, roll_up):
    """Yield (src_key, get_vec) for every upstream write (`_order < threshold`). get_vec(pos) → the [d] write at
    position `pos`. roll_up in {None,"neuron"} DECOMPOSES an upstream MLP write into its per-neuron writes
    (act_j · c_proj_row_j) + the c_proj bias (a constant write) — exact (they sum to ("mlp",i)); any other roll_up
    keeps the MLP write aggregated."""
    decompose = roll_up in (None, 'neuron')
    for key, w in writes.items():
        if _order(key) >= threshold:
            continue
        if isinstance(key, tuple) and key[0] == 'mlp' and decompose:
            i = key[1]
            act = np.asarray(internals[i]['act'], np.float64)
            rows, bias = backend.mlp_neuron_writes(model, i)
            rows = np.asarray(rows, np.float64)
            for j in range(rows.shape[0]):
                yield (('neuron', i, j), lambda pos, j=j, act=act, rows=rows: act[pos, j] * rows[j])
            if bias is not None:
                b = np.asarray(bias, np.float64)
                yield (('mlp_bias', i), lambda pos, b=b: b)
        else:
            wa = np.asarray(w, np.float64)
            yield (key, lambda pos, wa=wa: wa[pos])

def _fan_value(get_vec, taps, gamma, center, M):
    """The signed-fan kernel generalized: a write's contribution to the target's pre-activation, summed over the
    target's `taps` (each a (source_pos, pattern_weight, operating-point sigma)). center(write)·gamma/sigma @ M —
    the same math as `fan_through_norm`, with M a [d, out] linear readout (out=1 for a scalar target)."""
    out = 0.0
    for pos, weight, sigma in taps:
        wv = np.asarray(get_vec(pos), np.float64)
        wc = wv - wv.mean() if center else wv
        out = out + weight * (wc * (gamma / sigma) @ M)
    return np.atleast_1d(out)

def _target_spec(model, ids, target_node, backend, ro):
    """Resolve a target node to (taps, gamma, center, M, const, value, threshold) — the linear readout of an
    intermediate pre-activation the fan conserves to. Dispatches on target_node[0]:
      ("logit", pos[, token])  — through ln_f onto U[token] (scalar) or all of U.T (the [vocab] logit vector).
      ("pre"/"neuron", L, pos, j) — through ln_2 of layer L onto c_fc[:,j] (the neuron pre-activation, scalar).
      ("head", L, h, pos) — through ln_1 of layer L, summed over source positions weighted by the FIXED pattern,
                            onto W_v(h)·W_O(h) (the head's OV write vector [d]).
    `const` is the target's norm-bias/input-bias offset (β·M + input-bias); `value` is the operating-point target."""
    logits, resid_final, writes, internals = ro
    logits = np.asarray(logits, np.float64)
    resid_final = np.asarray(resid_final, np.float64)
    kind = target_node[0]
    if kind == 'logit':
        pos = target_node[1]
        gamma, beta, center, eps = backend.final_norm(model)
        gamma = np.asarray(gamma, np.float64)
        sigma = norm_sigma(resid_final[pos], center, eps)
        U = np.asarray(backend.unembed(model), np.float64)
        if len(target_node) >= 3:
            tok = target_node[2]
            M = U[tok][:, None]
            value = np.array([logits[pos, tok]], np.float64)
            const = np.array([float(beta @ U[tok])], np.float64) if beta is not None else np.array([0.0])
        else:
            M = U.T
            value = logits[pos].copy()
            const = U @ np.asarray(beta, np.float64) if beta is not None else np.zeros(U.shape[0])
        return ([(pos, 1.0, sigma)], gamma, center, M, const, value, float('inf'))
    if kind in ('pre', 'neuron'):
        layer, pos, j = (target_node[1], target_node[2], target_node[3])
        g2, b2, center2, eps2, in_bias = backend.mlp_pre(model, layer)
        g2 = np.asarray(g2, np.float64)
        mlp_in_all = np.asarray(internals[layer]['mlp_in'], np.float64)
        sigma = norm_sigma(mlp_in_all[pos], center2, eps2)
        fcW = np.asarray(backend.mlp_in_proj(model, layer), np.float64)
        read = fcW[:, j]
        M = read[:, None]
        value = np.array([float(np.asarray(internals[layer]['pre'], np.float64)[pos, j])], np.float64)
        c = float(np.asarray(b2, np.float64) @ read) if b2 is not None else 0.0
        c += float(np.asarray(in_bias, np.float64)[j]) if in_bias is not None else 0.0
        resid_in_all = np.asarray(internals[layer]['resid_in'], np.float64)
        parallel = mlp_in_all.shape == resid_in_all.shape and np.array_equal(mlp_in_all, resid_in_all)
        threshold = float(layer) if parallel else layer + 0.5
        return ([(pos, 1.0, sigma)], g2, center2, M, np.array([c], np.float64), value, threshold)
    if kind == 'head':
        layer, head, pos = (target_node[1], target_node[2], target_node[3])
        g1, b1, _epsv, Wv, bv = backend.attn_value_path(model, layer)
        g1 = np.asarray(g1, np.float64)
        b1 = np.asarray(b1, np.float64)
        Wv = np.asarray(Wv, np.float64)
        bv = np.asarray(bv, np.float64)
        _g1n, center1, eps1 = backend.attn_norm(model, layer)
        O = np.asarray(backend.head_out_proj(model, layer), np.float64)
        Wv_h = Wv[:, head, :]
        O_h = O[head]
        bv_h = bv[head]
        M = Wv_h @ O_h
        resid_in = np.asarray(internals[layer]['resid_in'], np.float64)
        pat = np.asarray(internals[layer]['pat'][head], np.float64)
        taps = []
        for s in range(resid_in.shape[0]):
            wt = float(pat[pos, s])
            if wt == 0.0:
                continue
            taps.append((s, wt, norm_sigma(resid_in[s], center1, eps1)))
        psum = float(pat[pos].sum())
        const = psum * (b1 @ M + bv_h @ O_h)
        value = np.asarray(writes['h', layer, head], np.float64)[pos].copy()
        return (taps, g1, center1, M, const, value, float(layer))
    raise ValueError(f'unknown target node kind: {target_node!r}')

def fan_to(model, ids, target_node, backend=None, roll_up=None, recon_out=None, eps=0.001):
    """The signed fan generalized to an INTERMEDIATE pre-activation target. `target_node` is one of:
      ("logit", pos[, token])       — the final logit (a token direction, or the whole vocab vector).
      ("pre"/"neuron", L, pos, j)   — an MLP neuron's pre-activation.
      ("head", L, head, pos)        — a head's OV write vector at the query position.
    Reads the operating-point attention patterns + activation gates from the from-weights forward and FIXES them; with
    them fixed the incoming contributions to the target's pre-activation are EXACT and CONSERVE. Ranks the upstream
    write edges by |contribution| and truncates via the EXACT coverage residual (`characterize.locate._coverage`).
    `roll_up` in {None,"neuron"} splits upstream MLP writes per-neuron; else keeps them per MLP layer. Pass
    `recon_out` (a cached `backend.recon(...)`) to fan many nodes from one forward.

    Returns a dict:
      value/const [out]     — the operating-point target value and its bias offset.
      edges                 — ranked (desc |contribution|) list of {src, contribution [out], mag}.
      residual (float)      — max|value − (Σ edges + const)| → 0 (the verification; a nonzero is an unnamed write).
      coverage              — {n_total, k_selected, covered_share, residual_share, total} (the truncation certificate).
      kept/dropped          — the src keys above / below the 1−eps mass line.
      trunc_residual/dropped_mass [out] — value−const−Σkept vs Σdropped (EQUAL by construction — the truncation tie).

    `fan_to(model, ids, ("logit", pos, token), roll_up="mlp")` reproduces `readers.single_logit_fan` exactly (the
    special case that certifies the generalization)."""
    backend = backend or _default_backend()
    ro = recon_out if recon_out is not None else backend.recon(model, ids)
    _logits, _resid, writes, internals = ro
    taps, gamma, center, M, const, value, threshold = _target_spec(model, ids, target_node, backend, ro)
    const = np.atleast_1d(np.asarray(const, np.float64))
    value = np.atleast_1d(np.asarray(value, np.float64))
    items = []
    for key, get_vec in _iter_sources(writes, internals, model, backend, threshold, roll_up):
        contrib = _fan_value(get_vec, taps, gamma, center, M)
        items.append({'src': key, 'contribution': contrib, 'mag': float(np.linalg.norm(contrib))})
    total = np.zeros_like(value)
    for it in items:
        total = total + it['contribution']
    residual = float(np.max(np.abs(value - (total + const))))
    cov = _coverage_fn()(items, 'mag', eps)
    ranked = cov['ranked']
    k = cov['k_selected']
    kept, dropped = (ranked[:k], ranked[k:])
    kept_sum = np.zeros_like(value)
    for it in kept:
        kept_sum = kept_sum + it['contribution']
    dropped_mass = np.zeros_like(value)
    for it in dropped:
        dropped_mass = dropped_mass + it['contribution']
    trunc_residual = value - const - kept_sum
    return {'target': target_node, 'value': value, 'const': const, 'edges': ranked, 'residual': residual, 'coverage': {kk: cov[kk] for kk in ('n_total', 'k_selected', 'covered_share', 'residual_share', 'total')}, 'kept': [it['src'] for it in kept], 'dropped': [it['src'] for it in dropped], 'trunc_residual': trunc_residual, 'dropped_mass': dropped_mass}

def attribution_graph(model, ids, backend=None, roll_up=None, positions=None, eps=0.001, recon_out=None):
    """The EXACT ATTRIBUTION GRAPH: nodes = {token embeddings (sources), per-head OV writes, per-neuron MLP writes,
    the final logit}; each non-source node's incoming edges = `fan_to` over its upstream writes, ranked + truncated by
    |contribution| with the exact coverage residual. roll_up in {None,"neuron"} = per-neuron MLP nodes + per-neuron
    edges; any other roll_up = MLP treated per-layer (no per-neuron target nodes, MLP source edges aggregated). Head
    nodes are enumerated at every query position; `positions` (default all) selects which positions carry a
    per-neuron and a final-logit target node. ONE recon feeds every node (pass `recon_out` to share further).

    Returns {nodes, fans, residuals, edges, meta}:
      nodes      — [{id, kind, is_source}]  (id is a tuple: ("embed",p)/("head",L,h,p)/("neuron",L,p,j)/("logit",p)).
      fans       — {node_id: the full fan_to dict} for every non-source node.
      residuals  — {node_id: per-node conservation residual}  (→ 0 machine-zero is the verification).
      edges      — flat [(target_id, src_key, mag)] for the kept edges (the pruned graph).
      meta       — {max_residual, n_nodes, roll_up, eps}."""
    backend = backend or _default_backend()
    ro = recon_out if recon_out is not None else backend.recon(model, ids)
    _logits, _resid, _writes, internals = ro
    n = len(ids)
    L = _n_layers(model)
    NH = _n_heads(model)
    positions = list(range(n)) if positions is None else list(positions)
    nodes, fans, residuals, edges = ([], {}, {}, [])
    for p in range(n):
        nodes.append({'id': ('embed', p), 'kind': 'embed', 'is_source': True})
    for l in range(L):
        for h in range(NH):
            for p in range(n):
                nid = ('head', l, h, p)
                f = fan_to(model, ids, nid, backend=backend, roll_up=roll_up, recon_out=ro, eps=eps)
                nodes.append({'id': nid, 'kind': 'head', 'is_source': False})
                fans[nid] = f
                residuals[nid] = f['residual']
                for it in f['edges'][:f['coverage']['k_selected']]:
                    edges.append((nid, it['src'], it['mag']))
    if roll_up in (None, 'neuron'):
        for l in range(L):
            n_inner = np.asarray(internals[l]['pre'], np.float64).shape[1]
            for p in positions:
                for j in range(n_inner):
                    nid = ('neuron', l, p, j)
                    f = fan_to(model, ids, nid, backend=backend, roll_up=roll_up, recon_out=ro, eps=eps)
                    nodes.append({'id': nid, 'kind': 'neuron', 'is_source': False})
                    fans[nid] = f
                    residuals[nid] = f['residual']
                    for it in f['edges'][:f['coverage']['k_selected']]:
                        edges.append((nid, it['src'], it['mag']))
    for p in positions:
        nid = ('logit', p)
        f = fan_to(model, ids, nid, backend=backend, roll_up=roll_up, recon_out=ro, eps=eps)
        nodes.append({'id': nid, 'kind': 'logit', 'is_source': False})
        fans[nid] = f
        residuals[nid] = f['residual']
        for it in f['edges'][:f['coverage']['k_selected']]:
            edges.append((nid, it['src'], it['mag']))
    max_res = max(residuals.values()) if residuals else 0.0
    return {'nodes': nodes, 'fans': fans, 'residuals': residuals, 'edges': edges, 'meta': {'max_residual': float(max_res), 'n_nodes': len(nodes), 'roll_up': roll_up, 'eps': eps}}

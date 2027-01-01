"""typed_transport.bridge — the [159] B_s machinery (covered-rank rule + spectrum + consumer pullback).

Lifted VERBATIM in numerics from experiments/159-bridge-rank/bridge_rank.py (load_store's covered-rank
rule, component_directions' component-equitable normalization, run_cell's SVD/b_eps/kappa/coupling block,
run_state_prep's c_s consumer pullback). Code ORGANIZATION is adapted (pure-array core split from the
model-side routes); the MATH is untouched, so the banked cells reproduce bit-for-bit (gate cell g).

The B_s object: for a decision state s, the certified bridge operator B_s : (component write directions) →
(store-tap preactivation space). Its left-singular geometry (U, sv), covered rank b_eps, consumption
alignment κ_s, and per-component coupling are what the typed readers stand on.

PURE-ARRAY CORE (model-free, gated offline): b_covered / bridge_spectrum / kappa_alignment /
component_coupling / equitable_normalize.

MODEL-SIDE ROUTES (need the backend + a real forward; the heavy B materialization + margin pullback,
already certified by gates.py --chain-check on backends.gpt2_torch): component_equitable_directions /
entry_of / consumer_pullback / materialize_bridge. Imported lazily so the offline gate stays light.
"""
from __future__ import annotations
import numpy as np
EPS_COVER = 0.1
MASS_BAR = 1e-12
CERT_BAR = 1e-09

def b_covered(sv, eps_cover=EPS_COVER, cap=None):
    """The [159] COVERED-RANK rule (VERBATIM): the smallest b whose top-b singular energy covers
    (1−eps_cover) of the total Σsv². `cap` optionally caps it (the [170] cap=24). Structural range
    [1, len(sv)] (∩ [1, cap]) — a real b, never a void class."""
    sv = np.asarray(sv, np.float64)
    csum = np.cumsum(sv * sv)
    b = int(np.searchsorted(csum, (1.0 - eps_cover) * float(csum[-1]), side='left')) + 1
    b = min(b, len(sv))
    if cap is not None:
        b = min(b, int(cap))
    return int(b)

def equitable_normalize(D_raw, mass_bar=MASS_BAR):
    """The component-equitable normalization (VERBATIM component_directions): scale a direction block
    (n_dirs, d) so its TOTAL Frobenius mass is exactly 1, and ASSERT |mass−1| ≤ mass_bar (machine-zero
    reading of 'each component carries unit input mass'). Raises on a zero block."""
    D_raw = np.asarray(D_raw, np.float64)
    fro = float(np.sqrt(np.sum(D_raw * D_raw)))
    if fro <= 0.0:
        raise ValueError('equitable_normalize: zero direction block')
    D = D_raw / fro
    mass = float(np.sum(D * D))
    if abs(mass - 1.0) > mass_bar:
        raise ValueError(f'component-equitable normalization violated: block Frobenius mass {mass!r} (|mass-1| > {mass_bar})')
    return (D, mass)

def kappa_alignment(B, c_s, sigma1=None):
    """The [159]-P2 consumption alignment κ_s = ‖B_sᵀ c_s‖ / (σ1 · ‖c_s‖) (VERBATIM). σ1 = top singular
    value of B (computed if not given). Structural range [0, 1]; raises if outside [0, 1+1e-12]."""
    B = np.asarray(B, np.float64)
    c_s = np.asarray(c_s, np.float64)
    if sigma1 is None:
        sigma1 = float(np.linalg.svd(B, compute_uv=False)[0])
    Bt_c = B.T @ c_s
    c_norm = float(np.linalg.norm(c_s))
    kappa = float(np.linalg.norm(Bt_c) / (sigma1 * c_norm)) if sigma1 > 0 and c_norm > 0 else 0.0
    if not 0.0 <= kappa <= 1.0 + 1e-12:
        raise ValueError(f'kappa {kappa!r} outside the structural [0, 1]')
    return kappa

def component_coupling(B_block, Ub):
    """The [159]-P3 per-component coupling into the top-b LEFT singular subspace (VERBATIM):
    Σ‖Ubᵀ C‖² / Σ‖C‖² for a component's column block C = B[:, lo:hi]. Range [0, 1]."""
    C = np.asarray(B_block, np.float64)
    Ub = np.asarray(Ub, np.float64)
    den = float(np.sum(C * C))
    return float(np.sum((Ub.T @ C) ** 2) / den) if den > 0 else 0.0

def bridge_spectrum(B, c_s=None, *, eps_cover=EPS_COVER, cap=None, want_vectors=True):
    """The run_cell SVD/b_eps/kappa block (VERBATIM numerics) on a materialized bridge matrix B
    (n_taps, n_cols): the exact dense SVD, fro² = the exact column-sum, the covered rank b_eps, σ1, and
    (if c_s given) κ_s. Returns a dict; U/sv/Vt included iff want_vectors."""
    B = np.asarray(B, np.float64)
    n_taps, n_cols = B.shape
    fro2_colsum = float(sum((float(B[:, j] @ B[:, j]) for j in range(n_cols))))
    U, S, Vt = np.linalg.svd(B, full_matrices=False)
    csum = np.cumsum(S * S)
    thr = (1.0 - eps_cover) * fro2_colsum
    i = int(np.searchsorted(csum, thr, side='left'))
    b_eps = min(i + 1, len(S))
    if cap is not None:
        b_eps = min(b_eps, int(cap))
    threshold_reached = bool(i < len(S))
    sigma1 = float(S[0])
    out = dict(n_taps=int(n_taps), n_cols=int(n_cols), b_eps=int(b_eps), reachable_range=[1, int(min(n_cols, n_taps))], threshold_reached=threshold_reached, sigma1=sigma1, fro2_colsum=fro2_colsum, fro2_sv_sum=float(csum[-1]))
    if c_s is not None:
        c_s = np.asarray(c_s, np.float64)
        Bt_c = B.T @ c_s
        out['kappa'] = kappa_alignment(B, c_s, sigma1)
        out['c_s_norm'] = float(np.linalg.norm(c_s))
        out['Bt_c_norm'] = float(np.linalg.norm(Bt_c))
    if want_vectors:
        out['U_topb'] = np.ascontiguousarray(U[:, :b_eps])
        out['Vt_topb'] = np.ascontiguousarray(Vt[:b_eps])
        out['sv'] = S
        out['U_full'] = U
    return out

def entry_of(comp):
    """PREREG-1 entry points (VERBATIM): a neuron at layer L writes post-MLP → block-(L+1) input; a head
    at layer L writes post-attn MID-BLOCK → the post-attn point of block L. `comp` = (kind, L, idx)."""
    kind, L, _j = comp
    return (L + 1, 'block_in') if kind == 'neuron' else (L, 'post_attn')

def component_equitable_directions(model, comp, charts, *, backend, mass_bar=MASS_BAR):
    """The write-direction columns under the component-equitable normalization (VERBATIM
    component_directions). Neuron: the unit c_proj write row. Head: the OV image chart's top-b basis rows
    sv-weighted, renormalized. Returns (D (n_dirs, d), rec). Model-side; `charts` from readers.head_ov_subspace.
    """
    kind, L, j = comp
    if kind == 'neuron':
        W, _bias = backend.mlp_neuron_writes(model, L)
        w = np.asarray(W[j], np.float64)
        D, mass = equitable_normalize(w.reshape(1, -1), mass_bar)
        rec = {'kind': kind, 'layer': int(L), 'index': int(j), 'n_dirs': 1, 'raw_write_norm': float(np.linalg.norm(w)), 'frobenius_mass': mass}
    else:
        ch = charts[L, j]
        b = int(ch['b'])
        sv = np.asarray(ch['sv'][:b], np.float64)
        wts = sv / float(np.linalg.norm(sv))
        D_raw = np.asarray(ch['basis'][:b], np.float64) * wts[:, None]
        D, mass = equitable_normalize(D_raw, mass_bar)
        rec = {'kind': kind, 'layer': int(L), 'index': int(j), 'n_dirs': b, 'ov_b': b, 'ov_sv_top': [float(s) for s in sv], 'sv_weights': [float(x) for x in wts], 'ov_off_chart_resid': float(ch['off_chart_resid']), 'frobenius_mass': mass}
    return (D, rec)

def consumer_pullback(model, ids, pos, taps_grouped, pair, *, backend, recon_out, layer_from=None, cert_bar=CERT_BAR):
    """The store-coordinate consumer covector c_s = ∂(margin)/∂(tap preacts), the [159] run_state_prep
    route (VERBATIM). Wraps backends.gpt2_torch.margin_pullback with the MANDATORY margin certificate
    (raises if cert_margin_abs > cert_bar). Returns dict(c_s, cert_margin_abs, grad_input, grad_bypass).
    `pair` = (top, runner) token ids for the break margin."""
    from atlas_whitebox.backends import gpt2_torch as gt
    if layer_from is None:
        layer_from = min((l for l, _idxs in taps_grouped))
    mp = gt.margin_pullback(model, ids, pos, layer_from=layer_from, taps=taps_grouped, pair=pair, recon_out=recon_out, backend=backend)
    cert = float(mp['cert_margin_abs'])
    if not cert <= cert_bar:
        raise ValueError(f'consumer_pullback: margin certificate {cert:.3e} > {cert_bar} (mandatory)')
    return dict(c_s=np.asarray(mp['c_s'], np.float64), cert_margin_abs=cert, grad_input=np.asarray(mp['grad_input'], np.float64), grad_bypass=np.asarray(mp['grad_bypass'], np.float64))

def materialize_bridge(model, ids, pos, members, taps_grouped, charts, *, backend, eps_cover=EPS_COVER, cap=None, cert_bar=CERT_BAR):
    """Orchestrate the [159] run_cell B materialization (VERBATIM): per component build its
    component-equitable directions, push each through its entry group's CERTIFIED bridge_linop
    (preact certificate mandatory), assemble B (n_taps, n_cols), then bridge_spectrum + per-component
    coupling. Model-side (needs the backend + a recon); the LinOp certificates are the [159]/chain-check
    contract. Returns dict(B, components, **bridge_spectrum, couplings)."""
    from atlas_whitebox.backends import gpt2_torch as gt
    ro = backend.recon(model, ids) if backend is not None else None
    comps, dirs = ([], [])
    for comp in members:
        D, rec = component_equitable_directions(model, comp, charts, backend=backend)
        e_layer, e_mode = entry_of(comp)
        rec['entry_layer'], rec['insert'] = (int(e_layer), e_mode)
        comps.append(rec)
        dirs.append(D)
    n_cols = int(sum((D.shape[0] for D in dirs)))
    n_taps = int(sum((len(idxs) for _l, idxs in taps_grouped)))
    B = np.zeros((n_taps, n_cols), np.float64)
    cache, cert_worst, col = ({}, 0.0, 0)
    for rec, D in zip(comps, dirs):
        key = (rec['entry_layer'], rec['insert'])
        if key not in cache:
            bl = gt.bridge_linop(model, ids, pos, layer_from=key[0], taps=taps_grouped, recon_out=ro, backend=backend, insert=key[1], name=f'B[{key[1]}@{key[0]}]')
            cache[key] = bl
            cert_worst = max(cert_worst, float(bl['cert_preact_maxabs']))
        bl = cache[key]
        rec['col_lo'], rec['col_hi'] = (int(col), int(col + D.shape[0]))
        for i in range(D.shape[0]):
            B[:, col] = bl['linop'].matvec(D[i])
            col += 1
    if not cert_worst <= cert_bar:
        raise ValueError(f'materialize_bridge: preact certificate {cert_worst:.3e} > {cert_bar} (mandatory)')
    spec = bridge_spectrum(B, eps_cover=eps_cover, cap=cap, want_vectors=True)
    Ub = spec['U_topb']
    for rec in comps:
        rec['coupling'] = component_coupling(B[:, rec['col_lo']:rec['col_hi']], Ub)
    spec['B'] = B
    spec['components'] = comps
    spec['cert_preact_worst'] = float(cert_worst)
    return spec

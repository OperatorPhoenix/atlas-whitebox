"""recovered/blockwise.py -- THE BLOCKWISE COMPOSITIONAL CERTIFICATE: block contracts, re-encoded interfaces and
their composition (2026-11-01).

The affine-form backend (`affine.py`) carries one input set through a whole net, its symbols capped at K by an order
reduction at every block end. Its stop at depth is the enclosure's growth per block in EXCESS of the network's own
first-order sensitivity (`RECOVERED_COMPUTATION_E_ARCHITECTURES.md` §4.4: Pythia ×24-52 a block against ×2.2), and
that excess is merge loss. This module certifies the same decision as a CHAIN OF BLOCK CONTRACTS: each block alone,
on a declared enclosure of the stream entering it, into an enclosure of the stream leaving it; each boundary
RE-ENCODED by a sound outer approximation into a fresh symbol space; the chain composed by repeated closure.
`--recovered-blockwise-check` gates it (`_check_recovered_blockwise.py`).

THE INTERFACE. S_l is a list over positions of `affine.Form`s, its symbols a FRESH space [0, k_l) (no symbol of S_l
is shared with any earlier block's), with a digest (sha256 of every center, coefficient and error term). The
SLAB-BOX FAMILY Pi(c, A, s, b) = {x : |A (x - c)| <= s, |x - c| <= b} (rows A [p, N] over the stream's N = T D
coordinates) is the interface shape a contract can be REUSED on: the zonotope Zp(c, A, P, s, b) = c + P diag(s) delta
+ (I - P A) diag(b) delta' (any P; its float generators' rounding in the error term) contains Pi, because any v with
|A v| <= s, |v| <= b is v = P (A v) + (I - P A) v with delta = A v / s and delta' = v / b in [-1, 1]. A zonotope Y
lies in Pi exactly when its supports along every row of A are within s and its coordinate hull within b about c --
a check of supports, exact up to outward rounding (`interface_contains`).

THE BLOCK CONTRACT (RC-BW-BLOCK). Block l's program F_l (FM.2-13 for GPT-2, FM.55-64 for NeoX through `archs.py`;
the real program F_R, or every member of the native class N, whose freedom is per operation, so N's members on the
whole net are exactly the compositions of per-block members) maps S_l into Z_(l+1), the forms the affine backend's
own transformers return on S_l when it runs block l alone (`composer._forward` / `archs.forward_arch` on a WINDOW of
the program: start = l, L = l + 1). Sound by RC-law/L-affine-form (each transformer sound on its input form), its
component verdicts in the contract's ledger. No order reduction runs inside a contract: K is the contract's own
symbol count (its input's k_l plus the block's promotions), never cumulative.

THE RE-ENCODING (RC-BW-REENC). Z_(l+1) (k symbols) is re-encoded into S_(l+1) by the projected merge generalized: a
kept set Kp of Z's symbols (their coefficients copied bit for bit), read rows A [p, N] and any P [N, p]; the dropped
part v = sum_(g not in Kp) eps_g G_g + E (E the error terms, |E| <= e) is v = P (A v) + (I - P A) v, |A v| <= s
(s_j = sum_g |(A G_g)_j| + (|A| e)_j, outward, Z0 for the product), and either
  "projected"  (I - P A) v = (I - P A) diag(b) delta', b = sum_g |G_g| + e (the full hull of v): a read in A's row space
               with A P = I sees none of it (`affine.project_merge`, lean: no N x N temporary);
  "box"        (I - P A) v = diag(b') delta'', b' >= |(I - P A) v| coordinatewise (every rounding of G_g - P (A G_g)
               bounded): the residual's own hull, small where A captures v; the reads in A's row space see |a| b'.
Sound for ANY Kp, A, P (the identity is exact over the reals; every float rounding is in the new error term). The
decision's read rows are THE DIRECTIONS DOWNSTREAM DECISIONS ARE SENSITIVE TO: the close rivals' margin gradients
a_u = (U_top - U_u) J_(l+1), J the Jacobian of the readout's normed vector with respect to the stream entering block
l + 1 at the declared point (one backward pass per output direction through a from-weights float64 mirror; a
tightness input only). "qr": A an orthonormal basis in order of closeness, P = A^T (the closest rival exact);
"pinv": A the rivals' unit rows, P = A^+ (every protected rival exact, A P = I). `pca` r adds the r principal
directions of the dropped mass (a randomized range finder) to A, so the "box" residual is the tail.

THE EXACT LOSS OBJECTIVE (the shared-support superadditivity, Codex's `shared_support_superadditive`: H(r + t) >= H(r)
+ H(t)). For a read row w the support of the re-encoded form exceeds the old one by EXACTLY sum_(g dropped)
lambda_g(w) + (an error-term part independent of the dropped set), with
  plain     lambda_g(w) = sum_i |w_i G_g,i| - |w . G_g|                               (>= 0, the triangle inequality)
  projected lambda_g(w) = sum_j |(w P)_j (A G_g)_j| + sum_i |(w (I - P A))_i G_g,i| - |w . G_g|
  box       lambda_g(w) = sum_j |(w P)_j (A G_g)_j| + sum_i |w_i ((I - P A) G_g)_i| - |w . G_g|
(each >= 0 since w . G_g = (w P)(A G_g) + w (I - P A) G_g): one symbol's coefficients over the coordinates that
shared it become independent per coordinate, and the gap is H(sum) against sum H. The loss is ADDITIVE over the
dropped symbols, so for a declared read family {w_u} with weights omega_u >= 0 the kept set of a given size that
minimizes the total loss sum_u omega_u (supp_S(w_u) - supp_Z(w_u)) is the set of largest Lambda_g = sum_u omega_u
lambda_g(w_u) (an exchange argument; `merge_losses`, `select_keep`). The declared family here: the close rivals'
margin gradients, omega_u = 1 / m_u (each rival's loss in units of its own margin). `select_keep(tol=)` chooses the
SMALLEST kept set whose total loss is within tol of the family's support: the per-block budget the decision needs,
not a cumulative cap.

THE COMPOSITION (RC-BW-COMPOSE: repeated closure, Codex's `composed_step` / `composed_iterate` with the image premise
q(I) subset J). x_0 in S_0 (the declared input: FM.1 as forms, the caller's binding) and, for each l, F_l(S_l) subset
Z_(l+1) (the contract) and Z_(l+1) subset S_(l+1) (the re-encoding) give x_l in S_l for every l by induction; the
chain's premise is checked, not assumed: the input digest of contract l + 1 equals the output digest of re-encoding
l. The readout (the last block at the read position, FM.14/19's pair margins as forms) then decides the token.
Premises carried: (Z0) the host's BLAS products are binary64 summation trees (every affine verdict); for N, the (A3)
ulp premises `native.premises()` emits.

THE REUSABLE CONTRACT. A `BlockContract` is a declared SHAPE -- (the program family's block, the transformer's
options) -- instantiated by (the block's weights digest, the semantics, the input interface, the output interface).
Certified once, it LICENSES a new occurrence without a run when (i) the occurrence's block has the same weights digest,
(ii) its semantics is covered (N covers N and F_R; F_R covers F_R), and (iii) its input set lies in the contract's
input interface (`interface_contains`: a pure slab-box contract, kept = 0, by supports; a contract with kept symbols
only by digest equality). Its conclusion is then the contract's output interface. Different blocks are different
INSTANCES of one shape: their weights differ, so a block's contract licenses no other block; what the shape shares is
the proof (RC-law/L-affine-form's transformers, RC-BW-REENC), not the run (`license`).

THE PER-BLOCK ACCOUNT (emitted at every boundary, `boundary_stats`): the decision support rho(S; a) = sum_g |a . G_g| +
|a| . e of the closest rival's gradient a before and after each step -- by the chain rule a_l = a_(l+1) J_l, so the
network's linear propagation carries rho UNCHANGED and the block's growth of rho is its own fresh rounding and
remainders, the re-encoding's growth its loss -- and the residual hull (the §4 metric) beside the network's own
first-order L-inf sensitivity ||a_l||_1 / ||a_(l+1)||_1 (E1's r1 ratio): their quotient is the excess the method must
remove.

BLIND CLASS. A verdict encloses the program of the weights this process loaded on the forms it was handed; that S_0
holds the declared inputs is the caller's binding. The kept set, the read rows, P, the complement and the PCA
directions are TIGHTNESS choices; no verdict's soundness rests on them. The rival gradients come from a float64
mirror (FM §10.10's smooth branch), tied to the composition's center by the caller.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import hashlib
import math
import time
from dataclasses import dataclass, field
from fractions import Fraction
import numpy as np
from . import affine as AF
from . import composer as CP
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
Verdict = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Verdict', extra='optional')
decide = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'decide', extra='optional')
_up, _dn = (CP._up, CP._dn)
_ER, _ETA = (AF._ER, AF._ETA)
_DROP = set()

def forms_digest(forms) -> str:
    """sha256 over every position's center, coefficient matrix and error term (float64 bytes, with their shapes)."""
    h = hashlib.sha256()
    for f in forms:
        for a in (f.c, f.G, f.e):
            a = np.ascontiguousarray(a, np.float64)
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
    return h.hexdigest()

def array_digest(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a, np.float64))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()

def block_digest(P, l: int) -> str:
    """The weights binding of block l: sha256 of its declared arrays in a fixed key order."""
    b = P.blocks[l]
    return array_digest(*(b[k] for k in sorted(b) if b[k] is not None))

class Window:
    """The program run through block l alone: every attribute is the program's, but `L` = l + 1, so `_forward` /
    `forward_arch` entered at start = l runs block l and stops (reading every position, or the read position when l
    is the program's last block)."""

    def __init__(self, P, l: int):
        object.__setattr__(self, '_P', P)
        object.__setattr__(self, 'L', l + 1)

    def __getattr__(self, k):
        return getattr(self._P, k)

def boundary_jacobians(fn, X_in, n_taps: int):
    """{l: J_l [D, N]}: the Jacobian of the mirror's readout vector y (the final norm's output at the read position)
    with respect to the stream ENTERING block l, at the declared point X_in [n, D] entering block 0: l = 0 is X_in
    itself, l >= 1 a zero tap after block l - 1 (`fn(X, deltas)`, `affine._torch_mirror` / `archs.arch_mirror`)."""
    torch = _wb_import_optional('torch', extra='torch')
    X = torch.as_tensor(np.asarray(X_in, np.float64))
    n, D = X.shape
    with torch.enable_grad():
        zs = tuple((torch.zeros(n * D, dtype=torch.float64) for _ in range(n_taps)))
        Js = torch.autograd.functional.jacobian(lambda x, *d: fn(x.view(n, D), [z.view(n, D) for z in d]), (X.reshape(-1),) + zs, vectorize=True)
        y = fn(X).detach().numpy()
    return ({l: J.detach().numpy() for l, J in enumerate(Js)}, y)

def rivals_at(U, y, top: int, bias=None):
    """The rivals in order of closeness at the point (the mirror's margins m_u = l_top - l_u), and those margins."""
    lg = U @ y + (bias if bias is not None else 0.0)
    m = lg[top] - lg
    m[top] = np.inf
    order = np.argsort(m, kind='stable')
    return (order[:-1], m)

def family_rows(J, U, top: int, rivals):
    """{l: (U_top - U_u) J_l for the declared rivals u}: the margin-gradient rows a chain reads, so the full Jacobians
    need not be held (`certify_blockwise(fam_rows=)`)."""
    W = U[top][None, :] - U[np.asarray(rivals)]
    return {l: W @ Jl for l, Jl in J.items()}

def read_basis(R, mode: str='qr', rtol: float=1e-09):
    """(A [p', N], P [N, p']) from read rows R [p, N] in order of importance. "qr": an orthonormal basis by a QR in that
    order (a row whose new part is below rtol of the largest is dropped), P = A^T -- the first row exact; "pinv": the
    independent rows themselves, normalized, P = A^+ (A P = I) -- every kept row exact."""
    R = np.asarray(R, np.float64)
    if R.shape[0] == 0:
        return (np.zeros((0, R.shape[1])), np.zeros((R.shape[1], 0)))
    Q, Rm = np.linalg.qr(R.T)
    d = np.abs(np.diag(Rm))
    sel = d > rtol * d.max()
    if mode == 'qr':
        A = np.ascontiguousarray(Q[:, sel].T)
        return (A, np.ascontiguousarray(A.T))
    if mode != 'pinv':
        raise Refusal('read-basis', mode)
    A = R[sel] / np.linalg.norm(R[sel], axis=1, keepdims=True)
    Qa, Ra = np.linalg.qr(A.T)
    Pm = Qa @ np.linalg.inv(Ra).T
    return (np.ascontiguousarray(A), np.ascontiguousarray(Pm))

def _offsets(forms):
    return np.concatenate([[0], np.cumsum([f.n for f in forms])]).astype(np.int64)

def row_products(forms, R):
    """R G^T [m, k]: every row's dot product with every symbol's coefficient vector over the whole stream."""
    k = max((f.k for f in forms))
    off = _offsets(forms)
    out = np.zeros((R.shape[0], k))
    for t, f in enumerate(forms):
        if f.k:
            out[:, :f.k] += R[:, off[t]:off[t + 1]] @ f.G.T
    return out

def supports(forms, R, center=None):
    """Upper bounds of the supports of the forms about `center` (default their own centers) along the rows R [m, N]:
    |R (c - center)| + sum_g |R G_g| + |R| e, every product bounded outward (Z0: gamma_N). Exact up to rounding: a
    zonotope's support along a direction is attained."""
    R = np.asarray(R, np.float64)
    off = _offsets(forms)
    N = int(off[-1])
    g, _, _, ne = CP._g(max(N, 1))
    absR = np.abs(R)
    RG = row_products(forms, R)
    cs = np.concatenate([f.colsum() for f in forms])
    e = np.concatenate([f.e for f in forms])
    k = RG.shape[1]
    s = _up(AF._vsum(np.abs(RG), axis=1) + _up(_up(g * AF._mm(absR, cs)) + _up(k * ne))) if k else np.zeros(R.shape[0])
    s = _up(s + AF._mm(absR, e))
    if center is not None:
        dc = np.concatenate([f.c for f in forms]) - np.asarray(center, np.float64).reshape(-1)
        adc = np.abs(dc)
        s = _up(s + _up(_up(np.abs(R @ dc) + _up(_up(g * AF._mm(absR, adc)) + ne)) + AF._mm(absR, _up(_ER * adc))))
    return s

def hull_radius(forms, center=None):
    """The coordinate hull radius about `center` (default the forms' centers), outward: [N]."""
    r = np.concatenate([f.rad() for f in forms])
    if center is None:
        return r
    dc = np.abs(np.concatenate([f.c for f in forms]) - np.asarray(center, np.float64).reshape(-1))
    return _up(r + _up(dc + _ER * dc))

def merge_losses(forms, R, w=None, A=None, P=None, complement: str='projected'):
    """Lambda_g = sum_u w_u lambda_g(R_u) for every symbol g of the forms (the module docstring's exact loss of
    dropping g alone, under the declared re-encoding: A None the plain merge; else (A, P) with the "projected" or "box"
    complement). A selection input (float arithmetic; soundness never rests on it)."""
    R = np.asarray(R, np.float64)
    w = np.ones(R.shape[0]) if w is None else np.asarray(w, np.float64)
    off = _offsets(forms)
    k = max((f.k for f in forms))
    if k == 0:
        return np.zeros(0)
    RG = row_products(forms, R)
    kept_cost = np.abs(RG).T @ w
    if A is None:
        cw = np.abs(R).T @ w
        merged = np.zeros(k)
        for t, f in enumerate(forms):
            if f.k:
                merged[:f.k] += np.abs(f.G) @ cw[off[t]:off[t + 1]]
        return merged - kept_cost
    P = A.T if P is None else P
    AG = row_products(forms, A)
    RP = R @ P
    c1 = np.abs(RP).T @ w
    merged = np.abs(AG).T @ c1
    if complement == 'projected':
        c2 = np.abs(R - RP @ A).T @ w
        for t, f in enumerate(forms):
            if f.k:
                merged[:f.k] += np.abs(f.G) @ c2[off[t]:off[t + 1]]
    elif complement == 'box':
        c2 = np.abs(R).T @ w
        for t, f in enumerate(forms):
            if f.k:
                H = f.G - AG[:, :f.k].T @ P[off[t]:off[t + 1]].T
                merged[:f.k] += np.abs(H) @ c2[off[t]:off[t + 1]]
    else:
        raise Refusal('complement', complement)
    return merged - kept_cost

def next_reads(P, l: int, centers, arch: bool=False):
    """THE NEXT BLOCK'S READS as a declared read family: per position t, the columns of M_t = J_N(c_t) (g * W) for
    block l's first linear reads (the norm's Jacobian at the center, FM.23, times its gain, times the read: GPT-2's
    qkv and c_fc reads, NeoX's q, kv and fc reads, the c_fc read taken at the block input, a first-order family) --
    the reads whose hulls feed the next block's nonlinear remainders. Returns a list over positions of [D, cols]."""
    if arch:
        b = P.blocks[l]
        reads = [(b['ln1g'], np.hstack([b['Wq'], b['Wkv']])), (b['ln2g'], b['fcW'])]
        rms = P.norm == 'rms'
    else:
        b = P.blocks[l]
        reads = [(b['ln1g'], b['caW']), (b['ln2g'], b['fcW'])]
        rms = False
    out = []
    for c in centers:
        D = c.shape[0]
        z = c if rms else c - c.mean()
        rho = 1.0 / math.sqrt(float(z @ z) / D + P.eps_f)
        zh = rho * z
        Ms = []
        for g, W in reads:
            GW = g[:, None] * W
            M = GW - np.outer(zh, zh @ GW) / D
            if not rms:
                M -= GW.mean(axis=0, keepdims=True)
            Ms.append(rho * M)
        out.append(np.hstack(Ms))
    return out

def next_read_losses(forms, Ms):
    """Lambda_g over the next block's reads, each read's loss in units of its own support (the relative hull growth
    the merge of g alone causes at that read): sum_(t, j) (|G_g,t| . |M_t,j| - |G_g,t . M_t,j|) / supp_Z(M_t,j)."""
    k = max((f.k for f in forms))
    lam = np.zeros(k)
    for f, M in zip(forms, Ms):
        if not f.k:
            continue
        GM = f.G @ M
        aM = np.abs(M)
        sup = AF._vsum(np.abs(GM), axis=0) + f.e @ aM
        w = 1.0 / np.maximum(sup, 1e-300)
        lam[:f.k] += np.abs(f.G) @ (aM @ w) - np.abs(GM) @ w
    return lam

def select_keep(lam, budget=None, tol=None, total=None, kmax=None):
    """The kept symbols: the `budget` of largest loss (exact optimum for the declared family), or with `tol` the
    SMALLEST kept set whose dropped loss sum is at most tol * total (`total` the family's support); `kmax` caps it."""
    lam = np.asarray(lam, np.float64)
    k = lam.size
    if k == 0:
        return np.zeros(0, np.int64)
    order = np.argsort(lam, kind='stable')
    if tol is not None:
        cum = np.cumsum(np.maximum(lam[order], 0.0))
        n_drop = int(np.searchsorted(cum, tol * total, side='right'))
        n_keep = k - n_drop
    else:
        n_keep = k if budget is None else min(k, int(budget))
    if kmax is not None:
        n_keep = min(n_keep, int(kmax))
    return np.sort(order[k - n_keep:]) if n_keep else np.zeros(0, np.int64)

def _pca_rows(forms, drop, r: int, seed: int=0):
    """The r principal directions [r, N] of the dropped generators (a randomized range finder with 10 extra columns)."""
    m = drop.size
    if r <= 0 or m == 0:
        return np.zeros((0, sum((f.n for f in forms))))
    rng = np.random.default_rng(seed)
    q = min(r + 10, m)
    Om = rng.standard_normal((m, q))
    off = _offsets(forms)
    N = int(off[-1])
    Y = np.empty((N, q))
    for t, f in enumerate(forms):
        Y[off[t]:off[t + 1]] = AF._rows(f.G, drop).T @ Om
    Qy, _ = np.linalg.qr(Y)
    B = np.zeros((Qy.shape[1], m))
    for t, f in enumerate(forms):
        B += Qy[off[t]:off[t + 1]].T @ AF._rows(f.G, drop).T
    Ub, _, _ = np.linalg.svd(B, full_matrices=False)
    return np.ascontiguousarray((Qy @ Ub[:, :min(r, Ub.shape[1])]).T)

def reencode(forms, keep, A=None, P=None, complement: str='projected', pca: int=0, seed: int=0, info=None):
    """Z -> S, a sound outer approximation over a FRESH symbol space: [the kept symbols, bit for bit; p symbols along
    P's columns (P diag(s)); the complement's symbols]. A None: no read rows (the dropped mass and the error terms
    all go to the complement). Returns (the forms, their symbol count). `info` receives s, b, the rows A used, the
    counts. Every float rounding of a new coefficient is in the new error term (premise Z0 for the products)."""
    forms = list(forms)
    k = max((f.k for f in forms))
    off = _offsets(forms)
    N = int(off[-1])
    keep = np.asarray(keep, np.int64)
    drop = np.setdiff1d(np.arange(k), keep)
    if 'truncate' in _DROP:
        out = [AF.Form(f.c, AF._rows(f.G, keep), f.e.copy()) for f in forms]
        if info is not None:
            info.update(kept=int(keep.size), p=0, complement=0, A=np.zeros((0, N)), P=np.zeros((N, 0)), s=np.zeros(0), b=np.concatenate([f.e for f in forms]), dropped=int(drop.size))
        return (out, int(keep.size))
    A = np.zeros((0, N)) if A is None else np.asarray(A, np.float64)
    if pca:
        Ap = _pca_rows(forms, drop, pca, seed)
        if A.shape[0]:
            A, P = read_basis(np.vstack([A, Ap]), 'qr')
        else:
            A, P = read_basis(Ap, 'qr')
    P = np.ascontiguousarray(A.T) if P is None else np.asarray(P, np.float64)
    p, m = (A.shape[0], drop.size)
    flags = {f'merge-{x}' for x in ('complement', 'error-projection') if x in _DROP}
    if complement == 'projected' or p == 0:
        mi = {}
        out, n_new = AF.project_merge(forms, keep, A, P, mi, flags=flags)
        if info is not None:
            info.update(s=mi['s'], b=mi['b'], A=A, P=P, kept=int(keep.size), p=int(p), complement=int(mi['nz'].size), dropped=int(m))
        return (out, int(keep.size) + n_new)
    if complement != 'box':
        raise Refusal('complement', complement)
    _, _, e, AM, s, F1, err = AF._read_symbols(forms, drop, A, P, flags)
    absA, absP = (np.abs(A), np.abs(P))
    gN, _, _, neN = CP._g(max(N, 1))
    gp, _, _, _ = CP._g(p)
    bG = np.empty(N)
    for t, f in enumerate(forms):
        bG[off[t]:off[t + 1]] = AF._colsum(AF._rows(f.G, drop)) if m else 0.0
    vAM = AF._vsum(np.abs(AM), axis=1) if m else np.zeros(p)
    tail = _up(_up(_up(gN * AF._mm(absA, bG)) + _up(m * neN)) + _up(gp * vAM))
    bp = np.empty(N)
    for t, f in enumerate(forms):
        sl = slice(off[t], off[t + 1])
        if m:
            H = AF._rows(f.G, drop) - AM.T @ P[sl].T
            hs = _up(_up(AF._colsum(H) * (1.0 + _ER)) + _up(m * _ETA))
            del H
        else:
            hs = np.zeros(f.n)
        bp[sl] = _up(_up(hs + AF._mm(absP[sl], tail)) + _up(f.e + AF._mm(absP[sl], AF._mm(absA, e))))
    nzs = [np.flatnonzero(bp[off[t]:off[t + 1]] > 0) if 'complement' not in _DROP else np.zeros(0, np.int64) for t in range(len(forms))]
    n_comp = int(sum((z.size for z in nzs)))
    start = np.concatenate([[0], np.cumsum([z.size for z in nzs])]).astype(np.int64)
    out = [None] * len(forms)
    for t, f in enumerate(forms):
        sl = slice(off[t], off[t + 1])
        C = np.zeros((n_comp, f.n))
        C[start[t] + np.arange(nzs[t].size), nzs[t]] = bp[sl][nzs[t]]
        out[t] = AF.Form(f.c, np.vstack([AF._rows(f.G, keep), F1[:, sl], C]), err[sl].copy())
    if info is not None:
        info.update(s=s, b=bp, A=A, P=P, kept=int(keep.size), p=int(p), complement=n_comp, dropped=int(m))
    return (out, int(keep.size) + int(p) + n_comp)

def reencoding_verdict(Z, S, keep, info) -> Verdict:
    """RC-BW-REENC's premises checked on the built forms: the centers bit for bit, the kept rows bit for bit, every new
    coefficient, s, b and error term finite and the error terms nonnegative; the conclusion Z subset S is the
    theorem's (sound for any kept set, rows and P)."""
    keep = np.asarray(keep, np.int64)
    bad_c = sum((int(not np.array_equal(z.c, s.c)) for z, s in zip(Z, S)))
    bad_k = sum((int(not np.array_equal(AF._rows(z.G, keep), s.G[:keep.size])) for z, s in zip(Z, S))) if keep.size else 0
    fin = all((np.all(np.isfinite(s.G)) and np.all(np.isfinite(s.e)) and np.all(s.e >= 0) for s in S))
    fin &= bool(np.all(np.isfinite(info.get('s', np.zeros(0))))) and bool(np.all(np.isfinite(info.get('b', np.zeros(0)))))
    em = {'centers_changed': Fraction(bad_c), 'kept_rows_changed': Fraction(bad_k), 'nonfinite': Fraction(int(not fin)), 'kept': Fraction(int(keep.size)), 'read_rows': Fraction(int(info.get('p', 0))), 'complement_symbols': Fraction(int(info.get('complement', 0))), 'premise_blas_tree': Fraction(1)}
    return decide('premise-check+written-theorem', 'RC-BW-REENC: v = P (A v) + (I - P A) v; Z subset S for any kept set, rows A and P', em, [('centers bit for bit', 'centers_changed', '==', 0), ('kept coefficients bit for bit', 'kept_rows_changed', '==', 0), ('every new bound finite', 'nonfinite', '==', 0)], 'PREMISE (Z0) ASSUMED, NOT CHECKED: the products A G^T are binary64 summation trees')

def semantics_name(native) -> str:
    if native is None:
        return 'F_R'
    pr = native.premises()
    return 'N:' + array_digest(np.array([float(pr[k]) for k in sorted(pr)]))[:16]

@dataclass
class BlockContract:
    """One certified block contract: the SHAPE (`shape`, `options`) and the INSTANCE (block, weights, semantics, the
    input set's digest and, for a pure slab-box input (kept = 0), its interface Pi_in = (c, A, s, b); the output
    forms' digest and the output interface Pi_out = (c, A_out, s_out, b_out) with s_out, b_out the output's outward
    supports and hull). `verdict` is the contract's own."""
    shape: str
    options: dict
    block: int
    weights: str
    semantics: str
    S_in: str
    Z_out: str
    Pi_in: tuple | None
    Pi_out: tuple | None
    verdict: Verdict
    seconds: float = 0.0
    symbols_in: int = 0
    symbols_out: int = 0
    stats: dict = field(default_factory=dict)

    def summary(self) -> dict:

        def pi(t):
            if t is None:
                return None
            c, A, s, b = t
            return {'center': array_digest(c), 'rows': array_digest(A), 'p': int(A.shape[0]), 's_max': float(np.max(s)) if s.size else 0.0, 'b_max': float(np.max(b)), 'b_mean': float(np.mean(b))}
        return {'shape': self.shape, 'options': self.options, 'block': self.block, 'weights': self.weights, 'semantics': self.semantics, 'S_in': self.S_in, 'Z_out': self.Z_out, 'Pi_in': pi(self.Pi_in), 'Pi_out': pi(self.Pi_out), 'holds': self.verdict.holds, 'seconds': self.seconds, 'symbols_in': self.symbols_in, 'symbols_out': self.symbols_out}

def interface_contains(Y, Pi) -> tuple:
    """Y (forms) inside the slab-box interface Pi = (c, A, s, b): every row's outward support of Y about c within s,
    and its outward coordinate hull about c within b. Returns (bool, the largest support ratio, the largest hull
    ratio)."""
    c, A, s, b = Pi
    sy = supports(Y, A, c) if A.shape[0] else np.zeros(0)
    hy = hull_radius(Y, c)
    rs = float(np.max(sy / np.where(s > 0, s, np.inf))) if A.shape[0] else 0.0
    if A.shape[0] and np.any((s == 0) & (sy > 0)):
        rs = np.inf
    rh = float(np.max(np.where(b > 0, hy / np.where(b > 0, b, 1.0), np.where(hy > 0, np.inf, 0.0))))
    return (bool(np.all(sy <= s) and np.all(hy <= b)), rs, rh)

def license(contract: BlockContract, Y, weights: str, semantics: str) -> Verdict:
    """May a certified contract stand for block `contract.block` at a new occurrence (its input forms Y, its block's
    weights digest, its semantics) without a run? (i) the same weights; (ii) the semantics covered (N covers N and
    F_R); (iii) Y inside the input set: the same forms (digest), or, for a contract whose input is a slab-box
    interface (an axis box, or a pure re-encoding), Y inside it by supports. Its conclusion, when it holds: the block
    maps Y into the contract's output, and the stored chain from this block decides Y as it decided its own input."""
    same_w = int(weights == contract.weights)
    cov = int(semantics == contract.semantics or (semantics == 'F_R' and contract.semantics.startswith('N:')))
    if forms_digest(Y) == contract.S_in:
        inside, rs, rh, how = (True, 1.0, 1.0, 'digest')
    elif contract.Pi_in is not None:
        inside, rs, rh = interface_contains(Y, contract.Pi_in)
        how = 'supports'
    else:
        inside, rs, rh, how = (False, float('nan'), float('nan'), 'digest')
    em = {'weights_match': Fraction(same_w), 'semantics_covered': Fraction(cov), 'input_inside': Fraction(int(inside)), 'contract_holds': Fraction(int(contract.verdict.holds)), 'support_ratio_max': Fraction(rs) if np.isfinite(rs) else Fraction(-1), 'hull_ratio_max': Fraction(rh) if np.isfinite(rh) else Fraction(-1)}
    return decide('contract-license', f"RC-BW-REUSE: block {contract.block}'s contract at a new occurrence ({how})", em, [('the same weights', 'weights_match', '==', 1), ('the semantics covered', 'semantics_covered', '==', 1), ('the occurrence inside the input interface', 'input_inside', '==', 1), ('the contract holds', 'contract_holds', '==', 1)])

def _contract_kind(native):
    return 'blockwise-block-contract' if native is None else 'native-blockwise-block-contract'

def contract_verdict(l, S_in_digest, chained_digest, Z, led, native, stats) -> Verdict:
    """RC-BW-BLOCK on one block: its component verdicts hold, its output forms are finite, and its input is the chain's
    (the previous re-encoding's output digest, or the declared input at block 0)."""
    fin = all((np.all(np.isfinite(f.c)) and np.all(np.isfinite(f.e)) and np.all(np.isfinite(f.G)) for f in Z))
    match = int(S_in_digest == chained_digest) if 'chain' not in _DROP else 1
    em = {'failed_component_verdicts': Fraction(len(led.failed)), 'nonfinite': Fraction(int(not fin)), 'input_is_the_chain': Fraction(match), 'premise_blas_tree': Fraction(1), 'symbols_in': Fraction(int(stats.get('symbols_in', 0))), 'symbols_out': Fraction(int(stats.get('symbols_out', 0)))}
    if native is not None:
        em.update(native.premises())
    return decide(_contract_kind(native), f'RC-BW-BLOCK: block {l} maps S_{l} into Z_{l + 1} (RC-law/L-affine-form on its window)', em, [('every component verdict holds', 'failed_component_verdicts', '==', 0), ('every output finite', 'nonfinite', '==', 0), ("the input is the chain's", 'input_is_the_chain', '==', 1)], AF._notes(native, int(stats.get('symbols_out', 0)), stats.get('promote', 'half')))

def carry_block(P, l, S, native, read_pos, opts=None, arch=False, top=None, led=None, trace=None):
    """Block l alone on the input forms S (a list over positions; S[t] the stream entering block l, l = 0 the FM.1
    forms -- the native embedding contact applied there). Not the last block: returns (the output forms over every
    position, the backend). The last block: the read position's residual then the FM.14/19 readout: returns (the
    result dict of `affine.enclose_affine`'s shape, the backend)."""
    opts = dict(opts or {})
    led = led if led is not None else CP.Ledger()
    W = Window(P, l)
    last = l == P.L - 1
    kw = dict(K=10 ** 9, promote=opts.get('promote', 'half'), trace=trace, second_order=opts.get('second_order', False), promote_top=opts.get('promote_top', 0), ops_from=opts.get('ops_from'))
    if arch:
        from . import archs as AR
        be = AR._ZonoArch(W, native, led, len(S), kw['K'], kw['promote'], trace, None, None, None, 'auto', kw['second_order'], kw['promote_top'], kw['ops_from'])
        run = lambda: AR.forward_arch(be, W, list(S), read_pos if last else None, l)
    else:
        be = AF._Zono(W, native, led, len(S), kw['K'], kw['promote'], trace, None, None, None, 'auto', kw['second_order'], kw['promote_top'], kw['ops_from'])
        run = lambda: CP._forward(be, W, list(S), read_pos if last else None, l)
    with np.errstate(invalid='ignore', over='ignore'):
        x = run()
        if not last:
            return (x, be)
        if top is None:
            z = x.c - x.c.mean() if not arch or P.norm == 'ln' else x.c
            y = z / math.sqrt(float(np.dot(z, z)) / x.n + P.eps_f) * P.lnfg + P.lnfb
            top = int(np.argmax(P.U @ y + (P.readout_bias if getattr(P, 'readout_bias', None) is not None else 0.0)))
        mlo, mhi = be.logits_read(x, int(top))
    return ({'top': int(top), 'margin_lo': mlo, 'margin_hi': mhi, 'ledger': led, 'symbols': be.k, 'margin_center': be.margin_center, 'margin_radius': be.margin_radius, 'residual': x}, be)

def boundary_stats(Z, S, a_next, R=None, w=None):
    """At one boundary: the closest rival's decision support rho along a_next before (Z) and after (S) the
    re-encoding, the residual hull before and after, and, with the read family R (weights w), its total weighted
    support before and after (the realized loss)."""
    out = {'rho_Z': float(supports(Z, a_next[None])[0]), 'rho_S': float(supports(S, a_next[None])[0]), 'hull_Z': float(np.max(hull_radius(Z))), 'hull_S': float(np.max(hull_radius(S)))}
    if R is not None:
        w = np.ones(R.shape[0]) if w is None else w
        out['family_Z'] = float(supports(Z, R) @ w)
        out['family_S'] = float(supports(S, R) @ w)
    return out
PLAN_DEFAULT = {'p': 16, 'basis': 'qr', 'complement': 'projected', 'keep': None, 'tol': None, 'kmax': None, 'pca': 0, 'family': 64, 'weight': 'margin', 'loss': 'decision'}

def _box_interface(S):
    """The input's slab-box interface when its forms are an axis box (every symbol on one coordinate, at most one symbol
    per coordinate: a ball or a point): Pi = (c, no rows, -, hull); else None."""
    for f in S:
        if f.k and (np.any(np.count_nonzero(f.G, axis=1) > 1) or np.any(np.count_nonzero(f.G, axis=0) > 1)):
            return None
    N = sum((f.n for f in S))
    return (np.concatenate([f.c for f in S]), np.zeros((0, N)), np.zeros(0), hull_radius(S))

def certify_blockwise(P, X0, read_pos: int, top=None, native=None, plan=None, opts=None, arch: bool=False, mirror=None, jac=None, log=None, contracts=None, reuse=None, start: int=0, stop=None, chain=None, rivals=None, fam_rows=None):
    """The chain of block contracts on one declared input X0 (forms entering block 0): per block, the contract (block
    l alone), then the re-encoding of its output by the plan (`PLAN_DEFAULT`: p read rows from the p closest rivals'
    margin gradients by `basis`; the kept set by the exact loss over the `family` closest rivals' gradients weighted
    1 / m_u, either `keep` symbols or the smallest set within `tol` of the family's support, capped by `kmax`; the
    complement; `pca` principal directions), and at the last block the readout. `mirror`: the float64 function
    fn(X, deltas) of the stream entering block 0 (default the GPT-2 mirror); `jac`: precomputed ({l: J_l}, y).
    `reuse` ({"contracts": {block: BlockContract}, "verdict": the stored chain's composed verdict}): at the input and
    at every boundary, before any re-encoding, a stored contract whose input interface licenses the current set
    (`license`) stands for the rest of the chain -- the run SPLICES into the stored suffix and stops (its conclusion
    is the stored chain's: every set inside that interface decides as certified). `start` > 0: X0 is the interface
    entering block `start` (`jac` then required, from the chain's own point), its chain digest `chain`; `stop`:
    return at the interface entering block `stop` (no readout: `interface`, `verdicts`, `jac`). `rivals`: the
    composed verdict against these tokens only (default every token). `fam_rows` ({l: [p_fam, N]}, with `jac` = (None, y)):
    the family's margin-gradient rows precomputed (`family_rows`), the full Jacobians not held. Returns a dict with the
    readout, every contract and re-encoding verdict, the per-boundary account and the composed verdict."""
    plan = {**PLAN_DEFAULT, **(plan or {})}
    opts = dict(opts or {})
    t_all = time.time()
    if mirror is None and jac is None:
        mirror = AF._torch_mirror(P, 0, read_pos)
    Xc = np.stack([np.asarray(f.c, np.float64) for f in X0])
    if jac is None:
        if start:
            raise Refusal('blockwise-entry', 'a chain entered mid-depth needs the decision rows of its point')
        jac = boundary_jacobians(mirror, Xc, P.L - 1)
    J, y = jac
    U = P.U
    bias = getattr(P, 'readout_bias', None)
    if top is None:
        top = int(np.argmax(U @ y + (bias if bias is not None else 0.0)))
    riv, m0 = rivals_at(U, y, top, bias)
    fam = riv[:max(plan['family'], plan['p'])]
    wfam = 1.0 / np.maximum(m0[fam], 1e-12) if plan['weight'] == 'margin' else np.ones(fam.size)
    wfam = wfam / wfam.max()
    if fam_rows is None:
        fam_rows = {l: (U[top][None, :] - U[fam]) @ J[l] for l in J}
    elif min((r.shape[0] for r in fam_rows.values())) < fam.size:
        raise Refusal('blockwise-rows', "the precomputed family rows are fewer than the plan's family")
    sem = semantics_name(native)
    shape = f"{('NeoX/Llama' if arch else 'GPT-2')} block ({getattr(P, 'laws', 'FM.2-13')}), affine-form transformers RC-law/L-affine-form, re-encoded by RC-BW-REENC"
    S = list(X0)
    S_digest = forms_digest(S)
    chained = S_digest if chain is None else chain
    pi_in = _box_interface(S) if start == 0 else None
    rows, verdicts, rverdicts, cons = ([], [], [], [])
    led_all = CP.Ledger()
    result = None
    stored = (reuse or {}).get('contracts', {})

    def splice(l, Y):
        """The stored contract for block l licenses the set Y entering it: the chain stops here, its conclusion the
        stored chain's composed verdict."""
        c = stored.get(l)
        if c is None:
            return None
        lic = license(c, Y, block_digest(P, l), sem)
        if not lic.holds:
            return None
        em = {'contracts_failed': Fraction(sum((int(not x.holds) for x in verdicts))), 'reencodings_failed': Fraction(sum((int(x is not None and (not x.holds)) for x in rverdicts))), 'license_holds': Fraction(int(lic.holds)), 'stored_verdict_holds': Fraction(int(reuse['verdict'].holds)), 'min_margin_lo': reuse['verdict'].emitted['min_margin_lo'], 'failed_component_verdicts': Fraction(len(led_all.failed)), 'premise_blas_tree': Fraction(1)}
        if native is not None:
            em.update(native.premises())
        vv = decide(_composed_kind(native), f"RC-BW-REUSE: the chain's own contracts to block {l}, then the stored chain from block {l} (licensed by its input interface)", em, [('every own contract holds', 'contracts_failed', '==', 0), ("every own re-encoding's premises hold", 'reencodings_failed', '==', 0), ('the license holds', 'license_holds', '==', 1), ("the stored chain's verdict holds", 'stored_verdict_holds', '==', 1), ('its least margin positive', 'min_margin_lo', '>', 0)])
        if contracts is not None:
            contracts.extend(cons)
        if log:
            log(f"block {l}: SPLICED into the stored chain (support ratio {float(lic.emitted['support_ratio_max']):.3g}, hull ratio {float(lic.emitted['hull_ratio_max']):.3g})")
        return {'top': int(top), 'blocks': rows, 'contracts': cons, 'contract_verdicts': [x.report() for x in verdicts], 'verdicts': verdicts, 'reencodings': rverdicts, 'license': lic.report(), 'spliced_at': l, 'seconds': round(time.time() - t_all, 1), 'readout': None, 'verdict': vv, 'plan': plan, 'opts': opts, 'semantics': sem, 'rivals': [int(u) for u in riv[:plan['family']]]}
    if stored:
        sp = splice(start, S)
        if sp is not None:
            return sp
    for l in range(start, P.L):
        if stop is not None and l == stop:
            if contracts is not None:
                contracts.extend(cons)
            return {'top': int(top), 'rivals': [int(u) for u in riv[:plan['family']]], 'blocks': rows, 'verdicts': verdicts, 'reencodings': rverdicts, 'contracts': cons, 'interface': S, 'jac': jac, 'plan': plan, 'opts': opts, 'semantics': sem, 'seconds': round(time.time() - t_all, 1), 'failed': len(led_all.failed)}
        t0 = time.time()
        led = CP.Ledger()
        k_in = max((f.k for f in S))
        a_in = fam_rows[l][0]
        if l == P.L - 1:
            result, be = carry_block(P, l, S, native, read_pos, opts, arch, top, led)
            Z = [result['residual']]
        else:
            Z, be = carry_block(P, l, S, native, read_pos, opts, arch, None, led)
        k_out = be.k
        secs = time.time() - t0
        for v in led.failed:
            led_all.failed.append(v)
        led_all.taken += led.taken
        st = {'block': l, 'symbols_in': int(k_in), 'symbols_out': int(k_out), 'seconds_block': round(secs, 2), 'rho_in': float(supports(S, a_in[None])[0]), 'hull_in': float(np.max(hull_radius(S))), 'grad_l1_in': float(np.abs(a_in).sum()), 'promote': opts.get('promote', 'half')}
        v = contract_verdict(l, S_digest, chained, Z, led, native, st)
        verdicts.append(v)
        if l == P.L - 1:
            st['hull_out'] = float(np.max(hull_radius(Z)))
            rows.append(st)
            cons.append(BlockContract(shape, dict(opts), l, block_digest(P, l), sem, S_digest, forms_digest(Z), pi_in, None, v, round(secs, 2), k_in, k_out, st))
            break
        if stored and v.holds:
            sp = splice(l + 1, Z)
            if sp is not None:
                st['spliced'] = True
                rows.append(st)
                return sp
        a_next = fam_rows[l + 1][0]
        R = fam_rows[l + 1][:fam.size]
        A, Pm = read_basis(R[:plan['p']], plan['basis']) if plan['p'] else (None, None)
        t1 = time.time()
        if plan['keep'] is None and plan['tol'] is None and (plan['kmax'] is None):
            keep = np.arange(max((f.k for f in Z)))
            lam_tot = 0.0
        else:
            lam = np.zeros(max((f.k for f in Z)))
            if plan['loss'] in ('decision', 'both'):
                lam += merge_losses(Z, R, wfam, A, Pm, plan['complement']) / max(float(supports(Z, R) @ wfam), 1e-300)
            if plan['loss'] in ('next', 'both'):
                Ms = next_reads(P, l + 1, [f.c for f in Z], arch)
                lam += next_read_losses(Z, Ms) / sum((M.shape[1] for M in Ms))
            if plan['loss'] == 'both':
                lam *= 0.5
            keep = select_keep(lam, plan['keep'], plan['tol'], 1.0, plan['kmax'])
            dmask = np.ones(lam.size, bool)
            dmask[keep] = False
            lam_tot = float(np.maximum(lam[dmask], 0).sum())
        info = {}
        S_new, k_new = reencode(Z, keep, A, Pm, plan['complement'], plan['pca'], seed=l, info=info)
        rv = reencoding_verdict(Z, S_new, keep, info)
        rverdicts.append(rv)
        st.update(boundary_stats(Z, S_new, a_next, R, wfam))
        st.update({'grad_l1_out': float(np.abs(a_next).sum()), 'kept': int(keep.size), 'read_rows': int(info['p']), 'complement_symbols': int(info['complement']), 'symbols_next': int(k_new), 'predicted_family_loss': lam_tot, 'seconds_reencode': round(time.time() - t1, 2)})
        st['net_growth'] = st['grad_l1_in'] / st['grad_l1_out'] if st['grad_l1_out'] > 0 else None
        st['hull_growth'] = st['hull_Z'] / st['hull_in'] if st['hull_in'] > 0 else None
        st['excess'] = st['hull_growth'] / st['net_growth'] if st['hull_growth'] and st['net_growth'] else None
        st['rho_block'] = st['rho_Z'] / st['rho_in'] if st['rho_in'] > 0 else None
        st['rho_reencode'] = st['rho_S'] / st['rho_Z'] if st['rho_Z'] > 0 else None
        rows.append(st)
        pure = keep.size == 0 and (plan['complement'] == 'projected' or info['p'] == 0) and (not plan['pca'])
        pi_next = (np.concatenate([f.c for f in S_new]), info['A'], info['s'], info['b']) if pure else None
        cons.append(BlockContract(shape, dict(opts), l, block_digest(P, l), sem, S_digest, forms_digest(Z), pi_in, pi_next if pi_next is not None else _pi_out(Z, A if A is not None else np.zeros((0, Xc.size))), v, round(secs, 2), k_in, k_out, st))
        del Z
        S = S_new
        pi_in = pi_next
        S_digest = forms_digest(S)
        chained = S_digest if 'chain' not in _DROP else chained
        if log:
            log(f"block {l}: k {k_in} -> {k_out} -> {k_new} (kept {keep.size}), rho {st['rho_in']:.3g} -> {st['rho_Z']:.3g} -> {st['rho_S']:.3g}, hull {st['hull_in']:.3g} -> {st['hull_Z']:.3g} -> {st['hull_S']:.3g}, net x{st['net_growth']:.3g}, hull x{st['hull_growth']:.3g}, excess x{st['excess']:.3g}, {secs:.1f} + {st['seconds_reencode']:.1f} s")
    if contracts is not None:
        contracts.extend(cons)
    out = {'top': int(top), 'rivals': [int(u) for u in riv[:plan['family']]], 'blocks': rows, 'contract_verdicts': [v.report() for v in verdicts], 'contracts': cons, 'verdicts': verdicts, 'reencodings': rverdicts, 'reencoding_verdicts': [None if v is None else v.report() for v in rverdicts], 'plan': plan, 'opts': opts, 'semantics': sem, 'seconds': round(time.time() - t_all, 1), 'readout': result, 'mirror_margins': m0}
    out['verdict'] = composed_verdict(verdicts, rverdicts, result, native, led_all, rivals)
    return out

def _pi_out(Z, A):
    """The output interface Pi_out = (c, A, s, b): Z's outward supports along A's rows and its outward hull, about its
    center -- Z subset Pi_out by construction."""
    c = np.concatenate([f.c for f in Z])
    return (c, np.asarray(A, np.float64), supports(Z, A) if A.shape[0] else np.zeros(0), hull_radius(Z))

def split_interface(S, g: int, pieces: int):
    """THE BOUNDARY SPLIT (RC-BW-SPLIT): the forms S over one symbol space, symbol g's range [-1, 1] cut into `pieces`
    (a power of two) equal cells; piece i is eps_g = m_i + h eps'_g, h = 1 / pieces, m_i = -1 + (2 i + 1) h, so its
    forms are c + m_i G_g (rounded; the rounding in e) and h G_g (exact: a power of two) -- the union of the pieces'
    sets is S's set exactly. Every piece keeps every other symbol unchanged."""
    if pieces < 1 or pieces & pieces - 1:
        raise Refusal('split-pieces', f'{pieces} is not a power of two')
    h = 1.0 / pieces
    out = []
    for i in range(pieces):
        mi = -1.0 + (2 * i + 1) * h
        piece = []
        for f in S:
            if g >= f.k:
                piece.append(AF.Form(f.c.copy(), f.G.copy(), f.e.copy()))
                continue
            sh = mi * f.G[g]
            c = f.c + sh
            e = _up(_up(f.e + _up(_up(2.0 ** (-53) * np.abs(sh)) + _ETA)) + _up(_up(_ER * np.abs(c)) + _ETA))
            G = f.G.copy()
            G[g] = h * f.G[g]
            piece.append(AF.Form(c, G, e))
        out.append(piece)
    return out

def _composed_kind(native):
    return 'blockwise-composed-enclosure' if native is None else 'native-blockwise-composed-enclosure'

def composed_verdict(contract_verdicts, reencoding_verdicts, readout, native, led_all, rivals=None) -> Verdict:
    """RC-BW-COMPOSE: every block contract holds (the chain premise inside each), every re-encoding's premises hold,
    the readout's every pair margin is positive and finite (against every token, or the declared rivals)."""
    if readout is None:
        raise Refusal('blockwise-no-readout', 'the chain did not reach the last block')
    riv = np.ones(readout['margin_lo'].shape[0], bool)
    if rivals is not None:
        riv[:] = False
        riv[list(rivals)] = True
    riv[readout['top']] = False
    m = readout['margin_lo'][riv]
    least = float(np.min(np.where(np.isfinite(m), m, -np.inf)))
    em = {'contracts': Fraction(len(contract_verdicts)), 'contracts_failed': Fraction(sum((int(not v.holds) for v in contract_verdicts))), 'reencodings_failed': Fraction(sum((int(v is not None and (not v.holds)) for v in reencoding_verdicts))), 'min_margin_lo': Fraction(least) if np.isfinite(least) else Fraction(-1), 'nonfinite_margins': Fraction(int(np.sum(~np.isfinite(m)))), 'failed_component_verdicts': Fraction(len(led_all.failed)), 'premise_blas_tree': Fraction(1)}
    if native is not None:
        em.update(native.premises())
    return decide(_composed_kind(native), 'RC-BW-COMPOSE: repeated closure of the block contracts S_l -> Z_(l+1) subset S_(l+1), then FM.14/19', em, [('every block contract holds', 'contracts_failed', '==', 0), ("every re-encoding's premises hold", 'reencodings_failed', '==', 0), ('every pair margin positive', 'min_margin_lo', '>', 0), ('every margin finite', 'nonfinite_margins', '==', 0), ('every component verdict holds', 'failed_component_verdicts', '==', 0)], 'PREMISE (Z0) ASSUMED, NOT CHECKED' + ('; ' + native.notes() if native is not None else ''))

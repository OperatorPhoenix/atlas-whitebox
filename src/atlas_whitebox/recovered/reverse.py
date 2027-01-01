"""recovered/reverse.py -- THE DECISION-DIRECTION REVERSE BOUND AT A POINT (track X: lanes RV, RV2, RV3, RV4).

WHAT IT COMPUTES. For a declared program (GPT-2's FM.1-14, or an `archs.ArchProgram`: NeoX, Llama) at a point (token
ids, or a residual entering block 0, with an optional input box), a verdict that every rival's pair margin is positive,
for the real program F_R (`native=None`) or every member of the native class N (`native_bounds`). The margin's adjoint
along the float64 reference trajectory pairs each operation's injection (N's contact plus the point residual), each
operation's second-order remainder over the deviation ball, and the backward pass's own local residual; the deviation is
grouped over depth by the realized block Jacobians (a Gram majorant), never by products of per-block norms. Entry
points: `certify_reverse` (the certificate) and `issue` (one certificate recorded, with R1). `--recovered-reverse-check`
gates it (`_check_recovered_reverse.py`).

THE THEOREM: `mechanics/developments/RECOVERED_COMPUTATION_CORE_PROOFS.md` T5 (the Llama factors, `reverse_llama`: T6).
The names the code carries: RV1 the exact identity with any multipliers, RV2 the bound, RV3 the deviation grouped over
depth, RV4 the per-operation remainders, RV5 the spectral upper bound, RV6 every rival (`..._X_REVERSE_BOUND.md` §2);
RX1-RX5, `rx` (kinds `*-ii`, `..._X_REVERSE_BOUND_II.md` §2); RV3-1..7, RV3-1 and RV3-7 always on, the rest in
RV3_FACTORS (kinds `*-iii`, `..._X_REVERSE_BOUND_III.md` §2); RV4-1, the serial residual's centring defect, and the
SwiGLU half's K-error factor (`_k_carry_factor`; `..._X_REVERSE_BOUND_IV.md` §2.1, §8); LL1, the norm's exact remainder
(SD §2.2). Every refinement is the minimum with the base bound of the same quantity where RV's chain consumes it.

PREMISES. F_R: (A1) IEEE binary64 for the interval primitives; (Z0) every float product of the JVPs, the VJPs, the Gram
recursion and the realized maps a summation tree of IEEE operations. N adds the class's (A2)-(A4) (its exp, tanh, erf
and pow budgets emitted as premises). THE LIBRARY ELEMENTARY FUNCTIONS within a declared slack: `math.log2` and
`math.exp2` in `spectral_upper` (1e-12 (|lg| + 1) on the exponent), `np.exp` in `_exp_up` (1e-15 relative), the powers
`** -3.5` and `** -2.5` in `rms_remainder_parts` (1e-12 relative). The Jacobian's ingredients (rho, the softmax rows,
f' at the point) come from the kernel's proven interval enclosures, never from a library's exp or tanh.

BLIND CLASS. A verdict is about the weights this process loaded at the declared point. The reference trajectory, the
multipliers, the kept rivals and the realized Jacobians are tightness choices: soundness rests on RV1 holding for ANY of
them and on each bound being an upper bound, rounded up. No hooks; no ablation; no per-unit statement.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import math
import time
from fractions import Fraction
import numpy as np
from . import composer as CP
NB = _wb_import_optional('atlas_whitebox.recovered.native_bounds', extra='optional')
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
decide = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'decide', extra='optional')
_up, _dn, _imul, _fmag, _uplin, _lin, _prods = (CP._up, CP._dn, CP._imul, CP._fmag, CP._uplin, CP._lin, CP._prods)
_DROP = set()

def _gam(n: int) -> float:
    return NB.float_up(NB.gamma(int(n)))

def _absfix(n: int) -> float:
    """A computed sum of n nonnegative terms underestimates the exact one by at most a factor 1 - gamma_n."""
    return NB.float_up(1 / (1 - NB.gamma(int(n))))

def fro_up(X) -> float:
    """An upper bound of ||X||_F (Z0: any tree for the sum of squares)."""
    X = np.asarray(X, np.float64)
    if X.size == 0:
        return 0.0
    s = float(np.sum(X * X))
    return float(_up(math.sqrt(_up(s * _absfix(X.size + 1)))))

def _row_up(X):
    """Per-row upper bounds of ||x||_2 over the last axis (`fro_up`'s bound row by row: the squares and their sum)."""
    X = np.asarray(X, np.float64)
    return _up(np.sqrt(_up(np.sum(X * X, -1) * _absfix(X.shape[-1] + 1))))

def spectral_upper(A, J: int=8) -> float:
    """An upper bound of rho(A) (>= lambda_max) for a symmetric float matrix A, by rho(A)^k <= ||A^k||_F at k = 2^J
    (RV5): repeated squaring with exact power-of-two rescaling and the products' running error (Z0). Tight to within
    rank^(2^-(J+1))."""
    A = np.asarray(A, np.float64)
    n = A.shape[0]
    nf = fro_up(A)
    if nf == 0.0:
        return 0.0
    if not np.isfinite(nf):
        return math.inf
    e = math.frexp(nf)[1]
    X = np.ldexp(A, -e)
    S, E = (0, 0.0)
    g = _gam(n)
    for _ in range(J):
        x = fro_up(X)
        E = float(_up(_up(g * _up(x * x)) + _up(E * _up(2.0 * x + E))))
        X = X @ X
        S *= 2
        y = fro_up(X)
        if y == 0.0:
            return float(_up(math.ldexp(_up(E), e)))
        s = math.frexp(y)[1]
        X = np.ldexp(X, -s)
        E = float(_up(math.ldexp(E, -s) + 2.0 ** (-1074)))
        S += s
    k = 2 ** J
    top = float(_up(fro_up(X) + E))
    lg = (S + math.log2(top)) / k + e
    return float(_up(float(np.exp2(lg + 1e-12 * (abs(lg) + 1.0)))))

def norm_upper(M, J: int=8) -> float:
    """An upper bound of ||M||_2: lambda_max of the smaller Gram matrix (symmetrized) plus its rounding (Weyl)."""
    M = np.asarray(M, np.float64)
    if M.size == 0:
        return 0.0
    G = M.T @ M if M.shape[1] <= M.shape[0] else M @ M.T
    m = max(M.shape)
    Gs = 0.5 * (G + G.T)
    f2 = fro_up(M) ** 2
    lam = spectral_upper(Gs, J)
    lam = float(_up(_up(lam + _up(_gam(m + 2) * f2)) + _up(2.0 ** (-52) * fro_up(G))))
    return float(_up(math.sqrt(lam)))

class Net:
    """The declared program in one layout: per block the fused Q|K|V read (norm ln1, W [D, nq + 2 nkv]), the output
    write, the MLP norm-read and down write; the rotation plans; the GQA map; the final norm and U. `P` is the source
    program (its float interval backend supplies the point enclosures and the native constants)."""

    def __init__(self, P):
        from . import archs as AR
        self.P = P
        self.arch = isinstance(P, AR.ArchProgram)
        if self.arch:
            self.kind, self.norm, self.act, self.parallel = (P.arch, P.norm, P.act, P.parallel)
            self.NH, self.NKV, self.DH, self.rot = (P.NH, P.NKV, P.DH, P.rot)
            blocks = [{'ln1g': b['ln1g'], 'ln1b': b['ln1b'], 'W': np.concatenate([b['Wq'], b['Wkv']], 1), 'b': np.concatenate([b['bq'], b['bkv']]), 'apW': b['apW'], 'apb': b['apb'], 'ln2g': b['ln2g'], 'ln2b': b['ln2b'], 'fcW': b['fcW'], 'fcb': b['fcb'], 'pjW': b['pjW'], 'pjb': b['pjb']} for b in P.blocks]
            self.scale = 1.0 / math.sqrt(P.DH)
        else:
            if P.score_bias is not None or P.gelu_form != 'tanh' or (not P.causal) or (P.readout_bias is not None):
                raise Refusal('reverse-domain', "GPT-2's FM §3.1 domain: causal, no score bias, the tanh GELU, no readout bias")
            self.kind, self.norm, self.act, self.parallel = ('gpt2', 'ln', 'tanh', False)
            self.NH = self.NKV = P.NH
            self.DH, self.rot = (P.DH, 0)
            blocks = [{'ln1g': b['ln1g'], 'ln1b': b['ln1b'], 'W': b['caW'], 'b': b['cab'], 'apW': b['apW'], 'apb': b['apb'], 'ln2g': b['ln2g'], 'ln2b': b['ln2b'], 'fcW': b['fcW'], 'fcb': b['fcb'], 'pjW': b['pjW'], 'pjb': b['pjb']} for b in P.blocks]
            self.scale = 1.0 / math.sqrt(P.DH)
        self.blocks = blocks
        self.L, self.D, self.eps = (len(blocks), P.D, P.eps_f)
        self.rep = self.NH // self.NKV
        self.nq, self.nkv = (self.NH * self.DH, self.NKV * self.DH)
        self.gidx = np.arange(self.NH) // self.rep
        self.F = blocks[0]['pjW'].shape[0] if blocks else 0
        self.U, self.lnfg, self.lnfb = (P.U, P.lnfg, P.lnfb)
        r = np.sqrt(np.float64(self.DH))
        self.rs = (_dn(1.0 / _up(r)), _up(1.0 / _dn(r)))
        self.sc_rad = float(_up(max(abs(self.scale - self.rs[0]), abs(self.rs[1] - self.scale))))
        self.sc_err = self._scale_err()
        self._norms = {}
        self._abs = {}
        self.nround = 4 * max(self.D, 2 * self.F, self.nq + 2 * self.nkv, self.DH, 16) + 64
        self.gam = _gam(self.nround)
        self.fix = _absfix(self.nround)

    def _scale_err(self) -> float:
        """RV3-1: an upper bound of |c - c^| (c = 1/sqrt(d_h) the real scale, c^ = self.scale the L-chain's): exactly 0.0
        when c^ is c (c^^2 d_h = 1 in rationals), else sc_rad, the enclosure's radius about c^."""
        return 0.0 if Fraction(self.scale) ** 2 * int(self.DH) == 1 else self.sc_rad

    def cover_keys(self, T):
        """(S1) the per-operation index of the JVP and VJP covers the softmax rows' and the blend's T-term sums too:
        nround = 4 max(widths, T + 3) + 64, unchanged while T + 3 is below every width."""
        n = 4 * max(self.D, 2 * self.F, self.nq + 2 * self.nkv, self.DH, 16, int(T) + 3) + 64
        if n != self.nround:
            self.nround, self.gam, self.fix = (n, _gam(n), _absfix(n))

    def set_scale(self, s: float):
        """The L-chain's float score scale as a tightness choice (RV1 holds for any L-chain; the gate's plant): c^ = s,
        with sc_rad and sc_err re-enclosing |c - c^| against the real c = 1/sqrt(d_h)."""
        self.scale = float(s)
        self.sc_rad = float(_up(max(abs(self.scale - self.rs[0]), abs(self.rs[1] - self.scale))))
        self.sc_err = self._scale_err()

    def gnorm(self, l, key, gkey, sl=None):
        """RV3-2: certified ||diag(gamma) W|| of a norm-read (gamma the norm's gain, W the read or its column slice): the
        realized carriage of the normalized coordinates' remainder, the products' rounding added; cached."""
        k = (l, 'g' + key, None if sl is None else (sl.start, sl.stop))
        if k not in self._norms:
            W = self.blocks[l][key] if sl is None else self.blocks[l][key][:, sl]
            g = self.blocks[l][gkey]
            M = W * g[:, None]
            self._norms[k] = float(_up(norm_upper(M) + _gam(2) * fro_up(np.abs(M))))
        return self._norms[k]

    def reads(self, l):
        """The kernel's float read structures for block l (`composer.Program._fread`), cached."""
        if ('reads', l) in self._abs:
            return self._abs['reads', l]
        b = self.blocks[l]
        self._abs['reads', l] = (CP.Program._fread(b['ln1g'], b['ln1b'], b['W'], b['b']), CP._FAff(b['apW'], self.absw(l, 'apW'), b['apb'], np.abs(b['apb'])), CP.Program._fread(b['ln2g'], b['ln2b'], b['fcW'], b['fcb']), CP._FAff(b['pjW'], self.absw(l, 'pjW'), b['pjb'], np.abs(b['pjb'])))
        return self._abs['reads', l]

    def absw(self, l, key):
        """|W| of a block weight, cached."""
        k = (l, key)
        if k not in self._abs:
            self._abs[k] = np.abs(self.blocks[l][key])
        return self._abs[k]

    def wnorm_slice(self, l, sl, key='W', J=8):
        """Certified ||W[:, sl]||_2 of a block weight's column slice (default the fused read; RV5 with J squarings),
        cached."""
        k = (l, key, sl.start, sl.stop, J)
        if k not in self._norms:
            self._norms[k] = norm_upper(self.blocks[l][key][:, sl], J)
        return self._norms[k]

    def wnorm_slice_rows(self, l, h):
        """Certified ||W_O,h||_2, head h's rows of the output write (RV2's RX3), cached."""
        k = (l, 'apW', h)
        if k not in self._norms:
            self._norms[k] = norm_upper(self.blocks[l]['apW'][h * self.DH:(h + 1) * self.DH, :])
        return self._norms[k]

    def wnorm(self, l, key):
        """Certified ||W||_2 of a block weight (RV5), cached."""
        k = (l, key)
        if k not in self._norms:
            self._norms[k] = norm_upper(self.blocks[l][key])
        return self._norms[k]

    def backend(self, native, led, T):
        """The kernel's float interval backend of this program (B = T rows): its point enclosures and native constants."""
        from . import archs as AR
        if self.arch:
            return AR._FloatArch(self.P, native, led, T, T)
        return CP._Float(self.P, native, led, T, T)

    def rope_tables(self, T):
        """Per position t: (idx, partner, cv [T, r], sv [T, r]) for the Q and K slices of the fused read, or None."""
        if not self.rot:
            return None
        P = self.P
        out = {}
        for part, plan, off in (('q', P.plan_q, 0), ('k', P.plan_k, self.nq)):
            cv = np.stack([P.rope_at(t, plan)[0] for t in range(T)])
            sv = np.stack([P.rope_at(t, plan)[1] for t in range(T)])
            out[part] = (plan[0] + off, plan[1] + off, cv, sv)
        return out

    def embed(self, ids):
        """FM.1 / FM.41 / FM.55 at the point: (x^ [T, D], the exact embedding's enclosure (lo, hi), the add's presence)."""
        ids = list(ids)
        if self.arch:
            if self.P.wte is None:
                raise Refusal('no-embedding', 'a declared program without an input embedding')
            x = np.asarray(self.P.wte[ids], np.float64).copy()
            return (x, (x, x), False)
        w, p = (self.P.wte[ids], self.P.wpe[:len(ids)])
        x = w + p
        return (x, (_dn(w + p), _up(w + p)), True)

class NetLean(Net):
    """`Net` with its per-block caches (|W| and the read structures) holding one block at a time: the same values,
    recomputed when a pass returns to a block (memory; the arithmetic is Net's). Lane SD's (`reverse_llama`), moved here
    by lane RV3 (SD §10's hook)."""

    def __init__(self, P):
        super().__init__(P)
        self._cur = None

    def _keep(self, l):
        if self._cur != l:
            self._abs = {k: v for k, v in self._abs.items() if (k[1] if k[0] == 'reads' else k[0]) == l}
            self._cur = l

    def absw(self, l, key):
        self._keep(l)
        return super().absw(l, key)

    def reads(self, l):
        self._keep(l)
        return super().reads(l)

def _norm_parts(net, x, g, b):
    """(rho [T], z [T, D] the normalized, h [T, D] = z g + b) as float64, the kernel's norm form."""
    xc = x - x.mean(-1, keepdims=True) if net.norm == 'ln' else x
    rho = 1.0 / np.sqrt((xc * xc).mean(-1) + net.eps)
    z = xc * rho[:, None]
    return (rho, z, z * g + b)

def _rope_apply(qkv, tabs):
    y = qkv.copy()
    for part in ('q', 'k'):
        idx, par, cv, sv = tabs[part]
        y[..., idx] = qkv[..., idx] * cv + qkv[..., par] * sv
    return y

def _gelu_np(x, act):
    if act == 'tanh':
        return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))
    erf = _wb_from_optional_one('scipy.special', 'erf', extra='symbolic')
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))

def trajectory(net: Net, X0, inject=None):
    """The float64 reference values of every operation, block by block, at the point X0 [T, D] entering block 0.
    `inject(l, key, value)` (a planted execution, the gate's): returns the value with an injection added."""
    J = inject if inject is not None else lambda l, k, v: v
    x = np.asarray(X0, np.float64)
    T = x.shape[0]
    tabs = net.rope_tables(T)
    mask = np.triu(np.ones((T, T), bool), 1)
    out = []
    for l, b in enumerate(net.blocks):
        r = {'x': x}
        r['rho1'], r['z1'], h1 = _norm_parts(net, x, b['ln1g'], b['ln1b'])
        r['qkv'] = J(l, 'qkv', h1 @ b['W'] + b['b'])
        r['qkvr'] = J(l, 'qkvr', _rope_apply(r['qkv'], tabs)) if tabs else r['qkv']
        Q = r['qkvr'][:, :net.nq].reshape(T, net.NH, net.DH)
        K = r['qkvr'][:, net.nq:net.nq + net.nkv].reshape(T, net.NKV, net.DH)[:, net.gidx]
        V = r['qkvr'][:, net.nq + net.nkv:].reshape(T, net.NKV, net.DH)[:, net.gidx]
        s = np.einsum('thd,shd->hts', Q, K, optimize=True) * net.scale
        s = np.where(mask[None], -np.inf, J(l, 's', np.where(mask[None], 0.0, s)))
        m = s.max(-1, keepdims=True)
        e = np.exp(s - m)
        p = J(l, 'p', e / e.sum(-1, keepdims=True)) * ~mask[None]
        r['s'], r['p'] = (s, p)
        r['z'] = J(l, 'z', np.einsum('hts,shd->thd', p, V, optimize=True).reshape(T, net.nq))
        r['a'] = J(l, 'a', r['z'] @ b['apW'] + b['apb'])
        r['xm'] = J(l, 'xm', x + r['a'])
        in2 = x if net.parallel else r['xm']
        r['rho2'], r['z2'], h2 = _norm_parts(net, in2, b['ln2g'], b['ln2b'])
        r['pre'] = J(l, 'pre', h2 @ b['fcW'] + b['fcb'])
        if net.act == 'swiglu':
            g = r['pre'][:, :net.F]
            r['sg'] = J(l, 'sg', g / (1.0 + np.exp(-g)))
            r['act'] = J(l, 'act', r['sg'] * r['pre'][:, net.F:])
        else:
            r['act'] = J(l, 'act', _gelu_np(r['pre'], net.act))
        r['mo'] = J(l, 'mo', r['act'] @ b['pjW'] + b['pjb'])
        r['y'] = J(l, 'y', r['xm'] + r['mo'])
        out.append(r)
        x = r['y']
    return (out, tabs)

def _final_parts(net, xF):
    rho, z, h = _norm_parts(net, xF[None], net.lnfg, net.lnfb)
    return (rho[0], z[0], h[0])

def _dist(v, lo, hi):
    """|v - f| <= this for every f in [lo, hi] (rounded up)."""
    return _up(np.maximum(_up(v - lo), _up(hi - v)))

def _row_softmax_iv(s_row, C):
    lo, hi = CP._softmax_rows(s_row, s_row, C)
    return (lo, hi)

def point_residuals(net: Net, tr, tabs, beR):
    """Per block and op: r^ >= |x^_k - f_k(x^_par)| coordinatewise (the kernel's interval primitives at the point), and
    the Jacobian ingredients' enclosures (rho, the centred vector, f' at the point). Refuses on any refusal code."""
    C = getattr(beR, 'XC', beR.C)
    out = []
    T = tr[0]['x'].shape[0]
    for l, r in enumerate(tr):
        Rq, Ra, Rf, Rp = net.reads(l)
        q = {}
        x = r['x']
        xlo, xhi, rlo, rhi = beR._centre((x, x))
        q['rho1'] = (rlo, rhi, xlo, xhi)
        lo, hi = beR.ln_read((x, x), Rq)
        q['qkv'] = _dist(r['qkv'], lo, hi)
        if tabs:
            from .archs import rope_box
            rr = np.zeros_like(r['qkv'])
            for part in ('q', 'k'):
                idx, par, cv, sv = tabs[part]
                for t in range(T):
                    a, b2 = rope_box(r['qkv'][t:t + 1], r['qkv'][t:t + 1], cv[t], sv[t], idx, par, None)
                    rr[t, idx] = _dist(r['qkvr'][t, idx], a[0, idx], b2[0, idx])
            q['qkvr'] = rr
        Qr = r['qkvr'][:, :net.nq].reshape(T, net.NH, net.DH)
        Kr = r['qkvr'][:, net.nq:net.nq + net.nkv].reshape(T, net.NKV, net.DH)
        Vr = r['qkvr'][:, net.nq + net.nkv:].reshape(T, net.NKV, net.DH)
        rs, rp = (np.zeros_like(r['s']), np.zeros_like(r['p']))
        rs[np.isinf(r['s'])] = 0.0
        rz = np.zeros((T, net.NH, net.DH))
        for h in range(net.NH):
            g = net.gidx[h]
            alo, ahi, _ = _prods([((Qr[:, h, c:c + 1], Qr[:, h, c:c + 1]), (Kr[None, :, g, c], Kr[None, :, g, c])) for c in range(net.DH)])
            slo, shi = _imul(alo, ahi, *net.rs)
            for t in range(T):
                rs[h, t, :t + 1] = _dist(r['s'][h, t, :t + 1], slo[t, :t + 1], shi[t, :t + 1])
                plo, phi = _row_softmax_iv(r['s'][h, t:t + 1, :t + 1], C)
                rp[h, t, :t + 1] = _dist(r['p'][h, t, :t + 1], plo[0], phi[0])
                pt = r['p'][h, t, :t + 1]
                zlo, zhi, _ = _prods([((pt[s:s + 1], pt[s:s + 1]), (Vr[s, g], Vr[s, g])) for s in range(t + 1)])
                zt = r['z'][t].reshape(net.NH, net.DH)[h]
                rz[t, h] = _dist(zt, zlo, zhi)
        q['s'], q['p'], q['z'] = (rs, rp, rz.reshape(T, net.nq))
        lo, hi, _ = _lin(r['z'], r['z'], Ra.W, Ra.absW)
        q['a'] = _dist(r['a'], _dn(lo + Ra.b), _up(hi + Ra.b))
        q['xm'] = _dist(r['xm'], _dn(x + r['a']), _up(x + r['a']))
        in2 = x if net.parallel else r['xm']
        xlo, xhi, rlo, rhi = beR._centre((in2, in2))
        q['rho2'] = (rlo, rhi, xlo, xhi)
        lo, hi = beR.ln_read((in2, in2), Rf)
        q['pre'] = _dist(r['pre'], lo, hi)
        if net.act == 'swiglu':
            from .archs import silu_interval, silu_derivative
            g = r['pre'][:, :net.F]
            lo, hi = silu_interval(g, g, C)
            q['sg'] = _dist(r['sg'], lo, hi)
            u = r['pre'][:, net.F:]
            lo, hi = _imul(r['sg'], r['sg'], u, u)
            q['act'] = _dist(r['act'], lo, hi)
            q['dact'] = silu_derivative(g, g, C)
        else:
            if net.act == 'tanh':
                from .affine import gelu_tanh_derivative
                lo, hi = CP._gelu_tanh_interval(r['pre'], r['pre'], C)
                q['dact'] = gelu_tanh_derivative(r['pre'], r['pre'], C)
            else:
                from .archs import gelu_erf_derivative, gelu_erf_interval
                lo, hi = gelu_erf_interval(r['pre'], r['pre'], C)
                q['dact'] = gelu_erf_derivative(r['pre'], r['pre'], C)
            q['act'] = _dist(r['act'], lo, hi)
        lo, hi, _ = _lin(r['act'], r['act'], Rp.W, Rp.absW)
        q['mo'] = _dist(r['mo'], _dn(lo + Rp.b), _up(hi + Rp.b))
        q['y'] = _dist(r['y'], _dn(r['xm'] + r['mo']), _up(r['xm'] + r['mo']))
        if np.any(beR.code):
            raise Refusal('reverse-point-refusal', f"block {l}: {set(beR.reasons()) - {''}}")
        out.append(q)
    return out

def _nr_jvp(net, dx, a, rho, z, g, W, absW):
    """Norm-read: dy = (rho g (.) (C dx - z (z . C dx) / D)) W; the abs map applied to a = e + gamma |dx|."""
    D = z.shape[-1]
    c = dx - dx.mean(-1, keepdims=True) if net.norm == 'ln' else dx
    t = np.einsum('btd,td->bt', c, z, optimize=True) / D
    dh = (c - z[None] * t[..., None]) * (rho[:, None] * g)[None]
    if a is None:
        return (dh @ W, None)
    ac = a + a.mean(-1, keepdims=True) if net.norm == 'ln' else a
    az = np.abs(z)
    at = np.einsum('btd,td->bt', ac, az, optimize=True) / D
    ah = (ac + az[None] * at[..., None]) * (rho[:, None] * np.abs(g))[None]
    return (dh @ W, ah @ absW * net.fix)

def _rope_jvp(dx, a, tabs):
    y = dx.copy()
    ya = None if a is None else a.copy()
    for part in ('q', 'k'):
        idx, par, cv, sv = tabs[part]
        y[..., idx] = dx[..., idx] * cv + dx[..., par] * sv
        if a is not None:
            ya[..., idx] = a[..., idx] * np.abs(cv) + a[..., par] * np.abs(sv)
    return (y, ya)

def block_jvp(net, l, r, q, tabs, dX, track: bool=True, nodes: bool=False):
    """The tangents dX [B, T, D] through block l's chain of L_k along the reference values: (dY [B, T, D], the running
    error bound EY >= |dY - Bt_l dX| when `track`, else None); `nodes`: also {value: (tangent, error bound)} for the
    scores, the softmax rows, the blend and the attention residual (RV3's realized intra-block part)."""
    b = net.blocks[l]
    T = dX.shape[1]
    g = net.gam
    A = (lambda dv, ev: (ev if ev is not None else 0.0) + g * np.abs(dv)) if track else lambda dv, ev: None
    ex = np.zeros_like(dX) if track else None
    dqkv, eqkv = _nr_jvp(net, dX, A(dX, ex), r['rho1'], r['z1'], b['ln1g'], b['W'], net.absw(l, 'W'))
    if tabs:
        dqkv, eqkv = _rope_jvp(dqkv, A(dqkv, eqkv), tabs)
    B = dX.shape[0]
    Q = r['qkvr'][:, :net.nq].reshape(T, net.NH, net.DH)
    Kh = r['qkvr'][:, net.nq:net.nq + net.nkv].reshape(T, net.NKV, net.DH)[:, net.gidx]
    Vh = r['qkvr'][:, net.nq + net.nkv:].reshape(T, net.NKV, net.DH)[:, net.gidx]
    dQ = dqkv[..., :net.nq].reshape(B, T, net.NH, net.DH)
    dK = dqkv[..., net.nq:net.nq + net.nkv].reshape(B, T, net.NKV, net.DH)[:, :, net.gidx]
    dV = dqkv[..., net.nq + net.nkv:].reshape(B, T, net.NKV, net.DH)[:, :, net.gidx]
    keep = ~np.triu(np.ones((T, T), bool), 1)
    ds = (np.einsum('bthd,shd->bhts', dQ, Kh, optimize=True) + np.einsum('thd,bshd->bhts', Q, dK, optimize=True)) * net.scale * keep
    p = r['p']
    dp = p[None] * (ds - (p[None] * ds).sum(-1, keepdims=True))
    dz = (np.einsum('bhts,shd->bthd', dp, Vh, optimize=True) + np.einsum('hts,bshd->bthd', p, dV, optimize=True)).reshape(B, T, net.nq)
    da = dz @ b['apW']
    if track:
        aq = A(dqkv, eqkv)
        aQ = aq[..., :net.nq].reshape(B, T, net.NH, net.DH)
        aK = aq[..., net.nq:net.nq + net.nkv].reshape(B, T, net.NKV, net.DH)[:, :, net.gidx]
        aV = aq[..., net.nq + net.nkv:].reshape(B, T, net.NKV, net.DH)[:, :, net.gidx]
        es = (np.einsum('bthd,shd->bhts', aQ, np.abs(Kh), optimize=True) + np.einsum('thd,bshd->bhts', np.abs(Q), aK, optimize=True)) * abs(net.scale) * keep * net.fix
        a_s = A(ds, es)
        ep = p[None] * (a_s + (p[None] * a_s).sum(-1, keepdims=True)) * net.fix
        a_p = A(dp, ep)
        ez = (np.einsum('bhts,shd->bthd', a_p, np.abs(Vh), optimize=True) + np.einsum('hts,bshd->bthd', p, aV, optimize=True)).reshape(B, T, net.nq) * net.fix
        ea = A(dz, ez) @ net.absw(l, 'apW') * net.fix
        exm = (A(dX, ex) + A(da, ea)) * net.fix
    dxm = dX + da
    din = dX if net.parallel else dxm
    ein = (ex if net.parallel else exm) if track else None
    dpre, epre = _nr_jvp(net, din, A(din, ein), r['rho2'], r['z2'], b['ln2g'], b['fcW'], net.absw(l, 'fcW'))
    gp = r['dact_mid']
    if net.act == 'swiglu':
        F = net.F
        up, sg = (r['pre'][:, F:], r['sg'])
        dsg = gp[None] * dpre[..., :F]
        dact = dsg * up[None] + sg[None] * dpre[..., F:]
        if track:
            ap = A(dpre, epre)
            esg = np.abs(gp)[None] * ap[..., :F] * net.fix
            eact = (A(dsg, esg) * np.abs(up)[None] + np.abs(sg)[None] * ap[..., F:]) * net.fix
    else:
        dact = gp[None] * dpre
        if track:
            eact = np.abs(gp)[None] * A(dpre, epre) * net.fix
    dmo = dact @ b['pjW']
    dY = dxm + dmo
    if not track:
        return (dY, None)
    emo = A(dact, eact) @ net.absw(l, 'pjW') * net.fix
    EY = (A(dxm, exm) + A(dmo, emo)) * net.fix
    if nodes:
        return (dY, EY, {'s': (ds, es), 'p': (dp, ep), 'z': (dz, ez), 'xm': (dxm, exm)})
    return (dY, EY)

def _nr_vjp(net, gy, rho, z, g, W, absW):
    """The transpose of `_nr_jvp` on gy [R, T, Dout]: (g_x, its local residual bound, ||g (.) W g_y|| per position)."""
    D = z.shape[-1]
    wv = gy @ W.T
    w = wv * (rho[:, None] * g)[None]
    t = np.einsum('rtd,td->rt', w, z, optimize=True) / D
    u = w - z[None] * t[..., None]
    gx = u - u.mean(-1, keepdims=True) if net.norm == 'ln' else u
    aw = np.abs(gy) @ absW.T * (rho[:, None] * np.abs(g))[None]
    az = np.abs(z)
    au = aw + az[None] * (np.einsum('rtd,td->rt', aw, az, optimize=True) / D)[..., None]
    ag = au + au.mean(-1, keepdims=True) if net.norm == 'ln' else au
    res = net.gam * ag * net.fix
    gh = np.sqrt(((wv * g[None, None]) ** 2).sum(-1)) * (1 + 4 * net.gam) + net.gam * np.sqrt(((aw / rho[None, :, None]) ** 2).sum(-1)) * net.fix
    return (gx, res, gh)

def block_vjp(net, l, r, tabs, gY):
    """The adjoints of block l's values from gY [R, T, D] at its output: a dict of every value's multiplier, the
    VJP's local residual bound at each value (RV1's rho_j), and the pairing norms ||g (.) W g_y|| of its norm-reads."""
    b = net.blocks[l]
    T = gY.shape[1]
    R = gY.shape[0]
    G, RES = ({}, {})
    gam, fix = (net.gam, net.fix)
    G['y'] = gY
    G['mo'] = gY
    gact = gY @ b['pjW'].T
    RES['act'] = gam * (np.abs(gY) @ net.absw(l, 'pjW').T) * fix
    G['act'] = gact
    gp = r['dact_mid']
    F = net.F
    if net.act == 'swiglu':
        up, sg = (r['pre'][:, F:], r['sg'])
        gsg = gact * up[None]
        G['sg'] = gsg
        RES['sg'] = gam * np.abs(gact) * np.abs(up)[None] * fix
        gpre = np.concatenate([gp[None] * gsg, gact * sg[None]], -1)
        RES['pre'] = gam * np.concatenate([np.abs(gp)[None] * np.abs(gsg), np.abs(gact) * np.abs(sg)[None]], -1) * fix
    else:
        gpre = gp[None] * gact
        RES['pre'] = gam * np.abs(gpre) * fix
    G['pre'] = gpre
    gin2, res2, gh2 = _nr_vjp(net, gpre, r['rho2'], r['z2'], b['ln2g'], b['fcW'], net.absw(l, 'fcW'))
    G['gh_fc'] = gh2
    if net.parallel:
        gxm = gY
        RES['xm'] = np.zeros_like(gY)
    else:
        gxm = gY + gin2
        RES['xm'] = (res2 + gam * (np.abs(gY) + np.abs(gin2))) * fix
    G['xm'] = gxm
    G['a'] = gxm
    gz = gxm @ b['apW'].T
    RES['z'] = gam * (np.abs(gxm) @ net.absw(l, 'apW').T) * fix
    G['z'] = gz
    Q = r['qkvr'][:, :net.nq].reshape(T, net.NH, net.DH)
    Kh = r['qkvr'][:, net.nq:net.nq + net.nkv].reshape(T, net.NKV, net.DH)[:, net.gidx]
    Vh = r['qkvr'][:, net.nq + net.nkv:].reshape(T, net.NKV, net.DH)[:, net.gidx]
    keep = ~np.triu(np.ones((T, T), bool), 1)
    gzh = gz.reshape(R, T, net.NH, net.DH)
    p = r['p']
    gpat = np.einsum('rthd,shd->rhts', gzh, Vh, optimize=True) * keep
    RES['p'] = gam * np.einsum('rthd,shd->rhts', np.abs(gzh), np.abs(Vh), optimize=True) * keep * fix
    gvh = np.einsum('hts,rthd->rshd', p, gzh, optimize=True)
    G['p'] = gpat
    gs = p[None] * (gpat - (p[None] * gpat).sum(-1, keepdims=True))
    RES['s'] = gam * p[None] * (np.abs(gpat) + (p[None] * np.abs(gpat)).sum(-1, keepdims=True)) * fix
    G['s'] = gs
    gq = np.einsum('rhts,shd->rthd', gs, Kh, optimize=True) * net.scale
    gkh = np.einsum('rhts,thd->rshd', gs, Q, optimize=True) * net.scale
    agq = np.einsum('rhts,shd->rthd', np.abs(gs), np.abs(Kh), optimize=True) * abs(net.scale)
    agk = np.einsum('rhts,thd->rshd', np.abs(gs), np.abs(Q), optimize=True) * abs(net.scale)
    agv = np.einsum('hts,rthd->rshd', p, np.abs(gzh), optimize=True)
    gk = np.zeros((R, T, net.NKV, net.DH))
    gv = np.zeros((R, T, net.NKV, net.DH))
    ak, av = (np.zeros_like(gk), np.zeros_like(gv))
    for h in range(net.NH):
        gk[:, :, net.gidx[h]] += gkh[:, :, h]
        gv[:, :, net.gidx[h]] += gvh[:, :, h]
        ak[:, :, net.gidx[h]] += agk[:, :, h]
        av[:, :, net.gidx[h]] += agv[:, :, h]
    gqkvr = np.concatenate([gq.reshape(R, T, net.nq), gk.reshape(R, T, net.nkv), gv.reshape(R, T, net.nkv)], -1)
    RES['qkvr'] = gam * np.concatenate([agq.reshape(R, T, net.nq), ak.reshape(R, T, net.nkv), av.reshape(R, T, net.nkv)], -1) * (T + net.DH + 4) * fix
    G['qkvr'] = gqkvr
    if tabs:
        gqkv = gqkvr.copy()
        RES['qkv'] = np.zeros_like(gqkv)
        for part in ('q', 'k'):
            idx, par, cv, sv = tabs[part]
            yb = gqkvr[..., idx]
            gqkv[..., idx] = yb * cv
            gqkv[..., par] += yb * sv
            RES['qkv'][..., idx] += gam * np.abs(yb) * np.abs(cv) * fix
            RES['qkv'][..., par] += gam * (np.abs(yb) * np.abs(sv) + np.abs(gqkv[..., par])) * fix
    else:
        gqkv = gqkvr
    G['qkv'] = gqkv
    gx1, res1, gh1 = _nr_vjp(net, gqkv, r['rho1'], r['z1'], b['ln1g'], b['W'], net.absw(l, 'W'))
    G['gh_qkv'] = gh1
    gX = gx1 + gxm
    resX = res1 + gam * (np.abs(gx1) + np.abs(gxm))
    if net.parallel:
        gX = gX + gin2
        resX = resX + res2 + gam * (np.abs(gX) + np.abs(gin2))
    RES['x'] = resX * fix
    G['x'] = gX
    return (G, RES)

def _centering_F2(beN, xbox):
    """RV3-7: per row an upper bound of ||F||_2, F_i >= |xc_nat,i - (C x)_i| the native centred coordinate's distance
    from the EXACT centring (`native_bounds` (i)-(ii): E_mu (1 + u) + u |xc_i| at the input box), computed as
    `composer._Float._centre` computes it."""
    lo, hi = xbox
    D = lo.shape[-1]
    mlo = _dn(CP._sum_bounds(lo)[0] / D)[..., None]
    mhi = _up(CP._sum_bounds(hi)[1] / D)[..., None]
    xlo, xhi = (_dn(lo - mhi), _up(hi - mlo))
    Emu = NB.ln_mu(beN.A, beN.ln, CP._nsum(_fmag(lo, hi), True))[..., None]
    F = NB.ln_center(beN.A, Emu, _fmag(xlo, xhi))
    return _up(np.sqrt(_up(np.sum(_sq(F), -1) * _absfix(D + 1))))

def _nr_contact(beN, net, xbox, R):
    """`_Float.ln_read`'s native widening at the input box: the norm-then-read contact per output (rows = positions).
    RV3-7 (Codex's CC1, `codex/source-internal-carry` @ `b4a1233e37`, CENTERING_CONTACT.md): `NB.ln_row` bounds the native
    read against the real read of the NATIVE centred vector z_nat, R(z_nat); the real operation here is the read of
    the EXACT centring, R(C x) (the composer widens its centred box first and evaluates R over it; this standalone
    contact does not), so for LayerNorm the contact adds |R_j(z_nat) - R_j(C x)| <= rho* ||gamma (.) W_j||_2 ||F||_2 per
    output j: the FULL consumer column (the native centring error is not centred, so no projection), rho* the bound of
    rho on the widened centred box (it holds the segment from C x to z_nat), ||Dh|| <= rho (h(z) = z / sigma(z))."""
    A = beN.A
    xlo, xhi, rlo, rhi = beN._centre(xbox)
    D = xlo.shape[-1]
    H, Hh = NB.ln_row(A, beN.ln, _fmag(xlo, xhi), rhi[:, None], R.gabs, R.babs)
    con = A.add(_uplin(NB.read_weight(A, D + 1, H, Hh), R.absW), NB.read_tail(A, D + 1, R.cabs, D))
    if net.norm == 'ln' and 'centering-contact' not in _DROP:
        M = R.W * R.g[:, None]
        cn = _up(np.sqrt(_up(np.sum(M * M, 0) * _absfix(D + 1))) * (1 + 2.0 ** (-51)))
        con = A.add(con, _up(_up(rhi[:, None] * cn[None, :]) * _centering_F2(beN, xbox)[:, None]))
    return con

def _box(v, d):
    """The coordinate box [v - d, v + d] for a per-row l2 radius d [rows]."""
    dd = np.asarray(d, np.float64)
    while dd.ndim < v.ndim:
        dd = dd[..., None]
    return (_dn(v - dd), _up(v + dd))

def _sq(x):
    return _up(x * x)

def _rho_ball(rhi, eps, d, D):
    """rho_max over the ball of l2 radius d about the reference row: sigma moves by at most d / sqrt(D)."""
    s2 = _dn(_dn(1.0 / _up(rhi * rhi)) - eps)
    sig = np.sqrt(np.maximum(0.0, s2))
    sm = np.maximum(0.0, _dn(sig - _up(d / math.sqrt(D))))
    return _up(1.0 / _dn(np.sqrt(_dn(sm * sm + eps))))

def _eps_nr(net, rho_iv, rho_fl, z_fl, xc_fl):
    """||J_h(x^) - L_h||_2 per row: the exact rho and centred vector against the float ones the L_k use. With
    J - L = (rho - rho^)(I - z^ z^T / D) C + rho (z^ z^T - z z^T) C / D, ||z^ z^T - z z^T|| <= dz (||z|| + ||z^||),
    ||z|| <= sqrt(D), and dz >= ||z - z^|| from z - z^ = (rho - rho^) x_c + rho^ (x_c - x^_c) + (rho^ x^_c - z^):
    unconditional."""
    rlo, rhi, xlo, xhi = rho_iv
    D = z_fl.shape[-1]
    drho = _dist(rho_fl, rlo, rhi)
    dxc = _row_up(_dist(xc_fl, xlo, xhi))
    zn = np.sqrt(np.sum(z_fl * z_fl, -1)) * 1.0000001
    xn = _up(np.sqrt(np.sum(xc_fl * xc_fl, -1)) * 1.0000001 + dxc)
    dz = _up(_up(drho * xn) + _up(rho_fl * dxc) + _up(2.0 ** (-52) * zn))
    return _up(_up(drho * _up(1.0 + zn * zn / D)) + _up(_up(rhi * _up(_up(math.sqrt(D)) + zn)) * dz / D))

def rms_r2_sup(rt, D, eta_hi):
    """LL1's exact quadratic supremum: an upper bound of sup ||z (3t^2/2 - e/2) - delta~ t|| over ||delta~|| <= rt (per
    row), for any 0 <= eta <= eta_hi (||z||^2 = D (1 - eta) <= D): (1/sqrt(D)) (max_a g(a))^(1/2), g(a) = 1/4 (r^2 - c a)^2
    + a (r^2 - a), a in [0, r^2], c = 1 - 3 eta_hi (r^2 - c a >= 0 grows as c falls, so c's floor is the worst)."""
    rt = np.asarray(rt, np.float64)
    r2 = _up(rt * rt)
    c = float(_dn(1.0 - _up(3.0 * float(eta_hi))))
    cand = [np.zeros_like(r2), r2]
    if c > -2.0:
        cand.append(np.clip(r2 / (2.0 + c), 0.0, r2))
    g = np.max([0.25 * (r2 - c * a) ** 2 + a * (r2 - a) for a in cand], axis=0)
    g = _up(g * (1 + 1e-12) + 4.0 * 2.0 ** (-52) * r2 * r2 * (1.0 + c * c) + 1e-300)
    return _up(np.sqrt(g) * (1 + 1e-15) / math.sqrt(D))

def rms_remainder_parts(rhi, d, D, eps):
    """LL1's two parts over ||C delta|| <= d per row, rhi >= rho = 1 / sigma(x) at the reference: (R2 the exact quadratic
    supremum, R3 the cubic rest's bound (Lagrange on f, f''' = -(15/8)(1 + s)^(-7/2)), ok: False where 2 r~ >= sqrt(D),
    the ball reaching sigma's floor)."""
    rt = _up(np.asarray(rhi, np.float64) * np.asarray(d, np.float64))
    eta_hi = float(np.max(_up(eps * _up(np.asarray(rhi) * np.asarray(rhi))))) if np.size(rhi) else 0.0
    R2 = rms_r2_sup(rt, D, eta_hi)
    sD = math.sqrt(D)
    tm = _up(rt / sD)
    e = _up(_up(rt * rt) / D)
    sm = _up(2.0 * tm + e)
    lo = _dn(1.0 - 2.0 * tm)
    ok = lo > 0
    los = np.where(ok, lo, 1.0)
    f3 = _up(_up(5.0 / 16.0 * los ** (-3.5)) * _up(sm ** 3)) * (1 + 1e-12)
    f2 = _up(_up(3.0 / 8.0 * los ** (-2.5)) * _up(sm * sm)) * (1 + 1e-12)
    R3 = _up(_up(sD * _up(_up(1.5 * tm * e) + _up(0.375 * e * e) + f3)) + _up(rt * _up(0.5 * e + f2)))
    return (R2, R3, ok)

def rms_remainder(rhi, d, D, eps):
    """LL1: an upper bound of ||n(x + delta) - n(x) - J_n(x) delta|| over ||C delta|| <= d per row (the exact quadratic
    supremum plus the cubic rest), rhi >= rho = 1 / sigma(x) at the reference. Infinite where 2 r~ >= sqrt(D) (the
    ball can reach sigma's floor)."""
    R2, R3, ok = rms_remainder_parts(rhi, d, D, eps)
    return np.where(ok, _up(R2 + R3), np.inf)

def _norm_rem(net, rho_iv, rho_fl, z_fl, x_in, d):
    """LL1 at one norm-read: the remainder of the normalized map over the per-position ball d, plus RV's ingredient term
    ||J_h(x^) - L_h|| d (the float rho and z the L_k use, `_eps_nr`)."""
    D = x_in.shape[-1]
    xc = x_in - x_in.mean(-1, keepdims=True) if net.norm == 'ln' else x_in
    epsh = _eps_nr(net, rho_iv, rho_fl, z_fl, xc)
    return _up(rms_remainder(rho_iv[1], d, D, net.eps) + _up(epsh * d))

def _mlp_half_x(net, l, r, t):
    """RX3/RX4 (RV2): the MLP half's L-chain at position t in the exact form `block_jvp` applies -- K_t = W_in^T
    diag(rho g) (I - z z^T / D) C (pre from the MLP input), M_t = W_out^T diag(the slopes at their interval midpoints)
    K_t -- as float matrices with bounds eK >= ||K - K_exact||_F and eM >= ||M - M_exact||_F (the L-chain is an exact
    real linear map defined by the float reference values; only the products round). Returns (K [F', D], eK, M [D, D],
    eM, the slopes gp)."""
    b = net.blocks[l]
    D = r['x'].shape[1]
    z = r['z2'][t]
    cz = z - z.mean() if net.norm == 'ln' else z
    Pm = (np.eye(D) - 1.0 / D if net.norm == 'ln' else np.eye(D)) - np.outer(z, cz) / D
    aP = (np.abs(np.eye(D) - 1.0 / D) if net.norm == 'ln' else np.eye(D)) + np.abs(np.outer(z, cz)) / D
    sc = b['ln2g'] * r['rho2'][t]
    Wg = b['fcW'].T * sc[None, :]
    K = Wg @ Pm
    eK = float(_up(_gam(3 * D + 8) * fro_up(np.abs(b['fcW']).T * np.abs(sc)[None, :]) * fro_up(aP)))
    gp = r['dact_mid'][t]
    if net.act == 'swiglu':
        F = net.F
        up, sg = (r['pre'][t, F:], r['sg'][t])
        Ja = gp[:, None] * up[:, None] * K[:F] + sg[:, None] * K[F:]
        eA = float(_up(_up(float(np.max(np.abs(gp * up))) + float(np.max(np.abs(sg)))) * eK + _gam(4) * fro_up(np.abs(K)) * (float(np.max(np.abs(gp * up))) + float(np.max(np.abs(sg))))))
    else:
        Ja = gp[:, None] * K
        eA = float(_up(float(np.max(np.abs(gp))) * eK + _gam(2) * fro_up(Ja)))
    M = b['pjW'].T @ Ja
    eM = float(_up(_up(fro_up(b['pjW']) * eA) + _up(_gam(Ja.shape[0] + 2) * fro_up(net.absw(l, 'pjW').T) * fro_up(np.abs(Ja)))))
    return (K, eK, M, eM, gp)

def swiglu_realized(net, l, r, q, positions=None):
    """The SwiGLU half's exact-form L-chain per position (`_mlp_half_x`: K_t [2F, D] the gate | up rows of the
    norm-read from the MLP input, M_t = W_out^T [diag(s' u) K_g + diag(s) K_u], their Frobenius error bounds), and the
    realized maps to the down write's output, each an RV5 bound plus its rounding: ||N_t|| (normalized input -> mo),
    ||P_t|| (pre -> mo, P_t = [diag(s' u) ; diag(s)] W_out) and ||S_t|| (sg -> mo, diag(u) W_out), with the row norms
    the triangles use. Lane SD's (`reverse_llama`, FM.160), moved here by lane RV3 for `mlp_realized(keep=...)`."""
    b = net.blocks[l]
    T, D = r['x'].shape
    F = net.F
    pos = range(T) if positions is None else positions
    out = {'K': {}, 'eK': {}, 'M': {}, 'eM': {}, 'Nn': {}, 'Pn': {}, 'Sn': {}, 'prow': {}, 'srow': {}}
    W = b['pjW']
    wrow = np.sqrt((W * W).sum(1)) * (1 + 1e-12)
    out['wrow'] = wrow
    Gh = b['fcW'] * b['ln2g'][:, None]
    aGh = np.abs(Gh)
    for t in pos:
        K, eK, M, eM, gp = _mlp_half_x(net, l, r, t)
        up, sg = (r['pre'][t, F:], r['sg'][t])
        a1, a2 = (gp * up, sg)
        Pt = np.concatenate([a1[:, None] * W, a2[:, None] * W], 0)
        ePt = float(_up(_gam(2) * fro_up(Pt)))
        Nt = Gh @ Pt
        eN = float(_up(_up(_gam(2 * F + 4) * fro_up(aGh) * fro_up(np.abs(Pt))) + _up(fro_up(aGh) * ePt)))
        St = up[:, None] * W
        out['K'][t], out['eK'][t], out['M'][t], out['eM'][t] = (K, eK, M, eM)
        out['Nn'][t] = float(_up(norm_upper(Nt, J=6) + eN))
        out['Pn'][t] = float(_up(norm_upper(Pt, J=6) + ePt))
        out['Sn'][t] = float(_up(norm_upper(St, J=6) + _gam(1) * fro_up(St)))
        out['prow'][t] = _up(np.concatenate([np.abs(a1), np.abs(a2)]) * np.concatenate([wrow, wrow]) * (1 + 2e-16))
        out['srow'][t] = _up(np.abs(up) * wrow * (1 + 2e-16))
    return out

def mlp_realized(net, l, r, q, positions=None, keep=None, swiglu=False):
    """The MLP half's REALIZED per-position Jacobians at the reference values: ||K_t|| (the norm-read's, K_t = W_in^T
    diag(g) rho (C - z z^T / D)) and ||I + M_t|| (the serial second half's; parallel: ||M_t||), M_t = W_out^T diag(the
    activation's slopes) K_t, each an RV5 bound plus the float products' rounding and the slopes' interval radius
    (Frobenius, rounded up). `keep` (RV2's RX3/RX4, a dict): also, per position, the exact-form K_t, M_t and their
    error bounds (`_mlp_half_x`), ||N_t|| (N_t = diag(g) W_in diag(g') W_out, the normalized input to the down write)
    and ||diag(g') W_out|| as RV5 bounds; the default path is unchanged. `swiglu` (RV3-5, SD's hook): on a SwiGLU net
    the keep is `swiglu_realized`'s (K_t, M_t and the SwiGLU half's realized maps), so RX3 at y has Lambda_t there; RX4's
    GELU parts never read it. RV4 (lane RV4, Codex's SB2): the L-chain `block_jvp` applies is L_t = K_t C, so ||K_t||
    bounds ||L_t|| (and M_t's parallel norm) as it stands, but ||I + M_t|| does not bound the serial residual's
    ||I + M_t C||: on a serial LayerNorm net nIM adds `_centering_defect`; RMSNorm (C = I) and parallel nets are
    unchanged byte for byte. K_t's own float error eK reaches M_t with `_k_carry_factor` (GELU 2.0; SwiGLU
    max (|s'| + rad) |u| + max |s|)."""
    b = net.blocks[l]
    T, D = r['x'].shape
    F = net.F
    dlo, dhi = q['dact']
    pos = range(T) if positions is None else positions
    nK, nIM = (np.full(T, np.inf), np.full(T, np.inf))
    I = np.eye(D)
    if keep is not None and net.act == 'swiglu' and swiglu:
        keep.update(swiglu_realized(net, l, r, q, list(pos)))
    if keep is not None and net.act != 'swiglu':
        keep.update({'K': {}, 'eK': {}, 'M': {}, 'eM': {}, 'Nn': {}, 'Pn': {}})
        wrow = np.sqrt((b['pjW'] * b['pjW']).sum(1)) * (1 + 1e-12)
        keep['wrow'] = wrow
        for t in pos:
            K, eK, M, eM, gp = _mlp_half_x(net, l, r, t)
            keep['K'][t], keep['eK'][t], keep['M'][t], keep['eM'][t] = (K, eK, M, eM)
            Gw = b['fcW'] * b['ln2g'][:, None] * gp[None, :]
            Nt = Gw @ b['pjW']
            eN = float(_up(_gam(F + 4) * fro_up(np.abs(Gw)) * fro_up(net.absw(l, 'pjW'))))
            keep['Nn'][t] = float(_up(norm_upper(Nt, J=6) + eN))
            Pt = gp[:, None] * b['pjW']
            keep['Pn'][t] = float(_up(norm_upper(Pt, J=6) + _gam(2) * fro_up(Pt)))
    for t in pos:
        z = r['z2'][t]
        Pm = (np.eye(D) - np.outer(np.ones(D), np.ones(D)) / D if net.norm == 'ln' else np.eye(D)) - np.outer(z, z) / D
        Kt = b['fcW'].T * (b['ln2g'] * r['rho2'][t])[None, :] @ Pm
        eK = _gam(3 * D + 8) * fro_up(net.absw(l, 'fcW').T * np.abs(b['ln2g'] * r['rho2'][t])[None, :]) * fro_up(np.abs(Pm))
        nK[t] = float(_up(norm_upper(Kt, J=6) + eK))
        gp = r['dact_mid'][t]
        rad = _up(0.5 * _up(dhi[t] - dlo[t]))
        if net.act == 'swiglu':
            up, sg = (r['pre'][t, F:], r['sg'][t])
            Ja = gp[:, None] * up[:, None] * Kt[:F] + sg[:, None] * Kt[F:]
            eA = _up(_up(float(np.max(rad * np.abs(up)))) * fro_up(Kt[:F]) + _gam(4) * fro_up(np.abs(Kt)) * float(np.max(np.abs(gp * up)) + np.max(np.abs(sg))))
        else:
            Ja = gp[:, None] * Kt
            eA = _up(float(np.max(rad)) * fro_up(Kt) + _gam(2) * fro_up(Ja))
        M = b['pjW'].T @ Ja
        eM = _up(_up(fro_up(b['pjW']) * _up(eA + _gam(2) * fro_up(Ja))) + _up(_gam(F + 2) * fro_up(net.absw(l, 'pjW').T) * fro_up(np.abs(Ja))))
        nIM[t] = float(_up(norm_upper(M if net.parallel else I + M, J=6) + eM + eK * fro_up(b['pjW']) * _k_carry_factor(net, r, q, t)))
        if net.norm == 'ln' and (not net.parallel) and ('nim-centering' not in _DROP):
            nIM[t] = float(_up(nIM[t] + _centering_defect(M)))
    return (nK, nIM)

def _centering_defect(M):
    """RV4 (Codex's SB2, `codex/source-budget-closure` @ `38627c345f`, `NormalizedProjectionObservation.lean`): an upper
    bound of ||M (I - C)||_2 = ||M 1||_2 / sqrt(D) for the float matrix M [D, D], C = I - 1 1^T / D the centring.
    The serial residual's L-chain is I + M_K C (`block_jvp` centres first: L = K C, `idempotent_factor`), while
    `mlp_realized` builds M_K from K = A (C - z z^T / D); with the stored z not exactly centred, ||I + M_K|| does not
    bound ||I + M_K C|| (the defect M_K (C - I) is rank one, `centering_defect`). By the triangle inequality and
    ||C|| = 1 (`contractive_input_bound`), ||I + M_K C|| <= ||I + M|| + ||M (I - C)|| + ||M_K - M||, the first and the
    last already in nIM. The row sums' rounding: |fl(M 1) - M 1| <= gamma_D |M| 1 entrywise (any summation order), and
    the computed |M| 1 falls short of the exact by at most the factor 1 - gamma_D."""
    D = M.shape[1]
    v = M.sum(1)
    av = np.abs(M).sum(1)
    m1 = _up(fro_up(v) + _up(_gam(D) * _up(_absfix(D) * fro_up(av))))
    return float(_up(m1 / _dn(math.sqrt(D))))

def _k_carry_factor(net, r, q, t) -> float:
    """The factor c carrying K_t's own float error into the MLP half's composite (`mlp_realized`): with Ja = diag(a) K
    (GELU) or diag(s' u) K_g + diag(s) K_u (SwiGLU) and M = W_out^T Ja, ||W_out^T (Ja(K + E) - Ja(K))||_F <=
    ||W_out||_F (max |a_1| ||E_1||_F + max |a_2| ||E_2||_F) <= c ||W_out||_F ||E||_F for every E. GELU: 2.0 (|f'| <= 1.13
    with its interval radius). SwiGLU: max (|s'| + rad) |u| + max |s|, the slopes over their interval (RV4's open
    coefficient, `RC-x-reverse4/swiglu-coefficient`: 2.0 under-counts once |s| > 2). The gate's adversary
    `swiglu-coefficient` restores 2.0 on SwiGLU nets."""
    if net.act != 'swiglu' or 'swiglu-coefficient' in _DROP:
        return 2.0
    dlo, dhi = q['dact']
    rad = _up(0.5 * _up(dhi[t] - dlo[t]))
    up, sg = (r['pre'][t, net.F:], r['sg'][t])
    return float(_up(float(np.max(_up(_up(np.abs(r['dact_mid'][t]) + rad) * np.abs(up)))) + float(np.max(np.abs(sg)))))

def _rot_pair_norm(tabs) -> float:
    """The rotation's certified operator norm: the largest spectral norm of its exact 2x2 pair blocks (the float tables
    read as reals), rounded up; 1 without a rotation."""
    rotn = 1.0
    if not tabs:
        return rotn
    for p_ in ('q', 'k'):
        idx, par, cv, sv = tabs[p_]
        pos_of = {int(v): k for k, v in enumerate(idx)}
        kk = np.array([pos_of[int(v)] for v in par])
        a_, b_, c_, d_ = (cv, sv, sv[:, kk], cv[:, kk])
        F2 = a_ * a_ + b_ * b_ + c_ * c_ + d_ * d_
        det = np.abs(a_ * d_ - b_ * c_)
        rotn = max(rotn, float(_up(np.sqrt(np.max(0.5 * (F2 + np.sqrt(np.maximum(0.0, F2 * F2 - 4 * det * det))))) * (1 + 1e-12))))
    return rotn

def _rot_block(tabs, part, t, lo, n):
    """The rotation's exact linear map (its float tables read as reals, as the L-chain reads them) at position t on the
    fused coordinates [lo, lo + n) of `part` ('q' or 'k'): R [n, n] with (R x)_i = x_i cv + x_par(i) sv for a rotated i,
    x_i otherwise (`_rope_apply`'s map). Refuses a pair crossing the slice."""
    idx, par, cv, sv = tabs[part]
    R = np.eye(n)
    m = (idx >= lo) & (idx < lo + n)
    if not np.any(m):
        return R
    i, p_ = (idx[m] - lo, par[m] - lo)
    if np.any((p_ < 0) | (p_ >= n)):
        raise Refusal('rotation-crosses-slice', f'{part} rotation pairs leave the slice [{lo}, {lo + n})')
    R[i, :] = 0.0
    R[i, i] = cv[t][m]
    np.add.at(R, (i, p_), sv[t][m])
    return R

def _qk_gram(Ksl, eK, R, rotn):
    """RV3-3: one slice's read at one position, rotated by R (None: no rotation): (G = Kr Kr^T as a float matrix, eG
    bounding its rounding, eKr >= ||R K_exact - Kr|| (Frobenius; K within eK of the exact L-chain), an upper bound of
    ||R K_exact||_2)."""
    if R is None:
        Kr, eKr = (Ksl, float(eK))
    else:
        Kr = R @ Ksl
        eKr = float(_up(_up(rotn * eK) + _up(_gam(R.shape[1] + 2) * fro_up(np.abs(R) @ np.abs(Ksl)))))
    G = Kr @ Kr.T
    G = 0.5 * (G + G.T)
    eG = float(_up(_gam(Kr.shape[1] + 4) * fro_up(Kr) ** 2))
    nK = float(_up(math.sqrt(max(float(_up(spectral_upper(G, J=6) + eG)), 0.0)) + eKr))
    return (G, eG, eKr, nK)

def _qk_bilinear(net, GA, dx, pq_h, pk_g, NH):
    """RV3-3: per head h, query t, key s <= t: an upper bound of sup |Dq_t . Dk_s| over the per-position balls
    ||Delta_t|| <= dx_t, with Dq_t = Kq_t Delta_t + iota_q (||iota_q|| <= pq), Dk_s likewise:
    ||Kq_t^T Kk_s|| dx_t dx_s + ||Kq_t|| dx_t pk_s + pq_t ||Kk_s|| dx_s + pq_t pk_s, where ||Kq^T Kk||^2 =
    lambda(Gq^1/2 Gk Gq^1/2) for Gq = Kq Kq^T, Gk = Kk Kk^T (the nonzero spectra of Kk^T Gq Kk and Gq Gk agree), by
    RV2's `gram_factor` / `_lam_GA`, plus the reads' float errors. The per-position product it replaces bounds the
    first term by ||Kq_t|| ||Kk_s||: equality iff their top input directions meet."""
    T = dx.shape[0]
    out = np.zeros((NH, T, T))
    lamk, facq = ({}, {})
    for h in range(NH):
        g = int(net.gidx[h])
        for t in range(T):
            Gq, eGq, eKq, nq = GA[t, h]
            fq = gram_factor(Gq, eGq)
            for s in range(t + 1):
                Gk, eGk, eKk, nk = GA[s, NH + g]
                if (s, g) not in lamk:
                    lamk[s, g] = float(_up(spectral_upper(Gk, J=6) + eGk))
                lam = _lam_GA(fq, Gk, eGk, lamk[s, g])
                core = float(_up(_up(math.sqrt(max(lam, 0.0)) + _up(eKq * nk)) + _up(_up(nq * eKk) + _up(eKq * eKk))))
                out[h, t, s] = float(_up(_up(_up(core * float(dx[t])) * float(dx[s])) + _up(_up(_up(nq * float(dx[t])) * float(pk_g[s, g])) + _up(_up(float(pq_h[t, h]) * nk) * float(dx[s]))) + _up(float(pq_h[t, h]) * float(pk_g[s, g]))))
    return out

def _nr_scores(net, l, r, tabs, Rn, qs, ks):
    """RV3-2: per head h, query t, key s <= t, an upper bound of |<a^k_ts, R_s>| + |<a^q_ts, R_t>|, the L-chain's
    response of the score s_ts (without its scale) to the norm-read's remainder at the key and the query slices. The
    remainder R_s (normalized coordinates; the norm's own remainder and its ingredient term, ||R_s|| <= Rn_s) reaches
    k_s as W_k^T (gamma (.) R_s), then the rotation R_s; s_ts reads it through q~_t, so its consumer is
    a^k_ts = C (gamma (.) W_k,g R_s^T q~_t) (C the centring: the remainder is centred for LayerNorm); the query side's
    is a^q_ts = C (gamma (.) W_q,h R_t^T k~_s). |<a, R>| <= ||a|| Rn, the consumer's norm realized; the per-op route
    bounds it by max|gamma| ||W_sl|| ||q~_t|| Rn. Codex's paired quadratic constituent at a fixed consumer
    (`RECOVERED_COMPUTATION_PAIRED_NORMALIZATION_REMAINDER.md`) improves LL1's quadratic part by at most 2/sqrt(3) at any
    one consumer (the page's §2.3), so it is not taken here."""
    b = net.blocks[l]
    T, D = r['x'].shape
    NH, DH = (net.NH, net.DH)
    W, gam = (b['W'], b['ln1g'])
    aW, ag = (net.absw(l, 'W'), np.abs(gam))
    Qv = r['qkvr']
    pairs = [(t, s) for t in range(T) for s in range(t + 1)]
    ti = np.array([p_[0] for p_ in pairs])
    si = np.array([p_[1] for p_ in pairs])
    gD = _gam(D + 2)

    def cnorm(A, E):
        n0 = np.sqrt((A * A).sum(0)) * (1 + 1e-12)
        if net.norm == 'ln':
            Ac = A - A.mean(0, keepdims=True)
            n0 = np.minimum(n0, np.sqrt((Ac * Ac).sum(0)) * (1 + 1e-12) + 2.0 * gD * n0)
        return _up(n0 + np.sqrt((E * E).sum(0)) * (1 + 1e-12))
    rot = {}
    if tabs:
        for t in range(T):
            for h in range(NH):
                rot['q', t, h] = _rot_block(tabs, 'q', t, qs[h].start, DH)
            for g in range(net.NKV):
                rot['k', t, g] = _rot_block(tabs, 'k', t, ks[g].start, DH)
    IR = np.zeros((NH, T, T))
    for h in range(NH):
        g = int(net.gidx[h])
        qsl, ksl = (qs[h], ks[g])
        Vk, aVk = (np.empty((DH, len(pairs))), np.empty((DH, len(pairs))))
        Vq, aVq = (np.empty((DH, len(pairs))), np.empty((DH, len(pairs))))
        for m, (t, s) in enumerate(pairs):
            qt, kv = (Qv[t, qsl], Qv[s, ksl])
            if tabs:
                Rk, Rq = (rot['k', s, g], rot['q', t, h])
                Vk[:, m], aVk[:, m] = (Rk.T @ qt, np.abs(Rk).T @ np.abs(qt))
                Vq[:, m], aVq[:, m] = (Rq.T @ kv, np.abs(Rq).T @ np.abs(kv))
            else:
                Vk[:, m], aVk[:, m] = (qt, np.abs(qt))
                Vq[:, m], aVq[:, m] = (kv, np.abs(kv))
        Ak = W[:, ksl] @ Vk * gam[:, None]
        Ek = _gam(DH + 4) * (aW[:, ksl] @ aVk * ag[:, None])
        Aq = W[:, qsl] @ Vq * gam[:, None]
        Eq = _gam(DH + 4) * (aW[:, qsl] @ aVq * ag[:, None])
        nk, nq = (cnorm(Ak, Ek), cnorm(Aq, Eq))
        IR[h, ti, si] = _up(_up(nk * Rn[si]) + _up(nq * Rn[ti]))
    return IR

def _rx_identity_level(p, rp):
    """RV3-4: RX2's payload level for the row remainder itself (Lambda = I, c* = p^): (||e_s - p^|| per key, the kappa
    term's payload bound ||p^R - p^|| <= ||r^_p|| (sum p^R = 1 exactly), ||c*|| = ||p^||), rounded up."""
    n = p.shape[0]
    E = np.eye(n) - p[:, None]
    cn = _up(np.sqrt((E * E).sum(0)) * (1 + 1e-12) + 2.0 ** (-50))
    kap = float(_up(math.sqrt(float(np.sum(_sq(rp)))) * (1 + 1e-12)))
    cst = float(_up(math.sqrt(float(np.sum(p * p))) * (1 + 1e-12)))
    return (cn, kap, cst)

def _sdef(p) -> float:
    """|sum p^ - 1| for one float softmax row p^ (its computed sum's error and the subtraction's covered)."""
    return float(_up(abs(1.0 - float(np.sum(p))) + _gam(p.size + 2)))

def _row_coefs(p):
    """The L-chain's coefficients at one float softmax row p^ (F2, F3): with sum p^ = 1 + eta, pi = p^ / (1 + eta),
    u^T J(p^) u = (1 + eta) Var_pi(u) - eta (1 + eta) (E_pi u)^2, so by Popoviciu ||J(p^)|| <= 1/2 + 3/2 |eta| + eta^2
    <= 1/2 + 2 sdef + sdef^2; and the blend's value path sum_s p^_s psi_s <= (1 + sdef) max ||psi_s||. Returns the two
    factors, rounded up; the gate's adversary `row-normalization` returns the exact row's 1/2 and 1."""
    if 'row-normalization' in _DROP:
        return (0.5, 1.0)
    s = _sdef(p)
    return (float(_up(0.5 + _up(_up(2.0 * s) + _sq(s)))), float(_up(1.0 + s)))

def block_account(net, l, r, q, tabs, dx, sem_native, beN, gelu_C, planted: float=0.0, real=None, mlp=None, rx=None):
    """Phase A and B of RV3 inside block l for the per-position input deviation dx [T] (l2): every value's deviation,
    the contacts e_k at the deviation boxes (N only), the injection bounds s_k = e_k + r^_k, the remainder data RV4
    needs for the adjoint pairing, and psi [T] (the block's injections and remainders driven from zero).
    `rx` (RV2): {"grams": [node_devs keeps], "mlp": mlp_realized's keep, "Ctt": per Gram the diagonal blocks (parallel
    MLP input), "factors"}: RX1-RX4 enter as minima with RV's quantities at the points RV's chain consumes them (the
    softmax remainder through the realized payloads at z, xm and y; the MLP half's remainders realized and joined over
    the deviation set); with rx None the path is RV's, unchanged."""
    b = net.blocks[l]
    T, D = r['x'].shape
    acc = {'d': {}, 's': {}, 'rem': {}}
    nat = sem_native
    rq, ra, rf, rp = net.reads(l)
    W1n, Wan, Wfn, Wpn = (net.wnorm(l, 'W'), net.wnorm(l, 'apW'), net.wnorm(l, 'fcW'), net.wnorm(l, 'pjW'))
    g1max, g2max = (float(np.max(np.abs(b['ln1g']))), float(np.max(np.abs(b['ln2g']))))

    def pl(key):
        """THE PLANTED CLASS (the gate's): every value may carry an injection up to planted (|x^| + 1)."""
        if not planted:
            return 0.0
        v = np.where(np.isfinite(r[key]), np.abs(r[key]), 0.0)
        if key == 's':
            v = np.where(np.isfinite(r['s']), v, -1.0)
        return _up(planted * _up(v + 1.0)) * (np.isfinite(r[key]) if key == 's' else 1.0)

    def inj(key, s):
        s = _up(s + pl(key))
        acc['s'][key] = s
        return np.sqrt(np.sum(_sq(s), axis=tuple(range(1, s.ndim)))) * (1 + 1e-12)
    rho1max = _rho_ball(q['rho1'][1], net.eps, dx, D)
    e_qkv = _nr_contact(beN, net, _box(r['x'], dx), rq) if nat else 0.0
    s_qkv = inj('qkv', q['qkv'] + e_qkv)
    xc1 = r['x'] - r['x'].mean(-1, keepdims=True) if net.norm == 'ln' else r['x']
    epsh1 = _eps_nr(net, q['rho1'], r['rho1'], r['z1'], xc1)
    Rh1 = _up(_up(3.0 * _sq(rho1max) / math.sqrt(D) * _sq(dx)) + _up(epsh1 * dx))
    fac = frozenset(rx.get('factors', ())) if rx is not None else frozenset()
    nr = 'nr' in fac
    if nr:
        Rh1 = np.minimum(Rh1, _norm_rem(net, q['rho1'], r['rho1'], r['z1'], r['x'], dx))
    acc['rem']['qkv'] = Rh1
    lip1 = W1n * g1max * rho1max
    Rq = _up(W1n * g1max * Rh1)
    if nr:
        Rq = np.minimum(Rq, _up(net.gnorm(l, 'W', 'ln1g') * Rh1))
    d_qkv = _up(_up(lip1 * dx) + s_qkv + Rq)
    psi_qkv = _up(s_qkv + Rq)
    if tabs:
        rot = max((float(np.max(np.abs(tabs[p_][2]) + np.abs(tabs[p_][3]))) for p_ in ('q', 'k')))
        e_rot = 0.0
        if nat:
            from .archs import rope_contact
            e_rot = np.zeros_like(r['qkv'])
            lo, hi = _box(r['qkv'], d_qkv)
            m = _fmag(lo, hi)
            for p_ in ('q', 'k'):
                idx, par, cv, sv = tabs[p_]
                e_rot[:, idx] = rope_contact(beN.A, _up(_up(m[:, idx] * np.abs(cv)) + _up(m[:, par] * np.abs(sv))))
        s_rot = inj('qkvr', q['qkvr'] + e_rot)
        d_qkv = _up(_up(rot * d_qkv) + s_rot)
        psi_qkv = _up(_up(rot * psi_qkv) + s_rot)
    NH, NKV, DHh = (net.NH, net.NKV, net.DH)
    qs = [slice(h * DHh, (h + 1) * DHh) for h in range(NH)]
    ks = [slice(net.nq + g * DHh, net.nq + (g + 1) * DHh) for g in range(NKV)]
    vs = [slice(net.nq + net.nkv + g * DHh, net.nq + net.nkv + (g + 1) * DHh) for g in range(NKV)]
    s_q = acc['s']['qkv'] + (acc['s']['qkvr'] if tabs else 0.0)
    sl_n = lambda a, sl: np.sqrt((a[:, sl] ** 2).sum(-1)) * (1 + 1e-12)
    if real is not None:
        rotn = _rot_pair_norm(tabs)
        nS = np.zeros((T, NH + 2 * NKV))
        Wq = b['W']
        qk = 'qk' in fac
        if qk:
            GA = {}
        for t in range(T):
            z = r['z1'][t]
            Pm = (np.eye(D) - 1.0 / D if net.norm == 'ln' else np.eye(D)) - np.outer(z, z) / D
            Kt = Wq.T * (b['ln1g'] * r['rho1'][t])[None, :] @ Pm
            eK = _gam(3 * D + 8) * fro_up(net.absw(l, 'W').T * np.abs(b['ln1g'] * r['rho1'][t])[None, :]) * fro_up(np.abs(Pm))
            for j, sl in enumerate(qs + ks + vs):
                nS[t, j] = float(_up(norm_upper(Kt[sl], J=5) + eK))
            if qk:
                for j, sl in enumerate(qs + ks):
                    GA[t, j] = _qk_gram(Kt[sl], eK, None if not tabs else _rot_block(tabs, 'q' if j < NH else 'k', t, sl.start, DHh), rotn)
        Wsl = [net.wnorm_slice(l, sl) for sl in qs + ks + vs]
        Rsl = np.stack([_up(w * g1max * Rh1) for w in Wsl], 1)
        if nr:
            Rsl = np.minimum(Rsl, np.stack([_up(net.gnorm(l, 'W', 'ln1g', sl) * Rh1) for sl in qs + ks + vs], 1))
        inj_sl = np.stack([sl_n(s_q, sl) for sl in qs + ks + vs], 1)
        rot_sl = np.array([rotn] * (NH + NKV) + [1.0] * NKV)
        dS = _up(rot_sl[None] * _up(_up(_up(nS * dx[:, None]) + Rsl) + inj_sl))
        pS = _up(rot_sl[None] * _up(Rsl + inj_sl))
        dq_h, dk_g, dv_g = (dS[:, :NH], dS[:, NH:NH + NKV], dS[:, NH + NKV:])
        pq_h, pk_g, pv_g = (pS[:, :NH], pS[:, NH:NH + NKV], pS[:, NH + NKV:])
        d_qkv = np.minimum(d_qkv, _up(np.sqrt((dS * dS).sum(1)) * (1 + 1e-12)))
        if nr:
            pF = _up(rot_sl[None] * inj_sl)
            pqF_h, pkF_g = (pF[:, :NH], pF[:, NH:NH + NKV])
            IR = _nr_scores(net, l, r, tabs, Rh1, qs, ks)
        if qk:
            Qb = _qk_bilinear(net, GA, dx, pq_h, pk_g, NH)
    else:
        dq_h = np.repeat(d_qkv[:, None], NH, 1)
        dk_g = dv_g = np.repeat(d_qkv[:, None], NKV, 1)
        pq_h = np.repeat(psi_qkv[:, None], NH, 1)
        pk_g = pv_g = np.repeat(psi_qkv[:, None], NKV, 1)
    acc['d']['qkv'] = d_qkv
    Qr = r['qkvr'][:, :net.nq].reshape(T, net.NH, net.DH)
    Kr = r['qkvr'][:, net.nq:net.nq + net.nkv].reshape(T, net.NKV, net.DH)
    Vr = r['qkvr'][:, net.nq + net.nkv:].reshape(T, net.NKV, net.DH)
    qn = np.sqrt((Qr * Qr).sum(-1)) * (1 + 1e-12)
    kn = np.sqrt((Kr * Kr).sum(-1)) * (1 + 1e-12)
    vn = np.sqrt((Vr * Vr).sum(-1)) * (1 + 1e-12)
    c = abs(net.scale)
    sc_hi = float(_up(c + net.sc_rad))
    DH_ = net.DH
    keep = ~np.triu(np.ones((T, T), bool), 1)
    knh = kn[:, net.gidx]
    dkh, pkh = (dk_g[:, net.gidx], pk_g[:, net.gidx])
    dv, pv = (dv_g, pv_g)
    ds = np.zeros((net.NH, T, T))
    psis = np.zeros((net.NH, T, T))
    hg = real is not None
    nr_s, qk_s = (nr and hg, 'qk' in fac and hg)
    Qm = np.zeros((net.NH, T, T)) if qk_s else None
    if nr_s:
        pqFh, pkFh = (pqF_h, pkF_g[:, net.gidx])
    for h in range(net.NH):
        lin = _up(_up(dq_h[:, h][:, None] * knh[None, :, h]) + _up(qn[:, h][:, None] * dkh[None, :, h]))
        quad = _up(dq_h[:, h][:, None] * dkh[None, :, h])
        if qk_s:
            quad = np.minimum(quad, Qb[h])
            Qm[h] = quad * keep
        ds[h] = _up(sc_hi * _up(lin + quad)) * keep
        if nr_s:
            psis[h] = _up(_up(sc_hi * _up(_up(_up(pqFh[:, h][:, None] * knh[None, :, h]) + _up(qn[:, h][:, None] * pkFh[None, :, h])) + quad)) + _up(sc_hi * IR[h])) * keep
        else:
            psis[h] = _up(sc_hi * _up(_up(_up(pq_h[:, h][:, None] * knh[None, :, h]) + _up(qn[:, h][:, None] * pkh[None, :, h])) + quad)) * keep
    if net.sc_err > 0.0 and 'score-scale' not in _DROP:
        sct = np.stack([_up(net.sc_err * _up(_up(dq_h[:, h][:, None] * knh[None, :, h]) + _up(qn[:, h][:, None] * dkh[None, :, h]))) * keep for h in range(net.NH)])
        psis = _up(psis + sct) * keep[None]
    else:
        sct = None
    if real is not None:
        rs2 = _up(real['s'] + np.sqrt((psis * psis).sum(-1)) * (1 + 1e-12))
        ds = np.minimum(ds, rs2[..., None]) * keep
    e_s = np.zeros_like(r['s'])
    e_p = np.zeros_like(r['p'])
    e_z = np.zeros((T, net.NH, net.DH))
    if nat:
        A = beN.A
        rad = np.zeros_like(r['qkvr'])
        for h in range(NH):
            rad[:, qs[h]] = dq_h[:, h][:, None]
        for g in range(NKV):
            rad[:, ks[g]] = dk_g[:, g][:, None]
            rad[:, vs[g]] = dv_g[:, g][:, None]
        qlo, qhi = (_dn(r['qkvr'] - rad), _up(r['qkvr'] + rad))
    for h in range(net.NH):
        g = net.gidx[h]
        if nat:
            off_k, off_v = (net.nq + g * net.DH, net.nq + net.nkv + g * net.DH)
            Ql, Qh = (qlo[:, h * net.DH:(h + 1) * net.DH], qhi[:, h * net.DH:(h + 1) * net.DH])
            Kl, Kh_ = (qlo[:, off_k:off_k + net.DH], qhi[:, off_k:off_k + net.DH])
            Vl, Vh_ = (qlo[:, off_v:off_v + net.DH], qhi[:, off_v:off_v + net.DH])
            _, _, ab = _prods([((Ql[:, cc:cc + 1], Qh[:, cc:cc + 1]), (Kl[None, :, cc], Kh_[None, :, cc])) for cc in range(net.DH)])
            sm = np.where(keep, _up(_up(np.abs(np.where(keep, r['s'][h], 0.0)) + ds[h]) + q['s'][h]), 0.0)
            e_s[h] = np.where(keep, NB.score_contact(A, beN.sc, ab, sm), 0.0)
        for t in range(T):
            row = slice(0, t + 1)
            if nat:
                slo = _dn(r['s'][h, t, row] - (ds[h, t, row] + e_s[h, t, row] + q['s'][h, t, row]))
                shi = _up(r['s'][h, t, row] + (ds[h, t, row] + e_s[h, t, row] + q['s'][h, t, row]))
                spread = _up(np.max(shi) - np.min(slo))
                rho_sm, tau, ph = NB.softmax_rel(A, beN.nc, np.array([spread]), T)
                if not ph[0] <= NB.float_dn(NB.SIZE_CAP):
                    raise Refusal('softmax-size-condition', f'block {l} head {h} row {t}')
                phi = CP._softmax_rows(slo[None], shi[None], beN.C)[1][0]
                e_p[h, t, row] = A.add(A.mul(phi, rho_sm[0]), tau)
                ab = np.zeros(net.DH)
                for s in range(t + 1):
                    ab = _up(ab + _up(np.abs(Vr[s, g]) + dv[s, g]))
                e_z[t, h] = NB.dot_contact(A, T, ab)
    s_s = _up(q['s'] + e_s + pl('s'))
    s_p = _up(q['p'] + e_p + pl('p') * keep[None])
    acc['s']['s'], acc['s']['p'] = (s_s, s_p)
    acc['s']['z'] = q['z'] + e_z.reshape(T, net.nq)
    dsf = _up(ds + s_s)
    psis = _up(psis + s_s)
    dinf = dsf.max(-1)
    d2 = np.sqrt((dsf * dsf).sum(-1)) * (1 + 1e-12)
    pinf, p2 = (psis.max(-1), np.sqrt((psis * psis).sum(-1)) * (1 + 1e-12))
    nk = np.arange(1, T + 1, dtype=np.float64)[None, :]
    dmx = q['p'].max(-1)
    eps_sm = _up(dmx * _up(_up(1.0 + _up(_up(2.0 * _up(np.sqrt(nk))) * _row_up(r['p']))) + _up(nk * dmx)))
    jc, bc = (np.ones((net.NH, T)), np.ones((net.NH, T)))
    for h in range(net.NH):
        for t in range(T):
            jc[h, t], bc[h, t] = _row_coefs(r['p'][h, t, :t + 1])
    vfac = np.ones((net.NH, T))
    for h in range(net.NH):
        for t in range(T):
            row = slice(0, t + 1)
            plo = CP._softmax_rows(_dn(r['s'][h, t:t + 1, row] - dsf[h, t:t + 1, row]), _up(r['s'][h, t:t + 1, row] + dsf[h, t:t + 1, row]), beN.C)[0][0]
            kk = int(np.argmax(r['p'][h, t, row]))
            vfac[h, t] = min(1.0, float(_up(4.0 * _up(1.0 - plo[kk]))))
    Vsm = _up(vfac * _up(dinf * dinf))
    R_sm = _up(Vsm + _up(eps_sm * d2))
    acc['rem']['s'] = (dq_h, dkh, sc_hi, net.sc_rad, qn, knh)
    acc['rem']['p'] = (Vsm, eps_sm, d2)
    if qk_s:
        acc['rem']['qk'] = Qm
    if nr_s:
        acc['rem']['nr'] = {'pq': pqFh, 'pk': pkF_g, 'IR': IR}
    if rx is not None:
        mk = rx.get('mlp') or {}
        nIMv = rx.get('nIM')
        SM = {k: np.zeros((net.NH, T)) for k in ('z', 'xm', 'y')}
        R_sm_rx = R_sm.copy()
        rows_rx = {}
        for h in range(net.NH):
            for t in range(1, T):
                pr, rpr = (r['p'][h, t, :t + 1], q['p'][h, t, :t + 1])
                injs = _up(psis[h, t, :t + 1] + _up(net.sc_rad * _up(qn[t, h] * dkh[:t + 1, h] + dq_h[t, h] * knh[:t + 1, h])))
                Mt = None if net.parallel else mk.get('M', {}).get(t)
                lv = _rx_levels(net, l, r, q, h, t, pr, rpr, Mt, mk.get('eM', {}).get(t, 0.0), float(nIMv[t]) if nIMv is not None else math.inf)
                if not net.parallel and Mt is None:
                    lv['y'] = (np.full(t + 1, math.inf), math.inf, math.inf)
                if 'rows' in fac:
                    lv['p'] = _rx_identity_level(pr, rpr)
                sm, bb = rx_softmax(net, h, t, pr, rpr, injs, rx['grams'], lv, float(d2[h, t]), float(eps_sm[h, t]))
                for k in SM:
                    SM[k][h, t] = sm[k]
                if 'rows' in fac:
                    R_sm_rx[h, t] = sm['p']
                rows_rx[h, t] = (injs, float(d2[h, t]), float(eps_sm[h, t]), bb, rpr.copy())
        acc['rx'] = {'rows': rows_rx, 'SM': SM}
    sp_row = np.sqrt((s_p * s_p).sum(-1)) * (1 + 1e-12)
    if 'rows' in fac and rx is not None:
        R_sm = np.minimum(R_sm, R_sm_rx)
    dp2 = _up(_up(_up(0.5 * d2) + R_sm) + sp_row)
    psip = _up(_up(_up(jc * p2) + R_sm) + sp_row)
    if real is not None:
        dp2 = np.minimum(dp2, _up(real['p'] + psip))
    vnh = vn[:, net.gidx]
    vsq = np.sqrt(np.cumsum(vnh * vnh, 0)) * (1 + 1e-12)
    dvsq = (np.sqrt(np.cumsum(dv * dv, 0)) * (1 + 1e-12))[:, net.gidx].T
    dvmax = np.maximum.accumulate(dv, 0)[:, net.gidx].T
    pvmax = np.maximum.accumulate(pv, 0)[:, net.gidx].T
    Rz = _up(dp2 * dvsq)
    acc['rem']['z'] = (dp2, dvsq)
    sz = inj('z', acc['s']['z'])
    dz_h = _up(_up(_up(dp2 * vsq.T) + dvmax) + Rz)
    psiz_h = _up(_up(_up(psip * vsq.T) + _up(pvmax * bc)) + Rz)
    dzt = _up(np.sqrt((dz_h * dz_h).sum(0)) * (1 + 1e-12) + sz)
    psiz = _up(np.sqrt((psiz_h * psiz_h).sum(0)) * (1 + 1e-12) + sz)
    if real is not None:
        Rsc_row = np.stack([np.sqrt(((_up(sc_hi * (dq_h[:, h][:, None] * dkh[None, :, h])) * keep) ** 2).sum(-1)) for h in range(NH)]) * (1 + 1e-12)
        if qk_s or sct is not None or nr_s:
            ext = np.stack([_up(sc_hi * (Qm[h] if qk_s else dq_h[:, h][:, None] * dkh[None, :, h])) for h in range(NH)])
            if sct is not None:
                ext = _up(ext + sct)
            if nr_s:
                ext = _up(ext + _up(sc_hi * IR))
            Rsc_row = np.sqrt(((ext * keep[None]) ** 2).sum(-1)) * (1 + 1e-12)
        ss_row = np.sqrt((s_s * s_s).sum(-1)) * (1 + 1e-12)
        if nr_s:
            kv2 = np.cumsum(pkF_g * pkF_g + pv_g * pv_g, 0)[:, net.gidx]
            pq2h = np.sqrt(pqF_h * pqF_h + kv2) * (1 + 1e-12)
        else:
            kv2 = np.cumsum(pk_g * pk_g + pv_g * pv_g, 0)[:, net.gidx]
            pq2h = np.sqrt(pq_h * pq_h + kv2) * (1 + 1e-12)
        rz = np.zeros((net.NH, T))
        rz0 = np.zeros((net.NH, T))
        for h in range(net.NH):
            g = net.gidx[h]
            for t in range(T):
                pr = r['p'][h, t, :t + 1]
                Vt = Vr[:t + 1, g]
                Js = np.diag(pr) - np.outer(pr, pr)
                As = Vt.T @ Js
                nAs = norm_upper(As, J=5) + float(_up(_gam(t + 4) * fro_up(np.abs(Vt)) * 2.0))
                nAp = norm_upper(Vt.T, J=5)
                Jq = c * (As @ Kr[:t + 1, g])
                nJq = norm_upper(Jq, J=5) + float(_up(_gam(max(t + DH_ + 8, 2 * t + 5)) * fro_up(np.abs(Vt)) * fro_up(Kr[:t + 1, g]) * c * 2))
                nqkv = math.sqrt(nJq ** 2 + (sc_hi * nAs * float(qn[t, h])) ** 2 + float(np.sum(pr * pr)) * (1 + 1e-12))
                rz[h, t] = _up(_up(_up(nqkv * 1.000001 * pq2h[t, h]) + _up(nAs * _up(ss_row[h, t] + Rsc_row[h, t]))) + _up(_up(nAp * _up(sp_row[h, t] + R_sm[h, t])) + Rz[h, t]))
                if rx is not None:
                    rz0[h, t] = _up(_up(_up(nqkv * 1.000001 * pq2h[t, h]) + _up(nAs * _up(ss_row[h, t] + Rsc_row[h, t]))) + _up(_up(nAp * sp_row[h, t]) + Rz[h, t]))
        psiz = np.minimum(psiz, _up(np.sqrt((rz * rz).sum(0)) * (1 + 1e-12) + sz))
        dzt = np.minimum(dzt, _up(real['z'] + psiz))
    if rx is not None:
        psip0 = _up(_up(jc * p2) + sp_row)
        psiz0_h = _up(_up(_up(psip0 * vsq.T) + _up(pvmax * bc)) + Rz)
        if real is not None:
            psiz0_h = np.minimum(psiz0_h, rz0)
        SMr = acc['rx']['SM']
        psiz_rx = _up(np.sqrt((_up(psiz0_h + SMr['z']) ** 2).sum(0)) * (1 + 1e-12) + sz)
        psiz = np.minimum(psiz, psiz_rx)
        psiz0 = _up(np.sqrt((psiz0_h * psiz0_h).sum(0)) * (1 + 1e-12) + sz)
        dzt = np.minimum(dzt, _up(_up(real['z'] + psiz) if real is not None else dzt))
        acc['rx']['psiz0'] = psiz0
    acc['d']['p'], acc['d']['z'] = (dp2, dzt)
    acc['d']['s_inf'], acc['d']['s2'] = (dinf, d2)
    e_a = NB.dot_contact(beN.A, ra.W.shape[0] + 1, beN.A.add(_uplin(_up(np.abs(r['z']) + dzt[:, None]), ra.absW), ra.babs)) if nat else 0.0
    sa = inj('a', q['a'] + e_a)
    da = _up(_up(Wan * dzt) + sa)
    psia = _up(_up(Wan * psiz) + sa)
    if rx is not None:
        psia = np.minimum(psia, _up(_up(_up(Wan * acc['rx']['psiz0']) + _up(acc['rx']['SM']['xm'].sum(0))) + sa))
    e_xm = NB.add_contact(beN.A, _up(np.abs(r['xm']) + (dx + da)[:, None])) if nat else 0.0
    sxm = inj('xm', q['xm'] + e_xm)
    dxm = _up(_up(dx + da) + sxm)
    psixm = _up(psia + sxm)
    if rx is not None:
        acc['rx']['psixm0'] = _up(_up(_up(Wan * acc['rx']['psiz0']) + sa) + sxm)
    if real is not None:
        dxm = np.minimum(dxm, _up(real['xm'] + psixm))
    acc['d']['a'], acc['d']['xm'] = (da, dxm)
    din = dx if net.parallel else dxm
    psin = np.zeros(T) if net.parallel else psixm
    in2 = r['x'] if net.parallel else r['xm']
    rho2max = _rho_ball(q['rho2'][1], net.eps, din, D)
    e_pre = _nr_contact(beN, net, _box(in2, din), rf) if nat else 0.0
    spre = inj('pre', q['pre'] + e_pre)
    xc2 = in2 - in2.mean(-1, keepdims=True) if net.norm == 'ln' else in2
    epsh2 = _eps_nr(net, q['rho2'], r['rho2'], r['z2'], xc2)
    Rh2 = _up(_up(3.0 * _sq(rho2max) / math.sqrt(D) * _sq(din)) + _up(epsh2 * din))
    if nr:
        Rh2 = np.minimum(Rh2, _norm_rem(net, q['rho2'], r['rho2'], r['z2'], in2, din))
    acc['rem']['pre'] = Rh2
    lip2 = Wfn * g2max * rho2max
    lip2p = Wfn * g2max * np.maximum(rho2max, r['rho2'])
    if mlp is not None:
        nK, nIM = mlp
        lip2 = np.minimum(lip2, nK)
        lip2p = np.minimum(lip2p, nK)
    Rpre = _up(Wfn * g2max * Rh2)
    if nr:
        Rpre = np.minimum(Rpre, _up(net.gnorm(l, 'fcW', 'ln2g') * Rh2))
    dpre = _up(_up(_up(lip2 * din) + spre) + Rpre)
    psipre = _up(_up(_up(lip2p * psin) + spre) + Rpre)
    psipre_in = _up(spre + Rpre)
    mk = rx.get('mlp') or {} if rx is not None else {}
    rxm = rx is not None and 'mlp' in rx.get('factors', ()) and bool(mk.get('K')) and (net.act != 'swiglu')
    if rxm:
        facs = {}
        for t in mk['K']:
            for i, gk in enumerate(rx['grams']):
                if net.parallel:
                    facs[i, t] = (gram_factor(rx['Ctt'][i][t], 0.0), gk['S'], 0.0, 0.0)
                else:
                    facs[i, t] = (gram_factor(gk['Gxm'][t], gk['eGxm'][t]), gk['S'], gk['dglob'], gk['Exm'][t])
        ones = np.ones(mk['K'][next(iter(mk['K']))].shape[0])
        for t in mk['K']:
            v = min((rx_mlp_quad(mk['K'][t], mk['eK'][t], ones, fa, S_, dg, E_, float(psin[t]), acc['s']['pre'][t], float(Rpre[t])) for (i, tt), (fa, S_, dg, E_) in facs.items() if tt == t))
            dpre[t] = min(dpre[t], v)
        acc['rx']['facs'] = facs
    acc['d']['pre'] = dpre
    dlo, dhi = q['dact']
    rad_d = _up(0.5 * _up(dhi - dlo))
    F = net.F
    if net.act == 'swiglu':
        from .archs import SILU_ARG_FLOOR, silu_contact, silu_derivative, silu_interval, silu_second
        gt = r['pre'][:, :F]
        glo, ghi = _box(gt, dpre)
        s1 = silu_derivative(glo, ghi, gelu_C)
        s2 = silu_second(glo, ghi, gelu_C)
        S1 = np.maximum(np.abs(s1[0]), np.abs(s1[1])).max(-1)
        S2 = np.maximum(np.abs(s2[0]), np.abs(s2[1])).max(-1)
        e_sg = e_act = 0.0
        if nat:
            if np.any(glo < SILU_ARG_FLOOR):
                raise Refusal('native-overflow-possible', f'block {l}: SiLU argument below {SILU_ARG_FLOOR}')
            sl, sh = silu_interval(glo, ghi, gelu_C)
            e_sg = silu_contact(beN.A, beN.nc, _fmag(sl, sh))
        ssg = inj('sg', q['sg'] + e_sg)
        radn = np.sqrt((rad_d * rad_d).sum(-1)) * (1 + 1e-12)
        Rsg = _up(_up(0.5 * S2 * _sq(dpre)) + _up(radn * dpre))
        acc['rem']['sg'] = (S2, rad_d, dpre)
        dsg = _up(_up(_up(S1 * dpre) + Rsg) + ssg)
        acc['d']['sg'] = dsg
        psisg = _up(_up(_up(S1 * psipre) + Rsg) + ssg)
        up_, sg_ = (r['pre'][:, F:], r['sg'])
        umax, smax = (np.abs(up_).max(-1), np.abs(sg_).max(-1))
        if nat:
            from .archs import mul_contact
            m = _up(_up(np.abs(sg_) + dsg[:, None]) * _up(np.abs(up_) + dpre[:, None]))
            e_act = mul_contact(beN.A, m)
        sact = inj('act', q['act'] + e_act)
        Rmul = _up(dsg * dpre)
        acc['rem']['act'] = (dsg, dpre)
        dact = _up(_up(_up(_up(umax * dsg) + _up(smax * dpre)) + Rmul) + sact)
        psiact = _up(_up(_up(_up(umax * psisg) + _up(smax * psipre)) + Rmul) + sact)
        psisg_in = _up(_up(_up(S1 * psipre_in) + Rsg) + ssg)
        psiact_in = _up(_up(_up(_up(umax * psisg_in) + _up(smax * psipre_in)) + Rmul) + sact)
    else:
        lo_, hi_ = _box(r['pre'], dpre)
        if net.act == 'tanh':
            from .affine import gelu_tanh_derivative, gelu_tanh_second
            d1, d2_ = (gelu_tanh_derivative(lo_, hi_, gelu_C), gelu_tanh_second(lo_, hi_, gelu_C))
        else:
            from .archs import gelu_erf_derivative, gelu_erf_second
            d1, d2_ = (gelu_erf_derivative(lo_, hi_, gelu_C), gelu_erf_second(lo_, hi_, gelu_C))
        G1 = np.maximum(np.abs(d1[0]), np.abs(d1[1])).max(-1)
        G2 = np.maximum(np.abs(d2_[0]), np.abs(d2_[1])).max(-1)
        e_act = NB.gelu_contact(beN.A, beN.gc, beN.nc, _fmag(lo_, hi_)) if nat else 0.0
        sact = inj('act', q['act'] + e_act)
        radn = np.sqrt((rad_d * rad_d).sum(-1)) * (1 + 1e-12)
        Ract = _up(_up(0.5 * G2 * _sq(dpre)) + _up(radn * dpre))
        acc['rem']['act'] = (G2, rad_d, dpre)
        dact = _up(_up(_up(G1 * dpre) + Ract) + sact)
        psiact = _up(_up(_up(G1 * psipre) + Ract) + sact)
        psiact_in = _up(_up(_up(G1 * psipre_in) + Ract) + sact)
        if rxm:
            G2i = np.maximum(np.abs(d2_[0]), np.abs(d2_[1]))
            wrow = mk['wrow']
            Ract_mo = np.full(T, np.inf)
            for t in mk['K']:
                w = _up(0.5 * _up(G2i[t] * wrow))
                qa = min((rx_mlp_quad(mk['K'][t], mk['eK'][t], w, fa, S_, dg, E_, float(psin[t]), acc['s']['pre'][t], float(Rpre[t])) for (i, tt), (fa, S_, dg, E_) in acc['rx']['facs'].items() if tt == t))
                rw = _up(rad_d[t] * wrow)
                Ract_mo[t] = float(_up(_up(qa * qa) + _up(math.sqrt(float(np.sum(rw * rw))) * (1 + 1e-12) * dpre[t])))
            acc['rx']['G2i'], acc['rx']['Ract_mo'] = (G2i, Ract_mo)
    acc['d']['act'] = dact
    e_mo = NB.dot_contact(beN.A, rp.W.shape[0] + 1, beN.A.add(_uplin(_up(np.abs(r['act']) + dact[:, None]), rp.absW), rp.babs)) if nat else 0.0
    smo = inj('mo', q['mo'] + e_mo)
    dmo = _up(_up(Wpn * dact) + smo)
    psimo = _up(_up(Wpn * psiact) + smo)
    e_y = NB.add_contact(beN.A, _up(np.abs(r['y']) + (dxm + dmo)[:, None])) if nat else 0.0
    sy = inj('y', q['y'] + e_y)
    dy = _up(_up(dxm + dmo) + sy)
    psiy = _up(_up(psixm + psimo) + sy)
    if mlp is not None:
        psimo_in = _up(_up(Wpn * psiact_in) + smo)
        if net.parallel:
            psiy = np.minimum(psiy, _up(_up(psixm + psimo_in) + sy))
        else:
            psiy = np.minimum(psiy, _up(_up(_up(nIM * psixm) + psimo_in) + sy))
    psiy_rv = psiy.copy()
    if rx is not None:
        attn = psixm if net.parallel else _up(_up(nIM * acc['rx']['psixm0']) + _up(acc['rx']['SM']['y'].sum(0)))
        if rxm:
            wrow = mk['wrow']
            gpa = np.abs(r['dact_mid'])
            own = np.full(T, np.inf)
            for t in mk['K']:
                bx_pre, bx_act = (acc['s']['pre'][t], acc['s']['act'][t])
                ipre = min(float(_up(mk['Pn'][t] * spre[t])), float(_up(np.sum(_up(_up(gpa[t] * bx_pre) * wrow)))))
                iact = min(float(_up(Wpn * sact[t])), float(_up(np.sum(_up(bx_act * wrow)))))
                own[t] = float(_up(_up(_up(ipre + _up(mk['Nn'][t] * Rh2[t])) + _up(acc['rx']['Ract_mo'][t] + iact)) + smo[t]))
            own = np.minimum(own, _up(_up(Wpn * psiact_in) + smo))
        else:
            own = _up(_up(Wpn * psiact_in) + smo)
        psiy = np.minimum(psiy, _up(_up(attn + own) + sy))
        acc['rx']['psi_y_rv'], acc['rx']['psi_y_rx'] = (psiy_rv, _up(_up(attn + own) + sy))
        acc['rx']['attn_y'], acc['rx']['own_y'] = (attn, own)
    acc['d']['mo'], acc['d']['y'], acc['d']['x'] = (dmo, dy, dx)
    acc['psi'] = psiy
    acc['lip'] = {'qkv': lip1, 'pre': lip2}
    mx = lambda v: float(np.max(v)) if np.size(v) else 0.0
    acc['trace'] = {'psi_qkv': mx(psi_qkv), 'R_qkv': mx(Rq), 'psi_s': mx(psis), 'R_softmax': mx(R_sm), 'psi_p': mx(psip), 'R_blend': mx(Rz), 'psi_z': mx(psiz), 'psi_a': mx(psia), 'psi_xm': mx(psixm), 'R_pre': mx(Rpre), 'psi_pre_in': mx(psipre_in), 'psi_act_in': mx(psiact_in), 'psi_y': mx(psiy), 'd_qkv': mx(d_qkv), 'd_s_inf': mx(dinf), 'd_p': mx(dp2), 'd_z': mx(dzt), 'd_xm': mx(dxm), 'd_pre': mx(dpre), 'd_act': mx(dact), 'lip_qkv': mx(lip1), 'lip_pre': mx(lip2), 's_fresh_max': max((mx(v) for v in acc['s'].values()))}
    if rx is not None:
        fin = lambda v: float(np.max(np.where(np.isfinite(v), v, -np.inf))) if np.size(v) else 0.0
        acc['trace'].update({'rx_SM_z': mx(acc['rx']['SM']['z']), 'rx_SM_xm': mx(acc['rx']['SM']['xm']), 'rx_SM_y': fin(acc['rx']['SM']['y'].sum(0)), 'rx_psi_y_rv': fin(acc['rx']['psi_y_rv']), 'rx_psi_y_rx': fin(acc['rx']['psi_y_rx']), 'rx_attn_y': fin(acc['rx']['attn_y']), 'rx_own_y': fin(acc['rx']['own_y']), 'rx_psixm0': mx(acc['rx']['psixm0']), 'rx_Ract_mo': fin(acc['rx'].get('Ract_mo', np.zeros(0)))})
        acc['rx'].pop('facs', None)
    if nat and np.any(beN.code):
        raise Refusal('reverse-native-refusal', f"block {l}: {set(beN.reasons()) - {''}}")
    return acc

def _gersh(C) -> float:
    """lambda_max(C) <= the largest absolute row sum (symmetric C), rounded up."""
    return float(_up(np.max(np.abs(C).sum(1)) * _absfix(C.shape[0] + 1)))

def block_jacobian(net, l, r, q, tabs, read_pos=None, chunk: int=512, nodes: bool=True):
    """B^_l [T D (or D at read_pos), T D] by batched JVPs, and eps_l >= ||Bt_l - B^_l||_2 (the running error's
    Frobenius norm); `nodes`: the realized Jacobians [T D, ...] of the scores, softmax rows, blend and attention
    residual with respect to the block's input, and their running errors' squared Frobenius norms."""
    T, D = r['x'].shape
    N = T * D
    rows = slice(None) if read_pos is None else slice(read_pos * D, (read_pos + 1) * D)
    out_n = N if read_pos is None else D
    Bm = np.empty((out_n, N))
    e2 = 0.0
    Jn, En = ({}, {})
    if nodes:
        shp = {'s': (net.NH, T, T), 'p': (net.NH, T, T), 'z': (T, net.nq), 'xm': (T, D)}
        Jn = {k: np.empty((N,) + v) for k, v in shp.items()}
        En = {k: np.zeros(v[:-1]) for k, v in shp.items()}
    for s in range(0, N, chunk):
        cols = np.arange(s, min(N, s + chunk))
        dX = np.zeros((cols.size, T, D))
        dX.reshape(cols.size, N)[np.arange(cols.size), cols] = 1.0
        if nodes:
            dY, EY, nd = block_jvp(net, l, r, q, tabs, dX, track=True, nodes=True)
            for k, (tv, ev) in nd.items():
                Jn[k][cols] = tv.reshape((cols.size,) + Jn[k].shape[1:])
                En[k] += np.sum(ev.reshape((cols.size,) + Jn[k].shape[1:]) ** 2, axis=(0, -1))
        else:
            dY, EY = block_jvp(net, l, r, q, tabs, dX, track=True)
        Bm[:, cols] = dY.reshape(cols.size, N)[:, rows].T
        e2 += float(np.sum(EY.reshape(cols.size, N)[:, rows] ** 2))
    eps = float(_up(math.sqrt(_up(e2 * _absfix(out_n * N + 1)))))
    return (Bm, eps, Jn, En) if nodes else (Bm, eps)

def node_devs(Jn, En, C, n_inj, dglob, keep=None):
    """RV3 inside the block: the block input's deviation carried to each intra-block value through its REALIZED
    Jacobian J and grouped with the Gram majorant, ||J_t Delta_l||^2 <= n_l lambda_max(J_t^T C J_t) (+ the JVP's running
    error times ||Delta_l||): per position (blend, attention residual) or per head and query row (scores, softmax).
    `keep` (RV2's RX2/RX4, a dict): also the Grams themselves -- the scores' row Grams G_ht = J_r^T C J_r and the
    attention residual's per-position G_t -- with their rounding bounds and the JVP's running-error norms, and the
    factor n_l and dglob they pair with; the default path is unchanged."""
    N = C.shape[0]
    fc = fro_up(C)
    out = {}
    if keep is not None:
        keep.update({'S': float(n_inj), 'dglob': float(dglob), 'Gs': {}, 'eGs': {}, 'Es': {}, 'Gxm': {}, 'eGxm': {}, 'Exm': {}})
    for k in ('z', 'xm'):
        J = Jn[k]
        T = J.shape[1]
        CJ = C @ J.reshape(N, -1)
        v = np.empty(T)
        for t in range(T):
            Jt = J[:, t, :]
            G = Jt.T @ CJ.reshape(N, T, -1)[:, t, :]
            G = 0.5 * (G + G.T)
            eg = float(_up(_gam(2 * N + 2) * fro_up(Jt) ** 2 * fc))
            lam = spectral_upper(G, J=6) + eg
            v[t] = _up(_up(math.sqrt(n_inj * lam)) + _up(math.sqrt(float(En[k][t]) * _absfix(N + 1)) * dglob))
            if keep is not None and k == 'xm':
                keep['Gxm'][t], keep['eGxm'][t] = (G, eg)
                keep['Exm'][t] = float(_up(math.sqrt(float(En[k][t]) * _absfix(N + 1))))
        out[k] = v
    for k in ('s', 'p'):
        J = Jn[k]
        NH, T = (J.shape[1], J.shape[2])
        CJ = (C @ J.reshape(N, -1)).reshape(J.shape)
        v = np.zeros((NH, T))
        for h in range(NH):
            for t in range(T):
                Jr = J[:, h, t, :t + 1]
                G = Jr.T @ CJ[:, h, t, :t + 1]
                G = 0.5 * (G + G.T)
                eg = float(_up(_gam(2 * N + 2) * fro_up(Jr) ** 2 * fc))
                lam = (spectral_upper(G, J=6) if t else _gersh(G)) + eg
                v[h, t] = _up(_up(math.sqrt(n_inj * max(lam, 0.0))) + _up(math.sqrt(float(En[k][h, t]) * _absfix(N + 1)) * dglob))
                if keep is not None and k == 's':
                    keep['Gs'][h, t], keep['eGs'][h, t] = (G, eg)
                    keep['Es'][h, t] = float(_up(math.sqrt(float(En[k][h, t]) * _absfix(N + 1))))
        out[k] = v
    return out

def _exp_up(b):
    """e^b rounded up (the library exp is within an ulp; 1e-15 relative covers it)."""
    return _up(np.exp(np.asarray(b, np.float64)) * (1.0 + 1e-15))

def _quad_sup(PG, ePG, S, w, inj):
    """RX2's joint support: an upper bound of sqrt(sup sum_s w_s u_s^2) over u = a + c with a a P J Delta (Delta Delta^T
    <= S C; PG = P J C J^T P^T as a float matrix within ePG in Frobenius) and |c_s| <= inj_s:
    sqrt(S lambda_max(W^1/2 PG W^1/2)) (Rayleigh over the ellipsoid; Weyl for the float error) plus ||W^1/2 inj||
    (Minkowski). w >= 0."""
    w = np.maximum(np.asarray(w, np.float64), 0.0)
    if not np.all(np.isfinite(w)) or not np.isfinite(ePG):
        return math.inf
    sw = np.sqrt(w) * (1 + 1e-15)
    M = sw[:, None] * PG * sw[None, :]
    M = 0.5 * (M + M.T)
    lam = spectral_upper(M, J=6) if M.shape[0] > 1 else max(float(M[0, 0]), 0.0)
    lam = float(_up(_up(lam + _up(_sq(float(np.max(sw))) * ePG)) + _up(_gam(4) * fro_up(M))))
    return float(_up(_up(math.sqrt(_up(S * max(lam, 0.0)))) + _up(math.sqrt(float(np.sum(_up(w * _sq(inj))))))))

def _row_gram(gk, h, t, p):
    """RX2's centred row Gram for one keep (one Gram majorant): (P G P^T, its error ePG, S, dglob, the JVP error E)."""
    G = gk['Gs'][h, t]
    n = t + 1
    P = np.eye(n) - np.outer(np.ones(n), p)
    PG = P @ G @ P.T
    fP = fro_up(P)
    ePG = float(_up(_up(fP * fP * gk['eGs'][h, t]) + _up(_gam(2 * n + 4) * fP * fP * fro_up(G))))
    return (0.5 * (PG + PG.T), ePG, gk['S'], gk['dglob'], gk['Es'][h, t], P)

def rx_softmax(net, h, t, p, rp, inj, grams, levels, d2row, eps_row):
    """RX1-RX2 for one score row (head h, query t): the real softmax's second-order remainder carried by each linear
    level's centred payloads, || Lambda R || <= 1/2 Q1 + 1/2 Q2 L1 + |kappa| ||sum p c^|| + ||C^||_F eps ||Delta s||.
    p, rp: the float row and |p - p^| (the point residual); inj [t+1]: |iota_s|, the score injections beyond the
    realized part; grams: the keeps (each Gram majorant with its S); levels: {name: (norms ||c^_s|| [t+1], kappa's
    payload bound)} -- the payload norms already bound the float products' error. Returns ({name: bound}, b [t+1])."""
    n = t + 1
    pu = _up(p + rp)
    corr = float(_up(math.sqrt(float(np.sum(_sq(rp)))) * d2row))
    best_b, rows = (None, [])
    for gk in grams:
        PG, ePG, S, dglob, E, P = _row_gram(gk, h, t, p)
        aP = np.abs(P)
        injP = _up(aP @ inj)
        jv = float(_up(_up(1.0 + math.sqrt(n) * math.sqrt(float(np.sum(p * p)))) * E * dglob))
        ii = _up(injP + _up(jv + corr))
        b = _up(np.sqrt(_up(S * _up(np.maximum(np.diag(PG), 0.0) + ePG))) + ii)
        rows.append((PG, ePG, S, ii, b))
        best_b = b if best_b is None else np.fmin(best_b, b)
    eb = _exp_up(best_b)
    q2w = _up(pu * eb)
    out = {}
    sdef = _sdef(p)
    pn2 = float(_row_up(p))
    for name, (cn, kap, cst) in levels.items():
        w1 = _up(q2w * cn)
        best = math.inf
        for PG, ePG, S, ii, b in rows:
            q1 = _quad_sup(PG, ePG, S, w1, ii) ** 2
            q2 = _quad_sup(PG, ePG, S, q2w, ii) ** 2
            L1 = float(_up(np.sum(_up(_up(pu * best_b) * cn))))
            ing = float(_up(_up(_up(math.sqrt(float(np.sum(_sq(cn)))) * eps_row) * d2row) + _up(_up(sdef * pn2) * _up(d2row * cst))))
            v = float(_up(_up(_up(0.5 * q1) + _up(0.5 * q2 * L1)) + _up(_up(0.5 * q2 * kap) + ing)))
            best = min(best, v)
        out[name] = best
    return (out, best_b)

def _rx_levels(net, l, r, q, h, t, pr, rp, Mt, eMt, nIMt):
    """RX3's realized payloads of row (h, t) at the blend (z), the attention residual (xm) and the block output (y):
    (v^_s - z^) at z, (v^_s - z^) W_O,h at xm, Lambda_t of that at y (Lambda_t = I + M_t serial, I parallel), each norm an
    upper bound of the exact L-chain image's (the float products' error added), with kappa's payload bound (the
    level's operator norm times |sum_s p^R_s v^_s - z^|) and ||c*|| (the level's image of z^)."""
    b = net.blocks[l]
    T = r['x'].shape[0]
    g = net.gidx[h]
    Vt = r['qkvr'][:t + 1, net.nq + net.nkv + g * net.DH:net.nq + net.nkv + (g + 1) * net.DH]
    zt = r['z'][t, h * net.DH:(h + 1) * net.DH]
    Wo = b['apW'][h * net.DH:(h + 1) * net.DH, :]
    aWo = net.absw(l, 'apW')[h * net.DH:(h + 1) * net.DH, :]
    dv = Vt - zt[None, :]
    adv = _up(np.abs(dv) * (1 + 2.0 ** (-52)))
    cz = _row_up(adv)
    pay = dv @ Wo
    epay = _up(_gam(net.DH + 2) * (adv @ aWo))
    cx = _up(_row_up(pay) + _row_up(epay))
    vnorm = _row_up(Vt)
    resid = float(_up(np.sum(_up(rp * vnorm)) + float(_row_up(q['z'][t, h * net.DH:(h + 1) * net.DH]))))
    Wh = float(net.wnorm_slice_rows(l, h))
    zW = zt @ Wo
    nzW = float(_row_up(zW))
    sz, sx = (float(_row_up(zt)), float(_up(nzW + _gam(net.DH + 2) * fro_up(np.abs(zt) @ aWo))))
    lv = {'z': (cz, float(_up(resid)), sz), 'xm': (cx, float(_up(Wh * resid)), sx)}
    if Mt is None:
        lv['y'] = lv['xm']
    else:
        Lam = np.eye(Mt.shape[0]) + Mt
        py = pay @ Lam.T
        aL = np.abs(Lam)
        pn = _up(_row_up(pay) + _row_up(epay))
        epy = _up(_up(_gam(Mt.shape[0] + 2) * _row_up(np.abs(pay) @ aL.T)) + _up(eMt * pn) + _up(fro_up(aL) * _row_up(epay)))
        cy = _up(_row_up(py) + epy)
        zy = zW @ Lam.T
        sy = float(_up(_row_up(zy) + _gam(Mt.shape[0] + 2) * fro_up(np.abs(zW) @ aL.T) + eMt * sx + fro_up(aL) * _up(sx - nzW)))
        lv['y'] = (cy, float(_up(nIMt * Wh * resid)), sy)
    return lv

def gram_factor(G, eG):
    """A factor of a float Gram that is PSD in exact arithmetic (within eG): (L, e, lamG) with G_exact <= L L^T + e I
    (L from the float eigendecomposition; e bounds the residual's norm, its rounding and eG) and lamG >= ||L||_2^2 and
    >= lambda_max(G_exact), as a bound of ||L||_2^2 plus e: ||L||_2 <= max(sw) ||Q||_2 + ||fl(Q sw) - Q sw||_F and
    ||Q||_2^2 <= 1 + ||Q^T Q - I|| (the float eigenvectors are not exactly orthonormal, and eigh's eigenvalues are not
    bounds). A non-finite Gram (a diverged deviation) or a failed decomposition gives the vacuous factor
    (None, inf, inf)."""
    if not (np.all(np.isfinite(G)) and np.isfinite(eG)):
        return (None, math.inf, math.inf)
    try:
        w, Q = np.linalg.eigh(0.5 * (G + G.T))
    except np.linalg.LinAlgError:
        return (None, math.inf, math.inf)
    sw = np.sqrt(np.maximum(w, 0.0))
    L = Q * sw[None, :]
    R = G - L @ L.T
    n = G.shape[0]
    e = float(_up(_up(fro_up(R) + _gam(n + 4) * (fro_up(np.abs(Q) * sw[None, :]) ** 2 + fro_up(G))) + eG))
    oq = float(_up(fro_up(Q.T @ Q - np.eye(n)) + _up(_gam(n + 2) * _sq(fro_up(np.abs(Q))))))
    nL = float(_up(_up(float(np.max(sw)) * _up(math.sqrt(_up(1.0 + oq)))) + _up(2.0 ** (-53) * fro_up(np.abs(Q) * sw[None, :]))))
    return (L, e, float(_up(_sq(nL) + e)))

def _lam_GA(fac, A, eA, lamA):
    """An upper bound of lambda_max(G^1/2 A G^1/2) for the factored Gram `fac` and A (float, within eA of an exact PSD
    A_x, lamA >= lambda_max(A_x)): lambda(G^1/2 A G^1/2) = lambda(A^1/2 G A^1/2) is monotone in G (A >= 0), so
    lambda <= lambda(L^T A_x L) + e lamA <= lambda(L^T A L) + ||L||^2 eA + e lamA (Weyl)."""
    L, e, lamG = fac
    if L is None or not np.isfinite(lamA):
        return math.inf
    LAL = L.T @ A @ L
    eL = float(_up(_gam(2 * L.shape[0] + 4) * fro_up(np.abs(L)) ** 2 * fro_up(np.abs(A))))
    return float(_up(_up(_up(spectral_upper(0.5 * (LAL + LAL.T), J=6) + eL) + _up(e * lamA)) + _up(lamG * eA)))

def rx_mlp_quad(K, eK, w, fac, S, dglob, E, inj_ball, inj_box, R_ball):
    """RX4's joint support for the MLP read: an upper bound of sqrt(sup sum_i w_i Delta pre_i^2) over Delta pre =
    K (J Delta + iota) + iota_pre, with J Delta in the Gram's ellipsoid (`fac`, the factored J C J^T, with S), the JVP's
    error E dglob, ||iota|| <= inj_ball (the attention half's injections at the MLP input), |iota_pre,i| <= inj_box_i
    (pre's own injection) plus a ball of radius R_ball (the norm-read remainder through W_in). w >= 0 [F']; K within
    eK (Frobenius) of the exact L-chain."""
    w = np.maximum(np.asarray(w, np.float64), 0.0)
    wmax = float(np.max(w))
    A = K.T * w[None, :] @ K
    A = 0.5 * (A + A.T)
    eA = float(_up(_up(2.0 * fro_up(K) * wmax * eK + wmax * eK * eK) + _up(_gam(K.shape[0] + 4) * wmax * fro_up(np.abs(K)) ** 2)))
    lamA = float(_up(spectral_upper(A, J=6) + eA))
    lam = _lam_GA(fac, A, eA, lamA)
    sqA = math.sqrt(lamA)
    return float(_up(_up(_up(math.sqrt(_up(S * lam))) + _up(sqA * _up(E * dglob + inj_ball))) + _up(_up(math.sqrt(float(np.sum(_up(w * _sq(inj_box)))))) + _up(math.sqrt(wmax) * R_ball))))

def _psi_majorant(psi_t, D):
    """Psi = (sum_s psi_s) blockdiag(psi_t I_D) >= psi psi^T (Cauchy-Schwarz with weights psi_t): its diagonal."""
    tot = float(_up(np.sum(psi_t) * (1 + 1e-12)))
    return np.repeat(_up(tot * psi_t), D)

def balanced_step(Cw, Bm, eps, nb, lamCw, psi, D):
    """RX5, one block of the balanced Gram: C'_(l+1) = (B^ C' B^^T + iso I)/theta + Psi_l/(1 - theta) with
    Psi_l = (sum psi) blockdiag(psi_t I_D) >= psi psi^T and iso covering B~ - B^ (eps, the JVP's error) and the products'
    rounding, so Delta_(l+1) Delta_(l+1)^T <= C'_(l+1) whenever Delta_l Delta_l^T <= C'_l (the weighted Cauchy-Schwarz
    (a + b)^2 <= a^2/theta + b^2/(1 - theta), any theta in (0, 1)). theta = sqrt(a) / (sqrt(a) + sqrt(b)), a and b the
    carried and the fresh scale (the largest diagonal block's lambda_max, the majorant's largest entry): a tightness
    choice. The gate's adversary "balanced-cs" drops both 1/theta factors. Returns (C'_(l+1), theta)."""
    N = Bm.shape[1]
    Cnw = Bm @ Cw @ Bm.T
    Cnw = 0.5 * (Cnw + Cnw.T)
    rndw = float(_up(_gam(2 * N + 2) * _up(fro_up(Bm) ** 2) * fro_up(Cw) + 2.0 ** (-52) * fro_up(Cnw)))
    isow = float(_up(_up(_up(2.0 * eps * nb * lamCw) + _up(eps * eps * lamCw)) + rndw))
    Cnw[np.diag_indices_from(Cnw)] = _up(Cnw.diagonal() + isow)
    npos = Cnw.shape[0] // D
    a = max((spectral_upper(Cnw[t * D:(t + 1) * D, t * D:(t + 1) * D]) for t in range(npos)))
    pm = _psi_majorant(psi, D)
    b = float(np.max(pm))
    if not (math.isfinite(a) and math.isfinite(b)):
        Cnw[...] = np.inf
        return (Cnw, float('nan'))
    if b == 0.0:
        return (Cnw, 1.0)
    theta = 1e-12 if a == 0.0 else min(max(math.sqrt(a) / (math.sqrt(a) + math.sqrt(b)), 1e-12), 1.0 - 1e-12)
    if 'balanced-cs' in _DROP:
        Cnw[np.diag_indices_from(Cnw)] = _up(Cnw.diagonal() + pm)
        return (Cnw, theta)
    Cnw *= float(_up(1.0 / _dn(theta))) if a > 0.0 else 0.0
    sr = float(_up(2.0 ** (-52) * fro_up(Cnw)))
    Cnw[np.diag_indices_from(Cnw)] = _up(_up(Cnw.diagonal() + sr) + _up(pm * float(_up(1.0 / _dn(1.0 - theta)))))
    return (Cnw, theta)

def _unread(psi):
    """RV3-6 (Codex's unread-record charge, `SupportedFreshAccount.unread_charge`, at the read I = {t}): per position t
    a lower bound of (sum_(s != t) psi_s) psi_t, the part of the global fresh majorant's block (t, t),
    (sum_s psi_s) psi_t I, that position t's own majorant psi_t^2 I (`local_majorant` on I = {t}) does not hold."""
    psi = np.asarray(psi, np.float64)
    n = psi.size
    tot = float(_dn(float(np.sum(psi)) * NB.float_dn(1 - NB.gamma(n + 1))))
    return np.maximum(0.0, _dn(np.maximum(0.0, _dn(tot - psi)) * psi))

def deviation(net, tr, q, tabs, s_embed, sem_native, beN, gelu_C, read_pos, ball=0.0, log=None, keep_accounts: bool=True, planted: float=0.0, rx=None, block_account=None, chunk: int=512):
    """RV3 over the whole net for one semantics. Returns per block the account (`block_account`) at the certified
    per-position deviations, the block's eps, the growth record, and the final stream's deviation d_F at read_pos.
    `rx` (RV2, a set of RX factors): RX1-RX4 inside every block; with "weighted", RX5 -- a second Gram C' with the
    balanced Cauchy-Schwarz weight theta_l = sqrt(a) / (sqrt(a) + sqrt(b)) (any theta in (0, 1) is sound: Delta Delta^T
    <= C'), every deviation the minimum of RV's and C''s, the node Grams kept from both; with rx None the path is RV's.
    RV3: `block_account` (default this module's) is called with this module's signature -- `reverse_llama`'s account
    reads rx["positions"] and rx["mlp"]; `chunk` the batched JVP's tangents; rx's "swiglu" keeps the SwiGLU half's realized maps; rx's "unread" (RV3-6) reads each position's deviation entering a
    block from its own marginal: with Delta_(l+1) = B Delta_l + psi_l and Delta_l Delta_l^T <= n C_l (the global
    recursion), (B Delta_l)_t (B Delta_l)_t^T <= n (B C_l B^T)_tt and psi_t psi_t^T <= psi_t^2 I, so by the same weighted
    Cauchy-Schwarz ||Delta_(l+1,t)||^2 <= (n + 1) lambda(C_(l+1,tt) - u_t I), u_t = (sum_(s != t) psi_s) psi_t, the last
    fresh account's unread charge at I = {t} (`unread_charge`); no causal premise is used (the older accounts' charges,
    mixed by B, are not subtracted); for C' the charge is u / (1 - theta)."""
    ba = block_account if block_account is not None else globals()['block_account']
    T, D = tr[0]['x'].shape
    N = T * D
    bl = np.broadcast_to(np.asarray(ball, np.float64), (T, D))
    sig = (np.sqrt((s_embed * s_embed).sum(-1)) + np.sqrt((bl * bl).sum(-1))) * (1 + 1e-12)
    C = np.diag(_psi_majorant(sig, D))
    n_inj = 1
    wtd = rx is not None and 'weighted' in rx
    pre = rx is not None and 'unread' in rx
    Cw = C.copy() if wtd else None
    u = _unread(sig) if pre else None
    uw = u.copy() if pre else None
    accs, recs = ([], [])
    blk = lambda M, t: M[t * D:(t + 1) * D, t * D:(t + 1) * D]
    for l, r in enumerate(tr):
        t0 = time.time()
        last = l == net.L - 1
        su = [spectral_upper(C[t * D:(t + 1) * D, t * D:(t + 1) * D]) for t in range(T)]
        dpos = np.array([math.sqrt(n_inj) * math.sqrt(su[t]) for t in range(T)]) * (1 + 1e-12)
        if pre:
            dpos = np.fmin(dpos, np.array([math.sqrt(n_inj) * math.sqrt(max(0.0, float(_up(su[t] - u[t])))) for t in range(T)]) * (1 + 1e-12))
        dpos_rv = dpos.copy()
        if wtd:
            suw = [spectral_upper(blk(Cw, t)) for t in range(T)]
            dw = np.array([math.sqrt(suw[t]) for t in range(T)]) * (1 + 1e-12)
            if pre:
                dw = np.fmin(dw, np.array([math.sqrt(max(0.0, float(_up(suw[t] - uw[t])))) for t in range(T)]) * (1 + 1e-12))
            dpos = np.fmin(dpos, dw)
        if 'depth-grouping' in _DROP and l > 0:
            dpos = np.zeros(T)
        lamC = _gersh(C)
        Bm, eps, Jn, En = block_jacobian(net, l, r, q[l], tabs, read_pos if last else None, chunk=chunk)
        rxd = None
        if rx is None:
            real = None if 'intra-crude' in _DROP else node_devs(Jn, En, C, n_inj, math.sqrt(n_inj * lamC) * (1 + 1e-12))
        else:
            kA = {}
            real = node_devs(Jn, En, C, n_inj, math.sqrt(n_inj * lamC) * (1 + 1e-12), keep=kA)
            grams, Ctt = ([kA], [{t: blk(C, t) * 1.0 for t in range(T)} if net.parallel else None])
            if wtd:
                lamCw = _gersh(Cw)
                kB = {}
                realB = node_devs(Jn, En, Cw, 1, math.sqrt(lamCw) * (1 + 1e-12), keep=kB)
                real = {k: np.fmin(real[k], realB[k]) for k in real}
                grams.append(kB)
                Ctt.append({t: blk(Cw, t) * 1.0 for t in range(T)} if net.parallel else None)
            if net.parallel:
                for gk, ct in zip(grams, Ctt):
                    gk['Ctt'] = ct
            rxd = {'grams': grams, 'Ctt': [gk.get('Ctt') for gk in grams], 'factors': rx}
            rxd['positions'] = [read_pos] if last else list(range(T))
        del Jn
        km = {} if rx is not None else None
        mlp = None if 'intra-crude' in _DROP else mlp_realized(net, l, r, q[l], [read_pos] if last else None, keep=km, swiglu=rx is not None and 'swiglu' in rx)
        if rxd is not None:
            rxd['mlp'], rxd['nIM'] = (km, mlp[1])
        acc = ba(net, l, r, q[l], tabs, dpos, sem_native, beN, gelu_C, planted, real=real, mlp=mlp, rx=rxd)
        if rxd is not None:
            acc['rx']['grams'] = [{k: gk[k] for k in ('S', 'dglob', 'Gs', 'eGs', 'Es')} for gk in rxd['grams']]
            del rxd, km
        nb = norm_upper(Bm, J=6)
        psi = acc['psi'] if not last else acc['psi'][read_pos:read_pos + 1]
        Cn = Bm @ C @ Bm.T
        Cn += Cn.T
        Cn *= 0.5
        rnd = float(_up(_gam(2 * N + 2) * _up(fro_up(Bm) ** 2) * fro_up(C) + 2.0 ** (-52) * fro_up(Cn)))
        iso = float(_up(_up(_up(2.0 * eps * nb * lamC) + _up(eps * eps * lamC)) + rnd))
        del C
        Cn[np.diag_indices_from(Cn)] = _up(Cn.diagonal() + _psi_majorant(psi, D) + iso)
        n_inj += 1
        theta = None
        if wtd:
            Cw, theta = balanced_step(Cw, Bm, eps, nb, lamCw, psi, D)
        if pre and (not last):
            u = _unread(psi)
            if wtd:
                okt = theta is not None and np.isfinite(theta) and (0.0 < theta < 1.0)
                uw = _dn(u * float(_dn(1.0 / _up(1.0 - theta)))) if okt else np.zeros(T)
        rec = {'block': l, 'd_in_max': float(dpos.max()), 'd_in': [float(v) for v in dpos], 'trace': acc['trace'], 'psi_max': float(np.max(psi)), 'norm_B_upper': nb, 'eps_jvp': eps, 'lambda_C_gersh': lamC, 'seconds': round(time.time() - t0, 2), 'psi_read': float(psi[-1] if last else psi[read_pos]), 'd_in_read': float(dpos[read_pos])}
        if rx is not None:
            rec.update({'d_in_rv_gram': float(dpos_rv.max()), 'theta': theta})
        if pre:
            rec['d_in_global_max'] = float(max((math.sqrt(n_inj - 1) * math.sqrt(v) for v in su)) * (1 + 1e-12))
        recs.append(rec)
        if log:
            trc = acc['trace']
            ll = f" [RX {trc['rx_psi_y']:.3e}; LL attn {trc['ll_attn_y']:.3e}, own {trc['ll_own_y']:.3e}]" if 'll_attn_y' in trc else ''
            log(f'    block {l}: d_in {dpos.max():.3e} (read {dpos[read_pos]:.3e}), psi {np.max(psi):.3e}{ll}, ||B|| <= {nb:.3g}, eps {eps:.1e}, {time.time() - t0:.1f} s' + (f" [RV's Gram {dpos_rv.max():.3e}; theta {theta}]" if rx is not None else ''))
        if keep_accounts:
            accs.append(acc)
        C = Cn
        del Bm
    dF = float(math.sqrt(n_inj) * math.sqrt(spectral_upper(C)) * (1 + 1e-12))
    out = {'accounts': accs, 'records': recs, 'd_F': dF, 'n_inj': n_inj}
    if wtd:
        dFw = float(math.sqrt(spectral_upper(Cw)) * (1 + 1e-12))
        out.update({'d_F_rv_gram': dF, 'd_F_weighted': dFw, 'd_F': min(dF, dFw)})
    return out

def readout_bounds(net, xF, top, dF, beR, beN, native):
    """Tier 1 for every rival u at once: the exact readout at x^_F enclosed, its native contact at the deviation box
    (N), and the mean-value Lipschitz term rho_max^F ||g_f (.) (U_top - U_u)|| d_F. Returns (lo, hi, con, lip, rho_max)."""
    x = xF[None]
    tp, mlo, mhi = beR.logits_read((x, x), np.array([top]))
    mlo, mhi = (mlo[0], mhi[0])
    D = xF.shape[0]
    Rf = beR.f['lnf']
    con = np.zeros(net.U.shape[0])
    if native is not None:
        A = beN.A
        lo, hi = _box(x, np.array([dF]))
        xlo, xhi, rlo, rhi = beN._centre((lo, hi))
        H, Hh = NB.ln_row(A, beN.ln, _fmag(xlo, xhi), rhi[:, None], Rf.gabs, Rf.babs)
        Cv = A.add(_uplin(A.add(H, A.mul(A.c(NB.gamma(D)), Hh)), Rf.absW), A.c(D * NB.ETA))[0]
        con = A.add(Cv[top], Cv)
    W = (net.U[top][None, :] - net.U) * net.lnfg[None, :]
    wn = np.sqrt((W * W).sum(1)) * (1 + 4e-16 * D) + 1e-300
    if native is not None and net.norm == 'ln' and ('centering-contact' not in _DROP):
        con = A.add(con, _up(_up(float(rhi[0]) * wn) * float(_centering_F2(beN, (lo, hi))[0])))
    _, _, _, rhi = beR._centre((x, x))
    rmax = float(_rho_ball(rhi, net.eps, np.array([dF]), D)[0])
    lip = _up(_up(rmax * wn) * dF)
    con[top] = 0.0
    return (mlo, mhi, con, lip, rmax)

def adjoint_bound(net, tr, tabs, dev, xF, top, u, beR, rmax_F, dF, embed_s, ball=0.0):
    """RV2 for one rival u: (first order, second order, the backward pass's residual term, the per-block split), from
    one backward pass along the reference values."""
    D = xF.shape[0]
    T = tr[0]['x'].shape[0]
    rho, z, h = _final_parts(net, xF)
    wv = net.U[top] - net.U[u]
    w = wv * net.lnfg * rho
    uu = w - z * ((w * z).sum() / D)
    gF = uu - uu.mean() if net.norm == 'ln' else uu
    aw = np.abs(wv) * np.abs(net.lnfg) * rho
    au = aw + np.abs(z) * (aw * np.abs(z)).sum() / D
    resF = _up(net.gam * (au + au.mean()) * net.fix + _up(2.0 ** (-52) * aw))
    xc = xF - xF.mean() if net.norm == 'ln' else xF
    xlo_, xhi_, rlo, rhi = beR._centre((xF[None], xF[None]))
    epsF = float(_eps_nr(net, (rlo, rhi, xlo_, xhi_), np.array([rho]), z[None], xc[None])[0])
    gwn = float(np.sqrt(((wv * net.lnfg) ** 2).sum()) * (1 + 1e-12))
    so = float(_up(gwn * _up(_up(3.0 * rmax_F * rmax_F / math.sqrt(D) * dF * dF) + _up(epsF * dF))))
    ar = float(_up(np.sqrt((resF * resF).sum()) * dF))
    fo = 0.0
    per_block = []
    gY = np.zeros((1, T, D))
    gY[0, dev['read_pos']] = gF
    for l in range(net.L - 1, -1, -1):
        r = tr[l]
        acc = dev['accounts'][l]
        G, RES = block_vjp(net, l, r, tabs, gY)
        d = acc['d']
        f_l = 0.0
        for key, sv in acc['s'].items():
            f_l += float(_up(np.sum(np.abs(G[key][0]) * sv) * _absfix(G[key][0].size + 1)))
        f_l = float(_up(f_l * _absfix(len(acc['s']) + 1)))
        fo += f_l
        s2 = float(np.sum(G['gh_qkv'][0] * acc['rem']['qkv']) + np.sum(G['gh_fc'][0] * acc['rem']['pre']))
        dq, dk, sc_hi, sc_rad, qn, knh = acc['rem']['s']
        gs = np.abs(G['s'][0])
        if 'qk' in acc['rem']:
            s2 += float(sc_hi * np.sum(gs * acc['rem']['qk']))
        else:
            s2 += float(sc_hi * np.sum(gs * (dq.T[:, :, None] * dk.T[:, None, :])))
        s2 += float(sc_rad * np.sum(gs * (dq.T[:, :, None] * knh.T[:, None, :] + qn.T[:, :, None] * dk.T[:, None, :])))
        Vsm, eps_sm, d2 = acc['rem']['p']
        gp_ = G['p'][0]
        if 'rx' not in acc:
            s2 += float(np.sum(np.abs(gp_).max(-1) * Vsm) + np.sum(np.sqrt((gp_ ** 2).sum(-1)) * eps_sm * d2))
        else:
            rvrow = np.abs(gp_).max(-1) * Vsm + np.sqrt((gp_ ** 2).sum(-1)) * eps_sm * d2
            rr = acc['rx']['rows']
            for (h, t), (injs, d2row, eps_row, bb, rpr) in rr.items():
                gr = gp_[h, t, :t + 1]
                pr = tr[l]['p'][h, t, :t + 1]
                cbar = float(np.dot(pr, gr))
                gh = _up(np.abs(gr - cbar) + _gam(t + 4) * (np.abs(gr) + float(np.dot(pr, np.abs(gr)))))
                kap = float(_up(np.sum(_up(rpr * np.abs(gr)))))
                sm, _ = rx_softmax(net, h, t, pr, rpr, injs, acc['rx']['grams'], {'g': (gh, kap, abs(cbar) * 1.000001)}, d2row, eps_row)
                rvrow[h, t] = min(float(rvrow[h, t]), sm['g'])
            one = tr[l]['p'][:, 0, 0] == 1.0
            rvrow[one, 0] = 0.0
            s2 += float(np.sum(rvrow))
        dp2, dvsq = acc['rem']['z']
        gz = np.sqrt((G['z'][0].reshape(T, net.NH, net.DH) ** 2).sum(-1)).T
        s2 += float(np.sum(gz * dp2 * dvsq[None, :]))
        if net.act == 'swiglu':
            S2, rad_d, dpre = acc['rem']['sg']
            gsg = G['sg'][0]
            s2 += float(np.sum(0.5 * S2 * np.abs(gsg).max(-1) * dpre * dpre) + np.sum(np.sqrt(((gsg * rad_d) ** 2).sum(-1)) * dpre))
            dsg, dpre2 = acc['rem']['act']
            s2 += float(np.sum(np.abs(G['act'][0]).max(-1) * dsg * dpre2))
        else:
            G2, rad_d, dpre = acc['rem']['act']
            ga = G['act'][0]
            quad = 0.5 * G2 * np.abs(ga).max(-1)
            if 'rx' in acc and 'G2i' in acc['rx']:
                quad = np.minimum(quad, 0.5 * (acc['rx']['G2i'] * np.abs(ga)).max(-1) * 1.000001)
            s2 += float(np.sum(quad * dpre * dpre) + np.sum(np.sqrt(((ga * rad_d) ** 2).sum(-1)) * dpre))
        so += float(_up(s2 * 1.000001))
        a_ = 0.0
        pair = {'x': d['x'], 'qkv': d['qkv'], 'qkvr': d['qkv'], 'p': d['p'], 's': d['s2'], 'z': d['z'], 'xm': d['xm'], 'pre': d['pre'], 'act': d['act'], 'sg': d.get('sg')}
        for key, res in RES.items():
            dd = pair.get(key)
            if dd is None:
                continue
            rr = res[0]
            a_ += float(np.sum(np.sqrt((rr * rr).sum(-1)) * dd))
        if 'adjoint-residual' in _DROP:
            a_ = 0.0
        ar += float(_up(a_ * 1.000001))
        per_block.append({'block': l, 'first_order': f_l, 'second_order': float(s2), 'residual': float(a_)})
        gY = G['x']
    g0 = gY[0]
    f_in = float(_up(np.sum(np.abs(g0) * _up(embed_s + np.asarray(ball, np.float64))) * _absfix(g0.size + 1)))
    fo += f_in
    per_block.reverse()
    if 'second-order' in _DROP:
        so = 0.0
    return {'first_order': float(_up(fo * _absfix(net.L + 1))), 'second_order': float(_up(so)), 'residual': float(_up(ar)), 'first_order_input': f_in, 'per_block': per_block, 'grad_input_l1': float(np.abs(g0).sum())}
RX_FACTORS = frozenset({'ratio', 'carry', 'mlp', 'weighted'})
RV3_FACTORS = frozenset({'nr', 'qk', 'rows', 'swiglu', 'unread'})

def _kind(native, rx=None):
    if rx is not None and rx & RV3_FACTORS:
        return 'reverse-decision-bound-iii' if native is None else 'native-reverse-decision-bound-iii'
    if rx is not None:
        return 'reverse-decision-bound-ii' if native is None else 'native-reverse-decision-bound-ii'
    return 'reverse-decision-bound' if native is None else 'native-reverse-decision-bound'

def certify_reverse(P, ids=None, X0=None, read_pos=None, native=None, top=None, report: int=8, ball=0.0, log=None, max_tier2: int=64, planted: float=0.0, rx=None, block_account=None, net_cls=None, chunk: int=512, kind=None, notes_extra: str=''):
    """THE DECISION-DIRECTION REVERSE BOUND at the point `ids` (or the declared residual X0 entering block 0, with no
    embedding contact), read at `read_pos` (default the last): F_R (`native=None`) or every member of N. Returns a
    dict: the verdict (every rival's lower margin > 0), the tier-1 and tier-2 accounts, the per-block deviation and
    first-order records, the costs. `rx` (RV2): a subset of RX_FACTORS (or True for all): RX1-RX5 as minima with RV's
    bounds of the same quantities, verdict kinds `*-reverse-decision-bound-ii`; None is RV's method unchanged. RV3: rx
    may add RV3_FACTORS (kinds `*-reverse-decision-bound-iii`); `block_account` and `chunk` are `deviation`'s, `net_cls`
    the net's class (`reverse_llama` passes its own); `kind` and `notes_extra` name a caller's method."""
    if rx is True:
        rx = RX_FACTORS
    if rx is not None:
        rx = frozenset(rx)
        if not rx <= RX_FACTORS | RV3_FACTORS or not {'ratio', 'carry'} <= rx:
            raise ValueError(f'RX factors: a subset of {sorted(RX_FACTORS | RV3_FACTORS)} holding ratio and carry, not {sorted(rx)}')
    t_all = time.time()
    net = (net_cls or Net)(P)
    led = CP.Ledger()
    if X0 is None:
        X0, emb_iv, _ = net.embed(ids)
    else:
        X0 = np.asarray(X0, np.float64)
        emb_iv = (X0, X0)
    T = X0.shape[0]
    net.cover_keys(T)
    read_pos = T - 1 if read_pos is None else int(read_pos)
    beR = net.backend(None, led, T)
    beN = net.backend(native if native is not None else NB.DEFAULT, led, T)
    from . import archs as AR
    gelu_C = AR.arch_constants(led) if net.arch or net.act != 'tanh' else beR.C
    tr, tabs = trajectory(net, X0)
    q = point_residuals(net, tr, tabs, beR)
    for l, r in enumerate(tr):
        lo, hi = q[l]['dact']
        r['dact_mid'] = 0.5 * (lo + hi)
    s_embed = _dist(X0, *emb_iv)
    if native is not None and (not net.arch):
        s_embed = _up(s_embed + NB.add_contact(beN.A, _up(np.abs(X0) + s_embed)))
    if planted:
        s_embed = _up(s_embed + _up(planted * _up(np.abs(X0) + 1.0)))
    t_tr = time.time() - t_all
    dev = deviation(net, tr, q, tabs, s_embed, native is not None, beN, gelu_C, read_pos, ball, log=log, planted=planted, rx=rx, block_account=block_account, chunk=chunk)
    dev['read_pos'] = read_pos
    xF = tr[-1]['y'][read_pos]
    rho, z, h = _final_parts(net, xF)
    lg = net.U @ h + 0.0
    top = int(np.argmax(lg)) if top is None else int(top)
    mlo, mhi, con, lip, rmax = readout_bounds(net, xF, top, dev['d_F'], beR, beN, native)
    if planted:
        pw = _up(planted * _up(_uplin(_up(np.abs(h) + 1.0)[None], np.abs((net.U[top][None, :] - net.U).T))[0] + 1.0))
        con = _up(con + pw)
    lower1 = _dn(_dn(mlo - con) - lip)
    upper1 = _up(_up(mhi + con) + lip)
    lower1[top] = np.inf
    m_hat = lg[top] - lg
    m_hat[top] = np.inf
    order = np.argsort(np.where(np.isfinite(m_hat), m_hat, np.inf))
    need = [int(u) for u in np.flatnonzero(~(lower1 > 0)) if u != top]
    close = [int(u) for u in order[:report] if u != top]
    over = len(need) > max_tier2 or not np.isfinite(dev['d_F'])
    if over:
        need = sorted(need, key=lambda u: m_hat[u])[:max_tier2]
    tier2 = list(dict.fromkeys(sorted(set(need) | set(close), key=lambda u: m_hat[u])))
    stop = next((r['block'] for r in dev['records'] if not (np.isfinite(r['psi_max']) and r['d_in_max'] < 0.01 and (r['psi_max'] < 0.01))), None)
    lower = lower1.copy()
    upper = upper1.copy()
    t2 = {}
    for u in tier2:
        ab = adjoint_bound(net, tr, tabs, dev, xF, top, u, beR, rmax, dev['d_F'], s_embed, ball)
        tot = float(_up(_up(ab['first_order'] + ab['second_order']) + ab['residual']))
        l2 = float(_dn(_dn(mlo[u] - con[u]) - tot))
        lower[u] = max(lower[u], l2)
        upper[u] = min(upper[u], float(_up(_up(mhi[u] + con[u]) + tot)))
        t2[u] = {**ab, 'lower_tier2': l2, 'lower_tier1': float(lower1[u]), 'm_hat': float(m_hat[u]), 'exact_lo': float(mlo[u]), 'exact_hi': float(mhi[u]), 'contact': float(con[u])}
    lower[top] = np.inf
    nonfinite = int(np.sum(~np.isfinite(np.delete(lower, top))))
    lower = np.where(np.isnan(lower), -np.inf, lower)
    u_min = int(np.argmin(lower))
    lmin = float(np.clip(lower[u_min], -np.finfo(np.float64).max, np.finfo(np.float64).max))
    em = {'min_lower_margin': Fraction(lmin), 'uncertified_rivals': Fraction(int(np.sum(~(lower > 0)))), 'nonfinite_bounds': Fraction(nonfinite), 'd_F': Fraction(float(min(dev['d_F'], np.finfo(np.float64).max))), 'tier2_rivals': Fraction(len(tier2)), 'deviation_stop_block': Fraction(-1 if stop is None else stop), 'tier1_unsettled': Fraction(len(need)), 'failed_component_verdicts': Fraction(len(led.failed)), 'premise_blas_tree': Fraction(1), 'premise_library_functions': Fraction(1)}
    if u_min in t2 and all(np.isfinite([t2[u_min][k] for k in ('first_order', 'second_order', 'residual')])):
        em.update({'first_order_at_min': Fraction(t2[u_min]['first_order']), 'second_order_at_min': Fraction(t2[u_min]['second_order']), 'residual_at_min': Fraction(t2[u_min]['residual'])})
    notes = "RV1-RV6 (`recovered/reverse.py`): the decision functional's adjoint along the float64 reference trajectory, the exact identity with any multipliers, the deviation grouped over depth by the realized block Jacobians; PREMISE (Z0) ASSUMED, NOT CHECKED for the JVP/VJP/Gram products; PREMISE (L) ASSUMED, NOT CHECKED: math.log2/exp2 within 1e-12 (|lg| + 1) of the exponent, np.exp within 1e-15 relative, x ** -3.5 and x ** -2.5 within 1e-12 relative"
    if rx is not None:
        notes += "; RV2's RX1-RX5 (" + ', '.join(sorted(rx)) + "): the tilt-ratio remainder joined over the deviation set and carried by the realized payloads, the MLP half's remainders realized, the balanced Gram; each the minimum with RV's bound of the same quantity"
        if rx & RV3_FACTORS:
            notes += "; RV3's (" + ', '.join(sorted(rx & RV3_FACTORS)) + "): the attention norm-read's remainder carried by realized maps and its scalar score consumers, the joint bilinear, the row remainder, the SwiGLU keep, each position's unread charge; each the minimum with RV2's bound of the same quantity"
        if 'd_F_weighted' in dev:
            em.update({'d_F_rv_gram': Fraction(float(min(dev['d_F_rv_gram'], np.finfo(np.float64).max))), 'd_F_weighted_gram': Fraction(float(min(dev['d_F_weighted'], np.finfo(np.float64).max)))})
    if net.sc_err > 0.0:
        notes += f"; RV3-1: the score scale's ingredient (c - c^)(Dq . k + q . Dk) carried, |c - c^| <= {net.sc_err:.3g}"
    notes += notes_extra
    if native is not None:
        em.update(native.premises())
        notes += '; ' + native.notes()
    v = decide(kind or _kind(native, rx), f"RV2/RV6: every rival's pair margin of the {('real program F_R' if native is None else 'native class N')} at the point, bounded through the decision direction's adjoint", em, [('every pair margin positive', 'min_lower_margin', '>', 0), ('every bound finite', 'nonfinite_bounds', '==', 0), ('every rival certified', 'uncertified_rivals', '==', 0), ('every component verdict holds', 'failed_component_verdicts', '==', 0)], notes)
    out = {'verdict': v, 'top': top, 'least_rival': u_min, 'least_lower': float(lower[u_min]), 'stop_block': stop, 'tier2_budget_exceeded': bool(over), 'm_hat_least': float(np.min(m_hat)), 'tier1_unsettled': len(need), 'tier2': t2, 'deviation': dev['records'], 'd_F': dev['d_F'], 'rho_max_F': rmax, 'lower': lower, 'upper': upper, 'm_hat': m_hat, 'seconds': round(time.time() - t_all, 1), 'seconds_trajectory': round(t_tr, 1), 'T': T, 'read_pos': read_pos}
    if rx is not None:
        out.update({'rx': sorted(rx), 'd_F_rv_gram': dev.get('d_F_rv_gram'), 'd_F_weighted': dev.get('d_F_weighted')})
    return out
PEAK = {'gb': 0.0, 'cap': None}

def _cap(cap_gb):
    """Sample the working set every 0.5 s into PEAK; past `cap_gb` the process ends itself (exit 3). Started once."""
    if PEAK['cap'] is not None:
        return
    import os
    import threading
    psutil = _wb_import_optional('psutil', extra='all')
    PEAK['cap'] = float(cap_gb)
    p = psutil.Process()

    def run():
        while True:
            m = p.memory_info()
            g = max(m.rss, getattr(m, 'private', 0)) / 2 ** 30
            PEAK['gb'] = max(PEAK['gb'], g)
            if g > PEAK['cap']:
                print(f"SELF-CAP: working set {g:.2f} GB past {PEAK['cap']} GB", flush=True)
                os._exit(3)
            time.sleep(0.5)
    threading.Thread(target=run, daemon=True).start()

def _mirror_margins(P, X0, read_pos, top):
    """R1's reference: the kernel's float64 mirror (`affine._torch_mirror`, `archs.arch_mirror`) at the point."""
    torch = _wb_import_optional('torch', extra='torch')
    from . import affine as AF
    from . import archs as AR
    with torch.no_grad():
        fn = AR.arch_mirror(P, 0, read_pos) if isinstance(P, AR.ArchProgram) else AF._torch_mirror(P, 0, read_pos)
        y = fn(torch.as_tensor(np.asarray(X0, np.float64))).numpy()
    lg = P.U @ y
    return lg[top] - lg

def issue(P, name, sem, ids=None, X0=None, rx=None, llama=False, cap_gb=None, log=None):
    """ONE CERTIFICATE AT A DECLARED POINT, ISSUED AND RECORDED: `certify_reverse` (RV's method, or with `rx` a set of
    RX/RV3 factors) or, with `llama`, `reverse_llama.certify_reverse_llama`, for F_R (`sem` "real") or N ("native"), at
    the token ids `ids` (or the residual X0 entering block 0), read at the last position. R1, for the caller to treat
    as decisive: the kernel's float64 mirror's margins lie inside [lower, upper] at every rival where both are finite
    (None when no rival is). `cap_gb` starts the working-set cap (once per process; `PEAK`). `log` (default a flushing
    print) takes the certificate's per-block lines and the row's summary. Returns (row, res): the record row and
    `certify_reverse`'s dict, or a typed refusal's row and None (a refused certificate is a RESULT)."""
    if llama and rx is not None:
        raise ValueError("the Llama factors are certify_reverse_llama's own: rx is RV's or RX's")
    say = log if log is not None else lambda s: print(s, flush=True)
    if cap_gb is not None:
        _cap(cap_gb)
    rx = RX_FACTORS if rx is True else None if rx is None else frozenset(rx)
    method = 'llama' if llama else 'rv' if rx is None else 'rx:' + ','.join(sorted(rx))
    if X0 is None:
        X0 = Net(P).embed(ids)[0]
    rp = X0.shape[0] - 1
    native = None if sem == 'real' else NB.DEFAULT
    t0 = time.time()
    try:
        if llama:
            from .reverse_llama import certify_reverse_llama
            res = certify_reverse_llama(P, ids=ids, X0=None if ids is not None else X0, native=native, log=say)
        else:
            res = certify_reverse(P, ids=ids, X0=None if ids is not None else X0, native=native, log=say, rx=rx)
    except Refusal as r:
        say(f'  {name} [{sem}]: REFUSED {r}')
        return ({'object': name, 'semantics': sem, 'method': method, 'certified': False, 'refusal': r.code, 'detail': str(r), 'R1_mirror_inside': None, 'seconds': round(time.time() - t0, 1), 'peak_gb_so_far': round(PEAK['gb'], 2)}, None)
    top, u = (res['top'], res['least_rival'])
    mm = _mirror_margins(P, X0, rp, top)
    lo, hi = (res['lower'], res['upper'])
    rivals = np.arange(mm.size) != top
    sel = rivals & np.isfinite(lo) & np.isfinite(hi)
    r1 = bool(np.all(mm[sel] >= lo[sel]) and np.all(mm[sel] <= hi[sel])) if sel.any() else None
    row = {'object': name, 'semantics': sem, 'method': method, 'T': res['T'], 'read_pos': rp, 'top': top, 'certified': res['verdict'].holds, 'least_lower': res['least_lower'], 'least_rival': u, 'float64_margin_at_least': float(mm[u]), 'mirror_least_margin': float(np.min(mm[rivals])), 'width_at_least': float(hi[u] - lo[u]), 'tier1_unsettled': res['tier1_unsettled'], 'tier2': {int(k): v for k, v in res['tier2'].items()}, 'd_F': res['d_F'], 'rho_max_F': res['rho_max_F'], 'd_F_rv_gram': res.get('d_F_rv_gram'), 'd_F_weighted': res.get('d_F_weighted'), 'deviation': res['deviation'], 'R1_mirror_inside': r1, 'R1_tokens_checked': int(sel.sum()), 'seconds': res['seconds'], 'stop_block': res['stop_block'], 'tier2_budget_exceeded': res['tier2_budget_exceeded'], 'seconds_trajectory': res['seconds_trajectory'], 'peak_gb_so_far': round(PEAK['gb'], 2), 'verdict': res['verdict'].report()}
    say(f"  {name} [{sem}]: certified {row['certified']}, least lower {row['least_lower']:.10g} (rival {u}, float64 {row['float64_margin_at_least']:.10g}, width {row['width_at_least']:.3g}), d_F {res['d_F']:.3g}, tier 1 unsettled {res['tier1_unsettled']}, R1 {r1}, {res['seconds']} s, peak {PEAK['gb']:.2f} GB")
    return (row, res)

"""recovered/composer.py -- THE BOX COMPOSER: enclosures carried through a GPT-2 net in FM order (2026-10-31).

The kernel encloses each transformer primitive (`enclosures.py`); this module carries a declared input box through a
whole GPT-2 net, op by op in FM.1-14's order, to its FM.19 pair margins, and issues the decision through `decide`. It
is F7's `_Net` (`relic_bridge/recovered/second_org.py`; the F7 page §7.1 owed the lift) made a kernel owner, with a
second arithmetic and a proved native semantics. `--recovered-composer-check` gates it.

ONE COMPOSITION, TWO ARITHMETICS. `_forward` is written once against a backend:

  exact   exact rationals, one input at a time. Every irrational quantity enters through a kernel verdict kept in a
          `Ledger`: a certificate whose ledger recorded one failed verdict does not hold. A stored float64 enters as
          its exact dyadic value. In the real semantics this is F7's `_Net` op for op (its partitions reproduce).
  float   float64 intervals, vectorized over a batch of inputs. Every basic operation's result is rounded OUTWARD
          (np.nextafter of the round-to-nearest result, so the float interval holds the real one); every reduction
          runs in a fixed order and its own rounding is bounded by gamma_n (Higham Lemma 3.1) with every bound
          rounded up; exp -- hence the softmax and the tanh GELU -- is a range-reduced Taylor polynomial with a proved
          Lagrange remainder; its constants (ln 2, 1/j!, sqrt(2/pi), 0.044715, the GELU minimum's bracket) come from
          exact rationals bracketed by floats. No premise beyond IEEE binary64 itself (A1, `platform_check`).

THE DECLARED NETS (2026-10-31). `Program(model)` reads a GPT-2 module (the FM §3.1 domain); `Program.declared(...)`
takes the same per-block arrays from any net of the pre-norm family with these declared departures (the Nano page's
D2-D3): `causal=False` (every key eligible: bidirectional attention), `score_bias` (a fixed additive score bias per
block, head, query and key, added after the 1/sqrt(d_h) scale), `gelu="cheb"` (the serving engine's Chebyshev-erfc
GELU G_NR with its stored coefficients, `enclosures.gelu_cheb_formula`), and a readout bias. `_forward` enters at
block `start` (a mid-depth entry: X0 is then a declared residual box, never an embedding), reads one position or,
with `read_pos=None`, every position (a per-row readout), and calls a backend's `end_block` / `mid` hooks where it
has them (the affine-form backend's symbol management, `affine.py`).

PER-ROW REFUSAL (2026-10-31). The float backend types each input's refusal by its own code and never the batch:
`native-overflow-possible` (an enclosure reaching 2^300), `native-radicand-floor`, `softmax-size-condition`,
`nan-input` (a non-finite enclosure: NaN or inf reached an operation), `nonpositive-radicand`; `_exp_bounds` maps a
NaN argument to [0, +inf] (the hull of e^x over the extended reals) instead of raising. A refused row is never
certified (`certify_tokens`' `refusal` names its code), and every other row of its batch is decided on its own.

TWO SEMANTICS (FM §1.1). `native=None`: the enclosure of F_R, the real program. `native=NativeClass`: the enclosure of
every member of the native class N (`native_bounds`): each FM operation's REAL enclosure on its native input box,
widened by that operation's PROVED contact bound -- per operation, never a leftover; the real program is the member
with every contact zero, so a native certificate also certifies the real decision.

THE OPERATIONS AND THEIR FORMS (FM.1-14, FM.19):
  FM.1      the embedding wte[id] + wpe[t], exact (the caller declares any other input box)
  FM.2-4    LayerNorm then an affine read, RC-N1 folded: y_j = rho sum_i xc_i g_i W_ij + k_j with ONE shared rho =
            1/sqrt(var + eps) (exact: the kernel's squaring-verified rsqrt; float: IEEE sqrt outward); the native
            centring contact widens the centred box before rho and the read
  FM.5-6    scores Q.K / sqrt(d_h) per key, then the softmax row by OPPOSITE endpoints per entry (the kernel's
            theorem; independent per-entry corners are unsound), then the blend sum_s p_s V_s
  FM.7-9    the attention output z W_O + b_O over all heads at once (the recon's matmul) and the residual add
  FM.10-13  LayerNorm, c_fc, the configured GELU (unimodal: the maximum at an endpoint, the minimum at the
            bracketed critical point), c_proj, the residual add
  FM.14/19  the pair margin with rho_f factored: rho_f <(x C_D) . g_f, d_vu> + <b_f, d_vu>, d_vu = U_v - U_u exact

THE ENTRIES. `decide_tokens_exact` (one token sequence, exact), `certify_tokens` (a finite domain, float),
`bisect_cover` (THE DYADIC COVER of a declared interval, RC-K1: the kernel's one copy, which the callers' covers call)
and `PerWire` / `perwire_verdict` (RC-K4's per-wire route of the js32 class over a declared net, one operation deep
from the executed stores). The soundness arguments (T2-T4) are in
`mechanics/developments/RECOVERED_COMPUTATION_CORE_PROOFS.md`.

BLIND CLASS. A verdict encloses the program of the weights this process loaded on the box it was handed. The box's
binding (that it holds the declared inputs) is the caller's. A native verdict is about N: it cannot see whether a
given library honours (A2)-(A3); `measure_contacts` tests the bounds against the recon's own per-operation contacts.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import math
import time
from dataclasses import dataclass, field
from fractions import Fraction
from math import factorial
import numpy as np
NB = _wb_import_optional('atlas_whitebox.recovered.native_bounds', extra='optional')
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
Verdict = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Verdict', extra='optional')
decide = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'decide', extra='optional')
from .enclosures import constant_enclosure, exp_enclosure, gelu_cheb_enclosure, gelu_cheb_formula, gelu_erf_enclosure, gelu_tanh_enclosure, rsqrt_enclosure, softmax_row_enclosure, tanh_enclosure
ZERO, ONE = (Fraction(0), Fraction(1))
_TANH_FORMS = ('gelu_new', 'gelu_pytorch_tanh')

def fx(x) -> Fraction:
    """The exact dyadic value of one stored float64 (every float64 is a rational)."""
    return Fraction(float(x))

def _npd(t):
    return t.detach().double().cpu().numpy()

class Ledger:
    """Every kernel verdict one certificate rests on; `failed` must be empty for the certificate to hold."""

    def __init__(self):
        self.taken = 0
        self.failed = []
        self.kinds = {}

    def take(self, v: Verdict) -> Verdict:
        self.taken += 1
        self.kinds[v.kind] = self.kinds.get(v.kind, 0) + 1
        if not v.holds:
            self.failed.append(v.report())
        return v

@dataclass
class _XRead:
    """An exact LayerNorm-then-read: folded columns (c, k), and for the native contact |W| columns, |g|, |b|, |c|."""
    kind: str
    cols: list
    gabs: list
    babs: list
    abscols: list = field(default_factory=list)
    cabs: list = field(default_factory=list)
    dabs: list = field(default_factory=list)
    uabs: list = field(default_factory=list)

@dataclass
class _XAff:
    cols: list
    bias: list
    n: int
    has_bias: bool

@dataclass
class _FRead:
    g: np.ndarray
    gabs: np.ndarray
    babs: np.ndarray
    W: np.ndarray
    absW: np.ndarray
    Klo: np.ndarray
    Khi: np.ndarray
    cabs: np.ndarray

@dataclass
class _FAff:
    W: np.ndarray
    absW: np.ndarray
    b: np.ndarray
    babs: np.ndarray
_BLOCK_KEYS = ('ln1g', 'ln1b', 'caW', 'cab', 'apW', 'apb', 'ln2g', 'ln2b', 'fcW', 'fcb', 'pjW', 'pjb')
GELU_FORMS = ('tanh', 'erf', 'cheb')

class Program:
    """FM.1-14 of one GPT-2 net on the FM §3.1 domain, read from the weights once (float64, as stored); or, by
    `Program.declared`, any pre-norm net of the same block shape with the declared departures."""

    def __init__(self, model):
        cfg = model.config
        if getattr(cfg, 'scale_attn_by_inverse_layer_idx', False) or not getattr(cfg, 'scale_attn_weights', True):
            raise Refusal('outside-fm-3.1-domain', 'non-default attention scaling')
        act = getattr(cfg, 'activation_function', 'gelu_new')
        if act not in _TANH_FORMS + ('gelu',):
            raise Refusal('outside-fm-3.1-domain', f'activation {act!r}')
        if getattr(model.lm_head, 'bias', None) is not None:
            raise Refusal('outside-fm-3.1-domain', 'a biased readout')
        if cfg.n_embd % cfg.n_head:
            raise Refusal('outside-fm-3.1-domain', 'n_embd not divisible by n_head')
        T = model.transformer
        blocks = [{'ln1g': _npd(h.ln_1.weight), 'ln1b': _npd(h.ln_1.bias), 'caW': _npd(h.attn.c_attn.weight), 'cab': _npd(h.attn.c_attn.bias), 'apW': _npd(h.attn.c_proj.weight), 'apb': _npd(h.attn.c_proj.bias), 'ln2g': _npd(h.ln_2.weight), 'ln2b': _npd(h.ln_2.bias), 'fcW': _npd(h.mlp.c_fc.weight), 'fcb': _npd(h.mlp.c_fc.bias), 'pjW': _npd(h.mlp.c_proj.weight), 'pjb': _npd(h.mlp.c_proj.bias)} for h in T.h]
        self._setup(blocks, (_npd(T.ln_f.weight), _npd(T.ln_f.bias)), _npd(model.lm_head.weight), cfg.n_head, float(cfg.layer_norm_epsilon), 'erf' if act == 'gelu' else 'tanh')
        self.model = model
        self.wte, self.wpe = (_npd(T.wte.weight), _npd(T.wpe.weight))

    def _setup(self, blocks, lnf, U, n_head, eps_f, gelu, causal=True, score_bias=None, cheb_cof=None, readout_bias=None, name='gpt2'):
        if gelu not in GELU_FORMS:
            raise Refusal('gelu-form', f"{gelu!r}; known: {', '.join(GELU_FORMS)}")
        if gelu == 'cheb' and (cheb_cof is None or len(cheb_cof) < 2):
            raise Refusal('chebyshev-coefficients', 'the engine GELU needs its stored coefficients')
        self.model, self.wte, self.wpe, self.name = (None, None, None, name)
        self.gelu_form, self.causal = (gelu, bool(causal))
        self.cheb_cof = None if cheb_cof is None else tuple((float(c) for c in cheb_cof))
        self.blocks = [{k: np.asarray(b[k], np.float64) for k in _BLOCK_KEYS} for b in blocks]
        self.L, self.NH = (len(self.blocks), int(n_head))
        self.D = self.blocks[0]['ln1g'].shape[0] if self.blocks else np.asarray(lnf[0]).shape[0]
        if self.D % self.NH:
            raise Refusal('outside-declared-domain', 'd_model not divisible by n_head')
        self.DH = self.D // self.NH
        self.eps_f = float(eps_f)
        self.eps = Fraction(self.eps_f)
        self.U = np.asarray(U, np.float64)
        self.V = self.U.shape[0]
        self.readout_bias = None if readout_bias is None else np.asarray(readout_bias, np.float64)
        self.score_bias = None if score_bias is None else [np.asarray(b, np.float64) for b in score_bias]
        if self.score_bias is not None and len(self.score_bias) != self.L:
            raise Refusal('shape', 'one score bias per block')
        self.lnfg, self.lnfb = (np.asarray(lnf[0], np.float64), np.asarray(lnf[1], np.float64))
        self._x = None
        self._f = None
        self._pairs = {}

    @classmethod
    def declared(cls, blocks, lnf, U, n_head: int, eps, causal: bool=True, score_bias=None, gelu: str='tanh', cheb_cof=None, readout_bias=None, name: str='declared') -> 'Program':
        """A declared pre-norm net: `blocks` a list of dicts with the GPT-2 keys in row-vector orientation (y = x W +
        b: ln1g, ln1b, caW [D, 3D] fused Q|K|V, cab, apW [D, D], apb, ln2g, ln2b, fcW [D, F], fcb, pjW [F, D], pjb);
        `lnf` (g, b); `U` [V, D] the readout rows; `score_bias` per block [NH, n, n] (query, key) or None; `gelu`
        one of GELU_FORMS (`cheb_cof` the engine's coefficients); `readout_bias` [V] or None. That these arrays are
        a source program's is the caller's binding."""
        P = cls.__new__(cls)
        P._setup(blocks, lnf, U, n_head, eps, gelu, causal, score_bias, cheb_cof, readout_bias, name)
        return P

    def keys(self, q: int, n: int):
        """The eligible keys of query q among n positions: 0..q (causal) or all n (bidirectional)."""
        return range(q + 1) if self.causal else range(n)

    @staticmethod
    def _xread(g, b, W, c):
        cols, abscols, cabs = ([], [], [])
        for j in range(W.shape[1]):
            cc = [(i, fx(g[i]) * fx(W[i, j])) for i in range(W.shape[0]) if W[i, j] != 0 and g[i] != 0]
            k = sum((fx(b[i]) * fx(W[i, j]) for i in range(W.shape[0]) if W[i, j] != 0 and b[i] != 0), fx(c[j]) if c is not None else ZERO)
            cols.append((cc, k))
            abscols.append([(i, abs(fx(W[i, j]))) for i in range(W.shape[0]) if W[i, j] != 0])
            cabs.append(abs(fx(c[j])) if c is not None else ZERO)
        return _XRead('affine', cols, [abs(fx(t)) for t in g], [abs(fx(t)) for t in b], abscols, cabs)

    @staticmethod
    def _xaff(W, b):
        cols = [[(i, fx(W[i, j])) for i in range(W.shape[0]) if W[i, j] != 0] for j in range(W.shape[1])]
        bias = [fx(t) for t in b] if b is not None else [ZERO] * W.shape[1]
        return _XAff(cols, bias, W.shape[0], b is not None)

    def exact(self):
        if self._x is None:
            out = []
            for b in self.blocks:
                out.append({'qkv': self._xread(b['ln1g'], b['ln1b'], b['caW'], b['cab']), 'attn': self._xaff(b['apW'], b['apb']), 'head': [self._xaff(b['apW'][hd * self.DH:(hd + 1) * self.DH], None) for hd in range(self.NH)], 'fc': self._xread(b['ln2g'], b['ln2b'], b['fcW'], b['fcb']), 'proj': self._xaff(b['pjW'], b['pjb'])})
            self._x = out
        return self._x

    def pair_read(self, pairs) -> _XRead:
        """FM.17-19: the pair directions d_vu = U_v - U_u (exact differences) folded through ln_f."""
        key = tuple(pairs)
        if key not in self._pairs:
            g, b = (self.lnfg, self.lnfb)
            cols, dabs, uabs = ([], [], [])
            for v, u in pairs:
                d = [fx(self.U[v, i]) - fx(self.U[u, i]) for i in range(self.D)]
                cols.append(([(i, fx(g[i]) * d[i]) for i in range(self.D) if d[i] != 0 and g[i] != 0], sum((fx(b[i]) * d[i] for i in range(self.D) if d[i] != 0 and b[i] != 0), ZERO)))
                dabs.append([(i, abs(d[i])) for i in range(self.D) if d[i] != 0])
                uabs.append([(i, abs(fx(self.U[v, i])) + abs(fx(self.U[u, i]))) for i in range(self.D)])
            self._pairs[key] = _XRead('pair', cols, [abs(fx(t)) for t in g], [abs(fx(t)) for t in b], dabs=dabs, uabs=uabs)
        return self._pairs[key]

    @staticmethod
    def _fread(g, b, W, c):
        absW = np.abs(W)
        Klo, Khi, _ = _lin(b[None, :], b[None, :], W, absW)
        if c is not None:
            Klo, Khi = (_dn(Klo + c), _up(Khi + c))
        return _FRead(g, np.abs(g), np.abs(b), W, absW, Klo[0], Khi[0], np.abs(c) if c is not None else np.zeros(W.shape[1]))

    def floats(self):
        if self._f is None:
            out = []
            for b in self.blocks:
                out.append({'qkv': self._fread(b['ln1g'], b['ln1b'], b['caW'], b['cab']), 'attn': _FAff(b['apW'], np.abs(b['apW']), b['apb'], np.abs(b['apb'])), 'fc': self._fread(b['ln2g'], b['ln2b'], b['fcW'], b['fcb']), 'proj': _FAff(b['pjW'], np.abs(b['pjW']), b['pjb'], np.abs(b['pjb']))})
            self._f = {'blocks': out, 'lnf': self._fread(self.lnfg, self.lnfb, np.ascontiguousarray(self.U.T), None)}
        return self._f

def _mul(alo, ahi, blo, bhi):
    if alo == ahi and blo == bhi:
        v = alo * blo
        return (v, v)
    ps = (alo * blo, alo * bhi, ahi * blo, ahi * bhi)
    return (min(ps), max(ps))

def _sq(lo, hi):
    if lo >= 0:
        return (lo * lo, hi * hi)
    if hi <= 0:
        return (hi * hi, lo * lo)
    return (ZERO, max(lo * lo, hi * hi))

def _mag(lo, hi):
    return max(abs(lo), abs(hi))

def point(v):
    """An exact point box from stored floats."""
    p = [fx(t) for t in v]
    return (p, list(p))
_INF = np.inf

def _up(x):
    return np.nextafter(x, _INF)

def _dn(x):
    return np.nextafter(x, -_INF)
_GC = {}

def _g(n: int):
    """(gamma_n, 1/(1 - gamma_n), 1/(1 + gamma_n) rounded down, n eta) as floats, each rounded the safe way."""
    if n not in _GC:
        g = NB.gamma(n)
        _GC[n] = (NB.float_up(g), NB.float_up(1 / (1 - g)), NB.float_dn(1 / (1 + g)), NB.float_up(n * NB.ETA))
    return _GC[n]

def _mr(lo, hi):
    """Midpoint and radius with [m - r, m + r] holding [lo, hi]."""
    m = 0.5 * (lo + hi)
    return (m, np.maximum(_up(hi - m), _up(m - lo)))

def _lin_parts(m, r, W, absW):
    """One fixed-order pass for x W, x = m +- r: (am, Aa, Ar, n) with |am - m W| <= gamma_n Aa + n eta, Aa >= |m||W|,
    Ar >= r |W| (the products and sums of the pass are each one IEEE operation)."""
    n, M = W.shape
    am = np.zeros(m.shape[:-1] + (M,))
    aa, ar, t = (np.zeros_like(am), np.zeros_like(am), np.empty_like(am))
    amag = np.abs(m)
    for i in range(n):
        np.multiply(m[..., i:i + 1], W[i], out=t)
        am += t
        np.multiply(amag[..., i:i + 1], absW[i], out=t)
        aa += t
        np.multiply(r[..., i:i + 1], absW[i], out=t)
        ar += t
    _, inv, _, ne = _g(n)
    return (am, _up(_up(aa + ne) * inv), _up(_up(ar + ne) * inv), n)

def _lin(lo, hi, W, absW):
    """{x W : x in [lo, hi]} for an exact float matrix W; returns (lo, hi, absum >= sum |x||W| on the box)."""
    m, r = _mr(lo, hi)
    am, Aa, Ar, n = _lin_parts(m, r, W, absW)
    g, _, _, ne = _g(n)
    R = _up(_up(_up(g * Aa) + ne) + Ar)
    return (_dn(am - R), _up(am + R), _up(Aa + Ar))

def _uplin(v, absW):
    """An upper bound of sum_i v_i |W_ij| for v >= 0."""
    n, M = absW.shape
    acc, t = (np.zeros(v.shape[:-1] + (M,)), np.empty(v.shape[:-1] + (M,)))
    for i in range(n):
        np.multiply(v[..., i:i + 1], absW[i], out=t)
        acc += t
    _, inv, _, ne = _g(n)
    return _up(_up(acc + ne) * inv)

def _prods(pairs):
    """sum_s a_s b_s over interval pairs ((alo, ahi), (blo, bhi)) of broadcastable arrays: (lo, hi, absum)."""
    s = sa = sr = None
    for (alo, ahi), (blo, bhi) in pairs:
        am, ar = _mr(alo, ahi)
        bm, br = _mr(blo, bhi)
        p, q = (am * bm, np.abs(am) * np.abs(bm))
        t = _up(_up(np.abs(am) * br) + _up(ar * _up(np.abs(bm) + br)))
        s, sa, sr = (p, q, t) if s is None else (s + p, sa + q, sr + t)
    g, inv, _, ne = _g(len(pairs))
    Aa, Ar = (_up(_up(sa + ne) * inv), _up(sr * inv))
    R = _up(_up(_up(g * Aa) + ne) + Ar)
    return (_dn(s - R), _up(s + R), _up(Aa + Ar))

def _rnsum(a):
    s = a[..., 0].copy()
    for i in range(1, a.shape[-1]):
        s += a[..., i]
    return s

def _sum_bounds(a):
    """(lower, upper) of the exact sum of a's last axis (signed terms)."""
    n = a.shape[-1]
    g, inv, _, _ = _g(n)
    e = _up(g * _up(_rnsum(np.abs(a)) * inv))
    s = _rnsum(a)
    return (_dn(s - e), _up(s + e))

def _nsum(a, upper: bool):
    """A bound of the exact sum of a's last axis, a >= 0: from above (upper) or below. The bound fl(sum) / (1 -+
    gamma_n) holds for nonnegative terms only (a signed sum is `_sum_bounds`'), so a negative operand raises; a NaN
    passes (the float backend refuses its row by code)."""
    if np.any(np.asarray(a) < 0):
        raise ValueError('composer._nsum: a negative operand (the nonnegative-sum bound does not hold for signed terms)')
    _, inv, inv1p, _ = _g(a.shape[-1])
    s = _rnsum(a)
    return _up(s * inv) if upper else np.maximum(0.0, _dn(s * inv1p))

def _imul(alo, ahi, blo, bhi):
    p1, p2, p3, p4 = (alo * blo, alo * bhi, ahi * blo, ahi * bhi)
    return (_dn(np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))), _up(np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))))

def _imul_pt(lo, hi, w):
    a, b = (lo * w, hi * w)
    return (_dn(np.minimum(a, b)), _up(np.maximum(a, b)))

def _isq(lo, hi):
    a, b = (lo * lo, hi * hi)
    l2 = np.where(lo >= 0, a, np.where(hi <= 0, b, 0.0))
    h2 = np.where(lo >= 0, b, np.where(hi <= 0, a, np.maximum(a, b)))
    return (np.maximum(0.0, _dn(l2)), _up(h2))

def _fmag(lo, hi):
    return np.maximum(np.abs(lo), np.abs(hi))
_EXP_N = 13
_EXP_RMAX = 0.36
_LN2_HI = float.fromhex('0x1.62e42feep-1')
_FC = {}

def _ln2_enclosure(n: int=110) -> Verdict:
    """ln 2 = sum_{k >= 1} 1/(k 2^k): the partial sum and the tail 0 < T_n <= 1/((n + 1) 2^n) (terms positive,
    T_n <= (1/(n+1)) sum_{k > n} 2^-k)."""
    s = sum((Fraction(1, k << k) for k in range(1, n + 1)), ZERO)
    em = {'lo': s, 'hi': s + Fraction(1, n + 1 << n), 'terms': Fraction(n)}
    return decide('series-enclosure', 'ln 2 = sum 1/(k 2^k), tail <= 1/((n+1) 2^n)', em, [('ordered', 'hi', '>', s), ('enough terms', 'terms', '>=', 64)])

def _float_constants(led: Ledger):
    """The float engine's constants, built once per process; every kernel verdict they rest on enters `led`."""
    if 'c' not in _FC:
        vs, brk = ([], {})

        def bracket(name, lo_q, hi_q):
            lo, hi = (NB.float_dn(lo_q), NB.float_up(hi_q))
            brk[name] = Fraction(lo) <= lo_q and hi_q <= Fraction(hi)
            return (lo, hi)
        ln2 = _ln2_enclosure()
        vs.append(ln2)
        c_lo, c_hi = bracket('ln2 - ln2_hi', ln2.emitted['lo'] - Fraction(_LN2_HI), ln2.emitted['hi'] - Fraction(_LN2_HI))
        co = [bracket(f'1/{j}!', Fraction(1, factorial(j)), Fraction(1, factorial(j))) for j in range(_EXP_N + 1)]
        e36 = exp_enclosure(Fraction(9, 25))
        vs.append(e36)
        rem = Fraction(144, 100) * Fraction(36, 100) ** (_EXP_N + 1) / factorial(_EXP_N + 1)
        s2p = constant_enclosure('sqrt(2/pi)')
        vs.append(s2p)
        s12 = constant_enclosure('1/sqrt2')
        vs.append(s12)
        gt = gelu_tanh_enclosure(-1, Fraction(-1, 2))
        vs.append(gt)
        C = {'LN2_C': (c_lo, c_hi), 'INV_LN2': 1.0 / math.log(2.0), 'CO_LO': np.array([c[0] for c in co]), 'CO_HI': np.array([c[1] for c in co]), 'REM': NB.float_up(rem), 'S2P': bracket('sqrt(2/pi)', s2p.emitted['lo'], s2p.emitted['hi']), 'S12': bracket('1/sqrt2', s12.emitted['lo'], s12.emitted['hi']), 'K': bracket('0.044715', Fraction(44715, 10 ** 6), Fraction(44715, 10 ** 6)), 'M_LO': NB.float_dn(gt.emitted['bracket_lo']), 'M_HI': NB.float_up(gt.emitted['bracket_hi']), 'GMIN_LO': NB.float_dn(gt.emitted['lo'])}
        em = {f'bracket[{k}]': Fraction(int(v)) for k, v in brk.items()}
        em['e^0.36 upper'] = e36.emitted['hi']
        em['gelu bracket side'] = gt.emitted['side']
        em['failed_kernel_verdicts'] = Fraction(sum((1 for v in vs if not v.holds)))
        claims = [(f'{k} holds the exact value', k, '==', 1) for k in em if k.startswith('bracket[')]
        claims += [('Lagrange constant: e^0.36 < 1.44', 'e^0.36 upper', '<', Fraction(144, 100)), ('the GELU bracket lies inside [-1, -1/2]', 'gelu bracket side', '==', 0), ('every kernel verdict holds', 'failed_kernel_verdicts', '==', 0)]
        _FC['c'] = C
        _FC['verdicts'] = vs + [decide('premise-check+written-theorem', "float brackets of the engine's constants", em, claims)]
    for v in _FC['verdicts']:
        led.take(v)
    return _FC['c']

def _exp_bounds(x, C):
    """(lo, hi) with lo <= e^x <= hi at every float x: k = rint(x / ln 2), r = x - k ln 2 enclosed (k * ln2_hi exact,
    ln 2 - ln2_hi bracketed), the degree-13 Taylor polynomial at the two ends with interval coefficients and its
    Lagrange remainder (|r| <= 0.36: 1.44 * 0.36^14 / 14!), times 2^k (exact in the normal range, widened below it).
    Past |x| > 762 the clamp: [0, 2^-1074] below, [DBL_MAX, inf] above. A NaN argument (an upstream enclosure that
    left the reals) maps to [0, inf], the hull of e^x over the extended reals: never a raise, so one input cannot
    refuse its batch -- the backend refuses that input by its own code."""
    x = np.asarray(x, np.float64)
    nan = np.isnan(x)
    if nan.any():
        x = np.where(nan, 0.0, x)
        lo, hi = _exp_bounds(x, C)
        return (np.where(nan, 0.0, lo), np.where(nan, _INF, hi))
    k = np.clip(np.rint(x * C['INV_LN2']), -1100.0, 1100.0)
    t = k * _LN2_HI
    r1lo, r1hi = (_dn(x - t), _up(x - t))
    clo, chi = C['LN2_C']
    pos = k >= 0
    a, b = (k * clo, k * chi)
    rlo = _dn(r1lo - _up(np.where(pos, b, a)))
    rhi = _up(r1hi - _dn(np.where(pos, a, b)))
    ok = (rlo >= -_EXP_RMAX) & (rhi <= _EXP_RMAX)
    rlo, rhi = (np.where(ok, rlo, 0.0), np.where(ok, rhi, 0.0))
    lo_c, hi_c = (C['CO_LO'], C['CO_HI'])

    def horner(r):
        plo = np.full_like(r, lo_c[_EXP_N])
        phi = np.full_like(r, hi_c[_EXP_N])
        rp = r >= 0
        for j in range(_EXP_N - 1, -1, -1):
            u, v = (plo * r, phi * r)
            plo, phi = (_dn(_dn(np.where(rp, u, v)) + lo_c[j]), _up(_up(np.where(rp, v, u)) + hi_c[j]))
        return (plo, phi)
    elo = _dn(horner(rlo)[0] - C['REM'])
    ehi = _up(horner(rhi)[1] + C['REM'])
    ki = k.astype(np.int64)
    with np.errstate(over='ignore'):
        lo, hi = (np.ldexp(elo, ki), np.ldexp(ehi, ki))
    lo = np.where((lo < 2.0 ** (-1022)) | ~np.isfinite(lo), np.maximum(0.0, _dn(lo)), lo)
    hi = np.where(hi < 2.0 ** (-1022), _up(hi), hi)
    big = ~ok & (x > 0)
    small = ~ok & (x < 0)
    lo = np.where(big, np.finfo(np.float64).max, np.where(small, 0.0, lo))
    hi = np.where(big, _INF, np.where(small, 2.0 ** (-1074), hi))
    return (lo, hi)

def _softmax_rows(slo, shi, C):
    """The softmax of each row on the box of scores [slo, shi] (last axis): opposite endpoints per entry,
    lo_i = 1/(1 + sum_{j != i} e^(hi_j - lo_i)), hi_i = 1/(1 + sum_{j != i} e^(lo_j - hi_i)), rounded outward."""
    n = slo.shape[-1]
    if n == 1:
        return (np.ones_like(slo), np.ones_like(shi))
    du = _up(shi[..., None, :] - slo[..., :, None])
    dd = _dn(slo[..., None, :] - shi[..., :, None])
    eu, ed = (_exp_bounds(du, C)[1], _exp_bounds(dd, C)[0])
    off = ~np.eye(n, dtype=bool)
    eu, ed = (np.where(off, eu, 0.0), np.where(off, ed, 0.0))
    su, sd = (eu[..., 0], ed[..., 0])
    for j in range(1, n):
        su, sd = (_up(su + eu[..., j]), np.maximum(0.0, _dn(sd + ed[..., j])))
    return (np.maximum(0.0, _dn(1.0 / _up(1.0 + su))), np.minimum(1.0, _up(1.0 / _dn(1.0 + sd))))

def _gelu_tanh_pt(x, C):
    """g(x) = x / (1 + e^(-2u)), u = c (x + k x^3) (= (x/2)(1 + tanh u)), at float points, outward."""
    x2 = (_dn(x * x), _up(x * x))
    x3 = _imul(x2[0], x2[1], x, x)
    kx3 = _imul(C['K'][0], C['K'][1], *x3)
    p = (_dn(x + kx3[0]), _up(x + kx3[1]))
    u = _imul(C['S2P'][0], C['S2P'][1], *p)
    elo = _exp_bounds(-2.0 * u[1], C)[0]
    ehi = _exp_bounds(-2.0 * u[0], C)[1]
    dlo, dhi = (_dn(1.0 + elo), _up(1.0 + ehi))
    pos = x >= 0
    return (np.where(pos, _dn(x / dhi), _dn(x / dlo)), np.where(pos, _up(x / dlo), _up(x / dhi)))

def _gelu_tanh_interval(a, b, C):
    """The tanh GELU on [a, b] (unimodal, `gelu_tanh_enclosure`'s theorem): the maximum at an endpoint, the minimum
    at b left of the bracket, at a right of it, else the global minimum's lower bound."""
    ga, gb = (_gelu_tanh_pt(a, C), _gelu_tanh_pt(b, C))
    lo = np.where(b <= C['M_LO'], gb[0], np.where(a >= C['M_HI'], ga[0], C['GMIN_LO']))
    return (lo, np.maximum(ga[1], gb[1]))

class _FlCheb:
    """float64 outward interval arithmetic for `gelu_cheb_formula`, vectorized (an interval is (lo, hi) arrays; the
    constants the formula adds are floats, exact): every result rounded outward, exp through `_exp_bounds`, 1/sqrt 2
    through its float bracket. Lifted from the Nano caller's box route (2026-10-31), its real semantics."""

    def __init__(self, C):
        self.C = C

    @staticmethod
    def const(c):
        return (np.float64(c), np.float64(c))

    @staticmethod
    def neg(a):
        return (-a[1], -a[0])

    @staticmethod
    def add(a, b):
        return (_dn(a[0] + b[0]), _up(a[1] + b[1]))

    @staticmethod
    def sub(a, b):
        return (_dn(a[0] - b[1]), _up(a[1] - b[0]))

    @staticmethod
    def mul(a, b):
        return _imul(a[0], a[1], b[0], b[1])

    @staticmethod
    def add_c(a, c):
        return (_dn(a[0] + c), _up(a[1] + c))

    @staticmethod
    def rsub_c(c, a):
        return (_dn(c - a[1]), _up(c - a[0]))

    @staticmethod
    def rdiv(c, a):
        return (_dn(c / a[1]), _up(c / a[0]))

    @staticmethod
    def scale(a, p):
        return (_dn(a[0] * p), _up(a[1] * p))

    def mul_s12(self, a):
        return _imul(a[0], a[1], *self.C['S12'])

    def exp(self, a):
        return (_exp_bounds(a[0], self.C)[0], _exp_bounds(a[1], self.C)[1])

def _gelu_cheb_interval(a, b, C, cof):
    """G_NR on [a, b] elementwise (the real function of the engine's printed formula): the formula's outward
    interval evaluation on each sign branch the interval meets ([a, min(b, 0)] and [max(a, 0), b]), the hull taken
    (`gelu_cheb_enclosure`'s theorem, in float64)."""
    Ar = _FlCheb(C)
    a, b = (np.asarray(a, np.float64), np.asarray(b, np.float64))
    lo, hi = (np.full(a.shape, _INF), np.full(a.shape, -_INF))
    with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
        for sg, sel in ((-1, a < 0), (1, b >= 0)):
            if sel.any():
                x = (a[sel], np.minimum(b[sel], 0.0)) if sg < 0 else (np.maximum(a[sel], 0.0), b[sel])
                v = gelu_cheb_formula(Ar, x, sg, cof)
                lo[sel], hi[sel] = (np.minimum(lo[sel], v[0]), np.maximum(hi[sel], v[1]))
    return (lo, hi)

def _box_native_domain(P: Program, native):
    """The box backends carry the recon64 native class only; the js32 dialect, a score bias and the engine GELU are
    native forms of the affine-form backend (`affine.py`)."""
    if native is None:
        return
    if native.js32 or P.score_bias is not None or P.gelu_form == 'cheb':
        raise Refusal('native-dialect', "the box backends' native class is recon64 on a GPT-2-form net; the js32 dialect, a score bias and the engine GELU are carried by affine.py")

class _Exact:
    """Exact rationals, one input; an interval vector is (list lo, list hi)."""

    def __init__(self, P: Program, native, led: Ledger, n_seq: int):
        _box_native_domain(P, native)
        self.P, self.nc, self.led, self.n = (P, native, led, n_seq)
        self.A = NB.EXACT
        self.Lc = 0
        self.gelu_enc = {'erf': gelu_erf_enclosure, 'tanh': gelu_tanh_enclosure, 'cheb': lambda a, b: gelu_cheb_enclosure(a, b, P.cheb_cof)}[P.gelu_form]
        self.x = P.exact()
        if native is not None:
            sv = led.take(rsqrt_enclosure(P.DH, P.DH))
            self.ln = NB.ln_constants(P.D)
            self.sc = NB.score_constants(P.DH, sv.emitted['lo'], sv.emitted['hi'])
            if P.gelu_form == 'tanh':
                c = led.take(constant_enclosure('sqrt(2/pi)'))
                self.gc = NB.gelu_constants('tanh', c.emitted['lo'], c.emitted['hi'])
            else:
                c, t = (led.take(constant_enclosure('1/sqrt2')), led.take(constant_enclosure('2/sqrt(pi)')))
                self.gc = NB.gelu_erf_constants((c.emitted['lo'], c.emitted['hi']), t.emitted['hi'])

    def block(self, L):
        self.Lc = L
        return self.x[L]

    @staticmethod
    def take(x):
        return x

    def _cap(self, lo, hi):
        if any((abs(t) >= NB.MAG_CAP for t in lo)) or any((abs(t) >= NB.MAG_CAP for t in hi)):
            raise Refusal('native-overflow-possible', 'an enclosure reaches 2^300')

    def _widen(self, lo, hi, con):
        return ([a - c for a, c in zip(lo, con)], [b + c for b, c in zip(hi, con)])

    def embed(self, x):
        if self.nc is None:
            return x
        lo, hi = self._widen(*x, [NB.add_contact(self.A, _mag(a, b)) for a, b in zip(*x)])
        self._cap(lo, hi)
        return (lo, hi)

    def ln_read(self, x, R: _XRead):
        lo, hi = x
        D = len(lo)
        nat, A = (self.nc is not None, self.A)
        mlo, mhi = (sum(lo) / D, sum(hi) / D)
        xlo = [l - mhi for l in lo]
        xhi = [h - mlo for h in hi]
        if nat:
            Emu = NB.ln_mu(A, self.ln, sum((_mag(a, b) for a, b in zip(lo, hi))))
            xlo, xhi = self._widen(xlo, xhi, [NB.ln_center(A, Emu, _mag(a, b)) for a, b in zip(xlo, xhi)])
        sq = [_sq(a, b) for a, b in zip(xlo, xhi)]
        vlo, vhi = (sum((s[0] for s in sq)) / D, sum((s[1] for s in sq)) / D)
        if nat and vlo + self.P.eps < NB.RADICAND_FLOOR:
            raise Refusal('native-radicand-floor', 'var + eps below 2^-900')
        v = self.led.take(rsqrt_enclosure(vlo, vhi, eps=self.P.eps))
        rlo, rhi = (v.emitted['lo'], v.emitted['hi'])
        olo, ohi = ([], [])
        for c, k in R.cols:
            nlo = nhi = ZERO
            for i, w in c:
                if w > 0:
                    nlo += w * xlo[i]
                    nhi += w * xhi[i]
                else:
                    nlo += w * xhi[i]
                    nhi += w * xlo[i]
            ylo, yhi = _mul(rlo, rhi, nlo, nhi)
            olo.append(ylo + k)
            ohi.append(yhi + k)
        if nat:
            HH = [NB.ln_row(A, self.ln, _mag(a, b), rhi, g, bb) for a, b, g, bb in zip(xlo, xhi, R.gabs, R.babs)]
            if R.kind == 'affine':
                w = [NB.read_weight(A, D + 1, h, hh) for h, hh in HH]
                con = [A.add(A.c(sum((a * w[i] for i, a in ac), ZERO)), NB.read_tail(A, D + 1, cb, D)) for ac, cb in zip(R.abscols, R.cabs)]
            else:
                gD = NB.gamma(D)
                con = [A.add(A.c(sum((a * HH[i][0] for i, a in da), ZERO) + gD * sum((a * HH[i][1] for i, a in ua), ZERO)), A.c(2 * D * NB.ETA)) for da, ua in zip(R.dabs, R.uabs)]
            olo, ohi = self._widen(olo, ohi, con)
            self._cap(olo, ohi)
        return (olo, ohi)

    def pattern(self, qkv, q, hd):
        sv = self.led.take(rsqrt_enclosure(self.P.DH, self.P.DH))
        sc = (sv.emitted['lo'], sv.emitted['hi'])
        D, base, DH, nat = (self.P.D, hd * self.P.DH, self.P.DH, self.nc is not None)
        bias = None if self.P.score_bias is None else self.P.score_bias[self.Lc][hd]
        slo, shi = ([], [])
        for s in self.P.keys(q, len(qkv)):
            alo = ahi = ab = ZERO
            for c in range(base, base + DH):
                a, b = _mul(qkv[q][0][c], qkv[q][1][c], qkv[s][0][D + c], qkv[s][1][D + c])
                alo += a
                ahi += b
                if nat:
                    ab += _mag(qkv[q][0][c], qkv[q][1][c]) * _mag(qkv[s][0][D + c], qkv[s][1][D + c])
            a, b = _mul(alo, ahi, *sc)
            if nat:
                con = NB.score_contact(self.A, self.sc, ab, _mag(a, b))
                a, b = (a - con, b + con)
            if bias is not None:
                a, b = (a + fx(bias[q, s]), b + fx(bias[q, s]))
            slo.append(a)
            shi.append(b)
        self.last_scores = (slo, shi)
        v = self.led.take(softmax_row_enclosure(slo, shi))
        plo = [v.emitted[f'lo[{s}]'] for s in range(len(slo))]
        phi = [v.emitted[f'hi[{s}]'] for s in range(len(slo))]
        if nat:
            rho, tau, phi_ = NB.softmax_rel(self.A, self.nc, max(shi) - min(slo), self.n)
            if phi_ > NB.SIZE_CAP:
                raise Refusal('softmax-size-condition', 'the row spread breaks Phi <= 2^-20')
            con = [self.A.add(self.A.mul(h, rho), tau) for h in phi]
            plo = [max(ZERO, l - c) for l, c in zip(plo, con)]
            phi = [min(ONE, h + c) for h, c in zip(phi, con)]
        return (plo, phi)

    def blend(self, p, qkv, q, hd):
        plo, phi = p
        D, base, nat = (self.P.D, hd * self.P.DH, self.nc is not None)
        zlo, zhi = ([], [])
        for c in range(base, base + self.P.DH):
            a = b = ab = ZERO
            for s in range(len(plo)):
                x, y = _mul(plo[s], phi[s], qkv[s][0][2 * D + c], qkv[s][1][2 * D + c])
                a += x
                b += y
                if nat:
                    ab += _mag(plo[s], phi[s]) * _mag(qkv[s][0][2 * D + c], qkv[s][1][2 * D + c])
            if nat:
                con = NB.dot_contact(self.A, self.n, ab)
                a, b = (a - con, b + con)
            zlo.append(a)
            zhi.append(b)
        return (zlo, zhi)

    @staticmethod
    def concat(parts):
        return ([t for p in parts for t in p[0]], [t for p in parts for t in p[1]])

    def affine(self, x, R: _XAff):
        lo, hi = x
        nat = self.nc is not None
        olo, ohi = ([], [])
        for c, bj in zip(R.cols, R.bias):
            a = b = bj
            s = abs(bj)
            for i, w in c:
                if w > 0:
                    a += w * lo[i]
                    b += w * hi[i]
                else:
                    a += w * hi[i]
                    b += w * lo[i]
                if nat:
                    s += abs(w) * _mag(lo[i], hi[i])
            if nat:
                con = NB.dot_contact(self.A, R.n + R.has_bias, s)
                a, b = (a - con, b + con)
            olo.append(a)
            ohi.append(b)
        if nat:
            self._cap(olo, ohi)
        return (olo, ohi)

    def add(self, x, y):
        lo = [a + b for a, b in zip(x[0], y[0])]
        hi = [a + b for a, b in zip(x[1], y[1])]
        if self.nc is not None:
            lo, hi = self._widen(lo, hi, [NB.add_contact(self.A, _mag(a, b)) for a, b in zip(lo, hi)])
            self._cap(lo, hi)
        return (lo, hi)

    def gelu(self, x):
        olo, ohi = ([], [])
        for a, b in zip(*x):
            v = self.led.take(self.gelu_enc(a, b))
            lo, hi = (v.emitted['lo'], v.emitted['hi'])
            if self.nc is not None:
                con = NB.gelu_contact(self.A, self.gc, self.nc, _mag(a, b))
                lo, hi = (lo - con, hi + con)
            olo.append(lo)
            ohi.append(hi)
        return (olo, ohi)

class _Float:
    """float64 intervals over a batch; an interval vector is (lo [B, n], hi [B, n])."""
    CODES = ('', 'native-overflow-possible', 'native-radicand-floor', 'softmax-size-condition', 'nan-input', 'nonpositive-radicand')

    def __init__(self, P: Program, native, led: Ledger, n_seq: int, B: int):
        if P.gelu_form == 'erf':
            raise Refusal('float-backend-erf-gelu', 'no float erf enclosure; the exact backend carries the erf GELU')
        _box_native_domain(P, native)
        self.P, self.nc, self.n = (P, native, n_seq)
        self.A = NB.FLOAT
        self.C = _float_constants(led)
        self.f = P.floats()
        self.code = np.zeros(B, np.int64)
        self.Lc = 0
        r = np.sqrt(np.float64(P.DH))
        self.rs = (_dn(1.0 / _up(r)), _up(1.0 / _dn(r)))
        if native is not None:
            c = led.take(constant_enclosure('sqrt(2/pi)'))
            self.ln = NB.ln_constants(P.D)
            self.sc = NB.score_constants(P.DH, Fraction(self.rs[0]), Fraction(self.rs[1]))
            self.gc = NB.gelu_constants('tanh', c.emitted['lo'], c.emitted['hi'])
            self.floor = NB.float_up(NB.RADICAND_FLOOR)
            self.cap = NB.float_dn(NB.MAG_CAP)

    @property
    def bad(self):
        """The refused rows (any code)."""
        return self.code != 0

    def reasons(self):
        return np.array([self.CODES[c] for c in self.code], dtype=object)

    def _flag(self, mask, code: str):
        """Refuse the rows of `mask` with `code` (a row keeps its first code)."""
        mask = np.asarray(mask, bool)
        self.code = np.where((self.code == 0) & mask, self.CODES.index(code), self.code)

    def _finite(self, lo, hi):
        """A row whose enclosure is not finite (NaN, or an inf end) is refused `nan-input`; its later arithmetic
        runs unchecked and is never certified."""
        ax = tuple(range(1, np.ndim(lo)))
        self._flag(~(np.all(np.isfinite(lo), axis=ax) & np.all(np.isfinite(hi), axis=ax)), 'nan-input')

    def block(self, L):
        self.Lc = L
        return self.f['blocks'][L]

    @staticmethod
    def take(x):
        return x

    def _cap(self, lo, hi):
        m = _fmag(lo, hi)
        self._flag(~np.all(m < self.cap, axis=tuple(range(1, m.ndim))), 'native-overflow-possible')

    def embed(self, x):
        self._finite(*x)
        if self.nc is None:
            return x
        c = NB.add_contact(self.A, _fmag(*x))
        lo, hi = (_dn(x[0] - c), _up(x[1] + c))
        self._cap(lo, hi)
        return (lo, hi)

    def _centre(self, x):
        """FM.2's centring, the native widening, the variance and rho: (xlo, xhi, rlo, rhi)."""
        lo, hi = x
        D = lo.shape[-1]
        mlo = _dn(_sum_bounds(lo)[0] / D)[..., None]
        mhi = _up(_sum_bounds(hi)[1] / D)[..., None]
        xlo, xhi = (_dn(lo - mhi), _up(hi - mlo))
        if self.nc is not None:
            Emu = NB.ln_mu(self.A, self.ln, _nsum(_fmag(lo, hi), True))[..., None]
            F = NB.ln_center(self.A, Emu, _fmag(xlo, xhi))
            xlo, xhi = (_dn(xlo - F), _up(xhi + F))
        s_lo, s_hi = _isq(xlo, xhi)
        wlo = _dn(_dn(_nsum(s_lo, False) / D) + self.P.eps_f)
        whi = _up(_up(_nsum(s_hi, True) / D) + self.P.eps_f)
        self._finite(xlo, xhi)
        if self.nc is not None:
            self._flag(~(wlo > self.floor), 'native-radicand-floor')
        self._flag(~(wlo > 0), 'nonpositive-radicand')
        wlo = np.where(wlo > 0, wlo, 1.0)
        return (xlo, xhi, _dn(1.0 / _up(np.sqrt(whi))), _up(1.0 / _dn(np.sqrt(wlo))))

    def ln_read(self, x, R: _FRead):
        xlo, xhi, rlo, rhi = self._centre(x)
        D = xlo.shape[-1]
        tlo, thi = _imul_pt(xlo, xhi, R.g)
        Nlo, Nhi, _ = _lin(tlo, thi, R.W, R.absW)
        ylo, yhi = _imul(rlo[:, None], rhi[:, None], Nlo, Nhi)
        ylo, yhi = (_dn(ylo + R.Klo), _up(yhi + R.Khi))
        if self.nc is not None:
            A = self.A
            H, Hh = NB.ln_row(A, self.ln, _fmag(xlo, xhi), rhi[:, None], R.gabs, R.babs)
            con = A.add(_uplin(NB.read_weight(A, D + 1, H, Hh), R.absW), NB.read_tail(A, D + 1, R.cabs, D))
            ylo, yhi = (_dn(ylo - con), _up(yhi + con))
            self._cap(ylo, yhi)
        return (ylo, yhi)

    def logits_read(self, x, top=None):
        """FM.14/19 at the read position: (top [B], margin lo [B, V], margin hi [B, V]) of the pair margins
        (top, u), rho_f factored; the top column is +inf / -inf. `top` None: the enclosure's own argmax."""
        R = self.f['lnf']
        xlo, xhi, rlo, rhi = self._centre(x)
        D = xlo.shape[-1]
        tm, tr = _mr(*_imul_pt(xlo, xhi, R.g))
        am, Aa, Ar, n = _lin_parts(tm, tr, R.W, R.absW)
        g, _, _, ne = _g(n)
        B, V = am.shape
        if top is None:
            mid = 0.5 * (rlo + rhi)[:, None] * am + 0.5 * (R.Klo + R.Khi)
            top = np.argmax(mid, axis=1)
        rows = np.arange(B)
        at, Aat, Art = (am[rows, top][:, None], Aa[rows, top][:, None], Ar[rows, top][:, None])
        Nm = at - am
        E = _up(_up(_up(2.0 ** (-52) * np.abs(Nm)) + _up(g * _up(Aat + Aa))) + _up(_up(Art + Ar) + 2 * ne))
        Nlo, Nhi = (_dn(Nm - E), _up(Nm + E))
        Klo = _dn(R.Klo[top][:, None] - R.Khi[None, :])
        Khi = _up(R.Khi[top][:, None] - R.Klo[None, :])
        if self.P.readout_bias is not None:
            rb = self.P.readout_bias
            Klo, Khi = (_dn(Klo + _dn(rb[top][:, None] - rb[None, :])), _up(Khi + _up(rb[top][:, None] - rb[None, :])))
        mlo, mhi = _imul(rlo[:, None], rhi[:, None], Nlo, Nhi)
        mlo, mhi = (_dn(mlo + Klo), _up(mhi + Khi))
        if self.nc is not None:
            A = self.A
            H, Hh = NB.ln_row(A, self.ln, _fmag(xlo, xhi), rhi[:, None], R.gabs, R.babs)
            Cv = A.add(_uplin(A.add(H, A.mul(A.c(NB.gamma(D)), Hh)), R.absW), A.c(D * NB.ETA))
            con = A.add(Cv[rows, top][:, None], Cv)
            mlo, mhi = (_dn(mlo - con), _up(mhi + con))
            self._cap(mlo, mhi)
        mlo[rows, top], mhi[rows, top] = (_INF, -_INF)
        return (top, mlo, mhi)

    def _heads(self, qkv, q, hd, part):
        D, DH, base = (self.P.D, self.P.DH, hd * self.P.DH)
        off = {'Q': 0, 'K': D, 'V': 2 * D}[part] + base
        if part == 'Q':
            return (qkv[q][0][:, off:off + DH], qkv[q][1][:, off:off + DH])
        keys = self.P.keys(q, len(qkv))
        return (np.stack([qkv[s][0][:, off:off + DH] for s in keys], axis=1), np.stack([qkv[s][1][:, off:off + DH] for s in keys], axis=1))

    def pattern(self, qkv, q, hd):
        Qlo, Qhi = self._heads(qkv, q, hd, 'Q')
        Klo, Khi = self._heads(qkv, q, hd, 'K')
        alo, ahi, ab = _prods([((Qlo[:, c:c + 1], Qhi[:, c:c + 1]), (Klo[:, :, c], Khi[:, :, c])) for c in range(self.P.DH)])
        slo, shi = _imul(alo, ahi, *self.rs)
        nat = self.nc is not None
        if nat:
            con = NB.score_contact(self.A, self.sc, ab, _fmag(slo, shi))
            slo, shi = (_dn(slo - con), _up(shi + con))
            self._cap(slo, shi)
        if self.P.score_bias is not None:
            b = self.P.score_bias[self.Lc][hd][q, list(self.P.keys(q, len(qkv)))]
            slo, shi = (_dn(slo + b), _up(shi + b))
        self._finite(slo, shi)
        self.last_scores = (slo, shi)
        plo, phi = _softmax_rows(slo, shi, self.C)
        if nat:
            spread = _up(np.max(shi, axis=1) - np.min(slo, axis=1))
            rho, tau, ph = NB.softmax_rel(self.A, self.nc, spread, self.n)
            self._flag(~(ph <= NB.float_dn(NB.SIZE_CAP)), 'softmax-size-condition')
            con = self.A.add(self.A.mul(phi, rho[:, None]), tau)
            plo, phi = (np.maximum(0.0, _dn(plo - con)), np.minimum(1.0, _up(phi + con)))
        return (plo, phi)

    def blend(self, p, qkv, q, hd):
        plo, phi = p
        Vlo, Vhi = self._heads(qkv, q, hd, 'V')
        zlo, zhi, ab = _prods([((plo[:, s:s + 1], phi[:, s:s + 1]), (Vlo[:, s, :], Vhi[:, s, :])) for s in range(plo.shape[1])])
        if self.nc is not None:
            con = NB.dot_contact(self.A, self.n, ab)
            zlo, zhi = (_dn(zlo - con), _up(zhi + con))
        return (zlo, zhi)

    @staticmethod
    def concat(parts):
        return (np.concatenate([p[0] for p in parts], axis=1), np.concatenate([p[1] for p in parts], axis=1))

    def affine(self, x, R: _FAff):
        lo, hi, ab = _lin(x[0], x[1], R.W, R.absW)
        lo, hi = (_dn(lo + R.b), _up(hi + R.b))
        if self.nc is not None:
            con = NB.dot_contact(self.A, R.W.shape[0] + 1, self.A.add(ab, R.babs))
            lo, hi = (_dn(lo - con), _up(hi + con))
            self._cap(lo, hi)
        self._finite(lo, hi)
        return (lo, hi)

    def add(self, x, y):
        lo, hi = (_dn(x[0] + y[0]), _up(x[1] + y[1]))
        if self.nc is not None:
            c = NB.add_contact(self.A, _fmag(lo, hi))
            lo, hi = (_dn(lo - c), _up(hi + c))
            self._cap(lo, hi)
        self._finite(lo, hi)
        return (lo, hi)

    def gelu(self, x):
        if self.P.gelu_form == 'cheb':
            return _gelu_cheb_interval(*x, self.C, self.P.cheb_cof)
        lo, hi = _gelu_tanh_interval(*x, self.C)
        if self.nc is not None:
            con = NB.gelu_contact(self.A, self.gc, self.nc, _fmag(*x))
            lo, hi = (_dn(lo - con), _up(hi + con))
        return (lo, hi)

def _forward(be, P: Program, X0, read_pos, start: int=0, frozen: int=0):
    """X0: the boxes of positions 0..n-1 entering block `start` -- the embeddings (FM.1) at start 0, a declared
    residual box at a mid-depth entry (no embedding contact is applied to it). For a causal net, positions after
    read_pos are irrelevant and the caller passes 0..read_pos. The last block runs only at read_pos (its attention
    reads the previous block's every position); `read_pos=None` reads every position. Returns the residual box
    entering ln_f at read_pos, or the list over positions. A backend's `mid(x, q)` sees each attention residual and
    its `end_block(L, X)` each block's output (the affine-form backend's symbol management); a backend's
    `qkv_read(X, R)` replaces the per-position qkv reads, and with `frees` the loop drops X[q] and qkv[q] once query q's
    attention residual is formed (the affine backend's memory: its head stacks hold every key and value).
    `frozen` s > 0 (THE FROZEN PREFIX, 2026-10-31; causal nets only): positions 0..s-1 are not carried -- X0[:s] are
    None -- and the backend's `qkv_read` supplies their keys and values at every block (the affine backend's
    `prefix_kv`); only positions s.. are queried and `end_block` sees positions s.. only. Default 0: unchanged."""
    if frozen and (not P.causal or not hasattr(be, 'qkv_read')):
        raise Refusal('frozen-prefix', 'a frozen prefix needs a causal net and a backend that supplies its keys')
    X = [None if t < frozen else be.embed(x) if start == 0 else be.take(x) for t, x in enumerate(X0)]
    n = len(X)
    mid, end = (getattr(be, 'mid', None), getattr(be, 'end_block', None))
    for L in range(start, P.L):
        blk = be.block(L)
        last = L == P.L - 1
        qkv = be.qkv_read(X, blk['qkv']) if hasattr(be, 'qkv_read') else [be.ln_read(x, blk['qkv']) for x in X]
        rows = [read_pos] if last and read_pos is not None else list(range(frozen, n))
        out = {}
        frees = getattr(be, 'frees', False)
        for q in rows:
            z = be.concat([be.blend(be.pattern(qkv, q, hd), qkv, q, hd) for hd in range(P.NH)])
            xa = be.add(X[q], be.affine(z, blk['attn']))
            if frees:
                X[q] = qkv[q] = None
            if mid is not None:
                xa = mid(xa, q)
            out[q] = be.add(xa, be.affine(be.gelu(be.ln_read(xa, blk['fc'])), blk['proj']))
        del qkv
        if last and read_pos is not None:
            return out[read_pos]
        X = [None] * frozen + [out.pop(q) for q in range(frozen, n)]
        if end is not None and (not last):
            X = [None] * frozen + end(L, X[frozen:])
    return X if read_pos is None else X[read_pos]

def _kind(native):
    return 'composed-enclosure' if native is None else 'native-class-enclosure'

def _theorem(native, backend):
    sem = 'F_R, the real program' if native is None else 'every member of the native class N'
    return f'RC-G-INTERVAL: FM.1-14 composed ({backend} backend), {sem}, FM.19 pair margins with rho_f factored'

def embed_exact(P: Program, ids):
    """FM.1 at a token sequence: the exact embedding wte[id] + wpe[t] as point boxes."""
    out = []
    for t, i in enumerate(ids):
        p = [fx(P.wte[i, j]) + fx(P.wpe[t, j]) for j in range(P.D)]
        out.append((p, list(p)))
    return out

def enclose(P: Program, X0, read_pos: int, pairs, native=None, n_seq=None, ledger=None, start: int=0):
    """The exact backend: the FM.19 pair margins (lo list, hi list) of `pairs` at read_pos from the input boxes X0
    (entering block `start`), and the ledger of kernel verdicts they rest on. `native`: a `NativeClass` (then every
    member of N is enclosed)."""
    led = ledger if ledger is not None else Ledger()
    be = _Exact(P, native, led, n_seq or len(X0))
    x = _forward(be, P, X0, read_pos, start)
    lo, hi = be.ln_read(x, P.pair_read(pairs))
    if P.readout_bias is not None:
        d = [fx(P.readout_bias[v]) - fx(P.readout_bias[u]) for v, u in pairs]
        lo, hi = ([a + t for a, t in zip(lo, d)], [b + t for b, t in zip(hi, d)])
    return ((lo, hi), led)

def margin_verdict(mlo, mhi, led: Ledger, native=None, backend='exact', sign=1, notes='') -> Verdict:
    """The decision on one box: every pair margin of the declared sign (strict), every component verdict holding."""
    key, op = ('min_margin_lo', '>') if sign > 0 else ('max_margin_hi', '<')
    em = {'min_margin_lo': min(mlo), 'max_margin_hi': max(mhi), 'failed_component_verdicts': Fraction(len(led.failed))}
    if native is not None:
        em.update(native.premises())
        notes = (notes + '; ' if notes else '') + native.notes()
    return decide(_kind(native), _theorem(native, backend), em, [('every pair margin of the declared sign', key, op, 0), ('every component verdict holds', 'failed_component_verdicts', '==', 0)], notes)

def decide_tokens_exact(P: Program, ids, read_pos: int, top: int, native=None):
    """The exact backend at one token sequence: top beats every other token strictly.
    Returns (verdict, (mlo, mhi), pairs, ledger)."""
    pairs = [(top, u) for u in range(P.V) if u != top]
    try:
        (mlo, mhi), led = enclose(P, embed_exact(P, ids[:read_pos + 1]), read_pos, pairs, native, n_seq=len(ids))
    except Refusal as r:
        raise Refusal(r.code, f'at {list(ids)}: {r}')
    return (margin_verdict(mlo, mhi, led, native), (mlo, mhi), pairs, led)

def bisect_cover(margin_of_cell, a: Fraction, b: Fraction, sign: int=1, max_depth: int=14, native=None, backend='exact', start: int=0):
    """THE DYADIC COVER (RC-K1), the kernel's one copy: [a, b] cut into 2^start equal closed cells, each bisected
    until it holds its verdict or reaches max_depth (a refused or failing cell is split like any other), then the
    cover verdict that the holding cells tile [a, b] with every leaf held. `margin_of_cell(lo, hi)` returns (mlo, mhi,
    ledger) -- decided here by `margin_verdict`, every margin of the declared sign -- or the cell's own Verdict (a
    caller's decision: two questions, a chained sweep); a Refusal refuses the cell. `leaves` lists every leaf in visit
    order (left to right) with its depth, whether it holds and its refusal code, for a caller's per-cell evidence."""
    n0 = 1 << start
    stack = [(a + (b - a) * Fraction(i, n0), a + (b - a) * Fraction(i + 1, n0), start) for i in range(n0)][::-1]
    cells, refused, leaves, taken = ([], [], [], 0)
    while stack:
        lo, hi, dep = stack.pop()
        code = mlo = mhi = None
        try:
            r = margin_of_cell(lo, hi)
            if isinstance(r, Verdict):
                v = r
                mlo, mhi = (r.emitted.get('min_margin_lo'), r.emitted.get('max_margin_hi'))
            else:
                mlo, mhi, led = r
                taken += led.taken
                v = margin_verdict(mlo, mhi, led, native, backend, sign)
                mlo, mhi = (min(mlo), max(mhi))
        except Refusal as e:
            v, code = (None, e.code)
        holds = v is not None and v.holds
        if not holds and dep < max_depth:
            mid = (lo + hi) / 2
            stack += [(mid, hi, dep + 1), (lo, mid, dep + 1)]
            continue
        leaves.append({'cell': [str(lo), str(hi)], 'depth': dep, 'holds': holds, 'refusal': code})
        if holds:
            cells.append((lo, hi, dep, mlo, mhi))
        elif code is not None:
            refused.append({'cell': [str(lo), str(hi)], 'refusal': code})
        else:
            refused.append({'cell': [str(lo), str(hi)], 'margin': None if mlo is None else [float(mlo), float(mhi)]})
    cells.sort()
    gaps = sum((1 for x, y in zip(cells, cells[1:]) if x[1] != y[0]))
    cover = decide('premise-check+written-theorem', 'finite partition: the closed cells tile [a, b]', {'first_lo': cells[0][0] if cells else b + 1, 'last_hi': cells[-1][1] if cells else a - 1, 'gaps': Fraction(gaps), 'refused_cells': Fraction(len(refused))}, [('starts at a', 'first_lo', '==', a), ('ends at b', 'last_hi', '==', b), ('no gap', 'gaps', '==', 0), ('no refused cell', 'refused_cells', '==', 0)])
    depth = {}
    for c in cells:
        depth[c[2]] = depth.get(c[2], 0) + 1
    marked = [c for c in cells if c[3] is not None and c[4] is not None]
    worst = min(marked, key=lambda c: c[3] if sign > 0 else -c[4]) if marked else None
    return {'box': [str(a), str(b)], 'sign': sign, 'semantics': 'real' if native is None else 'native', 'cells': len(cells), 'depth_histogram': dict(sorted(depth.items())), 'kernel_verdicts': taken, 'refused': refused, 'cover_holds': cover.holds, 'cover_report': cover.report(), 'leaves': leaves, 'tightest_cell': None if worst is None else {'cell': [str(worst[0]), str(worst[1])], 'margin': [float(worst[3]), float(worst[4])]}, 'margin_floor': None if worst is None else float(worst[3] if sign > 0 else worst[4])}

def enclose_float(P: Program, X0, read_pos: int, native=None, n_seq=None, top=None, ledger=None, start: int=0, reasons: bool=False):
    """The float backend on a batch of input boxes: X0 a list over positions 0..read_pos of (lo [B, D], hi [B, D])
    float arrays holding the declared inputs (entering block `start`). Returns (top [B], margin lo [B, V], margin hi
    [B, V], bad [B], ledger): the pair margins (top, u) for every u, the top column +inf / -inf; `bad` marks the
    inputs refused by their own code (a native size condition, the radicand floor, a non-finite enclosure);
    `reasons=True` appends the per-input code array ("" where none)."""
    led = ledger if ledger is not None else Ledger()
    be = _Float(P, native, led, n_seq or len(X0), X0[0][0].shape[0])
    with np.errstate(invalid='ignore', over='ignore'):
        tp, mlo, mhi = be.logits_read(_forward(be, P, X0, read_pos, start), top)
    be._finite(np.where(np.isinf(mlo) & (mlo > 0), 0.0, mlo), np.where(np.isinf(mhi) & (mhi < 0), 0.0, mhi))
    out = (tp, mlo, mhi, be.bad, led)
    return out + (be.reasons(),) if reasons else out

def embed_float(P: Program, ids, upto: int):
    """FM.1 on a batch of token sequences as float boxes [dn(w + p), up(w + p)] (the exact sum lies inside)."""
    out = []
    for t in range(upto + 1):
        w = P.wte[ids[:, t]] + P.wpe[t]
        out.append((_dn(w), _up(w)))
    return out

def certify_tokens(P: Program, ids, read_pos: int, native=None, chunk: int=4096, tops=None):
    """The float backend over a finite domain: per token sequence (rows of `ids`), the decision at read_pos and the
    least pair margin's lower end. A sequence is certified when top beats every other token strictly. `tops`: the
    decisions to certify (default: the enclosure's own argmax). Returns a dict with the per-input arrays and the
    domain verdict."""
    ids = np.asarray(ids, np.int64)
    N, n_seq = ids.shape
    led = Ledger()
    top = np.empty(N, np.int64)
    least = np.empty(N)
    runner = np.empty(N, np.int64)
    ok = np.zeros(N, bool)
    why = np.empty(N, dtype=object)
    t0 = time.time()
    for s in range(0, N, chunk):
        X = ids[s:s + chunk]
        tp, mlo, _, bad, _, rs = enclose_float(P, embed_float(P, X, read_pos), read_pos, native, n_seq, None if tops is None else np.asarray(tops)[s:s + chunk], led, reasons=True)
        with np.errstate(invalid='ignore'):
            m = np.where(np.isnan(mlo).any(axis=1), np.nan, np.nanmin(np.where(np.isnan(mlo), np.inf, mlo), axis=1))
        top[s:s + chunk], least[s:s + chunk] = (tp, m)
        runner[s:s + chunk] = np.argmin(np.where(np.isnan(mlo), -np.inf, mlo), axis=1)
        ok[s:s + chunk] = ~bad & np.isfinite(m) & (m > 0)
        why[s:s + chunk] = rs
    em = {'inputs': Fraction(N), 'uncertified': Fraction(int(N - ok.sum())), 'min_margin_lo': Fraction(float(least[np.isfinite(least)].min())) if np.isfinite(least).any() else Fraction(-1), 'failed_component_verdicts': Fraction(len(led.failed))}
    notes = ''
    if native is not None:
        em.update(native.premises())
        notes = native.notes()
    v = decide(_kind(native), _theorem(native, 'float'), em, [("every input's decision certified", 'uncertified', '==', 0), ('every component verdict holds', 'failed_component_verdicts', '==', 0)], notes)
    return {'top': top, 'margin_lo': least, 'runner_up': runner, 'certified': ok, 'refusal': why, 'verdict': v, 'seconds': round(time.time() - t0, 1), 'kernel_verdicts': led.taken}

def measure_contacts(P: Program, ids, read_pos: int, pairs, native=NB.DEFAULT, extra=None):
    """Each FM operation's native output (as `recon_forward` exposes it) against the REAL operation on ITS native
    inputs and the operation's proved contact bound there. Per op: the largest |native - real|, the largest ratio of
    the native value's distance outside the real enclosure to the bound's widening (<= 1 iff within the bound), and
    the escapes (native values outside the native enclosure; a theorem says 0). `extra`: caller rows
    (op, contact, bound). Returns (rows, logits, verdict)."""
    from ..backends.gpt2 import recon_forward
    logits, resid_final, writes, internals = recon_forward(P.model, list(ids))
    n = len(ids)
    led = Ledger()
    real, nat = (_Exact(P, None, led, n), _Exact(P, native, led, n))
    rows = {}

    def row(op):
        return rows.setdefault(op, {'n': 0, 'max_contact': ZERO, 'max_ratio': ZERO, 'escapes': 0})

    def rec(op, values, r, w):
        m = row(op)
        for v, rl, rh, wl, wh in zip(values, r[0], r[1], w[0], w[1]):
            v = fx(v)
            outside, widen = (max(rl - v, v - rh, ZERO), max(rl - wl, wh - rh, ZERO))
            m['n'] += 1
            m['max_contact'] = max(m['max_contact'], abs(v - rl), abs(v - rh))
            m['max_ratio'] = max(m['max_ratio'], outside / widen if widen else ZERO if not outside else Fraction(10 ** 9))
            m['escapes'] += int(not wl <= v <= wh)
    for op, c, b in extra or []:
        m = row(op)
        m['n'] += 1
        m['max_contact'] = max(m['max_contact'], c)
        m['max_ratio'] = max(m['max_ratio'], c / b if b else ZERO if not c else Fraction(10 ** 9))
        m['escapes'] += int(c > b)
    for t, e in enumerate(embed_exact(P, ids)):
        rec('FM.1 embed', writes['embed'][t], e, nat.embed(e))
    for L in range(P.L):
        I, bx, bn = (internals[L], real.block(L), nat.block(L))
        Rin = [point(I['resid_in'][t]) for t in range(n)]
        qr = [real.ln_read(x, bx['qkv']) for x in Rin]
        qn = [nat.ln_read(x, bn['qkv']) for x in Rin]
        nxt = internals[L + 1]['resid_in'] if L + 1 < P.L else resid_final
        for q in range(n):
            zr, zn = ([], [])
            for hd in range(P.NH):
                rec('FM.2-6 pattern', I['pat'][hd][q, :q + 1], real.pattern(qr, q, hd), nat.pattern(qn, q, hd))
                pn = point(I['pat'][hd][q, :q + 1])
                hr, hn = (real.blend(pn, qr, q, hd), nat.blend(pn, qn, q, hd))
                rec('FM.6-7 head write', writes['h', L, hd][q], real.affine(hr, bx['head'][hd]), nat.affine(hn, bn['head'][hd]))
                zr.append(hr)
                zn.append(hn)
            rec('FM.7-9 attention add', I['ln2_in'][q], real.add(Rin[q], real.affine(real.concat(zr), bx['attn'])), nat.add(Rin[q], nat.affine(nat.concat(zn), bn['attn'])))
            x2 = point(I['ln2_in'][q])
            rec('FM.10-11 pre-activation', I['pre'][q], real.ln_read(x2, bx['fc']), nat.ln_read(x2, bn['fc']))
            pre = point(I['pre'][q])
            rec('FM.11/13 GELU', I['act'][q], real.gelu(pre), nat.gelu(pre))
            act = point(I['act'][q])
            rec('FM.12 MLP write', writes['mlp', L][q], real.affine(act, bx['proj']), nat.affine(act, bn['proj']))
            mw = point(writes['mlp', L][q])
            rec('FM.12 MLP add', nxt[q], real.add(x2, mw), nat.add(x2, mw))
    rf = point(resid_final[read_pos])
    R = P.pair_read(pairs)
    margins = [fx(logits[read_pos, v]) - fx(logits[read_pos, u]) for v, u in pairs]
    rec('FM.14/19 pair margin', [float(m) for m in margins], real.ln_read(rf, R), nat.ln_read(rf, R))
    em = {f'escapes[{op}]': Fraction(m['escapes']) for op, m in rows.items()}
    em.update({f'max_ratio[{op}]': m['max_ratio'] for op, m in rows.items()})
    em['failed_component_verdicts'] = Fraction(len(led.failed))
    em.update(native.premises())
    v = decide('premise-check+written-theorem', "RC-G-CONTACT: each FM operation's native contact within its proved bound (native_bounds)", em, [*((f'{op} within its bound', f'escapes[{op}]', '==', 0) for op in rows), ('every component verdict holds', 'failed_component_verdicts', '==', 0)], native.notes())
    return (rows, logits, v)

class PerWire:
    """Every store of every member of the class lies in the HULL of admitted binary32 values carried here, and the
    hull is one value (the executed store) wherever the class has no say. The program: a declared net
    (`Program.declared`: the bidirectional score-biased family with the engine GELU and a readout bias) with its stem
    `stem` = (W [D, n_in], b [D], positions [N, D]) and its pooled value head `head` = (W1 [H, D], b1, W2 [1, H], b2),
    in the printed graph's order (`ops.linear`, `layerNorm`, the geometry attention, `softmaxRowInplace`, the value
    blend, `erf.ts`, `index.ts`). Arithmetic: round-to-nearest at the ENDPOINTS (`native_bounds.ep_*`), so on point
    inputs this IS the native operation; the freedom is Math.exp / Math.tanh within the class's premise and, with
    `any_tree`, every binary64 reduction in any summation tree. A store rounds both ends to binary32
    (`native_bounds.store_hull`); an UNSTABLE store passes its hull on. `run` reads the executed stored value of every
    node by the graph's node ids (`stem.sq`, `tokenize`, `block.<L>.ln1` .. `block.<L>.postFfn`, `final_ln`,
    `policy_logits`, `policy_probs`, `legal_probs`, `pool`, `value.fc1`, `value.fc2`) and books each store per node."""

    def __init__(self, P: Program, stem, head, native, led: Ledger, any_tree: bool=False):
        self.P, self.nc, self.A, self.led, self.any = (P, native, NB.FLOAT, led, any_tree)
        self.C = _float_constants(led)
        self.stem = tuple((np.asarray(a, np.float64) for a in stem))
        self.head = tuple((np.asarray(a, np.float64) for a in head))
        out_major = lambda W: np.ascontiguousarray(np.asarray(W, np.float64).T)
        self.w = [dict(b, qkvW=out_major(b['caW']), projW=out_major(b['apW']), ffn0W=out_major(b['fcW']), ffn2W=out_major(b['pjW'])) for b in P.blocks]
        self.scale = 1.0 / math.sqrt(P.DH)
        self.rows = {}

    def _row(self, node):
        k = node.split('.', 2)[-1] if node.startswith('block.') else node
        return self.rows.setdefault(k, {'stores': 0, 'unstable': 0, 'inconsistent': 0, 'boxed_inputs': 0})

    def store(self, node, lo, hi, trace=None):
        """A binary32 store of the admitted pre-values [lo, hi] (`native_bounds.store_hull`), booked per node."""
        try:
            a, b, unst, inc = NB.store_hull(lo, hi, trace)
        except Refusal as r:
            raise Refusal(r.code, f'at {node}: {r}')
        row = self._row(node)
        row['stores'] += a.size
        row['unstable'] += unst
        row['inconsistent'] += inc
        return (a, b)

    def _boxed(self, node, *xs):
        self._row(node)['boxed_inputs'] += int(sum((np.sum(x[0] != x[1]) for x in xs)))

    def linear(self, node, x, W, b, y):
        """`ops.linear`: acc = b; acc += x_i W_oi in i order; one store."""
        self._boxed(node, x)
        return self.store(node, *NB.ep_linear(x, W, b, self.any), y)

    def _seqsum(self, lo, hi, axis):
        return NB.ep_sum((lo, hi), axis, self.any)

    def layernorm(self, node, x, g, b, y):
        """`ops.layerNorm`, one store."""
        self._boxed(node, x)
        return self.store(node, *NB.ep_layernorm(x, g, b, self.P.eps_f, self.any), y)

    def scores(self, node, qkv, L, y):
        """dot = sum_t q_t k_t in t order; s = dot * scale; s += the score bias; one store (every head and query)."""
        self._boxed(node, qkv)
        D, H, DH, N = (self.P.D, self.P.NH, self.P.DH, qkv[0].shape[0])
        Q = [z[:, :D].reshape(N, H, DH).transpose(1, 0, 2) for z in qkv]
        K = [z[:, D:2 * D].reshape(N, H, DH).transpose(1, 0, 2) for z in qkv]
        lo, hi = (np.zeros((H, N, N)), np.zeros((H, N, N)))
        for h in range(H):
            for i in range(N):
                lo[h, i], hi[h, i] = NB.ep_scores((Q[0][h, i], Q[1][h, i]), (K[0][h], K[1][h]), self.scale, self.P.score_bias[L][h, i], self.any)
        return self.store(node, lo, hi, y)

    def softmax(self, node, s, y):
        """`softmaxRowInplace` / `softmaxAll` (`native_bounds.ep_softmax`); its numerator store booked too."""
        self._boxed(node, s)
        m = (s[0].max(axis=-1, keepdims=True), s[1].max(axis=-1, keepdims=True))
        self.store(node + '.numerator', *NB._ep_exp((s[0] - m[1], s[1] - m[0]), self.nc, self.C))
        return self.store(node, *NB.ep_softmax(s, self.nc, self.C, self.any), y)

    def blend(self, node, p, qkv, y):
        """merged[i, h dh + t] += p[h, i, j] v[j, h dh + t] in j order, each accumulation stored (`ep_blend`)."""
        self._boxed(node, p, qkv)
        D, H, DH, N = (self.P.D, self.P.NH, self.P.DH, qkv[0].shape[0])
        V = [z[:, 2 * D:].reshape(N, H, DH).transpose(1, 0, 2)[:, None] for z in qkv]
        lo, hi = NB.ep_blend(p, V)
        f = lambda z: z.transpose(1, 0, 2).reshape(N, D)
        return self.store(node, f(lo), f(hi), y)

    def gelu(self, node, x, y):
        """`erf.ts` + `ops.gelu` (`native_bounds.ep_gelu`), stored."""
        self._boxed(node, x)
        return self.store(node, *NB.ep_gelu(x, self.P.cheb_cof, self.nc, self.C), y)

    def add(self, node, x, a, y):
        self._boxed(node, x, a)
        return self.store(node, x[0] + a[0], x[1] + a[1], y)

    def renormalize(self, node, probs, legal, y):
        """`index.ts`: total = sum of the legal probabilities in index order; if total > 0, every p *= 1/total."""
        sel = legal > 0
        p = (np.where(sel, probs[0], 0.0), np.where(sel, probs[1], 0.0))
        if not sel.any():
            return self.store(node, p[0], p[1], y)
        tot = self._seqsum(p[0][None, sel], p[1][None, sel], -1)
        if tot[1][0] <= 0:
            return self.store(node, p[0], p[1], y)
        if tot[0][0] <= 0:
            self._row(node)['unstable'] += 1
            return self.store(node, np.zeros_like(p[0]), p[1] / max(tot[0][0], 1e-300), y)
        return self.store(node, p[0] * (1.0 / tot[1][0]), p[1] * (1.0 / tot[0][0]), y)

    def run(self, v, x0, legal, masked):
        """v: the executed stored values by node id (float64); x0 [N, n_in] the stem's exact input rows. Returns
        (value lo, value hi, winner or None)."""
        P = self.P
        N = x0.shape[0]
        W, b, pos = self.stem
        st = self.linear('stem.sq', (x0, x0), W, b, v['stem.sq'])
        e = (np.maximum(0.0, st[0]), np.maximum(0.0, st[1]))
        x = self.store('tokenize', e[0] + pos, e[1] + pos, v['tokenize'])
        for L, w in enumerate(self.w):
            bl = f'block.{L}'
            h = self.layernorm(f'{bl}.ln1', x, w['ln1g'], w['ln1b'], v[f'{bl}.ln1'])
            qkv = self.linear(f'{bl}.qkv', h, w['qkvW'], w['cab'], v[f'{bl}.qkv'])
            pr = self.softmax(f'{bl}.attn.probs', self.scores(f'{bl}.attn.scores', qkv, L, v[f'{bl}.attn.scores']), v[f'{bl}.attn.probs'])
            mg = self.blend(f'{bl}.wv', pr, qkv, v[f'{bl}.wv'])
            at = self.linear(f'{bl}.attn', mg, w['projW'], w['apb'], v[f'{bl}.attn'])
            xa = self.add(f'{bl}.postAttn', x, at, v[f'{bl}.postAttn'])
            h2 = self.layernorm(f'{bl}.ln2', xa, w['ln2g'], w['ln2b'], v[f'{bl}.ln2'])
            f0 = self.linear(f'{bl}.ffn0', h2, w['ffn0W'], w['fcb'], v[f'{bl}.ffn0'])
            gl = self.gelu(f'{bl}.gelu', f0, v[f'{bl}.gelu'])
            ff = self.linear(f'{bl}.ffn', gl, w['ffn2W'], w['pjb'], v[f'{bl}.ffn'])
            x = self.add(f'{bl}.postFfn', xa, ff, v[f'{bl}.postFfn'])
        y = self.layernorm('final_ln', x, P.lnfg, P.lnfb, v['final_ln'])
        lg = self.linear('policy_logits', y, P.U, P.readout_bias, v['policy_logits'].reshape(N, P.V))
        lg = (lg[0].reshape(-1), lg[1].reshape(-1))
        pp = self.softmax('policy_probs', (lg[0][None, :], lg[1][None, :]), v['policy_probs'].reshape(1, -1))
        if masked:
            self.renormalize('legal_probs', (pp[0][0], pp[1][0]), legal, v['legal_probs'].reshape(-1))
        idx = np.flatnonzero(legal > 0)
        win = -1 if len(idx) == 0 else None
        for k in idx:
            if np.all(lg[0][k] > lg[1][idx[idx < k]]) and np.all(lg[0][k] >= lg[1][idx[idx > k]]):
                win = int(k)
                break
        W1, b1, W2, b2 = self.head
        pl = self._seqsum(y[0], y[1], 0)
        pool = self.store('pool', (pl[0] / N)[None, :], (pl[1] / N)[None, :], v['pool'][None, :])
        f1 = self.linear('value.fc1', pool, W1, b1, v['value.fc1'][None, :])
        f1 = (np.maximum(0.0, f1[0]), np.maximum(0.0, f1[1]))
        f2 = self.linear('value.fc2', f1, W2, b2, v['value.fc2'][None, :])
        tv = self.led.take(tanh_enclosure(Fraction(float(f2[0][0, 0])), Fraction(float(f2[1][0, 0]))))
        lo, hi = (NB.float_dn(tv.emitted['lo']), NB.float_up(tv.emitted['hi']))
        pr = float(self.nc.tanh.bound(self.A, max(abs(lo), abs(hi))))
        return (float(_dn(lo - pr)), float(_up(hi + pr)), win)

    def totals(self):
        return {k: sum((r[k] for r in self.rows.values())) for k in ('stores', 'unstable', 'inconsistent', 'boxed_inputs')}

def _perwire_notes(native):
    return f"native class N_JS: IEEE binary64 round-to-nearest (B1, platform_check), any summation tree, binary32 round-to-nearest stores (B2), the source's constants (B4); PREMISES ASSUMED, NOT CHECKED (B3): Math.exp within {native.exp.ulps} ulp*, Math.tanh within {native.tanh.ulps} ulp*, ulp*(y) = 2^-51|y| + 2^-1074"

def perwire_verdict(P: Program, stem, head, v, x0, legal, masked: bool, native, any_tree: bool=False) -> dict:
    """The per-wire verdicts at one input (`PerWire` on the executed stores v): the FM.100-101 decision (the stored
    logits' hull leaves one winner over the legal support) and the value's sign, for every member of the class --
    N_JS^src, or with `any_tree` the frozen N_JS. A refused run returns its code and its location."""
    led = Ledger()
    t0 = time.time()
    pw = PerWire(P, stem, head, native, led, any_tree)
    try:
        with np.errstate(invalid='ignore', over='ignore'):
            vlo, vhi, win = pw.run(v, x0, legal, masked)
    except Refusal as r:
        return {'refused': r.code, 'detail': str(r), 'policy_holds': False, 'value_sign': {'holds': False}, 'value': [math.nan, math.nan], 'unstable': sum((x['unstable'] for x in pw.rows.values())), 'inconsistent': sum((x['inconsistent'] for x in pw.rows.values())), 'seconds': round(time.time() - t0, 2)}
    tot = pw.totals()
    em = {'decision_determined': Fraction(int(win is not None)), 'inconsistent_stores': Fraction(tot['inconsistent']), 'failed_component_verdicts': Fraction(len(led.failed)), 'unstable_stores': Fraction(tot['unstable']), 'stores': Fraction(tot['stores']), 'premise_ulps[exp]': Fraction(native.exp.ulps), 'premise_ulps[tanh]': Fraction(native.tanh.ulps)}
    common = [('every executed store lies in its admitted hull', 'inconsistent_stores', '==', 0), ('every component verdict holds', 'failed_component_verdicts', '==', 0)]
    cls = 'N_JS (any summation tree, as frozen)' if any_tree else "N_JS^src (the source's summation order)"
    thm = f'RC-K4 per-wire binary32 with carried hulls: every store of every member of {cls} lies in its hull (induction over the source order; round-to-nearest is monotone)'
    vd = decide('premise-check+written-theorem', thm + '; the stored logits leave one FM.100-101 winner', em, [('one winner over the legal support', 'decision_determined', '==', 1), *common], _perwire_notes(native))
    out = {'seconds': round(time.time() - t0, 2), **tot, 'decision': win, 'policy_holds': vd.holds, 'kernel_verdicts': led.taken, 'value': [vlo, vhi], 'unstable_by_node': {k: r['unstable'] for k, r in pw.rows.items() if r['unstable']}, 'boxed_inputs_by_node': {k: r['boxed_inputs'] for k, r in pw.rows.items() if r['boxed_inputs']}, 'inconsistent_by_node': {k: r['inconsistent'] for k, r in pw.rows.items() if r['inconsistent']}}
    sign = 1 if vlo > 0 else -1 if vhi < 0 else 0
    if sign:
        key, op = ('value_lo', '>') if sign > 0 else ('value_hi', '<')
        vv = decide('premise-check+written-theorem', thm + "; the value head's sign (Math.tanh within its premise)", {**em, 'value_lo': Fraction(vlo), 'value_hi': Fraction(vhi)}, [("the value's sign", key, op, 0), *common], _perwire_notes(native))
        out['value_sign'] = {'sign': sign, 'holds': vv.holds}
    else:
        out['value_sign'] = {'sign': 0, 'holds': False}
    return out

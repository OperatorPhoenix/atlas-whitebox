"""recovered/archs.py -- THE ARCHITECTURE BREADTH: GPT-NeoX/Pythia and Llama-style programs through the box and affine
backends (2026-10-31).

The kernel's composers (`composer.py`, `affine.py`) carry FM.1-14, the GPT-2 executable equation. This module gives the
same backends the two other decoder families of FM §10 (`tools/atlas_tools/docs/FORWARD_MECHANICS.md`), from their
laws, and the primitives those laws add. `--recovered-archs-check` gates it (`_check_recovered_archs.py`).

THE TWO PROGRAMS (`ArchProgram`; one forward, `forward_arch`, written once against a backend):

  neox    FM.55-64, the default Pythia path: X^0 = E_in[i] (an exact gather, no positions), LayerNorm (the config's
          epsilon), the fused QKV read (the native per-head interleave [q | k | v] permuted to Q | K | V, an exact
          column permutation), PARTIAL RoPE on the first d_r = floor(d_h rotary_pct) coordinates of each Q and K head
          (FM.57-58; the model's own cosine/sine tables, FM §10.2.2 item 5), causal softmax attention, the biased
          output projection, the erf GELU MLP, the PARALLEL residual X^(l+1) = X^l + A_l(X^l) + M_l(X^l) (FM.63; the
          serial NeoX variant FM.39 is the `parallel=False` declaration), the final LayerNorm and the untied,
          bias-free embed_out (FM.64).
  llama   FM.41-52: X^0 = E_tok[i], RMSNorm (FM.42), Q/K/V reads with optional bias (Qwen2's), FULL RoPE (FM.46), GQA
          with g(h) = floor(h / r_g) (FM.45), the bias-free o_proj (or a declared output bias), the SERIAL residual,
          SwiGLU a = SiLU(g) * u (FM.51), the final RMSNorm and U (tied or not) (FM.52). The rotary tables are a
          declared input: the reference recon's float64 `_cos_sin` ("recon") or the torch module's own float32-computed
          tables ("module"), so the program can be tied to either.

THE PRIMITIVES THE LAWS ADD (each a real enclosure, its affine-form transformer and its native contact; their soundness
is T2-T4 of `mechanics/developments/RECOVERED_COMPUTATION_CORE_PROOFS.md`):

  RMSNorm   h = rho(x) x, rho = 1/sqrt(|x|^2/D + eps): `affine._Zono._ln`'s mean-value form with no centring
            (`_ZonoArch._rms`); the box over the uncentred variance; native: `ln_row` at the uncentred magnitudes, no
            centring contact.
  RoPE      at a fixed position a declared constant linear map of the Q/K read (FM.46, FM.57): on a form the symbols
            rotate exactly and only the error term wraps (`rope_form`, `rope_box`); the declared tables are read as
            given; native: a 2-leaf dot product.
  GQA       an index map (FM.45): query head h reads the stacked keys and values of group g(h); no arithmetic.
  SiLU      s(x) = x sigma(x), unimodal: exact rationals (`silu_enclosure`), float64 outward (`silu_pt`,
            `silu_interval`), its first and second derivatives over a hull; native `silu_rel` (refused where the
            argument reaches -700, past A1).
  SwiGLU    a = SiLU(g) * u: the SiLU transformer, then the bilinear product (`affine.mul`); native: one product.
  erf GELU  g(x) = x Phi(x) in float64: erf by its alternating Maclaurin series on |z| <= 2, erfc by its Laplace
            continued fraction above (consecutive convergents bracket it), every operation outward; g', g'' over a
            hull; native: `native_bounds.gelu_contact`'s erf form (A3: erf within its budget).
  scores    the recons' scale fl(1 / fl(sqrt d_h)) (`score_constants_mul`).

THE NATIVE CLASS (recon64). N is `native_bounds`' class read on the reference recons' op graphs, `backends.neox.
recon_neox` and `backends.llama._recon_core` as written: the exact gather (no embedding add), LayerNorm / RMSNorm,
the folded reads (any summation tree), the rotation, the scores' scale multiply, the softmax, the value blend, the
per-head write accumulation plus bias (one tree over d + 1 leaves), the residual adds (parallel: fl(fl(x + a) + m)),
the erf GELU or SiLU-then-product, the final norm and the pair margin. The torch modules are not in N as written (fp32
rotary tables or kernels, Welford moments): they are tied to the program at their logits, never by this bound.

THE BACKENDS. `_FloatArch` (float64 intervals over a batch: the box) and `_ZonoArch` (affine forms) subclass the
kernel's `_Float` and `_Zono` and keep every method they share with GPT-2 (the folded LayerNorm read, the scores, the
softmax, the value blend, the writes, the adds, the promotions, the order reduction, the projected merge, the pair
margins as forms). They add: the K/V read of every position with its rotation into GQA-group stacks (`kv_read`), the
query read at its own position (`q_read`, so a block never holds every position's queries), RMSNorm, the erf GELU
and SwiGLU (`act`). The decision-direction inputs of the affine backend (the reduction weights, the projected merge's
basis) come from `arch_mirror`, a from-weights torch float64 mirror of the same declared program (a tightness input;
soundness never rests on it), which also ties the program to the toolbox recon and the torch module.

BLIND CLASS. A verdict encloses the program of the weights this process loaded on the forms or boxes it was handed;
that the input holds the declared inputs is the caller's binding; that the declared arrays are a source model's is
the caller's tie (`arch_mirror` against `backends.neox.recon_neox` / `backends.llama` and the torch module's logits).
A native verdict is about N under its premises (A3: exp, erf; Z0 for the affine backend's products).
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import math
from fractions import Fraction
import numpy as np
from . import affine as AF
from . import composer as CP
from . import enclosures as EN
NB = _wb_import_optional('atlas_whitebox.recovered.native_bounds', extra='optional')
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
Verdict = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Verdict', extra='optional')
decide = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'decide', extra='optional')
from .enclosures import constant_enclosure, gelu_erf_enclosure
_up, _dn, _imul, _imul_pt, _isq, _nsum = (CP._up, CP._dn, CP._imul, CP._imul_pt, CP._isq, CP._nsum)
_INF = np.inf
_ETA = 2.0 ** (-1074)
_DROP = set()
ARCHS = ('neox', 'llama')
NORMS = ('ln', 'rms')
ACTS = ('erf', 'tanh', 'swiglu')

def _sig_q(x: Fraction, w: int, pr) -> tuple:
    """sigma(x) = 1 / (1 + e^-x) at an exact point: the lower end through an UPPER bound of e^-x, the upper through a
    lower bound (the kernel's halved Taylor exp, relative on both sides)."""
    e_hi = EN._exp_hi(-x, w, pr)
    lo = Fraction(0) if e_hi is None else EN._dn(1 / (1 + e_hi), w)
    return (lo, EN._up(1 / (1 + EN._exp_lo(-x, w, pr)), w))

def _silu_point_q(x: Fraction, w: int, pr) -> tuple:
    return EN._imul((x, x), _sig_q(x, w, pr), w)

def _silu_dsign_q(x: Fraction, w: int, pr) -> tuple:
    """w(x) = 1 + x (1 - sigma(x)) = 1 + x / (1 + e^x): s'(x) = sigma(x) w(x), so sign s' = sign w."""
    s = _sig_q(x, w, pr)
    t = EN._imul((x, x), (1 - s[1], 1 - s[0]), w)
    return (EN._dn(1 + t[0], w), EN._up(1 + t[1], w))

def _silu_floor_q(j0: Fraction, j1: Fraction, w: int, pr) -> Fraction:
    """s >= j0 sigma(j1) on [j0, j1], j1 <= 0: x >= j0, j0 < 0 and 0 < sigma(x) <= sigma(j1)."""
    return EN._dn(j0 * _sig_q(j1, w, pr)[1], w)

def _silu_bracket(w: int) -> tuple:
    """(m_lo, m_hi, w_hi(m_lo), w_lo(m_hi)): bisection of [-2, -1] moving an end only on a CERTIFIED sign of w."""
    pr = EN._Premises()
    m_lo, m_hi = (Fraction(-2), Fraction(-1))
    left, right = (_silu_dsign_q(m_lo, w, pr)[1], _silu_dsign_q(m_hi, w, pr)[0])
    target = Fraction(1, 1 << w - EN._GUARD + 2)
    while m_hi - m_lo > target:
        mid = (m_lo + m_hi) / 2
        d = _silu_dsign_q(mid, w, pr)
        if d[1] < 0:
            m_lo, left = (mid, d[1])
        elif d[0] > 0:
            m_hi, right = (mid, d[0])
        else:
            break
    return (m_lo, m_hi, left, right)
_SILU_BRACKETS = {}

def silu_enclosure(a, b=None, bits: int=64, claims=()) -> Verdict:
    """s(x) = x sigma(x) = x / (1 + e^-x), the SiLU (Llama's SwiGLU gate) as a real function, on [a, b].

    UNIMODAL (the written theorem). s'(x) = sigma(x) w(x), w(x) = 1 + x (1 - sigma(x)) = 1 + x / (1 + e^x). On
    [0, inf) w >= 1 > 0. On (-inf, 0), w'(x) = (1 + e^x (1 - x)) / (1 + e^x)^2 > 0 (1 - x > 1), so w is strictly
    increasing there, w -> -inf as x -> -inf and w(0) = 1: one zero x* (~ -1.27846, inside [-2, -1]); s falls on
    (-inf, x*] and rises on [x*, inf), so the maximum on [a, b] is at an endpoint and the minimum at clamp(x*, a, b).
    The bracket is certified by w(m_lo) < 0 < w(m_hi); on the bracket s >= j0 sigma(j1). Emits `lo`, `hi`, the bracket,
    its two signs and `side` (-1, 0, 1 as [a, b] lies left of, meets, or lies right of the bracket)."""
    a, b = EN._interval(a, b)
    w = EN._precision(bits)
    if max(abs(a), abs(b)) > EN._HORIZON:
        raise Refusal('beyond-exp-horizon', f'[{a}, {b}] leaves |x| <= 2^16')
    pr = EN._Premises()
    if w not in _SILU_BRACKETS:
        _SILU_BRACKETS[w] = _silu_bracket(w)
    m_lo, m_hi, left, right = _SILU_BRACKETS[w]
    ga, gb = (_silu_point_q(a, w, pr), _silu_point_q(b, w, pr))
    if b <= m_lo:
        lo, side = (gb[0], -1)
    elif a >= m_hi:
        lo, side = (ga[0], 1)
    else:
        lo, side = (_silu_floor_q(max(a, m_lo), min(b, m_hi), w, pr), 0)
    hi = max(ga[1], gb[1])
    em = {'lo': lo, 'hi': hi, 'width': hi - lo, 'bracket_lo': m_lo, 'bracket_hi': m_hi, 'dsign_hi_at_bracket_lo': left, 'dsign_lo_at_bracket_hi': right, 'side': Fraction(side)}
    return decide('unimodal-enclosure', "SiLU unimodal: sign s' = sign w, w = 1 + x/(1 + e^x) strictly increasing on x < 0, w >= 1 on x >= 0", em, [('decreasing left of the bracket', 'dsign_hi_at_bracket_lo', '<', 0), ('increasing right of the bracket', 'dsign_lo_at_bracket_hi', '>', 0), ('ordered', 'hi', '>=', lo), *pr.claims(em), *claims])
_ERF_N = 40
_ERF_SPLIT = 2.0
_CF_N = 80

def arch_constants(led: CP.Ledger):
    """The float engines' constants, every kernel verdict they rest on taken into `led`: the composer's exp machinery,
    2/sqrt(pi), 1/sqrt(pi), 1/sqrt(2 pi), 1/sqrt 2 bracketed by floats; the erf GELU's minimum bracket and floor
    (`gelu_erf_enclosure(-1, -1/2)`); the SiLU's (`silu_enclosure(-2, -1)`)."""
    C = dict(CP._float_constants(led))
    if '_arch' not in _ARCH_C:
        vs = []
        tsp = constant_enclosure('2/sqrt(pi)')
        i2p = constant_enclosure('1/sqrt(2pi)')
        s12 = constant_enclosure('1/sqrt2')
        ge = gelu_erf_enclosure(-1, Fraction(-1, 2))
        sl = silu_enclosure(-2, -1)
        vs += [tsp, i2p, s12, ge, sl]
        X = {'TSP': (NB.float_dn(tsp.emitted['lo']), NB.float_up(tsp.emitted['hi'])), 'ISP': (NB.float_dn(tsp.emitted['lo'] / 2), NB.float_up(tsp.emitted['hi'] / 2)), 'I2P': (NB.float_dn(i2p.emitted['lo']), NB.float_up(i2p.emitted['hi'])), 'S12': (NB.float_dn(s12.emitted['lo']), NB.float_up(s12.emitted['hi'])), 'EM_LO': NB.float_dn(ge.emitted['bracket_lo']), 'EM_HI': NB.float_up(ge.emitted['bracket_hi']), 'EMIN_LO': NB.float_dn(ge.emitted['lo']), 'SM_LO': NB.float_dn(sl.emitted['bracket_lo']), 'SM_HI': NB.float_up(sl.emitted['bracket_hi']), 'SMIN_LO': NB.float_dn(sl.emitted['lo']), 's12_q': (s12.emitted['lo'], s12.emitted['hi']), 'tsp_hi_q': tsp.emitted['hi']}
        _ARCH_C['_arch'], _ARCH_C['verdicts'] = (X, vs)
    for v in _ARCH_C['verdicts']:
        led.take(v)
    C.update(_ARCH_C['_arch'])
    return C
_ARCH_C = {}

def _erf_series(z, C):
    """erf at float points 0 <= z <= 2: (2/sqrt pi) sum (-1)^n z^(2n+1) / (n! (2n+1)) with every term and partial sum
    rounded outward; cut at N = 40 with N + 1 >= z^2, so the terms decrease from N on and the limit lies between S_N
    and S_(N+1): the tail is the next term t_(N+1), added on both sides."""
    z = np.asarray(z, np.float64)
    z2l, z2h = (_dn(z * z), _up(z * z))
    pl, ph = (z.copy(), z.copy())
    sl, sh = (z.copy(), z.copy())
    for n in range(1, _ERF_N + 1):
        pl, ph = (np.maximum(0.0, _dn(_dn(pl * z2l) / n)), _up(_up(ph * z2h) / n))
        tl, th = (_dn(pl / (2 * n + 1)), _up(ph / (2 * n + 1)))
        if n % 2:
            sl, sh = (_dn(sl - th), _up(sh - tl))
        else:
            sl, sh = (_dn(sl + tl), _up(sh + th))
    n = _ERF_N + 1
    th = _up(_up(_up(ph * z2h) / n) / (2 * n + 1))
    if 'erf-series-tail' not in _DROP:
        sl, sh = (_dn(sl - th), _up(sh + th))
    lo, hi = _imul(C['TSP'][0], C['TSP'][1], sl, sh)
    return (np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0))

def _cf_convergent(z, N):
    """The N-th convergent of 1 / (z + (1/2) / (z + 1 / (z + (3/2) / (z + ...)))) = sqrt(pi) e^(z^2) erfc(z), z > 0,
    by the backward recurrence t_(k-1) = z + (k/2) / t_k, t_N = z, as an outward interval (t decreasing in its tail)."""
    tl, th = (z.copy(), z.copy())
    for k in range(N, 0, -1):
        a = 0.5 * k
        tl, th = (_dn(z + _dn(a / th)), _up(z + _up(a / tl)))
    return (_dn(1.0 / th), _up(1.0 / tl))

def _erfc_cf(z, C):
    """erfc at float points z >= 2: e^(-z^2) / sqrt(pi) times the continued fraction, whose consecutive convergents
    bracket it (positive elements, convergent for z > 0); the hull of convergents 80 and 81."""
    al, ah = _cf_convergent(z, _CF_N)
    if 'erf-cf-bracket' in _DROP:
        fl, fh = (al, ah)
    else:
        bl, bh = _cf_convergent(z, _CF_N + 1)
        fl, fh = (np.minimum(al, bl), np.maximum(ah, bh))
    z2l, z2h = (_dn(z * z), _up(z * z))
    el, eh = (CP._exp_bounds(-z2h, C)[0], CP._exp_bounds(-z2l, C)[1])
    return (np.maximum(0.0, _dn(_dn(fl * el) * C['ISP'][0])), _up(_up(fh * eh) * C['ISP'][1]))

def erfc_pt(z, C):
    """(lo, hi) with lo <= erfc(z) <= hi at float points z >= 0 (relative on the tail)."""
    z = np.asarray(z, np.float64)
    lo, hi = (np.empty(z.shape), np.empty(z.shape))
    s = z < _ERF_SPLIT
    if s.any():
        el, eh = _erf_series(z[s], C)
        lo[s], hi[s] = (np.maximum(0.0, _dn(1.0 - eh)), np.minimum(1.0, _up(1.0 - el)))
    if (~s).any():
        lo[~s], hi[~s] = _erfc_cf(z[~s], C)
    return (lo, hi)

def erf_pt(z, C):
    """(lo, hi) of erf at float points (odd: erf(-z) = -erf(z))."""
    z = np.asarray(z, np.float64)
    a = np.abs(z)
    lo, hi = (np.empty(z.shape), np.empty(z.shape))
    s = a < _ERF_SPLIT
    if s.any():
        lo[s], hi[s] = _erf_series(a[s], C)
    if (~s).any():
        cl, ch = _erfc_cf(a[~s], C)
        lo[~s], hi[~s] = (np.maximum(0.0, _dn(1.0 - ch)), np.minimum(1.0, _up(1.0 - cl)))
    neg = z < 0
    return (np.where(neg, -hi, lo), np.where(neg, -lo, hi))

def phi_cdf_pt(x, C):
    """(lo, hi) of Phi(x) = (1 + erf(x / sqrt 2)) / 2 at float points: x >= 0 as 1 - erfc(z)/2, x < 0 as erfc(z)/2 (the
    negative tail relative), z = |x| / sqrt 2 enclosed through the bracket of 1/sqrt 2 (erfc decreasing)."""
    x = np.asarray(x, np.float64)
    a = np.abs(x)
    zl, zh = (_dn(a * C['S12'][0]), _up(a * C['S12'][1]))
    cl_at_zh = erfc_pt(zh, C)[0]
    ch_at_zl = erfc_pt(zl, C)[1]
    pos = x >= 0
    lo = np.where(pos, _dn(1.0 - _up(0.5 * ch_at_zl)), _dn(0.5 * cl_at_zh))
    hi = np.where(pos, _up(1.0 - _dn(0.5 * cl_at_zh)), _up(0.5 * ch_at_zl))
    return (np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0))

def phi_pdf_interval(a, b, C):
    """phi(x) = e^(-x^2/2) / sqrt(2 pi) over [a, b] elementwise (x^2 by `_isq`, exp decreasing in x^2)."""
    ql, qh = _isq(np.asarray(a, np.float64), np.asarray(b, np.float64))
    el = CP._exp_bounds(_dn(-0.5 * qh), C)[0]
    eh = CP._exp_bounds(_up(-0.5 * ql), C)[1]
    return (np.maximum(0.0, _dn(el * C['I2P'][0])), _up(eh * C['I2P'][1]))

def gelu_erf_pt(x, C):
    """g(x) = x Phi(x) at float points, outward."""
    x = np.asarray(x, np.float64)
    pl, ph = phi_cdf_pt(x, C)
    pos = x >= 0
    return (np.where(pos, _dn(x * pl), _dn(x * ph)), np.where(pos, _up(x * ph), _up(x * pl)))

def gelu_erf_interval(a, b, C):
    """The erf GELU on [a, b] elementwise (unimodal, `gelu_erf_enclosure`'s theorem): the maximum at an endpoint, the
    minimum at b left of the bracket, at a right of it, else the kernel's floor of the global minimum."""
    a, b = (np.asarray(a, np.float64), np.asarray(b, np.float64))
    ga, gb = (gelu_erf_pt(a, C), gelu_erf_pt(b, C))
    if 'gelu-erf-min' in _DROP:
        lo = np.minimum(ga[0], gb[0])
    else:
        lo = np.where(b <= C['EM_LO'], gb[0], np.where(a >= C['EM_HI'], ga[0], C['EMIN_LO']))
    return (lo, np.maximum(ga[1], gb[1]))

def gelu_erf_derivative(a, b, C):
    """g' = Phi + x phi over [a, b]: Phi increasing, x phi by interval multiplication (every factor outward)."""
    a, b = (np.asarray(a, np.float64), np.asarray(b, np.float64))
    Pl, Ph = (phi_cdf_pt(a, C)[0], phi_cdf_pt(b, C)[1])
    fl, fh = phi_pdf_interval(a, b, C)
    tl, th = _imul(a, b, fl, fh)
    return (_dn(Pl + tl), _up(Ph + th))

def gelu_erf_second(a, b, C):
    """g'' = phi(x) (2 - x^2) over [a, b] (g' = Phi + x phi, phi' = -x phi)."""
    a, b = (np.asarray(a, np.float64), np.asarray(b, np.float64))
    fl, fh = phi_pdf_interval(a, b, C)
    ql, qh = _isq(a, b)
    return _imul(fl, fh, _dn(2.0 - qh), _up(2.0 - ql))

def sigmoid_pt(x, C):
    """(lo, hi) of sigma(x) = 1 / (1 + e^-x) at float points (exp by the composer's range-reduced Taylor engine)."""
    x = np.asarray(x, np.float64)
    el, eh = CP._exp_bounds(-x, C)
    return (np.maximum(0.0, _dn(1.0 / _up(1.0 + eh))), np.minimum(1.0, _up(1.0 / _dn(1.0 + el))))

def silu_pt(x, C):
    x = np.asarray(x, np.float64)
    sl, sh = sigmoid_pt(x, C)
    pos = x >= 0
    return (np.where(pos, _dn(x * sl), _dn(x * sh)), np.where(pos, _up(x * sh), _up(x * sl)))

def silu_interval(a, b, C):
    """SiLU on [a, b] elementwise (unimodal, `silu_enclosure`'s theorem): the maximum at an endpoint, the minimum at b
    left of the bracket, at a right of it, else the kernel's floor of the global minimum."""
    a, b = (np.asarray(a, np.float64), np.asarray(b, np.float64))
    ga, gb = (silu_pt(a, C), silu_pt(b, C))
    if 'silu-min' in _DROP:
        lo = np.minimum(ga[0], gb[0])
    else:
        lo = np.where(b <= C['SM_LO'], gb[0], np.where(a >= C['SM_HI'], ga[0], C['SMIN_LO']))
    return (lo, np.maximum(ga[1], gb[1]))

def silu_derivative(a, b, C):
    """s' = sigma (1 + x (1 - sigma)) over [a, b] (sigma increasing; interval products outward)."""
    a, b = (np.asarray(a, np.float64), np.asarray(b, np.float64))
    Sl, Sh = (sigmoid_pt(a, C)[0], sigmoid_pt(b, C)[1])
    tl, th = _imul(a, b, _dn(1.0 - Sh), _up(1.0 - Sl))
    return _imul(Sl, Sh, _dn(1.0 + tl), _up(1.0 + th))

def silu_second(a, b, C):
    """s'' = sigma (1 - sigma) (2 + x (1 - 2 sigma)) over [a, b]."""
    a, b = (np.asarray(a, np.float64), np.asarray(b, np.float64))
    Sl, Sh = (sigmoid_pt(a, C)[0], sigmoid_pt(b, C)[1])
    ssl, ssh = (np.maximum(0.0, _dn(Sl * _dn(1.0 - Sh))), _up(Sh * _up(1.0 - Sl)))
    tl, th = _imul(a, b, _dn(1.0 - 2.0 * Sh), _up(1.0 - 2.0 * Sl))
    return _imul(ssl, ssh, _dn(2.0 + tl), _up(2.0 + th))
SILU_ARG_FLOOR = -700.0

def silu_rel(nc: NB.NativeClass) -> Fraction:
    """rho_silu: |s_nat / s - 1| <= rho_silu for the recon's x / fl(1 + exp_nat(-x)) (or x * fl(1 / fl(1 + .))):
    exp_nat(-x) = e^-x (1 + theta') with |theta'| <= k (2^-51 + 2^-1074 / e^-x), so 1 + exp_nat = (1 + e^-x)(1 + theta),
    |theta| <= tau = k (2^-51 + 2^-1074); then one rounding of the sum and at most two of the quotient."""
    k = nc.exp.ulps
    tau = k * (NB.ULP_REL + NB.ETA)
    return NB._up_bits((1 + NB.U) ** 2 / ((1 - NB.U) * (1 - tau)) - 1)

def silu_contact(A, nc, smag):
    """|s_nat - s| <= rho_silu |s| + eta/2 at |s| <= smag."""
    return A.add(A.mul(A.c(silu_rel(nc)), smag), A.c(NB.HALF_ETA))

def mul_contact(A, r):
    """One IEEE product: |fl(a b) - a b| <= u |a b| + eta/2, r >= |a b|."""
    return A.add(A.mul(A.c(NB.U), r), A.c(NB.HALF_ETA))

def rope_contact(A, s):
    """y = fl(fl(x c) + fl(x' s)): a 2-leaf dot product, gamma_2 s + 2 eta, s >= |x||c| + |x'||s|."""
    return NB.dot_contact(A, 2, s)

def score_constants_mul(DH: int, rs_lo: Fraction, rs_hi: Fraction) -> NB.ScoreConstants:
    """The scores' constants for s_nat = fl(a_nat * scale), scale = fl(1 / fl(sqrt d_h)) (A4, the NeoX and Llama
    recons): s_nat - a / sqrt(d_h) = (a_nat - a) kappa' (1 + d) / sqrt(d_h) + s (kappa' (1 + d) - 1) + e with kappa' =
    scale sqrt(d_h) enclosed from [rs_lo, rs_hi] >= 1/sqrt(d_h) -- `native_bounds.score_contact`'s form with kappa'."""
    sc = Fraction(1.0 / math.sqrt(DH))
    k_lo, k_hi = (sc * DH * rs_lo, sc * DH * rs_hi)
    return NB.ScoreConstants(DH, NB._up_bits(rs_hi * k_hi * (1 + NB.U)), NB._up_bits(max(k_hi * (1 + NB.U) - 1, 1 - k_lo * (1 - NB.U), Fraction(0))))
_BLOCK_KEYS = ('ln1g', 'ln1b', 'Wq', 'bq', 'Wkv', 'bkv', 'apW', 'apb', 'ln2g', 'ln2b', 'fcW', 'fcb', 'pjW', 'pjb')

def _npd(t):
    return t.detach().double().cpu().numpy()

def _rope_plan(n_heads: int, DH: int, rot: int):
    """The rotated coordinates of an n_heads x DH vector: (idx, partner, j, sign) -- coordinate idx = h DH + j, j < rot,
    reads itself times cos_t[j] and its half-swap partner h DH + (j +- rot/2) times sign sin_t[j], sign -1 for j < rot/2
    (HF's rotate_half: cat(-x2, x1)), +1 above."""
    half = rot // 2
    j = np.tile(np.arange(rot), n_heads)
    h = np.repeat(np.arange(n_heads), rot)
    idx = h * DH + j
    partner = h * DH + np.where(j < half, j + half, j - half)
    sign = np.where(j < half, -1.0, 1.0)
    return (idx.astype(np.int64), partner.astype(np.int64), j.astype(np.int64), sign)

class ArchProgram:
    """One declared decoder program of FM §10 (`arch` "neox" or "llama"), read from the weights once (float64, as
    stored). `blocks`: dicts with `_BLOCK_KEYS` in row-vector orientation (y = x W + b): ln1g, ln1b (zeros for RMSNorm),
    Wq [D, NH DH], bq, Wkv [D, 2 NKV DH] (K | V), bkv, apW [NH DH, D], apb, ln2g, ln2b, fcW [D, F] (SwiGLU: [D, 2F] gate
    | up), fcb, pjW [F, D], pjb; `lnf` (g, b); U [V, D]; `rope_cos`, `rope_sin` [n_max, rot] the declared tables (rot
    the rotated coordinates per head, the first `rot` of each head, pairs (j, j + rot/2)); `norm` "ln" | "rms"; `act`
    "erf" | "tanh" | "swiglu"; `parallel` the residual topology (FM.39 / FM.40)."""

    def __init__(self, arch, blocks, lnf, U, n_head, n_kv, d_head, eps, norm, act, parallel, rope_cos, rope_sin, rot, wte=None, name='declared', table_source='declared'):
        if arch not in ARCHS or norm not in NORMS or act not in ACTS:
            raise Refusal('outside-declared-domain', f'arch {arch!r}, norm {norm!r}, act {act!r}')
        if n_kv <= 0 or n_head % n_kv:
            raise Refusal('outside-declared-domain', f'GQA needs n_head % n_kv == 0 ({n_head}, {n_kv})')
        if rot % 2 or not 0 <= rot <= d_head:
            raise Refusal('outside-declared-domain', f'rotary dims {rot} must be even and <= d_head {d_head}')
        self.arch, self.name, self.norm, self.act, self.parallel = (arch, name, norm, act, bool(parallel))
        self.NH, self.NKV, self.DH, self.rot = (int(n_head), int(n_kv), int(d_head), int(rot))
        self.rep = self.NH // self.NKV
        self.nq, self.nkv = (self.NH * self.DH, self.NKV * self.DH)
        self.blocks = []
        for b in blocks:
            d = {}
            for k in _BLOCK_KEYS:
                v = b.get(k)
                d[k] = None if v is None else np.asarray(v, np.float64)
            D = d['Wq'].shape[0]
            for k, n in (('ln1b', D), ('bq', self.nq), ('bkv', 2 * self.nkv), ('apb', D), ('ln2b', D), ('fcb', d['fcW'].shape[1]), ('pjb', D)):
                if d[k] is None:
                    d[k] = np.zeros(n)
            if d['Wq'].shape[1] != self.nq or d['Wkv'].shape[1] != 2 * self.nkv or d['apW'].shape[0] != self.nq:
                raise Refusal('shape', 'Wq [D, NH DH], Wkv [D, 2 NKV DH], apW [NH DH, D]')
            if act == 'swiglu' and d['fcW'].shape[1] != 2 * d['pjW'].shape[0]:
                raise Refusal('shape', 'SwiGLU: fcW [D, 2F] (gate | up), pjW [F, D]')
            self.blocks.append(d)
        self.L = len(self.blocks)
        self.U = np.asarray(U, np.float64)
        self.V, self.D = self.U.shape
        self.F = self.blocks[0]['pjW'].shape[0] if self.blocks else 0
        self.lnfg = np.asarray(lnf[0], np.float64)
        self.lnfb = np.zeros(self.D) if lnf[1] is None else np.asarray(lnf[1], np.float64)
        self.eps_f = float(eps)
        self.eps = Fraction(self.eps_f)
        self.rope_cos = np.asarray(rope_cos, np.float64).reshape(-1, rot) if rot else np.zeros((0, 0))
        self.rope_sin = np.asarray(rope_sin, np.float64).reshape(-1, rot) if rot else np.zeros((0, 0))
        self.wte = None if wte is None else np.asarray(wte, np.float64)
        self.table_source = table_source
        self.causal, self.score_bias, self.readout_bias, self.cheb_cof = (True, None, None, None)
        self.gelu_form = 'arch'
        self.model = None
        self._f = None
        self.plan_q = _rope_plan(self.NH, self.DH, self.rot)
        self.plan_k = _rope_plan(self.NKV, self.DH, self.rot)

    @property
    def laws(self) -> str:
        if self.arch == 'neox':
            return f"FM.55-64 (GPT-NeoX: LayerNorm, partial RoPE, erf GELU, {('parallel' if self.parallel else 'serial')} residual, untied readout)"
        return 'FM.41-52 (Llama: RMSNorm, full RoPE, GQA, SwiGLU, serial residual)'

    def keys(self, q: int, n: int):
        return range(q + 1)

    def group(self, h: int) -> int:
        """FM.45: the KV group of query head h."""
        return h // self.rep

    def rope_at(self, t: int, plan):
        """(cv, sv) for the rotated coordinates of `plan` at position t: cos_t[j] and sign sin_t[j]."""
        if t >= self.rope_cos.shape[0]:
            raise Refusal('rope-table', f'position {t} beyond the declared table ({self.rope_cos.shape[0]} rows)')
        _, _, j, sign = plan
        return (self.rope_cos[t, j], sign * self.rope_sin[t, j])

    def floats(self):
        if self._f is None:
            out = []
            for b in self.blocks:
                out.append({'q': CP.Program._fread(b['ln1g'], b['ln1b'], b['Wq'], b['bq']), 'kv': CP.Program._fread(b['ln1g'], b['ln1b'], b['Wkv'], b['bkv']), 'attn': CP._FAff(b['apW'], np.abs(b['apW']), b['apb'], np.abs(b['apb'])), 'fc': CP.Program._fread(b['ln2g'], b['ln2b'], b['fcW'], b['fcb']), 'proj': CP._FAff(b['pjW'], np.abs(b['pjW']), b['pjb'], np.abs(b['pjb']))})
            self._f = {'blocks': out, 'lnf': CP.Program._fread(self.lnfg, self.lnfb, self.U.T, None)}
        return self._f

    def embed(self, ids):
        """FM.41 / FM.55: the exact gather E[i] (point forms, no rounding)."""
        if self.wte is None:
            raise Refusal('no-embedding', 'a declared program without an input embedding takes declared residuals')
        return [AF.Form(self.wte[i].copy(), np.zeros((0, self.D)), np.zeros(self.D), np.zeros(self.D)) for i in ids]

    @classmethod
    def from_neox(cls, model, n_max: int=256, name: str='neox'):
        """A GPTNeoXForCausalLM (FM §10.2's supported path): the fused interleaved QKV permuted to Q | K | V, the
        model's OWN rotary tables (`backends.neox._neox_rope_tables`, the recon's), the config's epsilon."""
        from ..backends.neox import _neox_rope_tables
        c = model.config
        if getattr(c, 'hidden_act', 'gelu') != 'gelu':
            raise Refusal('outside-fm-10.2-domain', f'hidden_act {c.hidden_act!r} (FM.62 is the erf GELU)')
        if getattr(c, 'rope_scaling', None):
            raise Refusal('outside-fm-10.2-domain', 'rope_scaling')
        if getattr(c, 'tie_word_embeddings', False):
            raise Refusal('outside-fm-10.2-domain', "tied embeddings (FM.64's untied path)")
        D, NH = (c.hidden_size, c.num_attention_heads)
        DH = D // NH
        rot = int(DH * c.rotary_pct)
        blocks = []
        for ly in model.gpt_neox.layers:
            W = _npd(ly.attention.query_key_value.weight).T.reshape(D, NH, 3, DH)
            bb = ly.attention.query_key_value.bias
            bq = None if bb is None else _npd(bb).reshape(NH, 3, DH)
            ab = ly.attention.dense.bias
            blocks.append({'ln1g': _npd(ly.input_layernorm.weight), 'ln1b': _npd(ly.input_layernorm.bias), 'Wq': W[:, :, 0].reshape(D, NH * DH).copy(), 'Wkv': np.concatenate([W[:, :, 1].reshape(D, NH * DH), W[:, :, 2].reshape(D, NH * DH)], 1), 'bq': None if bq is None else bq[:, 0].reshape(-1).copy(), 'bkv': None if bq is None else np.concatenate([bq[:, 1].reshape(-1), bq[:, 2].reshape(-1)]), 'apW': _npd(ly.attention.dense.weight).T.copy(), 'apb': None if ab is None else _npd(ab), 'ln2g': _npd(ly.post_attention_layernorm.weight), 'ln2b': _npd(ly.post_attention_layernorm.bias), 'fcW': _npd(ly.mlp.dense_h_to_4h.weight).T.copy(), 'fcb': _npd(ly.mlp.dense_h_to_4h.bias), 'pjW': _npd(ly.mlp.dense_4h_to_h.weight).T.copy(), 'pjb': _npd(ly.mlp.dense_4h_to_h.bias)})
        cos, sin, rot_ = _neox_rope_tables(model, n_max)
        ne = model.gpt_neox
        P = cls('neox', blocks, (_npd(ne.final_layer_norm.weight), _npd(ne.final_layer_norm.bias)), _npd(model.embed_out.weight), NH, NH, DH, float(getattr(c, 'layer_norm_eps', 1e-05)), 'ln', 'erf', bool(getattr(c, 'use_parallel_residual', True)), cos, sin, rot_, wte=_npd(ne.embed_in.weight), name=name, table_source="the model's own rotary tables (backends.neox._neox_rope_tables)")
        P.model = model
        return P

    @classmethod
    def from_llama(cls, model, n_max: int=256, tables: str='recon', name: str='llama'):
        """A Llama/Qwen2/Mistral-shaped causal LM (FM §10.1's supported path). `tables` "recon": the reference recon's
        float64 `backends.llama._cos_sin`; "module": the torch module's own rotary tables (float32-computed)."""
        from ..backends.llama import _cfg_from, _cos_sin
        c = model.config
        if getattr(c, 'hidden_act', 'silu') != 'silu':
            raise Refusal('outside-fm-10.1-domain', f'hidden_act {c.hidden_act!r} (FM.51 is SwiGLU)')
        rs = getattr(c, 'rope_scaling', None)
        if rs and rs.get('rope_type', rs.get('type')) not in (None, 'default'):
            raise Refusal('outside-fm-10.1-domain', f'rope_scaling {rs!r}')
        if getattr(c, 'mlp_bias', False):
            raise Refusal('outside-fm-10.1-domain', 'mlp_bias (FM.49-51 are bias-free)')
        cfg = _cfg_from(c)
        D, NH, NKV, DH = (cfg['H'], cfg['NH'], cfg['NKV'], cfg['HD'])
        tbl = dict(model.named_parameters())
        g = lambda k: _npd(tbl[k]) if k in tbl else None
        blocks = []
        for i in range(cfg['L']):
            p = f'model.layers.{i}.'
            bq, bk, bv = (g(p + 'self_attn.q_proj.bias'), g(p + 'self_attn.k_proj.bias'), g(p + 'self_attn.v_proj.bias'))
            blocks.append({'ln1g': g(p + 'input_layernorm.weight'), 'ln1b': None, 'Wq': g(p + 'self_attn.q_proj.weight').T.copy(), 'Wkv': np.concatenate([g(p + 'self_attn.k_proj.weight').T, g(p + 'self_attn.v_proj.weight').T], 1), 'bq': bq, 'bkv': None if bk is None else np.concatenate([bk, bv]), 'apW': g(p + 'self_attn.o_proj.weight').T.copy(), 'apb': g(p + 'self_attn.o_proj.bias'), 'ln2g': g(p + 'post_attention_layernorm.weight'), 'ln2b': None, 'fcW': np.concatenate([g(p + 'mlp.gate_proj.weight').T, g(p + 'mlp.up_proj.weight').T], 1), 'fcb': None, 'pjW': g(p + 'mlp.down_proj.weight').T.copy(), 'pjb': None})
        emb = g('model.embed_tokens.weight')
        U = emb if cfg['tie'] else g('lm_head.weight')
        if tables == 'recon':
            cos, sin = _cos_sin(n_max, DH, cfg['theta'])
            src = "the reference recon's float64 table (backends.llama._cos_sin)"
        elif tables == 'module':
            torch = _wb_import_optional('torch', extra='torch')
            with torch.no_grad():
                cs = model.model.rotary_emb(torch.zeros(1, n_max, D, dtype=torch.float64), torch.arange(n_max).unsqueeze(0))
            cos, sin = (_npd(t).reshape(n_max, -1) for t in cs)
            src = "the torch module's own rotary table (float32-computed, cast)"
        else:
            raise Refusal('rope-table', f'tables {tables!r}; known: recon, module')
        P = cls('llama', blocks, (g('model.norm.weight'), None), U, NH, NKV, DH, cfg['eps'], 'rms', 'swiglu', False, cos, sin, DH, wte=emb, name=name, table_source=src)
        P.model = model
        return P

class _View:
    """The program as the base backends' constructors read it: every attribute forwarded, `gelu_form` neutral (the
    GPT-2 GELU branches are the architecture's `act`, not the base's)."""

    def __init__(self, P):
        self._P = P
        self.gelu_form = 'arch'

    def __getattr__(self, k):
        return getattr(self._P, k)

def rope_form(f: AF.Form, cv, sv, idx, partner, native_A=None, inplace: bool=False):
    """y_i = x_i cv_i + x_partner(i) sv_i on the coordinates idx (others unchanged): the symbols rotate exactly (each
    computed coefficient's rounding, gamma_2 (|G_i||cv| + |G_p||sv|) summed over symbols + k eta, into e), the error term
    wraps as |cv_i| e_i + |sv_i| e_partner(i); `native_A`: the recon's rotation contact added (`rope_contact`).
    `inplace`: f's coefficient matrix is overwritten (a fresh read's own, held by no other form)."""
    c, G, e = (f.c, f.G, f.e)
    k = f.k
    acv, asv = (np.abs(cv), np.abs(sv))
    g2 = NB.float_up(NB.gamma(2))
    cn = c.copy()
    cn[idx] = c[idx] * cv + c[partner] * sv
    ac, ap = (np.abs(c[idx]), np.abs(c[partner]))
    err = _up(_up(g2 * _up(_up(ac * acv) + _up(ap * asv))) + _ETA)
    if k:
        cs = f.colsum()
        new = G[:, idx] * cv + G[:, partner] * sv
        Gn = G if inplace else G.copy()
        Gn[:, idx] = new
        del new
        err = _up(err + _up(_up(g2 * _up(_up(cs[idx] * acv) + _up(cs[partner] * asv))) + _up(k * _ETA)))
        csn = cs.copy()
        csn[idx] = AF._colsum(Gn[:, idx])
    else:
        Gn, csn = (G, np.zeros(f.n))
    en = e.copy()
    wrap = _up(e[idx] * acv) if 'rope-error-partner' in _DROP else _up(_up(e[idx] * acv) + _up(e[partner] * asv))
    en[idx] = _up(wrap + err)
    if native_A is not None:
        m = f.mag()
        en[idx] = _up(en[idx] + rope_contact(native_A, _up(_up(m[idx] * acv) + _up(m[partner] * asv))))
    return AF.Form(cn, Gn, en, csn)

def rope_box(lo, hi, cv, sv, idx, partner, native_A=None):
    """The rotation of a float box [lo, hi] (last axis the vector): exact interval arithmetic of a linear combination
    of independent coordinates, outward; `native_A`: the rotation contact."""
    lo, hi = (lo.copy(), hi.copy())
    al, ah = _imul_pt(lo[..., idx], hi[..., idx], cv)
    bl, bh = _imul_pt(lo[..., partner], hi[..., partner], sv)
    nl, nh = (_dn(al + bl), _up(ah + bh))
    if native_A is not None:
        m = CP._fmag(lo, hi)
        con = rope_contact(native_A, _up(_up(m[..., idx] * np.abs(cv)) + _up(m[..., partner] * np.abs(sv))))
        nl, nh = (_dn(nl - con), _up(nh + con))
    lo[..., idx], hi[..., idx] = (nl, nh)
    return (lo, hi)

def project_merge_lean(X, keep, A, info=None, consume=False):
    """`affine.project_merge` with P = A^T (a forwarding name: the kernel's merge builds its per-coordinate block
    position by position, so it forms no N x N temporary for any P)."""
    return AF.project_merge(X, keep, A, None, info, consume)

class _FloatArch(CP._Float):
    """float64 intervals over a batch (the box) for an `ArchProgram`; recon64 native class only."""

    def __init__(self, P: ArchProgram, native, led, n_seq: int, B: int):
        if native is not None and native.js32:
            raise Refusal('native-dialect', 'the architecture programs carry the recon64 native class')
        super().__init__(_View(P), native, led, n_seq, B)
        self.P = P
        self.XC = arch_constants(led)
        self._kvb = None
        if native is not None:
            self.sc = score_constants_mul(P.DH, Fraction(self.rs[0]), Fraction(self.rs[1]))
            self.gc = _gelu_consts(P, self.XC, led)

    def embed(self, x):
        """FM.41 / FM.55: the input box is the declared residual (an exact gather has no contact)."""
        self._finite(*x)
        return x

    def _centre(self, x):
        if self.P.norm == 'ln':
            return super()._centre(x)
        lo, hi = x
        D = lo.shape[-1]
        s_lo, s_hi = _isq(lo, hi)
        wlo = _dn(_dn(_nsum(s_lo, False) / D) + self.P.eps_f)
        whi = _up(_up(_nsum(s_hi, True) / D) + self.P.eps_f)
        self._finite(lo, hi)
        if self.nc is not None:
            self._flag(~(wlo > self.floor), 'native-radicand-floor')
        self._flag(~(wlo > 0), 'nonpositive-radicand')
        wlo = np.where(wlo > 0, wlo, 1.0)
        return (lo, hi, _dn(1.0 / _up(np.sqrt(whi))), _up(1.0 / _dn(np.sqrt(wlo))))

    def kv_read(self, X, R):
        P = self.P
        idx, par = (P.plan_k[0], P.plan_k[1])
        out = []
        for t, x in enumerate(X):
            lo, hi = self.ln_read(x, R)
            if P.rot:
                cv, sv = P.rope_at(t, P.plan_k)
                lo, hi = rope_box(lo, hi, cv, sv, idx, par, self.A if self.nc is not None else None)
            out.append((lo, hi))
        self._kvb = out
        return [None] * len(X)

    def q_read(self, x, q, R):
        P = self.P
        lo, hi = self.ln_read(x, R)
        if P.rot:
            cv, sv = P.rope_at(q, P.plan_q)
            lo, hi = rope_box(lo, hi, cv, sv, P.plan_q[0], P.plan_q[1], self.A if self.nc is not None else None)
        return (lo, hi)

    def release(self, qkv):
        self._kvb = None

    def _heads(self, qkv, q, hd, part):
        P, DH = (self.P, self.P.DH)
        if part == 'Q':
            return (qkv[q][0][:, hd * DH:(hd + 1) * DH], qkv[q][1][:, hd * DH:(hd + 1) * DH])
        off = (0 if part == 'K' else P.nkv) + P.group(hd) * DH
        keys = P.keys(q, len(qkv))
        return (np.stack([self._kvb[s][0][:, off:off + DH] for s in keys], axis=1), np.stack([self._kvb[s][1][:, off:off + DH] for s in keys], axis=1))

    def act(self, x):
        P, C = (self.P, self.XC)
        if P.act == 'tanh':
            return self.gelu(x)
        if P.act == 'erf':
            lo, hi = gelu_erf_interval(x[0], x[1], C)
            if self.nc is not None:
                con = NB.gelu_contact(self.A, self.gc, self.nc, CP._fmag(*x))
                lo, hi = (_dn(lo - con), _up(hi + con))
            return (lo, hi)
        F = x[0].shape[-1] // 2
        gl, gh, ul, uh = (x[0][:, :F], x[1][:, :F], x[0][:, F:], x[1][:, F:])
        sl, sh = silu_interval(gl, gh, C)
        if self.nc is not None:
            self._flag(~np.all(gl >= SILU_ARG_FLOOR, axis=1), 'native-overflow-possible')
            con = silu_contact(self.A, self.nc, CP._fmag(sl, sh))
            sl, sh = (_dn(sl - con), _up(sh + con))
        lo, hi = _imul(sl, sh, ul, uh)
        if self.nc is not None:
            con = mul_contact(self.A, CP._fmag(lo, hi))
            lo, hi = (_dn(lo - con), _up(hi + con))
        self._finite(lo, hi)
        return (lo, hi)

def _gelu_consts(P, XC, led):
    if P.act == 'erf':
        return NB.gelu_erf_constants(XC['s12_q'], XC['tsp_hi_q'])
    if P.act == 'tanh':
        c = led.take(constant_enclosure('sqrt(2/pi)'))
        return NB.gelu_constants('tanh', c.emitted['lo'], c.emitted['hi'])
    return None

class _ZonoArch(AF._Zono):
    """Affine forms, one input, for an `ArchProgram`; recon64 native class only."""

    def __init__(self, P: ArchProgram, native, led, n_seq: int, K: int=4096, promote: str='half', trace=None, observe=None, jac=None, crit=None, weight: str='auto', second_order: bool=False, promote_top: int=0, ops_from=None):
        if native is not None and native.js32:
            raise Refusal('native-dialect', 'the architecture programs carry the recon64 native class')
        super().__init__(_View(P), native, led, n_seq, K, promote, trace, observe, jac, crit, weight, second_order, promote_top, ops_from)
        self.P = P
        self.XC = arch_constants(led)
        if native is not None:
            self.sc = score_constants_mul(P.DH, Fraction(self.rs[0]), Fraction(self.rs[1]))
            self.gc = _gelu_consts(P, self.XC, led)

    def embed(self, x):
        """FM.41 / FM.55: the declared input forms (the exact gather has no contact)."""
        x = self.take(x)
        return self._cap(x) if self.nc is not None else x

    def _ln(self, x):
        return super()._ln(x) if self.P.norm == 'ln' else self._rms(x)

    def _rms(self, x):
        """RMSNorm h = rho(x) x (FM.42; J = rho I - rho^3 x x^T / D, FM.23 with P_f = I): `affine._Zono._ln`'s
        mean-value transformer with NO centring -- z = x, the form itself -- and no native centring contact (the
        recon's `rms_forward` subtracts no mean). The arithmetic below is `_ln`'s after its centring, unchanged."""
        D, k = (x.n, x.k)
        z0, Gz, ez = (x.c, x.G, x.e)
        csz = x.colsum() if k else np.zeros(D)
        R = _up(csz + ez)
        az = np.abs(z0)
        zl, zh = (_dn(z0 - R), _up(z0 + R))
        sl, sh = _isq(zl, zh)
        eps = self.P.eps_f
        vlo = _dn(_dn(_nsum(sl, False) / D) + eps)
        vhi = _up(_up(_nsum(sh, True) / D) + eps)
        s0l, s0h = _isq(z0, z0)
        RR = AF._dot(R, R)
        if k:
            t = Gz @ z0
            g2, _, _, ne = CP._g(D)
            errt = _up(_up(g2 * AF._dot(csz, az)) + _up(k * ne))
        if self.second_order:
            T = _up((_up(AF._vsum(np.abs(t)) + errt) if k else 0.0) + AF._dot(az, ez))
            S0l, S0h = (_nsum(s0l, False), _nsum(s0h, True))
            vlo = max(vlo, _dn(_dn(max(0.0, _dn(S0l - _up(2.0 * T))) / D) + eps))
            vhi = min(vhi, _up(_up(_up(_up(S0h + _up(2.0 * T)) + RR) / D) + eps))
        if self.nc is not None and (not vlo > self.floor):
            raise Refusal('native-radicand-floor', 'mean square + eps below 2^-900')
        if not vlo > 0:
            raise Refusal('nonpositive-radicand', 'the mean-square interval reaches -eps')
        rlo, rhi = (_dn(1.0 / _up(np.sqrt(vhi))), _up(1.0 / _dn(np.sqrt(vlo))))
        v0l = _dn(_dn(_nsum(s0l, False) / D) + eps)
        v0h = _up(_up(_nsum(s0h, True) / D) + eps)
        r0l, r0h = (_dn(1.0 / _up(np.sqrt(v0h))), _up(1.0 / _dn(np.sqrt(v0l))))
        rt = 0.5 * (r0l + r0h)
        hl, hh = _imul(r0l, r0h, z0, z0)
        ch, erh = CP._mr(hl, hh)
        at = rt * rt * rt / D
        a_lo = _dn(_dn(_dn(rlo * rlo) * rlo) / D)
        a_hi = _up(_up(_up(rhi * rhi) * rhi) / D)
        drho = max(_up(rhi - rt), _up(rt - rlo))
        da = max(_up(a_hi - at), _up(at - a_lo))
        M = _up(az + R)
        MR, zR = (AF._dot(M, R), AF._dot(az, R))
        if self.second_order:
            MR, zR = (min(MR, _up(T + RR)), min(zR, T))
        E = drho * R
        if 'ln-rank-one' not in AF._DROP:
            E = _up(_up(E) + _up(_up(da * _up(M * MR)) + _up(at * _up(_up(R * _up(zR + RR)) + _up(az * RR)))))
        E = E if AF._REMAINDER else 0.0
        e = _up(_up(_up(rt * ez) + _up(at * _up(az * AF._dot(az, ez)))) + _up(E + erh))
        if k:
            ft = at * t
            Gh = rt * Gz - ft[:, None] * z0[None, :]
            csh = AF._colsum(Gh)
            sft = AF._vsum(np.abs(ft))
            cs1, cs2 = (AF._scaled_cs(csz, rt, k), AF._scaled_cs(sft, az, k))
            fe = _up(_up(AF._rnd_cs(cs1, k) + AF._rnd_cs(cs2, k)) + _up(AF._rnd_cs(csh, k) + _up(_up(_up(AF._ER * sft) + k * _ETA) * az)))
            e = _up(_up(e + fe) + _up(_up(at * errt) * az))
        else:
            Gh, csh = (Gz, csz)
        il, ih = _imul(rlo, rhi, zl, zh)
        h = AF.Form(ch, Gh, e, csh)
        return (AF.hull_choice(h, il, ih) if AF._REMAINDER else h, _up(az + R), rhi)

    def ln_read(self, x, R, op: str='c_fc read'):
        """FM.2-4 / FM.43-44 / FM.56: the norm then the read y = (h * g) W + K (`affine._Zono.ln_read`, recon64)."""
        h, Z, rhi = self._ln(x)
        y = AF.add_const(AF.lin(AF.scale_vec(self._pr(h), R.g), R.W, R.absW), R.Klo, R.Khi)
        if self.nc is not None:
            A, D = (self.A, x.n)
            H, Hh = NB.ln_row(A, self.ln, Z, rhi, R.gabs, R.babs)
            con = A.add(CP._uplin(NB.read_weight(A, D + 1, H, Hh), R.absW), NB.read_tail(A, D + 1, R.cabs, D))
            y = self._cap(self._widen(y, con))
        return self._see(op, y)

    def kv_read(self, X, R):
        """Every position's K | V read (FM.44 / FM.56), K rotated at its position (FM.46 / FM.58), stacked per KV
        group and shared by the group's query heads (FM.45); the queries are read at their own position (`q_read`).
        promote="ops" in this block (its reads promote inside, so the forms' symbol counts differ): padded stacks."""
        P, n, nkv, DH = (self.P, len(X), self.P.nkv, self.P.DH)
        idx, par = (P.plan_k[0], P.plan_k[1])
        nat = self.A if self.nc is not None else None

        def read(t, x):
            y = self.ln_read(x, R, 'kv read')
            if P.rot:
                y = rope_form(y, *P.rope_at(t, P.plan_k), idx, par, nat, inplace=True)
            return y
        CK, EK, SK = (np.empty((n, nkv)), np.empty((n, nkv)), np.empty((n, nkv)))
        CV, EV, SV = (np.empty((n, nkv)), np.empty((n, nkv)), np.empty((n, nkv)))
        if self._ops():
            ys = [read(t, x) for t, x in enumerate(X)]
            k0 = max((y.k for y in ys))
        else:
            ys = None
            k0 = max([self.k] + [x.k for x in X if isinstance(x, AF.Form)])
        GK, GV = (np.zeros((k0, n, nkv)), np.zeros((k0, n, nkv)))
        for t in range(n):
            y = ys[t] if ys is not None else read(t, X[t])
            if y.k > k0:
                raise RuntimeError('kv_read: a read registered symbols')
            cs = y.colsum()
            GK[:y.k, t], GV[:y.k, t] = (y.G[:, :nkv], y.G[:, nkv:])
            CK[t], EK[t], SK[t] = (y.c[:nkv], y.e[:nkv], cs[:nkv])
            CV[t], EV[t], SV[t] = (y.c[nkv:], y.e[nkv:], cs[nkv:])
            if ys is not None:
                ys[t] = None
            del y
        RK, RV = (_up(SK + EK), _up(SV + EV))
        qkv = [None] * n
        groups = {}
        for g in range(P.NKV):
            b = slice(g * DH, (g + 1) * DH)
            groups[g] = (CK[:, b], GK[:, :, b], EK[:, b], RK[:, b], SK[:, b], CV[:, b], GV[:, :, b], EV[:, b], RV[:, b], SV[:, b])
        for h in range(P.NH):
            self._kv[id(qkv), h] = groups[P.group(h)]
        return qkv

    def q_read(self, x, q, R):
        """The query read at position q, rotated there (FM.46 / FM.58)."""
        P = self.P
        y = self.ln_read(x, R, 'q read')
        if P.rot:
            y = rope_form(y, *P.rope_at(q, P.plan_q), P.plan_q[0], P.plan_q[1], self.A if self.nc is not None else None, inplace=True)
        return y

    def release(self, qkv):
        self._kv = {}

    def _weights(self, L, X):
        """The reduction weights: the decision's stream-Jacobian column norms when given (`jac`), else the next
        block's read sensitivity rho_t |g_i| sum_j |W_ij| over its Q, K | V and MLP reads (a tightness choice only)."""
        if self.jac is not None and L in self.jac and (self.weight != 'ln'):
            return super()._weights(L, X)
        nxt = self.f['blocks'][L + 1]
        s = nxt['q'].gabs * nxt['q'].absW.sum(axis=1) + nxt['kv'].gabs * nxt['kv'].absW.sum(axis=1) + nxt['fc'].gabs * nxt['fc'].absW.sum(axis=1)
        out = []
        for f in X:
            z = f.c - f.c.mean() if self.P.norm == 'ln' else f.c
            out.append(s / math.sqrt(float(np.dot(z, z)) / f.n + self.P.eps_f))
        return out

    def act(self, x):
        if self.P.act == 'tanh':
            return self.gelu(x)
        if self.P.act == 'erf':
            return self._gelu_erf(x)
        return self._swiglu(x)

    def _elementwise(self, x, pt, dv, sec, iv):
        """The mean-value transformer of an elementwise C^2 function (value `pt` at the center, `dv` its derivative
        over the hull), with `second_order` the Taylor-2 transformer (`sec` its second derivative over the hull) taken
        per coordinate where narrower, and the box interval `iv` where much narrower (`affine.hull_choice`)."""
        lo, hi = x.hull()
        C = self.XC
        vl, vh = pt(x.c, C)
        y = AF.mean_value(x, vl, vh, *dv(lo, hi, C))
        if self.second_order:
            y = AF.pick(y, AF.taylor2(x, vl, vh, *dv(x.c, x.c, C), *sec(lo, hi, C)))
        return AF.hull_choice(y, *iv(lo, hi, C)) if AF._REMAINDER else y

    def _gelu_erf(self, x):
        y = self._elementwise(x, gelu_erf_pt, gelu_erf_derivative, gelu_erf_second, gelu_erf_interval)
        if self.nc is not None:
            y = self._cap(self._widen(y, NB.gelu_contact(self.A, self.gc, self.nc, x.mag())))
        return self._see('gelu', self._pr(y))

    def _swiglu(self, x):
        """FM.51: a = SiLU(g) * u on the fused gate | up read; the SiLU transformer, then `affine.mul`."""
        F = x.n // 2
        g, u = (x.slice(slice(0, F)), x.slice(slice(F, 2 * F)))
        s = self._elementwise(g, silu_pt, silu_derivative, silu_second, silu_interval)
        if self.nc is not None:
            glo = g.hull()[0]
            if not np.all(glo >= SILU_ARG_FLOOR):
                raise Refusal('native-overflow-possible', 'a SiLU argument reaches -700 (exp(-x) overflows)')
            sl, sh = s.hull()
            s = self._cap(self._widen(s, silu_contact(self.A, self.nc, CP._fmag(sl, sh))))
        s = self._see('silu', self._pr(s))
        a = AF.mul(s, u)
        if self.nc is not None:
            a = self._cap(self._widen(a, mul_contact(self.A, a.mag())))
        return self._see('swiglu', self._pr(a))

def forward_arch(be, P: ArchProgram, X0, read_pos, start: int=0):
    """X0: the inputs of positions 0..n-1 entering block `start` (the exact gather at start 0, a declared residual at a
    mid-depth entry). Per block: every position's K | V read (rotated, grouped), then per query its own read, the
    heads, the attention write and the MLP -- on the block input X^l (parallel, FM.40/FM.63: fl(fl(x + a) + m)) or on
    the attention residual (serial, FM.39) -- and the block end (`end_block`: the affine backend's symbol management).
    The last block runs at read_pos only; read_pos None reads every position. Returns the residual entering the final
    norm at read_pos, or the list."""
    X = [be.embed(x) for x in X0] if start == 0 else [be.take(x) for x in X0]
    n = len(X)
    mid, end = (getattr(be, 'mid', None), getattr(be, 'end_block', None))
    for L in range(start, P.L):
        blk = be.block(L)
        last = L == P.L - 1
        qkv = be.kv_read(X, blk['kv'])
        rows = [read_pos] if last and read_pos is not None else list(range(n))
        out = {}
        for q in rows:
            qkv[q] = be.q_read(X[q], q, blk['q'])
            z = be.concat([be.blend(be.pattern(qkv, q, hd), qkv, q, hd) for hd in range(P.NH)])
            qkv[q] = None
            a = be.affine(z, blk['attn'])
            if P.parallel:
                m = be.affine(be.act(be.ln_read(X[q], blk['fc'])), blk['proj'])
                out[q] = be.add(be.add(X[q], a), m)
            else:
                xa = be.add(X[q], a)
                if mid is not None:
                    xa = mid(xa, q)
                out[q] = be.add(xa, be.affine(be.act(be.ln_read(xa, blk['fc'])), blk['proj']))
            X[q] = None
        be.release(qkv)
        del qkv
        if last and read_pos is not None:
            return out[read_pos]
        X = [out.pop(q) for q in range(n)]
        if end is not None and (not last):
            X = end(L, X)
    return X if read_pos is None else X[read_pos]

def _theorem(P, native, backend):
    sem = 'F_R, the real program' if native is None else 'every member of the native class N (recon64)'
    return f'RC-G-INTERVAL: {P.laws} composed ({backend} backend), {sem}, FM.19 pair margins with the final norm factored'

def enclose_arch_float(P: ArchProgram, X0, read_pos: int, native=None, n_seq=None, top=None, ledger=None, start: int=0):
    """The box backend on a batch of input boxes (X0: a list over positions of (lo [B, D], hi [B, D])). Returns (top
    [B], margin lo [B, V], margin hi [B, V], bad [B], ledger, reasons [B]) as `composer.enclose_float`."""
    led = ledger if ledger is not None else CP.Ledger()
    be = _FloatArch(P, native, led, n_seq or len(X0), X0[0][0].shape[0])
    with np.errstate(invalid='ignore', over='ignore'):
        tp, mlo, mhi = be.logits_read(forward_arch(be, P, X0, read_pos, start), top)
    be._finite(np.where(np.isinf(mlo) & (mlo > 0), 0.0, mlo), np.where(np.isinf(mhi) & (mhi < 0), 0.0, mhi))
    return (tp, mlo, mhi, be.bad, led, be.reasons())

def arch_box_verdict(P: ArchProgram, top, mlo, bad, led, native=None, notes='') -> Verdict:
    """The decision on every box of a batch: every pair margin's lower end > 0, no row refused, every component
    verdict holding."""
    least = np.where(np.isnan(mlo), -np.inf, mlo).min(axis=1)
    em = {'inputs': Fraction(len(least)), 'uncertified': Fraction(int(np.sum(bad | ~(least > 0)))), 'min_margin_lo': Fraction(float(least.min())) if np.isfinite(least.min()) else Fraction(-1), 'failed_component_verdicts': Fraction(len(led.failed))}
    if native is not None:
        em.update(native.premises())
        notes = (notes + '; ' if notes else '') + native.notes()
    kind = 'composed-enclosure' if native is None else 'native-class-enclosure'
    return decide(kind, _theorem(P, native, 'float'), em, [("every input's decision certified", 'uncertified', '==', 0), ('every component verdict holds', 'failed_component_verdicts', '==', 0)], notes)

def enclose_arch_affine(P: ArchProgram, X0, read_pos, native=None, start: int=0, top=None, K: int=4096, promote: str='half', trace=None, ledger=None, jac=None, crit=None, weight: str='auto', second_order: bool=False, promote_top: int=0, ops_from=None, also_tops=()):
    """The affine-form backend on one input (X0: a list over positions of `Form`s or float boxes) with
    `affine.enclose_affine`'s options; returns its dict (margin_lo, margin_hi with the top column +inf / -inf, top,
    ledger, symbols, margin_center, margin_radius). `also_tops`: further rows v whose pair margins (v, u) are read off
    the same final form (`also`: {v: (lo, hi)}; a declared pair predicate such as an IOI name pair). A Refusal
    propagates (one input: the refusal is its result)."""
    led = ledger if ledger is not None else CP.Ledger()
    be = _ZonoArch(P, native, led, len(X0), K, promote, trace, None, jac, crit, weight, second_order, promote_top, ops_from)
    with np.errstate(invalid='ignore', over='ignore'):
        x = forward_arch(be, P, X0, read_pos, start)
        if top is None:
            top = int(np.argmax(P.U @ _norm_np(P, x.c, P.lnfg, P.lnfb)))
        also = {int(v): be.logits_read(x, int(v)) for v in also_tops}
        mlo, mhi = be.logits_read(x, int(top))
    return {'top': int(top), 'margin_lo': mlo, 'margin_hi': mhi, 'ledger': led, 'symbols': be.k, 'margin_center': be.margin_center, 'margin_radius': be.margin_radius, 'also': also}

def arch_pair_verdict(P: ArchProgram, res: dict, v: int, u: int, native=None, K: int=4096, promote: str='half') -> Verdict:
    """A declared pair predicate on the same enclosure: logit_v - logit_u > 0 at the read position (FM.19's pair
    margin as a form, the symbols cancelling), every component verdict holding."""
    lo, hi = res['also'][v] if v != res['top'] else (res['margin_lo'], res['margin_hi'])
    em = {'pair_margin_lo': Fraction(float(lo[u])) if np.isfinite(lo[u]) else Fraction(-1), 'pair_margin_hi': Fraction(float(hi[u])) if np.isfinite(hi[u]) else Fraction(0), 'failed_component_verdicts': Fraction(len(res['ledger'].failed)), 'premise_blas_tree': Fraction(1)}
    if native is not None:
        em.update(native.premises())
    return decide(AF._kind(native), f'RC-law/L-affine-form: {P.laws}, the pair margin ({v}, {u}) as a form', em, [('the declared pair margin positive', 'pair_margin_lo', '>', 0), ('every component verdict holds', 'failed_component_verdicts', '==', 0)], AF._notes(native, K, promote))

def arch_affine_verdict(P: ArchProgram, res: dict, native=None, K: int=4096, promote: str='half', notes: str='') -> Verdict:
    """The decision on one input set: every pair margin's lower end > 0 against every other token, every margin
    finite, every component verdict holding; the (Z0) premise emitted and named."""
    riv = np.ones(res['margin_lo'].shape[0], bool)
    riv[res['top']] = False
    m = res['margin_lo'][riv]
    least = float(np.min(np.where(np.isfinite(m), m, -np.inf)))
    em = {'min_margin_lo': Fraction(least) if np.isfinite(least) else Fraction(-1), 'nonfinite_margins': Fraction(int(np.sum(~np.isfinite(m)))), 'failed_component_verdicts': Fraction(len(res['ledger'].failed)), 'premise_blas_tree': Fraction(1), 'symbols_kept_max': Fraction(K)}
    if native is not None:
        em.update(native.premises())
    return decide(AF._kind(native), f'RC-law/L-affine-form: {P.laws} composed over affine forms, FM.19 pair margins as forms', em, [('every pair margin positive', 'min_margin_lo', '>', 0), ('every margin finite', 'nonfinite_margins', '==', 0), ('every component verdict holds', 'failed_component_verdicts', '==', 0)], (notes + '; ' if notes else '') + AF._notes(native, K, promote))

def _norm_np(P, x, g, b):
    if P.norm == 'ln':
        z = x - x.mean(-1, keepdims=True)
        return z / np.sqrt((z * z).mean(-1, keepdims=True) + P.eps_f) * g + b
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + P.eps_f) * g

def mirror_norm(P: ArchProgram, x, g, b, hold_scale: bool=False):
    """The declared norm in torch float64: LayerNorm, or RMSNorm with no bias; `hold_scale` holds the RMS scale
    constant under differentiation (the streaming gate's adversary)."""
    torch = _wb_import_optional('torch', extra='torch')
    if P.norm == 'ln':
        xc = x - x.mean(-1, keepdim=True)
        return xc / torch.sqrt((xc ** 2).mean(-1, keepdim=True) + P.eps_f) * g + b
    r = torch.sqrt((x * x).mean(-1, keepdim=True) + P.eps_f)
    return x / (r.detach() if hold_scale else r) * g

def mirror_block(P: ArchProgram, w, n: int, norm=None):
    """One block of the declared program's FM equations as a torch float64 function X [n, D] -> X' [n, D] (`w`: the
    block's arrays as tensors; `norm` in place of `mirror_norm`): the body `arch_mirror` composes, and one block
    resident for a streamed program (`streaming.block_mirror`)."""
    torch = _wb_import_optional('torch', extra='torch')
    T = lambda a: torch.as_tensor(np.asarray(a, np.float64))
    cos, sin = (T(P.rope_cos), T(P.rope_sin))
    NH, NKV, DH, nq, nkv, rot, rep = (P.NH, P.NKV, P.DH, P.nq, P.nkv, P.rot, P.rep)
    norm = norm or (lambda x, g, b: mirror_norm(P, x, g, b))
    mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)

    def rope(t):
        if not rot:
            return t
        half = rot // 2
        tr, tp = (t[..., :rot], t[..., rot:])
        rh = torch.cat([-tr[..., half:], tr[..., :half]], dim=-1)
        return torch.cat([tr * cos[:n, None, :] + rh * sin[:n, None, :], tp], dim=-1)

    def act(p):
        if P.act == 'erf':
            return 0.5 * p * (1.0 + torch.erf(p / math.sqrt(2.0)))
        if P.act == 'tanh':
            return 0.5 * p * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (p + 0.044715 * p ** 3)))
        F = p.shape[-1] // 2
        g = p[..., :F]
        return g / (1.0 + torch.exp(-g)) * p[..., F:]

    def fn(X):
        h = norm(X, w['ln1g'], w['ln1b'])
        Q = rope((h @ w['Wq'] + w['bq']).view(n, NH, DH))
        kv = h @ w['Wkv'] + w['bkv']
        K = rope(kv[:, :nkv].reshape(n, NKV, DH)).repeat_interleave(rep, dim=1)
        V = kv[:, nkv:].reshape(n, NKV, DH).repeat_interleave(rep, dim=1)
        s = torch.einsum('qhd,khd->hqk', Q, K) / math.sqrt(DH)
        s = s.masked_fill(mask.unsqueeze(0), float('-inf'))
        z = torch.einsum('hqk,khd->qhd', torch.softmax(s, dim=-1), V).reshape(n, nq)
        a = z @ w['apW'] + w['apb']
        if P.parallel:
            return X + a + act(norm(X, w['ln2g'], w['ln2b']) @ w['fcW'] + w['fcb']) @ w['pjW'] + w['pjb']
        X = X + a
        return X + act(norm(X, w['ln2g'], w['ln2b']) @ w['fcW'] + w['fcb']) @ w['pjW'] + w['pjb']
    return fn

def arch_mirror(P: ArchProgram, start: int=0, read_pos=None):
    """The declared program's FM equations from block `start` as a torch float64 function of the residual X [n, D]
    entering it (`deltas`: perturbations added after each block but the last, the stream taps), returning the final
    norm's output at read_pos (all positions when None). The real program on its smooth branch (FM §10.10)."""
    torch = _wb_import_optional('torch', extra='torch')
    T = lambda a: torch.as_tensor(np.asarray(a, np.float64))
    blocks = [{k: T(v) for k, v in b.items()} for b in P.blocks[start:]]
    lnfg, lnfb = (T(P.lnfg), T(P.lnfb))

    def fn(X, deltas=None):
        n = X.shape[0]
        for L, w in enumerate(blocks):
            X = mirror_block(P, w, n)(X)
            if deltas is not None and L < len(deltas):
                X = X + deltas[L]
        return mirror_norm(P, X if read_pos is None else X[read_pos], lnfg, lnfb)
    return fn

def arch_logits(P: ArchProgram, X0, start: int=0):
    """The mirror's logits [n, V] at every position from the residual X0 [n, D] entering block `start`."""
    torch = _wb_import_optional('torch', extra='torch')
    with torch.no_grad():
        Y = arch_mirror(P, start, None)(torch.as_tensor(np.asarray(X0, np.float64))).numpy()
    return Y @ P.U.T

def arch_decision_inputs(P: ArchProgram, X_in, read_pos: int, top: int, p: int=16, start: int=0, rtol: float=1e-09):
    """The affine backend's decision-direction inputs at the declared point X_in [n, D] entering block `start`, from
    the mirror by reverse sweeps with a zero tap after each block but the last (FM §10.10): (`jac`: {L: the column l1
    norms of the stream Jacobian J_L of the final-norm output at read_pos, as a [1, n D] row -- the reduction weights},
    `crit`: {L: A_L, an orthonormal basis of the margin gradients (U_top - U_u) J_L of the p rivals closest at the
    point, a QR in order of closeness -- the projected merge's read directions}, the rivals). One backward pass per
    output coordinate and per rival; no J_L is held. A tightness input: soundness never rests on it."""
    torch = _wb_import_optional('torch', extra='torch')
    n, D = np.asarray(X_in).shape
    Ls = list(range(start, P.L - 1))
    if not Ls:
        return ({}, {}, np.zeros(0, np.int64))
    fn = arch_mirror(P, start, read_pos)
    X = torch.as_tensor(np.asarray(X_in, np.float64))
    with torch.enable_grad():
        zs = [torch.zeros(n, D, dtype=torch.float64, requires_grad=True) for _ in Ls]
        y = fn(X, zs)
        yv = y.detach().numpy()
        lg = P.U @ yv
        m0 = lg[top] - lg
        m0[top] = np.inf
        riv = np.argsort(m0, kind='stable')[:p]
        cw = {L: np.zeros(n * D) for L in Ls}
        for r in range(D):
            gs = torch.autograd.grad(y[r], zs, retain_graph=True)
            for L, g in zip(Ls, gs):
                cw[L] += np.abs(g.numpy().reshape(-1))
        Wd = P.U[top][None, :] - P.U[riv]
        rows = {L: np.zeros((len(riv), n * D)) for L in Ls}
        for i in range(len(riv)):
            gs = torch.autograd.grad(y, zs, grad_outputs=torch.as_tensor(Wd[i]), retain_graph=i + 1 < len(riv))
            for L, g in zip(Ls, gs):
                rows[L][i] = g.numpy().reshape(-1)
    crit = {}
    for L in Ls:
        Q, Rm = np.linalg.qr(rows[L].T)
        d = np.abs(np.diag(Rm))
        crit[L] = np.ascontiguousarray(Q[:, d > rtol * d.max()].T) if d.size and d.max() > 0 else np.zeros((0, n * D))
    return ({L: (cw[L] + 1e-300)[None, :] for L in Ls}, crit, riv)

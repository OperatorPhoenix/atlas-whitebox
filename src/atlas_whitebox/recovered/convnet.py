"""recovered/convnet.py -- THE CONVOLUTIONAL COMPOSER: a declared residual convolutional program over boxes and affine
forms, in the real semantics and the native binary32 class (2026-10-31).

`composer._forward` is FM.1-14, the GPT-2 executable equation. A convolutional policy/value net (conv-policy-net: a stem, four
squeeze-excitation refinements, a policy and a value head) is outside that domain, so this module declares its own
program -- a typed DAG of operations, written once -- and carries an input set through it by three executors and two
enclosing backends. `--recovered-affine-check` gates the new transformers (cells 9-11).

THE PROGRAM (`ConvProgram`). Nodes in topological order; every vector is flattened channel-major (c, y, x).
  conv       y = conv_k(x) + b: zero 'same' padding, stride 1, odd k; carried as its dense matrix W [n_in, n_out]
             (exact float64 copies of the stored weights; a padded or off-kernel entry an exact zero), with the reduction
             length n_red = C_in k^2 (+ 1 for the bias) its native leaf count. `keep` restricts the outputs (a gather
             after a convolution is a column selection of W).
  batchnorm  eval batch norm with stored statistics: real y = a (x - mu) + b, a = g / sqrt(v + eps) ENCLOSED per channel
             (the kernel's squaring-verified rsqrt); native y = fl(fl(fl(fl(x - mu) / s) g) + b), s the binary32
             denominator fl(sqrt(fl(v + eps))) (`native_bounds.bn_constants32`)
  relu, logistic (sigma(x) = 1 / (1 + e^-x)), tanh                     elementwise
  mean       per channel over the spatial positions (a sum, then / S)
  linear     y = x W^T + b (the source's [out, in] layout)
  mul, add   elementwise products and sums of two vectors (a gate times a proposal; a residual)
  select     an index map: a slice, a broadcast, a gather (exact)

THE EXECUTORS. `F32Replay`: the declared native op order in numpy binary32 -- the drawer's local realization (products
stored, then sums stored, sequential in the source's reduction order, bias last; batch norm unfused): a program built
from the weights ties the drawer bit for bit or it is not the drawer's program. `Real64`: a float64 point evaluation
of F_R (plain arithmetic, no certificate: sampling and the tie of an enclosure). The two ENCLOSING backends:

  Box      float64 intervals rounded outward, op by op (the control; `composer`'s `_lin`, `_imul` and `_exp_bounds`)
  Affine   `affine.py`'s forms: the symbols carried exactly through every linear map (`lin`); batch norm by its
           enclosed scale (`scale_ivec`); ReLU by the zonotope relaxation (`relu`); the logistic by its mean-value
           form, sigma' = sigma(1 - sigma) enclosed over the hull (`mean_value`); the gate product as a bilinear form
           (`mul`); a tanh by its hull. SYMBOL MANAGEMENT: after every node of a kind in `promote` an error term above
           `tau` is promoted to a fresh symbol per coordinate (its residual / e lies in [-1, 1] -- a function of the
           input, so the symbol is shared by every form that later reads it); when the symbol count passes K, every
           LIVE form is order-reduced together (`reduce_forms`: a dropped symbol's |G_g| into the error term of every
           form it touches). Both are tightness choices; soundness never rests on them. Each symbol carries the tag
           of the node that made it, so a margin's radius splits by origin (`attribute`).

TWO SEMANTICS. `native=None`: F_R, the real program. `native=NB.F32` (`NativeF32`): every member of the binary32 class
N32 -- each operation's REAL transformer on its native input set, widened by that operation's proved contact bound
(`native_bounds`, the f32 dialect: dot/sum gamma32_n, add/mul u32, the batch norm's kappa form, the logistic's and
tanh's premises); the real program is the member with every contact zero, so an N32 certificate also certifies F_R.
The transformers' and the bounds' soundness is T2-T4 of `mechanics/developments/RECOVERED_COMPUTATION_CORE_PROOFS.md`.
Refusals: `native-overflow-possible` (an enclosure reaching 2^100), `logistic-overflow-possible` (a native logistic
argument below -80), `nan-input`.

BLIND CLASS. A verdict encloses the program of the weights it was handed, on the input set it was handed; that the
input set holds the declared inputs (a carrier's binary32 values) is the caller's binding, and that the program is the
drawer's is the caller's tie. The affine backend inherits premise (Z0) (the host's BLAS products are summation trees
of IEEE binary64 operations) and names it. An N32 verdict is about the class: it cannot see whether numpy's float32
exp and tanh honour (C3).
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import time
from dataclasses import dataclass, field
from fractions import Fraction
import numpy as np
from . import affine as AF
from . import composer as CP
NB = _wb_import_optional('atlas_whitebox.recovered.native_bounds', extra='optional')
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
Verdict = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Verdict', extra='optional')
decide = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'decide', extra='optional')
from .enclosures import rsqrt_enclosure
_up, _dn = (CP._up, CP._dn)

@dataclass
class Node:
    name: str
    op: str
    src: tuple
    shape: tuple
    p: dict = field(default_factory=dict)

def _size(shape):
    return int(np.prod(shape))

def conv_matrix(weights, H: int, W: int):
    """The dense matrix [C_in H W, C_out H W] of a stride-1 'same' zero-padded convolution with odd kernel k (channel-
    major flattening): entry (ci, y', x') -> (co, y, x) is weights[co, ci, y' - y + p, x' - x + p] inside the kernel,
    an exact zero elsewhere. Exact float64 copies of the stored weights."""
    w = np.asarray(weights, np.float64)
    co, ci, kh, kw = w.shape
    if kh != kw or kh % 2 == 0:
        raise Refusal('conv-kernel', f'kernel {kh}x{kw}: odd and square only')
    p, HW = (kh // 2, H * W)
    M = np.zeros((ci * HW, co * HW))
    rci, cco = (np.arange(ci)[:, None] * HW, np.arange(co)[None, :] * HW)
    for ky in range(kh):
        for kx in range(kw):
            blk = w[:, :, ky, kx].T
            for y in range(H):
                yy = y + ky - p
                if not 0 <= yy < H:
                    continue
                for x in range(W):
                    xx = x + kx - p
                    if 0 <= xx < W:
                        M[rci + yy * W + xx, cco + y * W + x] = blk
    return M

class ConvProgram:
    """A declared residual convolutional program: nodes in topological order, each a typed operation on named values."""

    def __init__(self):
        self.nodes: list[Node] = []
        self.by_name: dict[str, Node] = {}

    def _add(self, name, op, src, shape, **p):
        if name in self.by_name:
            raise Refusal('program-duplicate', name)
        for s in src:
            if s not in self.by_name:
                raise Refusal('program-order', f'{name} reads {s} before it is defined')
        nd = Node(name, op, tuple(src), tuple(shape), p)
        self.nodes.append(nd)
        self.by_name[name] = nd
        return name

    def shape(self, name):
        if name not in self.by_name:
            raise Refusal('program-order', f'{name} is read before it is defined')
        return self.by_name[name].shape

    def input(self, name, shape):
        return self._add(name, 'input', (), shape)

    def conv(self, name, src, weights, bias=None, keep=None):
        C, H, W = self.shape(src)
        w32 = np.asarray(weights, np.float32)
        co, ci, kh, _ = w32.shape
        if ci != C:
            raise Refusal('program-shape', f'{name}: {ci} input channels on a {C}-channel value')
        M = conv_matrix(w32, H, W)
        b32 = None if bias is None else np.asarray(bias, np.float32)
        b = None if b32 is None else np.repeat(b32.astype(np.float64), H * W)
        shape = (co, H, W)
        if keep is not None:
            keep = np.asarray(keep, np.int64)
            M, b, shape = (M[:, keep], None if b is None else b[keep], (len(keep),))
        M = np.ascontiguousarray(M)
        return self._add(name, 'conv', (src,), shape, W=M, absW=np.abs(M), b=b, babs=None if b is None else np.abs(b), n_red=ci * kh * kh + (0 if b is None else 1), w32=w32, b32=b32, keep=keep, k=kh, hw=(H, W))

    def batchnorm(self, name, src, mean, var, gamma, beta, eps):
        C, H, W = self.shape(src)
        S = H * W

        def rs(q):
            v = rsqrt_enclosure(q)
            if not v.holds:
                raise Refusal('rsqrt-enclosure', str(q))
            return (v.emitted['lo'], v.emitted['hi'])
        bc = NB.bn_constants32(var, gamma, eps, rs)
        rep = lambda a: np.repeat(np.asarray(a, np.float64), S)
        m32, b32 = (np.asarray(mean, np.float32), np.asarray(beta, np.float32))
        return self._add(name, 'batchnorm', (src,), (C, H, W), mu=rep(m32), beta=rep(b32), a_lo=rep(bc.a_lo), a_hi=rep(bc.a_hi), lam=rep(bc.lam), E=rep(bc.E), m32=m32, v32=np.asarray(var, np.float32), g32=np.asarray(gamma, np.float32), b32=b32, eps32=np.float32(eps))

    def relu(self, name, src):
        return self._add(name, 'relu', (src,), self.shape(src))

    def logistic(self, name, src):
        return self._add(name, 'logistic', (src,), self.shape(src))

    def tanh(self, name, src):
        return self._add(name, 'tanh', (src,), self.shape(src))

    def mean(self, name, src):
        C, H, W = self.shape(src)
        S = H * W
        ones = np.zeros((C * S, C))
        ones[np.arange(C * S), np.repeat(np.arange(C), S)] = 1.0
        inv = Fraction(1, S)
        return self._add(name, 'mean', (src,), (C,), ones=ones, S=S, inv=(NB.float_dn(inv), NB.float_up(inv)))

    def linear(self, name, src, weight, bias=None):
        w32 = np.asarray(weight, np.float32)
        n_out, n_in = w32.shape
        if n_in != _size(self.shape(src)):
            raise Refusal('program-shape', f'{name}: {n_in} inputs on a value of size {_size(self.shape(src))}')
        W = np.ascontiguousarray(w32.T.astype(np.float64))
        b32 = None if bias is None else np.asarray(bias, np.float32)
        b = None if b32 is None else b32.astype(np.float64)
        return self._add(name, 'linear', (src,), (n_out,), W=W, absW=np.abs(W), b=b, babs=None if b is None else np.abs(b), n_red=n_in + (0 if b is None else 1), w32=w32, b32=b32)

    def mul(self, name, a, b):
        if _size(self.shape(a)) != _size(self.shape(b)):
            raise Refusal('program-shape', f'{name}: {self.shape(a)} * {self.shape(b)}')
        return self._add(name, 'mul', (a, b), self.shape(a))

    def add(self, name, a, b):
        if _size(self.shape(a)) != _size(self.shape(b)):
            raise Refusal('program-shape', f'{name}: {self.shape(a)} + {self.shape(b)}')
        return self._add(name, 'add', (a, b), self.shape(a))

    def select(self, name, src, idx, shape=None):
        idx = np.asarray(idx, np.int64).ravel()
        if idx.size and (idx.min() < 0 or idx.max() >= _size(self.shape(src))):
            raise Refusal('program-shape', f'{name}: an index outside {self.shape(src)}')
        return self._add(name, 'select', (src,), shape if shape is not None else (idx.size,), idx=idx)

    def last_use(self):
        last = {}
        for i, nd in enumerate(self.nodes):
            for s in nd.src:
                last[s] = i
        return last

def run(prog: ConvProgram, be, x, outputs, observe=None):
    """Evaluate `prog` on the input value x (the first node's) with backend `be`; returns {name: value} for `outputs`.
    A value is released after its last reader; a backend's `after(node, env)` hook sees the live values after each node
    (the affine backend's promotion and order reduction); `observe(node, value)` sees each node's output."""
    outputs = list(outputs)
    keep = set(outputs)
    last = prog.last_use()
    env = {prog.nodes[0].name: be.take(x)}
    after = getattr(be, 'after', None)
    with np.errstate(invalid='ignore', over='ignore'):
        for i, nd in enumerate(prog.nodes[1:], 1):
            env[nd.name] = getattr(be, nd.op)(nd, *[env[s] for s in nd.src])
            for s in set(nd.src):
                if last.get(s) == i and s not in keep:
                    del env[s]
            if after is not None:
                env = after(nd, env)
            if observe is not None:
                observe(nd, env[nd.name])
    return {o: env[o] for o in outputs}

class F32Replay:
    """The declared native op order in numpy binary32 (not a certificate: the program's own execution, for the tie)."""
    f = np.float32

    @staticmethod
    def take(x):
        return np.asarray(x, np.float32).ravel()

    @staticmethod
    def _dot(x, w32, b32):
        """Sequential binary32: out += x_i w_i (product stored, then the sum stored) in input order, the bias last."""
        out = np.zeros((*x.shape[:-1], w32.shape[0]), np.float32)
        for i in range(w32.shape[1]):
            np.add(out, np.multiply(x[..., i, None], w32[:, i], dtype=np.float32), out=out)
        return out if b32 is None else np.add(out, b32, dtype=np.float32)

    def conv(self, nd, x):
        H, W = nd.p['hw']
        w32, kh = (nd.p['w32'], nd.p['k'])
        co, ci = w32.shape[:2]
        p = kh // 2
        X = x.reshape(ci, H, W)
        if nd.p['keep'] is not None:
            Wk = nd.p['W'].astype(np.float32).T
            return self._dot(x, Wk, None if nd.p['b32'] is None else nd.p['b'].astype(np.float32))
        padded = np.pad(X, ((0, 0), (p, p), (p, p)))
        patches = np.lib.stride_tricks.sliding_window_view(padded, (kh, kh), axis=(1, 2))
        matrix = patches.transpose(1, 2, 0, 3, 4).reshape(H * W, -1)
        return self._dot(matrix, w32.reshape(co, -1), nd.p['b32']).T.reshape(-1)

    @staticmethod
    def batchnorm(nd, x):
        C = nd.p['m32'].shape[0]
        X = x.reshape(C, -1)
        v = lambda a: np.asarray(a, np.float32)[:, None]
        denom = np.sqrt(np.add(v(nd.p['v32']), nd.p['eps32'], dtype=np.float32))
        cen = np.subtract(X, v(nd.p['m32']), dtype=np.float32)
        nrm = np.divide(cen, denom, dtype=np.float32)
        return np.add(np.multiply(nrm, v(nd.p['g32']), dtype=np.float32), v(nd.p['b32']), dtype=np.float32).ravel()

    @staticmethod
    def relu(nd, x):
        return np.maximum(x, np.float32(0))

    @staticmethod
    def mean(nd, x):
        S = nd.p['S']
        flat = x.reshape(-1, S)
        out = np.zeros(flat.shape[0], np.float32)
        for s in range(S):
            np.add(out, flat[:, s], out=out)
        return np.divide(out, np.float32(S), dtype=np.float32)

    def linear(self, nd, x):
        return self._dot(x, nd.p['w32'], nd.p['b32'])

    @staticmethod
    def logistic(nd, x):
        with np.errstate(over='ignore'):
            return np.divide(np.float32(1), np.add(np.float32(1), np.exp(-x), dtype=np.float32), dtype=np.float32)

    @staticmethod
    def tanh(nd, x):
        return np.tanh(x)

    @staticmethod
    def mul(nd, a, b):
        return np.multiply(a, b, dtype=np.float32)

    @staticmethod
    def add(nd, a, b):
        return np.add(a, b, dtype=np.float32)

    @staticmethod
    def select(nd, x):
        return x[nd.p['idx']]

class Real64:
    """F_R at a point in plain float64 (no certificate): sampling, and the point an enclosure must hold."""

    @staticmethod
    def take(x):
        return np.asarray(x, np.float64).ravel()

    @staticmethod
    def conv(nd, x):
        y = x @ nd.p['W']
        return y if nd.p['b'] is None else y + nd.p['b']
    linear = conv

    @staticmethod
    def batchnorm(nd, x):
        a = 0.5 * (nd.p['a_lo'] + nd.p['a_hi'])
        return a * (x - nd.p['mu']) + nd.p['beta']

    @staticmethod
    def relu(nd, x):
        return np.maximum(x, 0.0)

    @staticmethod
    def mean(nd, x):
        return x @ nd.p['ones'] / nd.p['S']

    @staticmethod
    def logistic(nd, x):
        return 1.0 / (1.0 + np.exp(-x))

    @staticmethod
    def tanh(nd, x):
        return np.tanh(x)

    @staticmethod
    def mul(nd, a, b):
        return a * b

    @staticmethod
    def add(nd, a, b):
        return a + b

    @staticmethod
    def select(nd, x):
        return x[nd.p['idx']]

def logistic_interval(lo, hi, C):
    """sigma on [lo, hi] (increasing): [1 / (1 + e^-lo)] from below, [1 / (1 + e^-hi)] from above, inside [0, 1]."""
    e_hi = CP._exp_bounds(-np.asarray(lo, np.float64), C)[1]
    e_lo = CP._exp_bounds(-np.asarray(hi, np.float64), C)[0]
    return (np.maximum(0.0, _dn(1.0 / _up(1.0 + e_hi))), np.minimum(1.0, _up(1.0 / _dn(1.0 + e_lo))))

def logistic_deriv_interval(lo, hi, C):
    """sigma' = e^-|x| / (1 + e^-|x|)^2 on [lo, hi]: even, decreasing in |x|, increasing in E = e^-|x| on E <= 1; the
    maximum at the point nearest 0 (1/4 when 0 is inside), the minimum at the end farthest from 0."""
    lo, hi = (np.asarray(lo, np.float64), np.asarray(hi, np.float64))
    near = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(np.abs(lo), np.abs(hi)))
    far = np.maximum(np.abs(lo), np.abs(hi))
    El = CP._exp_bounds(-far, C)[0]
    Eh = np.minimum(1.0, CP._exp_bounds(-near, C)[1])
    d_lo = np.maximum(0.0, _dn(El / _up(_up(1.0 + El) * _up(1.0 + El))))
    d_hi = np.minimum(0.25, _up(Eh / _dn(_dn(1.0 + Eh) * _dn(1.0 + Eh))))
    return (d_lo, d_hi)

def tanh_interval(lo, hi, C):
    """tanh = 1 - 2 / (1 + e^(2x)) on [lo, hi] (increasing), inside [-1, 1]."""
    El = CP._exp_bounds(2.0 * np.asarray(lo, np.float64), C)[0]
    Eh = CP._exp_bounds(2.0 * np.asarray(hi, np.float64), C)[1]
    return (np.maximum(-1.0, _dn(1.0 - _up(2.0 / _dn(1.0 + El)))), np.minimum(1.0, _up(1.0 - _dn(2.0 / _up(1.0 + Eh)))))

def _mag(lo, hi):
    return np.maximum(np.abs(lo), np.abs(hi))

class Box:
    """Float64 intervals (lo, hi) rounded outward; `native` None (F_R) or a `NativeF32` (every member of N32)."""

    def __init__(self, native=None, ledger=None):
        self.nc = native
        self.led = ledger if ledger is not None else CP.Ledger()
        self.C = CP._float_constants(self.led)
        self.A = NB.FLOAT
        self.cap = NB.float_dn(NB.MAG_CAP32)

    def _chk(self, lo, hi):
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise Refusal('nan-input', 'a box left the reals')
        if self.nc is not None and (not np.all(_mag(lo, hi) < self.cap)):
            raise Refusal('native-overflow-possible', 'an enclosure reaches 2^100')
        return (lo, hi)

    def _widen(self, lo, hi, con):
        return self._chk(_dn(lo - con), _up(hi + con))

    @staticmethod
    def take(x):
        lo, hi = x
        return (np.asarray(lo, np.float64).ravel(), np.asarray(hi, np.float64).ravel())

    def conv(self, nd, x):
        lo, hi, absum = CP._lin(x[0], x[1], nd.p['W'], nd.p['absW'])
        if nd.p['b'] is not None:
            lo, hi = (_dn(lo + nd.p['b']), _up(hi + nd.p['b']))
            absum = _up(absum + nd.p['babs'])
        if self.nc is not None:
            return self._widen(lo, hi, NB.dot_contact_f32(self.A, nd.p['n_red'], absum))
        return self._chk(lo, hi)
    linear = conv

    def batchnorm(self, nd, x):
        clo, chi = (_dn(x[0] - nd.p['mu']), _up(x[1] - nd.p['mu']))
        ylo, yhi = CP._imul(clo, chi, nd.p['a_lo'], nd.p['a_hi'])
        ylo, yhi = (_dn(ylo + nd.p['beta']), _up(yhi + nd.p['beta']))
        if self.nc is not None:
            con = NB.bn_contact_f32(self.A, nd.p['lam'], nd.p['E'], _mag(nd.p['a_lo'], nd.p['a_hi']), _mag(clo, chi), _mag(ylo, yhi))
            return self._widen(ylo, yhi, con)
        return self._chk(ylo, yhi)

    @staticmethod
    def relu(nd, x):
        return (np.maximum(x[0], 0.0), np.maximum(x[1], 0.0))

    def mean(self, nd, x):
        lo, hi, absum = CP._lin(x[0], x[1], nd.p['ones'], nd.p['ones'])
        il, ih = nd.p['inv']
        lo, hi = CP._imul(lo, hi, il, ih)
        if self.nc is not None:
            return self._widen(lo, hi, NB.mean_contact_f32(self.A, nd.p['S'], absum))
        return self._chk(lo, hi)

    def logistic(self, nd, x):
        if self.nc is not None and (not np.all(x[0] >= NB.LOGISTIC_FLOOR)):
            raise Refusal('logistic-overflow-possible', 'a native logistic argument below -80')
        lo, hi = logistic_interval(x[0], x[1], self.C)
        if self.nc is not None:
            lo, hi = self._widen(lo, hi, NB.logistic_contact_f32(self.A, self.nc, hi))
        return (lo, hi)

    def tanh(self, nd, x):
        lo, hi = tanh_interval(x[0], x[1], self.C)
        if self.nc is not None:
            lo, hi = self._widen(lo, hi, NB.tanh_contact_f32(self.A, self.nc, _mag(lo, hi)))
        return (lo, hi)

    def mul(self, nd, a, b):
        lo, hi = CP._imul(a[0], a[1], b[0], b[1])
        if self.nc is not None:
            return self._widen(lo, hi, NB.mul_contact_f32(self.A, _mag(lo, hi)))
        return self._chk(lo, hi)

    def add(self, nd, a, b):
        lo, hi = (_dn(a[0] + b[0]), _up(a[1] + b[1]))
        if self.nc is not None:
            return self._widen(lo, hi, NB.add_contact_f32(self.A, _mag(lo, hi)))
        return self._chk(lo, hi)

    @staticmethod
    def select(nd, x):
        return (x[0][nd.p['idx']], x[1][nd.p['idx']])
PROMOTE_DEFAULT = ('relu', 'logistic', 'mul', 'add')

class Affine:
    """Affine forms (`affine.Form`), one input set. `native` None (F_R) or a `NativeF32`. `promote`: the node kinds
    after which error terms above `tau` become fresh symbols; `K`: the symbol budget (every live form reduced together
    when it is passed). `tags[g]`: the index of the node that made symbol g (-1 for an input symbol)."""

    def __init__(self, native=None, ledger=None, K: int=6144, promote=PROMOTE_DEFAULT, tau: float=1e-11):
        self.nc = native
        self.led = ledger if ledger is not None else CP.Ledger()
        self.C = CP._float_constants(self.led)
        self.A = NB.FLOAT
        self.cap = NB.float_dn(NB.MAG_CAP32)
        self.K, self.promote, self.tau = (int(K), tuple(promote), float(tau))
        self.k = 0
        self.tags = np.zeros(0, np.int64)
        self.node_index = {}
        self.reductions = 0
        self.t0 = time.time()

    def _chk(self, f: AF.Form):
        if not (np.all(np.isfinite(f.c)) and np.all(np.isfinite(f.e))):
            raise Refusal('nan-input', 'a form left the reals')
        if self.nc is not None and (not np.all(f.mag() < self.cap)):
            raise Refusal('native-overflow-possible', 'an enclosure reaches 2^100')
        return f

    def _widen(self, f: AF.Form, con):
        return self._chk(AF.Form(f.c, f.G, _up(f.e + con), f.cs))

    def take(self, x):
        if not isinstance(x, AF.Form):
            x = AF.Form.box(*x)
        if x.k > self.k:
            self.tags = np.concatenate([self.tags, np.full(x.k - self.k, -1, np.int64)])
            self.k = x.k
        return x

    def _promote(self, f: AF.Form, tag: int) -> AF.Form:
        idx = np.flatnonzero(f.e > self.tau)
        if idx.size == 0:
            return f
        k0 = self.k
        self.k += idx.size
        self.tags = np.concatenate([self.tags, np.full(idx.size, tag, np.int64)])
        G = np.zeros((self.k, f.n))
        G[:f.k] = f.G
        G[k0 + np.arange(idx.size), idx] = f.e[idx]
        cs = f.colsum().copy()
        cs[idx] = _up(cs[idx] + f.e[idx])
        e = f.e.copy()
        e[idx] = 0.0
        return AF.Form(f.c, G, e, cs)

    def after(self, nd, env):
        if nd.op in self.promote:
            env[nd.name] = self._promote(env[nd.name], self.node_index.setdefault(nd.name, len(self.node_index)))
        else:
            self.node_index.setdefault(nd.name, len(self.node_index))
        if self.k > self.K:
            env = self.reduce(env, nd)
        return env

    def reduce(self, env, nd):
        """REDUCE, THEN PROMOTE (as `affine._Zono.end_block`): keep the heaviest symbols of every live form together
        (budget K/2 less the live coordinates), merge the rest into the error terms, then promote every error term
        above tau -- so merged mass re-enters as one symbol per coordinate and is never wrapped by the next maps."""
        names = list(env)
        live = sum((env[n].n for n in names))
        forms, keep = AF.reduce_forms([env[n] for n in names], max(0, self.K // 2 - live))
        self.tags = self.tags[keep]
        self.k = len(keep)
        self.reductions += 1
        tag = self.node_index[nd.name]
        return {n: self._promote(f, tag) for n, f in zip(names, forms)}

    def conv(self, nd, x: AF.Form):
        y = AF.lin(x, nd.p['W'], nd.p['absW'], nd.p['b'])
        if self.nc is not None:
            s = AF._mm(x.mag(), nd.p['absW'])
            if nd.p['babs'] is not None:
                s = _up(s + nd.p['babs'])
            return self._widen(y, NB.dot_contact_f32(self.A, nd.p['n_red'], s))
        return self._chk(y)
    linear = conv

    def batchnorm(self, nd, x: AF.Form):
        c = AF.add_const(x, -nd.p['mu'])
        y = AF.add_const(AF.scale_ivec(c, nd.p['a_lo'], nd.p['a_hi']), nd.p['beta'])
        if self.nc is not None:
            con = NB.bn_contact_f32(self.A, nd.p['lam'], nd.p['E'], _mag(nd.p['a_lo'], nd.p['a_hi']), c.mag(), y.mag())
            return self._widen(y, con)
        return self._chk(y)

    @staticmethod
    def relu(nd, x: AF.Form):
        return AF.relu(x)

    def mean(self, nd, x: AF.Form):
        s = AF.lin(x, nd.p['ones'], nd.p['ones'])
        il, ih = nd.p['inv']
        y = AF.scale_iv(s, il, ih)
        if self.nc is not None:
            return self._widen(y, NB.mean_contact_f32(self.A, nd.p['S'], AF._mm(x.mag(), nd.p['ones'])))
        return self._chk(y)

    def logistic(self, nd, x: AF.Form):
        lo, hi = x.hull()
        if self.nc is not None and (not np.all(lo >= NB.LOGISTIC_FLOOR)):
            raise Refusal('logistic-overflow-possible', 'a native logistic argument below -80')
        vl, vh = logistic_interval(x.c, x.c, self.C)
        dl, dh = logistic_deriv_interval(lo, hi, self.C)
        il, ih = logistic_interval(lo, hi, self.C)
        y = AF.mean_value(x, vl, vh, dl, dh)
        y = AF.hull_choice(y, il, ih) if AF._REMAINDER else y
        if self.nc is not None:
            return self._widen(y, NB.logistic_contact_f32(self.A, self.nc, np.minimum(1.0, _up(y.c + y.rad()))))
        return self._chk(y)

    def tanh(self, nd, x: AF.Form):
        lo, hi = tanh_interval(*x.hull(), self.C)
        y = AF.Form.box(lo, hi)
        if self.nc is not None:
            return self._widen(y, NB.tanh_contact_f32(self.A, self.nc, _mag(lo, hi)))
        return y

    def mul(self, nd, a: AF.Form, b: AF.Form):
        y = AF.mul(a, b)
        if self.nc is not None:
            return self._widen(y, NB.mul_contact_f32(self.A, y.mag()))
        return self._chk(y)

    def add(self, nd, a: AF.Form, b: AF.Form):
        y = AF.add(a, b)
        if self.nc is not None:
            return self._widen(y, NB.add_contact_f32(self.A, y.mag()))
        return self._chk(y)

    @staticmethod
    def select(nd, x: AF.Form):
        return AF.select(x, nd.p['idx'])

    def attribute(self, f: AF.Form, i: int, j: int | None=None):
        """The radius of coordinate i of f (or of the difference f_i - f_j) split by the tag of each symbol:
        {tag: sum_g |G_g|}, plus 'error' (the error term). Tags: -1 the input symbols, else a node index."""
        g = f.G[:, i] if j is None else f.G[:, i] - f.G[:, j]
        e = f.e[i] if j is None else f.e[i] + f.e[j]
        tags = self.tags[:f.k]
        out = {}
        for t in np.unique(tags):
            out[int(t)] = float(np.abs(g[tags == t]).sum())
        out['error'] = float(e)
        return out

def diff_bounds(v, i: int, j: int):
    """(lo, hi) of v_i - v_j: for a form the shared symbols cancel exactly; for a box the two intervals are
    independent (the control)."""
    if isinstance(v, AF.Form):
        g = v.G[:, i] - v.G[:, j]
        cm = v.c[i] - v.c[j]
        k = v.k
        cs = AF._colsum(g[:, None])[0] if k else 0.0
        rad = _up(_up(cs + (AF._rnd_cs(np.array([cs]), k)[0] if k else 0.0)) + _up(_up(v.e[i] + v.e[j]) + AF._rnd(np.array([cm]))[0]))
        return (float(_dn(cm - rad)), float(_up(cm + rad)))
    lo, hi = v
    return (float(_dn(lo[i] - hi[j])), float(_up(hi[i] - lo[j])))

def bounds(v, i: int):
    if isinstance(v, AF.Form):
        lo, hi = v.hull()
        return (float(lo[i]), float(hi[i]))
    return (float(v[0][i]), float(v[1][i]))

def _kind(native, backend):
    if backend == 'box':
        return 'composed-enclosure' if native is None else 'native-class-enclosure'
    return 'affine-form-enclosure' if native is None else 'native-affine-form-enclosure'

def cell_verdict(margins_lo, value_hi, ledger, native=None, backend='affine', notes='') -> Verdict:
    """The decision on one input set: every declared margin's lower end > 0 (`margins_lo`, a dict name -> float) and,
    when `value_hi` is given, the value's upper end < 0; every component verdict holding."""
    em = {f'margin_lo[{k}]': Fraction(v) for k, v in margins_lo.items()}
    claims = [(f'{k} positive', f'margin_lo[{k}]', '>', 0) for k in margins_lo]
    if value_hi is not None:
        em['value_hi'] = Fraction(value_hi)
        claims.append(('the value negative', 'value_hi', '<', 0))
    em['failed_component_verdicts'] = Fraction(len(ledger.failed))
    claims.append(('every component verdict holds', 'failed_component_verdicts', '==', 0))
    if backend == 'affine':
        em['premise_blas_tree'] = Fraction(1)
    if native is not None:
        em.update(native.premises())
        notes = (notes + '; ' if notes else '') + native.notes()
    sem = 'F_R, the real program' if native is None else 'every member of the native binary32 class N32'
    return decide(_kind(native, backend), f'RC-law/L-affine-form/RC-G-INTERVAL: a declared convolutional program composed ({backend} backend), {sem}', em, claims, notes)

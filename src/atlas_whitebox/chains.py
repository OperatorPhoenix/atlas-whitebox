"""chains.py — the MATRIX-FREE top-axis of a LINEARIZED OPERATOR CHAIN (the [141] racer, lifted).

CANON §XIV instrument debt: "the matrix-free top-axis-of-a-linearized-chain lift (the [141] racer
pattern — the 7B enabler for loop-channel reads; dense assembly is infeasible at d=4096)". A
loop-channel read is naturally a COMPOSITION of Jacobian / linear factors (block after block, the
transpose = reverse the order + transpose each factor), each available only as a matvec closure. This
module gives the top singular / eigen axis (and top-k) of such an operator WITHOUT ever assembling it,
carrying the H34 self-certification discipline (`calculus.lanczos_topk`): the solver may ITERATE, the
RESULT self-certifies pair by pair — residuals → 0, REPORTED; determinism from a fixed seed; a dense
path for small d.

PLACEMENT (top-level, beside `nulls.py`): this is a CROSS-CUTTING numeric primitive — the natural form
of a whole family of reads (loop-channel Jacobian chains, response operators, any J/Jᵀ pair from a
from-weights forward), not a member of any one drawer. It DEPENDS on `calculus.curvature.lanczos_topk`
(the certified iterative eigensolver — the H34 iterate-and-certify kernel), the way `nulls.py` depends
on `prior.beta_floor_prior`. Keeping it top-level keeps `calculus/` about the loss calculus and lets
the loop-channel readers import a small, self-describing surface.

THE ONE RULE OF EVIDENCE. `chains` is pure linear algebra over CALLER-SUPPLIED closures — it never
forms a hook and never touches a live forward. The `LinOp.from_torch` constructor reads the EXACT
derivative of a from-weights forward via `torch.func` (forward-mode JVP + reverse-mode VJP of ONE
function — a genuine adjoint pair, the racer's `linearize`/`vjp`), so an operator built from a model is
still a native read (an exact Jacobian recomputed from the weights, no perturbation of the model).

WHAT THE RACER DID → WHAT THIS KEEPS / GENERALIZES.
  KEPT (the certified numerics, verbatim in spirit):
    * top RIGHT-singular pair = top eigenpair of the GRAM operator AᵀA, found by `lanczos_topk`
      (seeded, full twice-reorthogonalization, self-certifying residual ‖(AᵀA)v − λv‖).
    * the ADJOINT-PAIR guard ⟨u,Av⟩ == ⟨Aᵀu,v⟩ (matvec/rmatvec are a genuine adjoint pair) — the
      racer's Job 2, relative bar 1e-10. ENGINE FIX 2: it now runs BEFORE the spectral work and
      REFUSES (`AdjointMismatch`) instead of reporting a number after the fact — and it is joined by
      `symmetry_residual` (uᵀAv vs vᵀAu, `matvec` on BOTH sides), the REAL symmetry certificate that
      the adjoint probe never was (FM.399: a correct rmatvec makes every NONsymmetric A pass the
      adjoint identity). `top_eigen` refuses a nonsymmetric operator (`NonSymmetricOperator`) rather
      than feeding it to symmetric Lanczos.
    * the SINGULAR-TRIPLET certificate: u := Av/‖Av‖ so ‖Av − σu‖ ≡ 0 by construction, and the
      BINDING residual ‖Aᵀu − σv‖/σ → 0 is the real certificate (the racer's `res_bind`).
    * MULTI-SEED agreement (two extra seeds must agree on the top vector, else MULTIPLE/AMBIGUOUS —
      the near-degenerate top-gap flag), deterministic sign, and a DENSE tie for small d.
  GENERALIZED (the interface):
    * the operator is ANY (matvec, rmatvec) pair over R^n→R^m (`LinOp`), not one hard-wired block
      chain — and `compose([A,B,…])` builds A·B·… as closures (rmatvec reverses the order and
      transposes each factor), the loop-channel form.
    * `from_torch(fn, x0)` promotes the racer's exact-autograd J/Jᵀ construction to a one-liner on
      ANY torch function (a composed transformer block chain, a response map).
    * top-K (not just top-1), a symmetric-operator EIGEN path (`top_eigen`, directly certified
      ‖Av − λv‖), and adaptive thick-restart Krylov (reusing `lanczos_topk`'s `state=`).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
from .calculus.curvature import lanczos_topk
_TINY = 1e-300

class LinOp:
    """A linear operator R^n → R^m given ONLY by two closures (never assembled):
        matvec(v)  = A · v     (v: (n,) → (m,))
        rmatvec(u) = Aᵀ · u    (u: (m,) → (n,))
    `shape` = (m, n). fp64 in/out. `.T` is the transpose (swaps the closures), `A @ B` composes
    (A·B, a new LinOp whose rmatvec reverses+transposes), `.to_dense()` materializes by probing the
    columns (for the small-d tie only)."""

    def __init__(self, matvec, rmatvec, shape, name=None):
        m, n = (int(shape[0]), int(shape[1]))
        self._mv = matvec
        self._rmv = rmatvec
        self.shape = (m, n)
        self.name = name

    def matvec(self, v):
        v = np.asarray(v, np.float64).ravel()
        if v.shape[0] != self.shape[1]:
            raise ValueError(f'matvec: expected input dim {self.shape[1]}, got {v.shape[0]}')
        out = np.asarray(self._mv(v), np.float64).ravel()
        if out.shape[0] != self.shape[0]:
            raise ValueError(f'matvec: expected output dim {self.shape[0]}, got {out.shape[0]}')
        return out

    def rmatvec(self, u):
        u = np.asarray(u, np.float64).ravel()
        if u.shape[0] != self.shape[0]:
            raise ValueError(f'rmatvec: expected input dim {self.shape[0]}, got {u.shape[0]}')
        out = np.asarray(self._rmv(u), np.float64).ravel()
        if out.shape[0] != self.shape[1]:
            raise ValueError(f'rmatvec: expected output dim {self.shape[1]}, got {out.shape[0]}')
        return out

    @property
    def T(self):
        return LinOp(self._rmv, self._mv, (self.shape[1], self.shape[0]), name=None if self.name is None else self.name + 'ᵀ')

    def __matmul__(self, other):
        """self @ other = the composite A·B (apply B first). rmatvec reverses the order and
        transposes each factor: (A·B)ᵀ = Bᵀ·Aᵀ — the loop-channel adjoint chain."""
        if not isinstance(other, LinOp):
            return NotImplemented
        if self.shape[1] != other.shape[0]:
            raise ValueError(f'compose: inner dims {self.shape[1]} != {other.shape[0]}')
        return LinOp(lambda v: self.matvec(other.matvec(v)), lambda u: other.rmatvec(self.rmatvec(u)), (self.shape[0], other.shape[1]), name=f"({self.name or 'A'}·{other.name or 'B'})")

    def to_dense(self):
        return to_dense(self)

    @classmethod
    def from_matrix(cls, A, name=None):
        """Wrap an explicit dense/sparse-like matrix as a LinOp (matvec = A@v, rmatvec = Aᵀ@u)."""
        A = np.asarray(A, np.float64)
        return cls(lambda v: A @ v, lambda u: A.T @ u, A.shape, name=name)

    @classmethod
    def from_torch(cls, fn, x0, name=None):
        """The racer's EXACT-AUTOGRAD construction, generalized: J = DG at x0 as forward-mode JVP
        (`torch.func.linearize`, falling back to `torch.func.jvp`) and Jᵀ as reverse-mode VJP
        (`torch.func.vjp`) of ONE torch function `fn: R^n → R^m`. They are a genuine adjoint pair
        (derivatives of one function), so `adjoint_residual` lands at machine zero. fp64. `fn` must map
        a 1-D fp64 tensor to a tensor (any shape; flattened). This is how a loop-channel block chain
        becomes a `LinOp` (see [141] build_l3fast: gp = the causal-prefix block chain, read at pos)."""
        torch = _wb_import_optional('torch', extra='torch')
        x0t = torch.as_tensor(np.asarray(x0, np.float64), dtype=torch.float64).ravel()
        n = int(x0t.numel())
        y0 = fn(x0t)
        out_shape = tuple(y0.shape)
        m = int(y0.numel())
        try:
            _, jvp_fn = torch.func.linearize(fn, x0t)
            use_lin = True
        except Exception:
            jvp_fn, use_lin = (None, False)
        _, vjp_fn = torch.func.vjp(fn, x0t)

        def matvec(v):
            vt = torch.as_tensor(np.asarray(v, np.float64), dtype=torch.float64)
            out = jvp_fn(vt) if use_lin else torch.func.jvp(fn, (x0t,), (vt,))[1]
            return out.detach().numpy().ravel()

        def rmatvec(u):
            ut = torch.as_tensor(np.asarray(u, np.float64), dtype=torch.float64).reshape(out_shape)
            return vjp_fn(ut)[0].detach().numpy().ravel()
        return cls(matvec, rmatvec, (m, n), name=name)

def compose(ops, name=None):
    """Compose a list of `LinOp`s into A_1·A_2·…·A_L (apply A_L first). The composite is matrix-free:
    matvec threads the chain, rmatvec threads the REVERSED chain of transposes — the loop-channel form
    (block after block; the adjoint reverses the block order and transposes each factor)."""
    ops = list(ops)
    if not ops:
        raise ValueError('compose: empty operator list')
    out = ops[0]
    for op in ops[1:]:
        out = out @ op
    if name is not None:
        out.name = name
    return out
chain = compose

def to_dense(op):
    """Materialize `op` as a dense [m,n] matrix by probing each column with a basis vector
    (m·n matvecs). For the SMALL-d tie / dense reference ONLY — the whole point of the module is to
    never need this at scale."""
    m, n = op.shape
    A = np.zeros((m, n), np.float64)
    e = np.zeros(n, np.float64)
    for j in range(n):
        e[j] = 1.0
        A[:, j] = op.matvec(e)
        e[j] = 0.0
    return A

class OperatorContractError(ValueError):
    """The supplied operator violates the contract a reader REQUIRES (not a numeric quality flag — a
    typed refusal: the read is VOID, not merely noisy)."""

class AdjointMismatch(OperatorContractError):
    """`rmatvec` is not the adjoint of `matvec` (FM.399). Every Gram-based singular read is then reading a
    DIFFERENT operator than the caller believes."""

class NonSymmetricOperator(OperatorContractError):
    """`matvec` does not implement a SYMMETRIC operator, and symmetric Lanczos was asked for. FM.393's
    three-term recurrence assumes A = Aᵀ; on a nonsymmetric A the returned "eigen"pairs are not certified
    by ‖Av − λv‖ being small for the Ritz values Lanczos produces."""

def adjoint_residual(op, seed=0, n_pairs=3):
    """The ⟨u, A v⟩ == ⟨Aᵀ u, v⟩ identity on `n_pairs` random unit pairs — matvec/`rmatvec` are a genuine
    adjoint pair iff this is 0. Returns (worst_relative_residual, [per-pair residuals]). Deterministic
    given `seed`. The racer's Job-2 guard (bar 1e-10); a nonzero value means the closures are NOT a
    transpose pair (a wrong rmatvec — the defect the certificate must catch before any spectrum).

    WHAT IT DOES *NOT* ESTABLISH (FM.399, ENGINE FIX 2): this validates the SUPPLIED `rmatvec` AGAINST
    `matvec`. If `rmatvec(u) = Aᵀu` is CORRECT, then EVERY nonsymmetric A passes it identically — the
    identity ⟨u,Av⟩ == ⟨Aᵀu,v⟩ is true for every matrix. It is an ADJOINT probe, NOT a symmetry
    certificate. The symmetry question (A == Aᵀ, which symmetric Lanczos REQUIRES) is `symmetry_residual`,
    which never touches `rmatvec`."""
    m, n = op.shape
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(n_pairs):
        v = rng.standard_normal(n)
        v /= np.linalg.norm(v) + _TINY
        u = rng.standard_normal(m)
        u /= np.linalg.norm(u) + _TINY
        Av = op.matvec(v)
        Atu = op.rmatvec(u)
        lhs = float(u @ Av)
        rhs = float(Atu @ v)
        denom = max(abs(lhs), abs(rhs), float(np.linalg.norm(Av)) * float(np.linalg.norm(u)), _TINY)
        res.append(abs(lhs - rhs) / denom)
    return (float(max(res)), [float(r) for r in res])

def symmetry_residual(op, seed=0, n_pairs=5):
    """THE SYMMETRY CERTIFICATE `adjoint_residual` is not (FM.399 / ENGINE FIX 2). A is symmetric iff

        uᵀ(A v) == vᵀ(A u)     for all u, v

    and this probes exactly that — `matvec` on BOTH sides, `rmatvec` NEVER touched (so a perfectly correct
    adjoint closure cannot launder a nonsymmetric A past it, which is precisely how the old
    `symmetry_check` field passed every nonsymmetric operator). Requires a SQUARE operator.

    Returns (worst_relative_residual, [per-pair residuals]) on `n_pairs` seeded unit pairs; deterministic
    given `seed`. HONEST GRAIN: finitely many probes cannot PROVE A = Aᵀ on the whole space (a random
    pair misses a symmetric-part-only defect with probability zero, but "probability zero" is not
    "impossible"); it is a discriminating, non-vacuous test that a nonsymmetric operator fails at O(1)
    — which the pre-fix guard could not do at all."""
    m, n = op.shape
    if m != n:
        raise ValueError(f'symmetry_residual: operator must be square, got {op.shape}')
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(n_pairs):
        v = rng.standard_normal(n)
        v /= np.linalg.norm(v) + _TINY
        u = rng.standard_normal(n)
        u /= np.linalg.norm(u) + _TINY
        Av = op.matvec(v)
        Au = op.matvec(u)
        lhs = float(u @ Av)
        rhs = float(v @ Au)
        denom = max(abs(lhs), abs(rhs), float(np.linalg.norm(Av)) * float(np.linalg.norm(u)), float(np.linalg.norm(Au)) * float(np.linalg.norm(v)), _TINY)
        res.append(abs(lhs - rhs) / denom)
    return (float(max(res)), [float(r) for r in res])

def _default_schedule(n, k, krylov):
    """The adaptive Krylov schedule: doubling from max(4k,20) up to a cap, with the FULL space as the
    final fallback for small n (guarantees dense-exactness there). `krylov` (if given) pins a single m."""
    if krylov is not None:
        return [min(int(krylov), n)]
    base = max(4 * k, 20)
    cap = n if n <= 256 else 256
    sched, m = ([], base)
    while m < cap:
        sched.append(m)
        m *= 2
    sched.append(cap)
    return sorted(set((min(s, n) for s in sched)))

def _adaptive_lanczos(hvp, n, k, seed, tol, schedule):
    """Run `lanczos_topk` on the symmetric operator `hvp` (R^n) over an increasing Krylov schedule,
    reusing the factorization via thick-restart `state=` (each step only runs the NEW HVPs). Stop when
    the worst per-pair RELATIVE residual r/|λ| ≤ tol, or the Krylov space is exhausted / the schedule
    ends. Returns (pairs, info) with the H34 self-certificate carried in `pairs` (each (λ, v, resid))."""
    state, pairs, worst = (None, None, np.inf)
    m_used = schedule[-1]
    for kry in schedule:
        pairs, state = lanczos_topk(hvp, n, k, seed=seed, krylov=kry, state=state, return_state=True)
        m_used = kry
        worst = max((r / (abs(l) + _TINY) for l, _v, r in pairs))
        if worst <= tol or state['exhausted']:
            break
    info = dict(m_eff=int(state['m_eff']), hvps=int(state['hvps']), exhausted=bool(state['exhausted']), krylov_final=int(m_used), worst_res_rel=float(worst), converged=bool(worst <= tol or state['exhausted']))
    return (pairs, info)

def _sign_fix(v):
    """Deterministic sign: the largest-|component| entry is made positive (the dense-build convention —
    a stable, sign-invariant-comparable vector)."""
    v = np.asarray(v, np.float64)
    k = int(np.argmax(np.abs(v)))
    return v * (1.0 if v[k] >= 0 else -1.0)

def top_singular(op, k=1, seed=0, tol=1e-08, krylov=None, n_seeds=3, seed_stride=100000, check_adjoint=True, adjoint_tol=1e-08):
    """The top-k SINGULAR triplets (σ, u, v) of `op` (R^n→R^m), MATRIX-FREE and self-certified.

    Method (the racer): the top right-singular vectors are the top eigenvectors of the Gram operator
    G(v) = Aᵀ(A v) (symmetric PSD, R^n), found by the certified `lanczos_topk`; then σ = ‖Av‖ and
    u = Av/‖Av‖. Each triplet carries:
      res_triplet_fwd = ‖A v − σ u‖/σ    → 0 BY CONSTRUCTION (u := Av/‖Av‖, σ := ‖Av‖).
      res_bind        = ‖Aᵀ u − σ v‖/σ   → 0 is the BINDING certificate (a genuine singular pair).
      res_sigma_gap   = |σ − √λ|/σ        → 0 is Ritz-vs-realized agreement (convergence).
      resid_eig       = ‖G v − λ v‖       → the raw `lanczos_topk` self-certificate.
    Determinism: fixed `seed` → identical Lanczos start → byte-identical result. `n_seeds` (≥1)
    independent seeds (stride `seed_stride`) must agree on the top vector to ≥1−1e-8, else `multiple`
    (a near-degenerate σ1≈σ2 top gap — the two bases legitimately resolve different vectors in the
    cluster).

    THE GUARD NOW RUNS FIRST AND REFUSES (ENGINE FIX 2; the pre-fix code ran the adjoint probe AFTER the
    primary Lanczos search — despite this docstring saying "first" — and never rejected anything at a
    threshold). The Gram operator IS `rmatvec ∘ matvec`, so a wrong `rmatvec` means the solver spectrally
    resolved a DIFFERENT operator than the caller thinks: that is a VOID read, not a reported number.
    `check_adjoint=True` (default) runs ⟨u,Av⟩ == ⟨Aᵀu,v⟩ BEFORE any HVP and raises `AdjointMismatch`
    when the worst relative residual exceeds `adjoint_tol` (1e-8). `check_adjoint=False` skips the guard
    entirely (the caller then owns the contract; `adjoint_worst` is None).

    Returns a dict:
      {singular_values, top_v, top_u, triplets[...], adjoint_worst, agree_min, restart_cos, multiple,
       converged, worst_res_rel, res_bind_worst, hvps, m_eff, k_eff, seed}."""
    m, n = op.shape
    schedule = _default_schedule(n, k, krylov)
    adj_worst = None
    if check_adjoint:
        adj_worst, _adj = adjoint_residual(op, seed=seed)
        if adjoint_tol is not None and adj_worst > float(adjoint_tol):
            raise AdjointMismatch(f"top_singular: rmatvec is not the adjoint of matvec (worst relative adjoint residual {adj_worst:.3e} > {float(adjoint_tol):.1e}). The Gram operator AᵀA the solver would diagonalize is NOT the caller's operator — the read is VOID. Fix the rmatvec closure (or pass check_adjoint=False to own the contract yourself).")
    counter = {'n': 0}

    def gram(v):
        counter['n'] += 1
        return op.rmatvec(op.matvec(v))

    def _one_seed(sd):
        c0 = counter['n']
        pairs, info = _adaptive_lanczos(gram, n, k, sd, tol, schedule)
        trips = []
        for lam, v, resid_eig in pairs:
            v = v / (np.linalg.norm(v) + _TINY)
            Av = op.matvec(v)
            sfwd = float(np.linalg.norm(Av))
            u = Av / (sfwd + _TINY)
            sig_eig = float(np.sqrt(max(lam, 0.0)))
            Atu = op.rmatvec(u)
            r_fwd = float(np.linalg.norm(Av - sfwd * u)) / (sfwd + _TINY)
            r_bind = float(np.linalg.norm(Atu - sfwd * v)) / (sfwd + _TINY)
            r_gap = abs(sfwd - sig_eig) / (sfwd + _TINY)
            trips.append(dict(sigma=sfwd, sigma_eig=sig_eig, lam=float(lam), v=v, u=u, res_triplet_fwd=r_fwd, res_bind=r_bind, res_sigma_gap=r_gap, resid_eig=float(resid_eig), res_rel_eig=float(resid_eig / (abs(lam) + _TINY))))
        info['hvps'] = counter['n'] - c0
        return (trips, info)
    prim, info = _one_seed(seed)
    v_top = _sign_fix(prim[0]['v'])
    restart_cos = []
    for i in range(1, max(1, n_seeds)):
        r_trips, _ri = _one_seed(seed + i * seed_stride)
        restart_cos.append(abs(float(v_top @ _sign_fix(r_trips[0]['v']))))
    agree_min = float(min(restart_cos)) if restart_cos else 1.0
    multiple = agree_min < 1.0 - 1e-08
    for t in prim:
        t['v'] = _sign_fix(t['v'])
        Av = op.matvec(t['v'])
        t['u'] = Av / (float(np.linalg.norm(Av)) + _TINY)
    return dict(singular_values=[t['sigma'] for t in prim], top_v=prim[0]['v'], top_u=prim[0]['u'], triplets=prim, adjoint_worst=None if adj_worst is None else float(adj_worst), agree_min=agree_min, restart_cos=restart_cos, multiple=bool(multiple), converged=bool(info['converged']), worst_res_rel=float(info['worst_res_rel']), res_bind_worst=float(max((t['res_bind'] for t in prim))), hvps=int(info['hvps']), m_eff=int(info['m_eff']), k_eff=len(prim), seed=int(seed))

def top_eigen(op, k=1, seed=0, tol=1e-08, krylov=None, n_seeds=3, seed_stride=100000, symmetry_check=True, symmetry_tol=1e-08, adjoint_tol=1e-08):
    """The top-k |λ| EIGENpairs of a SYMMETRIC operator `op` (R^n→R^n), MATRIX-FREE and self-certified
    by `lanczos_topk`'s exact residual resid = ‖A v − λ v‖ (the direct eigen certificate — no Gram
    squaring). Determinism + multi-seed agreement as in `top_singular`.

    THE SYMMETRY CERTIFICATE IS NOW REAL, RUNS FIRST, AND REFUSES (FM.399 / ENGINE FIX 2). The pre-fix
    `symmetry_check` ran `adjoint_residual` — which compares ⟨u,Av⟩ against ⟨Aᵀ_supplied·u, v⟩ and
    therefore validates the SUPPLIED `rmatvec` against `matvec`. With a CORRECT `rmatvec`, that identity
    holds for EVERY matrix, so every nonsymmetric operator passed, its `symmetry_worst` field reported
    ~1e-16, and the operator was fed to SYMMETRIC Lanczos anyway. `symmetry_worst` now carries
    `symmetry_residual` — uᵀAv vs vᵀAu, `matvec` on both sides, `rmatvec` never touched — the quantity
    the name always claimed. It runs BEFORE any spectral work and raises `NonSymmetricOperator` when the
    worst relative residual exceeds `symmetry_tol` (1e-8): symmetric Lanczos on a nonsymmetric operator is
    a VOID read, not a reported number. The FM.399 adjoint probe is still run and returned separately as
    `adjoint_worst` (honestly named for what it measures), raising `AdjointMismatch` past `adjoint_tol`
    when the operator supplies an rmatvec at all. `symmetry_check=False` skips BOTH guards (the caller
    then owns the contract; both fields are None).

    Returns {eigenvalues, top_v, pairs[...], symmetry_worst, adjoint_worst, symmetry_certified,
    agree_min, multiple, converged, resid_worst, hvps, m_eff, k_eff, seed}."""
    m, n = op.shape
    if m != n:
        raise ValueError(f'top_eigen: operator must be square, got {op.shape}')
    schedule = _default_schedule(n, k, krylov)
    sym_worst = adj_worst = None
    if symmetry_check:
        sym_worst, _s = symmetry_residual(op, seed=seed)
        if symmetry_tol is not None and sym_worst > float(symmetry_tol):
            raise NonSymmetricOperator(f"top_eigen: the operator is NOT symmetric (worst relative |uᵀAv − vᵀAu| residual {sym_worst:.3e} > {float(symmetry_tol):.1e}). Symmetric Lanczos (FM.393) assumes A = Aᵀ; its Ritz values on a nonsymmetric A are not the operator's eigenvalues — the read is VOID. Use `top_singular` (the Gram path is defined for any A), symmetrize the operator explicitly, or pass symmetry_check=False to own the contract yourself.")
        adj_worst, _a = adjoint_residual(op, seed=seed)
        if adjoint_tol is not None and adj_worst > float(adjoint_tol):
            raise AdjointMismatch(f"top_eigen: rmatvec is not the adjoint of matvec (worst relative adjoint residual {adj_worst:.3e} > {float(adjoint_tol):.1e}). The operator's own closures disagree — the read is VOID.")
    counter = {'n': 0}

    def av(v):
        counter['n'] += 1
        return op.matvec(v)

    def _one_seed(sd):
        c0 = counter['n']
        pairs, info = _adaptive_lanczos(av, n, k, sd, tol, schedule)
        out = []
        for lam, v, resid in pairs:
            v = v / (np.linalg.norm(v) + _TINY)
            out.append(dict(lam=float(lam), v=v, resid=float(resid), res_rel=float(resid / (abs(lam) + _TINY))))
        info['hvps'] = counter['n'] - c0
        return (out, info)
    prim, info = _one_seed(seed)
    v_top = _sign_fix(prim[0]['v'])
    restart_cos = []
    for i in range(1, max(1, n_seeds)):
        r_pairs, _ri = _one_seed(seed + i * seed_stride)
        restart_cos.append(abs(float(v_top @ _sign_fix(r_pairs[0]['v']))))
    agree_min = float(min(restart_cos)) if restart_cos else 1.0
    multiple = agree_min < 1.0 - 1e-08
    for t in prim:
        t['v'] = _sign_fix(t['v'])
    return dict(eigenvalues=[t['lam'] for t in prim], top_v=prim[0]['v'], pairs=prim, symmetry_worst=None if sym_worst is None else float(sym_worst), adjoint_worst=None if adj_worst is None else float(adj_worst), symmetry_certified=bool(symmetry_check), agree_min=agree_min, restart_cos=restart_cos, multiple=bool(multiple), converged=bool(info['converged']), resid_worst=float(max((t['resid'] for t in prim))), hvps=int(info['hvps']), m_eff=int(info['m_eff']), k_eff=len(prim), seed=int(seed))

def dense_top_singular(op, k=1):
    """Dense SVD of `op.to_dense()` → the top-k (σ, u, v) reference for the tie. Small-d only."""
    A = to_dense(op)
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    kk = min(k, S.shape[0])
    return [dict(sigma=float(S[i]), u=U[:, i].copy(), v=Vt[i].copy()) for i in range(kk)]

def dense_top_eigen(op, k=1):
    """Dense symmetric eig of `op.to_dense()` (symmetrized) → the top-k |λ| (λ, v) reference. Small-d."""
    A = to_dense(op)
    A = 0.5 * (A + A.T)
    w, V = np.linalg.eigh(A)
    order = np.argsort(-np.abs(w))[:min(k, w.shape[0])]
    return [dict(lam=float(w[i]), v=V[:, i].copy()) for i in order]

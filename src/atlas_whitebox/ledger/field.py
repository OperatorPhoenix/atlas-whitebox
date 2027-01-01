"""ledger/field.py — the freedom-field machinery (the [219] equation's ingredients).

The law form (derived on the [219] feasibility page BEFORE first use): at a certified rank-d
optimum θ* (∇L ≈ 0 by the certificate), the exact quadratic-model reachability of a margin
coordinate m with parameter sensitivity g = ∇_θ m under a loss tolerance ε is

    max |Δm|  s.t.  ½ δᵀH δ ≤ ε   =   √(2ε · gᵀH⁺g)        (g ∈ range(H); flat component → unbounded)

so the FIELD f(coord) = gᵀH⁺g over coordinates, from ONE Hessian, ORDERS the margin coordinates by
reachability AT A FIXED CAPACITY. That ordinal use is what [219] scored and it is what this module
supports.

**WITHDRAWN 2026-07-13 (floor audit, exploratory disclosed re-read; scratchpad H2_tau_ladder).**
This docstring previously claimed the field is "the arithmetic predictor of the across-init
reachable-spread census ([215]'s depth–loss decoupling, [216]/[217]'s drain, [218]'s pinning)".
That CROSS-CAPACITY claim is not supported and is contradicted by its own shipped lens:

  - [216]/[218] contain no Hessian, no eigenvalue and no floor. Their "freedom" is the across-init
    margin SPREAD (max−min over the certified optima per capacity). Those results are floor-free
    by construction and owe nothing to this field.
  - At the shipped floor (1e-6) the field ANTI-PREDICTS the measured drain: median f RISES ~1032×
    over d=4→49 while the measured spread FALLS ~46× (21.30 → 0.46 nats). The field's peak capacity
    is floor-MOBILE (d=49 at floors ≤1e-5; d=16 at 1e-4; d=8 only at floors ≥1e-3, which discard
    34–55% of |g|²). The cross-capacity trend is a near-floor eigenvalue pile-up: eigenvalues in
    (floor, 10·floor] go 11 (d=8) → 487 (d=49), each contributing (g·vᵢ)²/λᵢ at λ≈1e-6.
  - [219]'s ACTUAL scored claim — the fixed-capacity (d=8) coordinate ORDERING — is floor-stable:
    Spearman +0.612 identical from 1e-12 to 1e-5 (six orders), breaking only at ≥1e-3. At d=8 /
    1e-6 only 0.01% of |g|² is discarded and the ten smallest retained eigenvalues carry 0.35% of f.
    That law is mechanism, not artifact, and it is unaffected by this withdrawal.

**√(2εf) IS NOT A REACHABILITY CERTIFICATE ON THIS SUBSTRATE.** Every basin is INDEFINITE at every
capacity (genuine negatives 7–8 at d=4 → ~1235 at d=49 = 25.7% of the spectrum; λ_min ≈ −1e-5…−3e-5,
i.e. 10–30× the shipped floor IN MAGNITUDE), and the burn's own log shows the discarded mass q_floor
> 1e-9 for 379/379 coordinates at all four swept floors. Per FM.387 an indefinite H makes the
quadratic sublevel set NONCOMPACT: negative curvature can subsidise arbitrarily large positive-subspace
motion, so the retained-subspace number bounds nothing. Use it as an ORDINAL LENS at fixed capacity —
which is the only mode [219] scored — and never as a magnitude, a budget, or a cross-capacity law.
The eigenvalue floor is a LENS CHOICE; every consumer sweeps floors and prints the spectrum.

Consumers that read a MAGNITUDE off this field (e.g. a √(2ε·f̄) band used to define an event) inherit
that boundary and owe a band-sensitivity check, not a loss-equivalence interpretation.

  factored_loss_hessian — the exact fp64 loss Hessian in flattened (E, U) space (torch autograd
        through the identical weighted-CE loss; symmetric; may be indefinite at a nonconvex
        stationary point — the negative-eigenvalue census is part of the return).
  count_table_hessian — the SAME exact Hessian from the V×V count table alone (FM.248: the loss
        factors through C, so this IS factored_loss_hessian's value, ~491× cheaper and bandwidth-free
        — the [234] arm C lift, napkin 0b2; drop-in (H, info) twin).
  margin_sensitivity — g = ∇_θ (Z[x,a] − Z[x,b]) in closed form (assembled exactly, no autograd).
  freedom_field — eigendecompose H once; per coordinate and per eigenvalue floor: the retained
        f = Σ_{λ>floor} (g·vᵢ)²/λᵢ and the flat mass Σ_{λ≤floor} (g·vᵢ)² (unbounded quadratic
        motion when > 0).
  reachable_delta — √(2ε·f), the closed form per tolerance.

Type note: pure-array derivations + one autograd Hessian on declared toy substrates — ladder
machinery, not model-evidence reads. Gate: `--ledger-check` cells (9)/(10).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np

def factored_loss_hessian(E, U, x_all, y_all):
    """The exact loss Hessian in flattened θ = [E.ravel(), U.ravel()] space (fp64 autograd).
    Loss = cross_entropy(Z[x_all], y_all) with Z = E@U — byte-identical to the trainers' loss.
    Returns (H, info) with info = {sym_err, n_neg, min_eig, max_eig} (eigs of the symmetrized H)."""
    torch = _wb_import_optional('torch', extra='torch')
    V, d = E.shape
    theta = torch.tensor(np.concatenate([E.ravel(), U.ravel()]), requires_grad=True)
    xt = torch.as_tensor(np.asarray(x_all))
    yt = torch.as_tensor(np.asarray(y_all))

    def lossfn(th):
        Ee = th[:V * d].reshape(V, d)
        Uu = th[V * d:].reshape(d, V)
        return torch.nn.functional.cross_entropy((Ee @ Uu)[xt], yt)
    H = torch.autograd.functional.hessian(lossfn, theta).numpy()
    sym_err = float(np.max(np.abs(H - H.T)))
    Hs = 0.5 * (H + H.T)
    eigs = np.linalg.eigvalsh(Hs)
    info = {'sym_err': sym_err, 'n_neg': int((eigs < 0).sum()), 'min_eig': float(eigs[0]), 'max_eig': float(eigs[-1])}
    return (Hs, info)

def count_table_hessian(E, U, C):
    """The exact loss Hessian in flattened θ = [E.ravel(), U.ravel()] space, computed from the
    V×V bigram count table C ALONE (fp64 autograd double-backward; symmetrized; may be indefinite
    at a nonconvex stationary point — the negative-eigenvalue census is part of the return).

    THIS IS factored_loss_hessian's VALUE, NOT AN APPROXIMATION. FM.248: the ledger cross-entropy
    depends on the corpus only through the count table C, so the loss is
        L(θ) = −(1/N) Σ_{x,y} C[x,y] · log softmax(E@U)[x, y],   N = C.sum()
    which is the SAME scalar function of θ as the full-sample mean cross_entropy over the
    N = C.sum() (source, target) pairs — the two differ only in whether identical (x, y) pairs are
    summed once-with-a-weight or N-times-individually. Same scalar ⇒ same gradient ⇒ same Hessian.
    So this returns factored_loss_hessian's exact value from the (generally V×V) count table,
    ~491× cheaper (the sample axis is collapsed to the V×V grid before the double-backward).

    WHY THIS LIVES IN THE TOOLBOX (napkin 0b2): the full-sample form backprops through all N rows and
    is BANDWIDTH-BOUND — it saturates memory bandwidth and gains nothing from workers; the count-table
    form is bandwidth-free and PARALLELIZES freely across basins. Measured on the [234]/[220] substrate
    (49×49 table, 282624 samples): max|ΔH| ~1.3e-13 vs the full-sample form with 379/379 identical
    freedom-field ranks at every knot ([234] arm C tiecert); the s40 commitment prereg P0 re-verified
    the tie at 3.3e-13. On the indefinite substrate the field is an ORDINAL lens only (see this module's
    header) — count_table_hessian changes the assembly cost, never that discipline.

    Lifted VERBATIM (the θ pack, the count-table cross-entropy loss, the autograd Hessian, the fp64
    symmetrization) from probe_threecurves_s39.py::compact_hessian ([234] arm C). SIGNATURE
    NORMALIZATION vs the source: N is derived internally as C.sum() (the source passed it as an
    argument; it always equalled C.sum()), and the return is factored_loss_hessian's (H, info) pair
    (the source returned a bare H) so count_table_hessian is a drop-in twin — same contract, cheaper
    input.

    DOMAIN: C must be the (V, V) count table matching E's vocabulary (V from E.shape). A wrong-shaped
    C is a source defect — the loss factors through the (V, V) bigram grid only (FM.248) — and is a
    typed rejection, not a silent broadcast/wrong number, mirroring the a != b guard in
    margin_sensitivity. Returns (H, info) with info = {sym_err, n_neg, min_eig, max_eig}."""
    torch = _wb_import_optional('torch', extra='torch')
    V, d = E.shape
    C = np.asarray(C)
    if C.shape != (V, V):
        raise ValueError(f'count_table_hessian: C must be the {V}x{V} count table matching E (E is {V}x{d}, so V={V}); got C.shape={C.shape}. The ledger loss factors through the (V, V) bigram grid only -- see FM.248')
    theta = torch.tensor(np.concatenate([E.ravel(), U.ravel()]), requires_grad=True)
    Ct = torch.as_tensor(C)
    Nt = float(C.sum())

    def lossfn(th):
        Ee = th[:V * d].reshape(V, d)
        Uu = th[V * d:].reshape(d, V)
        Z = Ee @ Uu
        logp = Z - torch.logsumexp(Z, dim=1, keepdim=True)
        return -(Ct * logp).sum() / Nt
    H = torch.autograd.functional.hessian(lossfn, theta).numpy()
    sym_err = float(np.max(np.abs(H - H.T)))
    Hs = 0.5 * (H + H.T)
    eigs = np.linalg.eigvalsh(Hs)
    info = {'sym_err': sym_err, 'n_neg': int((eigs < 0).sum()), 'min_eig': float(eigs[0]), 'max_eig': float(eigs[-1])}
    return (Hs, info)

def margin_sensitivity(E, U, x, a, b):
    """g = ∇_θ (Z[x,a] − Z[x,b]) in flattened (E, U) space, closed form:
    ∂m/∂E[x,:] = U[:,a] − U[:,b];  ∂m/∂U[:,a] = E[x];  ∂m/∂U[:,b] = −E[x].

    DOMAIN: a != b. The two U columns are ASSIGNED, not accumulated, so at a == b the second
    assignment overwrites the first and returns gU[:, a] = −E[x] — a NONZERO sensitivity for an
    IDENTICALLY ZERO margin. Any downstream field/reachability read would then score real freedom
    on a coordinate that does not exist. FM.384 types this as a source defect, not a degenerate
    valid read; it is now a typed domain rejection rather than a silent wrong number."""
    if int(a) == int(b):
        raise ValueError(f'margin_sensitivity: a == b == {int(a)} is not a margin coordinate (m is identically 0, so grad m is identically 0); distinct output IDs are a domain condition -- see FM.384')
    V, d = E.shape
    g = np.zeros(V * d + d * V)
    gE = np.zeros((V, d))
    gE[x] = U[:, a] - U[:, b]
    gU = np.zeros((d, V))
    gU[:, a] = E[x]
    gU[:, b] = -E[x]
    g[:V * d] = gE.ravel()
    g[V * d:] = gU.ravel()
    return g

def freedom_field(H, G, floors):
    """Eigendecompose H once; for each sensitivity row g in G (K×P) and each eigenvalue floor:
    f = Σ_{λ>floor} (g·vᵢ)²/λᵢ (the retained curvature-weighted projection) and
    flat = Σ_{λ≤floor} (g·vᵢ)² (mass on the ≤floor subspace — unbounded in the quadratic model).
    Returns {floor: {"f": [K], "flat": [K]}}, plus the spectrum for the caller to print."""
    lam, V = np.linalg.eigh(H)
    GV = np.asarray(G) @ V
    out = {}
    for floor in floors:
        keep = lam > floor
        with np.errstate(divide='ignore', invalid='ignore'):
            inv = np.where(keep, 1.0 / lam, 0.0)
        f = (GV ** 2 * inv[None, :]).sum(axis=1)
        flat = (GV ** 2 * (~keep)[None, :]).sum(axis=1)
        out[floor] = {'f': f, 'flat': flat}
    return (out, lam)

def reachable_delta(f, eps):
    """The closed form: max |Δm| at loss tolerance ε in the quadratic model = √(2ε·f)."""
    return np.sqrt(2.0 * eps * np.asarray(f))

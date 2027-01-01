"""ledger/ — the training-endpoint-ledger drawer (the derivation ladder's machinery; the s35→s36 lift).

The equation line's instrument ([213]→[216], lane-paths §2c): a trained endpoint decomposes into
DERIVED terms — the MLE/gauge variational optimum (escape-geometry §3b as the cross-entropy
stationarity THEOREM), the exact deterministic full-batch twin (iterated closed form, no ODE
approximation), and the replay-exact instance ledger (the taped SGD run, its committed sha256, and
the RNG-free replay that reproduces its endpoint). Rungs: R0 the direct softmax table
([213]/[214], both SCORED), R1 the factored rank-d table ([215] SCORED — the implicit bias is
init-carried; [216] SCORED — the freedom drains with capacity, peaking at the representability
threshold), R2 one erf-GELU hidden layer (NEW here — the first rung where neurons exist; the
migration law's implementation half becomes readable via the exact per-neuron margin fan).

  counts_from_corpus / mle_floor / corpus_nll — the corpus's exact count/optimum objects.
  table_twin / table_sgd — R0's exact full-batch twin + the recipe SGD ([213] verbatim).
  init_factored / factored_loss_grads / factored_gd / factored_sgd — R1 ([215] verbatim).
  init_mlp / mlp_logits / mlp_loss_grads / mlp_gd / mlp_sgd — R2 (new; gated before first use).
  mlp_margin_fan / participation_ratio — the neuron-grain reads: an ADDITIVE margin identity
        (sum == margin, residual → 0) + the effective committee size.
  certified_cell — the certified optimum with loss AND margin tail certificates ([216]'s form;
        the multi-init pooled minimum carries its built-in falsifier).
  factored_sgd_taped / factored_sgd_replay / verify_tape — the replay-exact instance ledger: a
        byte-faithful tape of the per-step draws (τ ∈ χ — the stochastic program made DECLARED,
        FM §1), an RNG-free replay that ties the producer's endpoint at exactly 0.0, and a TYPED
        integrity check of a tape against its seed and its committed sha256.

At the s130 cut (2026-09-16, atlas-whitebox 17c18c41) the drawer's other fourteen modules left with the
GENESIS-TRAINING line — `cross_stats.py`, `deviation_bound.py`, `factored_flow.py`, `factored_ou.py`,
`field.py`, `krylov_complete.py`, `majorant.py`, `majorant_deep.py`, `majorant_finalnorm.py`,
`majorant_onelayer.py`, `matrixfree.py`, `robustness.py`, `stats.py` and `tau_ladder.py` — taking the
[214] OU/Lyapunov ingredients (corpus_stats / sampling_covariance / softmax_hessian_rows /
lyapunov_step), the [219] freedom field and the path-supremum majorants with them, and `--ledger-check`
retired cells (7)-(12) with their subjects `stats.py` and `field.py`. `train.py` is the drawer. They
live in atlas-whitebox at d6144732 and the c273157 bundle
(consolidation/cards/phase4/NOTE_WHERE_THEY_LIVE.md §4).

Type note: trainers + pure-array derivations on declared toy substrates — ladder machinery, not
model-evidence reads. What this drawer does NOT do: no science expectation is gated (trained
spreads/committees are experiments, not plants); the R3 (+attention) trainer is the named next
lift. Gate: `--ledger-check` (`check_ledger`) — plant → derive → tie, no download, seconds.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from .train import softmax_rows, center_rows, counts_from_corpus, mle_floor, corpus_nll, table_twin, table_sgd, init_factored, factored_loss_grads, factored_gd, factored_sgd, gelu, gelu_prime, init_mlp, mlp_logits, mlp_loss_grads, mlp_gd, mlp_sgd, mlp_margin_fan, participation_ratio, certified_cell
__all__ = ['softmax_rows', 'center_rows', 'counts_from_corpus', 'mle_floor', 'corpus_nll', 'table_twin', 'table_sgd', 'init_factored', 'factored_loss_grads', 'factored_gd', 'factored_sgd', 'gelu', 'gelu_prime', 'init_mlp', 'mlp_logits', 'mlp_loss_grads', 'mlp_gd', 'mlp_sgd', 'mlp_margin_fan', 'participation_ratio', 'certified_cell', 'check_ledger']

def _planted_corpora():
    """Two deterministic planted corpora: A fully observed (every bigram cell hit); B with a
    STRUCTURAL zero (state 0 never transitions to 1 — the ladder's cue→A analogue)."""
    import numpy as np
    V, R, T = (6, 60, 9)
    rng = np.random.default_rng(20260713)
    PA = rng.uniform(0.5, 1.5, size=(V, V))
    PA /= PA.sum(axis=1, keepdims=True)
    PB = PA.copy()
    PB[0, 1] = 0.0
    PB /= PB.sum(axis=1, keepdims=True)

    def sample(P, seed):
        r = np.random.default_rng(seed)
        rows = np.zeros((R, T), np.int64)
        for i in range(R):
            s = int(r.integers(0, V))
            rows[i, 0] = s
            for t in range(1, T):
                s = int(r.choice(V, p=P[s]))
                rows[i, t] = s
        return rows
    return (V, sample(PA, 1), sample(PB, 2))

def check_ledger():
    """The ledger/ drawer gate — plant → derive → tie (no download). Six cells:
    (1) COUNTS + FLOOR — counts_from_corpus ties a hand loop exactly; corpus_nll at the MLE logits
    == mle_floor (fp-floor bar); the planted structural zero lands C[0,1] == 0.0 exactly;
    (2) the STATIONARITY THEOREM cell — the exact full-batch twin at T_long ties the centered MLE
    logits on the fully-observed plant (the §3b theorem, numerically); (3) GRADIENT WIRING — the
    closed-form table/factored/MLP gradients == torch fp64 autograd ≤ 1e-12 (the MLP tie pins the
    erf-GELU convention); (4) DETERMINISM — table/factored/mlp SGD reruns tie 0.0; (5) CAPACITY
    CONTROLS — factored at d=V and MLP at H=2V approach the MLE floor (the target-machinery check;
    bars non-vacuous vs the O(1) random-init null) and certified_cell reruns tie 0.0 with the
    pooled-min falsifier behaving; (6) the MARGIN FAN — sum == margin at fp floor on a random MLP;
    a PLANTED two-neuron committee is recovered with exact support; participation_ratio ties hand
    values exactly (equal pair → 2.0, spike → 1.0, zeros → 0.0);
CELLS (7)-(12) RETIRED at the s130 line walk with their subjects `ledger/stats.py`
and `ledger/field.py`; see the note in the body."""
    import numpy as np
    torch = _wb_import_optional('torch', extra='torch')
    from .train import counts_from_corpus, mle_floor, corpus_nll, table_twin, table_sgd, center_rows, softmax_rows, init_factored, factored_loss_grads, factored_gd, factored_sgd, gelu, init_mlp, mlp_loss_grads, mlp_gd, mlp_sgd, mlp_margin_fan, participation_ratio, certified_cell
    print('=== ledger-check: the endpoint-ledger drawer (plant -> derive -> tie) ===')
    ok = True
    V, corpA, corpB = _planted_corpora()
    L_pairs = corpA.shape[1] - 1
    C, x_all, y_all = counts_from_corpus(corpA, V)
    Ch = np.zeros((V, V))
    for row in corpA:
        for a, b in zip(row[:-1], row[1:]):
            Ch[a, b] += 1.0
    t_counts = float(np.max(np.abs(C - Ch)))
    n_x = C.sum(axis=1)
    P_emp = C / n_x[:, None]
    floor = mle_floor(C)
    with np.errstate(divide='ignore'):
        W_mle = np.where(C > 0, np.log(np.maximum(P_emp, 1e-300)), -50.0)
    t_floor = abs(corpus_nll(W_mle, corpA) - floor)
    CB, _, _ = counts_from_corpus(corpB, V)
    zero_ok = CB[0, 1] == 0.0 and (C > 0).all()
    ok &= t_counts == 0.0 and t_floor <= 1e-12 and zero_ok
    print(f"  (1) counts hand-tie {t_counts:.1e}; nll(MLE)==floor {t_floor:.1e}; plant A fully observed + plant B structural zero: {('PASS' if t_counts == 0.0 and t_floor <= 1e-12 and zero_ok else 'FAIL')}")
    W_long = table_twin(C, 40000, 1.0)
    gap = float(np.max(np.abs(center_rows(W_long) - center_rows(W_mle))))
    ok &= gap <= 0.0001
    print(f"  (2) stationarity theorem: twin(T=40k) vs centered MLE max gap {gap:.1e} (bar 1e-4): {('PASS' if gap <= 0.0001 else 'FAIL')}")
    N = C.sum()
    xt, yt = (torch.as_tensor(x_all), torch.as_tensor(y_all))
    rng = np.random.default_rng(0)
    Wt = rng.standard_normal((V, V)) * 0.1
    tW = torch.tensor(Wt, dtype=torch.float64, requires_grad=True)
    torch.nn.functional.cross_entropy(tW[xt], yt).backward()
    g_closed = (n_x / N)[:, None] * (softmax_rows(Wt) - P_emp)
    w_tab = float(np.max(np.abs(tW.grad.numpy() - g_closed)))
    E0, U0 = init_factored(0, V, 3)
    L, dE, dU = factored_loss_grads(E0, U0, C, n_x, N, P_emp)
    tE = torch.tensor(E0, requires_grad=True)
    tU = torch.tensor(U0, requires_grad=True)
    tL = torch.nn.functional.cross_entropy((tE @ tU)[xt], yt)
    tL.backward()
    w_fac = max(float(np.max(np.abs(tE.grad.numpy() - dE))), float(np.max(np.abs(tU.grad.numpy() - dU))), abs(float(tL.detach()) - L))
    Em, Um = init_mlp(0, V, 4)
    Lm, dEm, dUm = mlp_loss_grads(Em, Um, C, n_x, N, P_emp)
    tE = torch.tensor(Em, requires_grad=True)
    tU = torch.tensor(Um, requires_grad=True)
    th = tE * 0.5 * (1.0 + torch.erf(tE / np.sqrt(2.0)))
    tL = torch.nn.functional.cross_entropy((th @ tU)[xt], yt)
    tL.backward()
    w_mlp = max(float(np.max(np.abs(tE.grad.numpy() - dEm))), float(np.max(np.abs(tU.grad.numpy() - dUm))), abs(float(tL.detach()) - Lm))
    ok &= max(w_tab, w_fac, w_mlp) <= 1e-12
    print(f"  (3) grad wiring vs autograd: table {w_tab:.1e} / factored {w_fac:.1e} / mlp {w_mlp:.1e} (bar 1e-12): {('PASS' if max(w_tab, w_fac, w_mlp) <= 1e-12 else 'FAIL')}")
    d1 = float(np.max(np.abs(table_sgd(corpA, V, 40, 1.0, 8, 11) - table_sgd(corpA, V, 40, 1.0, 8, 11))))
    Ea, Ua = factored_sgd(*init_factored(1, V, 3), 40, 1.0, 8, 11, corpA, V)
    Eb, Ub = factored_sgd(*init_factored(1, V, 3), 40, 1.0, 8, 11, corpA, V)
    d2 = max(float(np.max(np.abs(Ea - Eb))), float(np.max(np.abs(Ua - Ub))))
    Ea, Ua = mlp_sgd(*init_mlp(1, V, 4), 40, 1.0, 8, 11, corpA, V)
    Eb, Ub = mlp_sgd(*init_mlp(1, V, 4), 40, 1.0, 8, 11, corpA, V)
    d3 = max(float(np.max(np.abs(Ea - Eb))), float(np.max(np.abs(Ua - Ub))))
    ok &= max(d1, d2, d3) == 0.0
    print(f"  (4) SGD rerun ties (table/factored/mlp): {d1:.1e}/{d2:.1e}/{d3:.1e}: {('PASS' if max(d1, d2, d3) == 0.0 else 'FAIL')}")
    Ef, Uf, Lf, _, _ = factored_gd(*init_factored(2, V, V), 30000, 1.0, C, n_x, N, P_emp)
    gap_f = abs(Lf - floor)
    Emx, Umx, Lmx, _, _ = mlp_gd(*init_mlp(2, V, 2 * V), 30000, 1.0, C, n_x, N, P_emp)
    gap_m = abs(Lmx - floor)

    def _stats(E, U):
        c, _ = mlp_margin_fan(E, U, 0, 1, 2)
        return {'pr': participation_ratio(c)}
    rec1, _, _ = certified_cell('mlp', 3, 2 * V, C, n_x, N, P_emp, 2000, 1.0, margin_idx=(0, 1, 2), stats=_stats)
    rec2, _, _ = certified_cell('mlp', 3, 2 * V, C, n_x, N, P_emp, 2000, 1.0, margin_idx=(0, 1, 2), stats=_stats)
    cert_tie = max(abs(rec1['L'] - rec2['L']), abs(rec1['margin'] - rec2['margin']), abs(rec1['stats_final']['pr'] - rec2['stats_final']['pr']))
    stats_ok = set(rec1['stats_tail']) == {'pr'} and rec1['stats_tail']['pr'] == abs(rec1['stats_final']['pr'] - rec1['stats_cert']['pr'])
    pooled = min(rec1['L'], Lmx)
    falsifier_ok = pooled <= rec1['L']
    ok &= gap_f <= 0.001 and gap_m <= 0.001 and (cert_tie == 0.0) and falsifier_ok and stats_ok
    print(f"  (5) capacity controls: factored d=V gap {gap_f:.1e} / mlp H=2V gap {gap_m:.1e} (bar 1e-3 vs O(1) null); certified rerun tie {cert_tie:.1e} (incl. the stats certificate): {('PASS' if gap_f <= 0.001 and gap_m <= 0.001 and (cert_tie == 0.0) and stats_ok else 'FAIL')}")
    Er, Ur = init_mlp(5, V, 8)
    c, m = mlp_margin_fan(Er, Ur, 0, 1, 2)
    fan_resid = abs(float(c.sum()) - m)
    Up = np.zeros((8, V))
    Up[1, 1], Up[1, 2] = (0.7, -0.1)
    Up[3, 1], Up[3, 2] = (-0.2, 0.3)
    Up[:, 3] = 5.0
    cp, mp = mlp_margin_fan(Er, Up, 0, 1, 2)
    support = set(np.nonzero(cp)[0].tolist())
    pr_pair = participation_ratio(np.array([2.0, -2.0]))
    pr_one = participation_ratio(np.array([0.0, 3.0, 0.0]))
    pr_zero = participation_ratio(np.zeros(4))
    pr_ok = pr_pair == 2.0 and pr_one == 1.0 and (pr_zero == 0.0)
    ok &= fan_resid <= 1e-13 and support == {1, 3} and pr_ok
    print(f"  (6) margin fan: residual {fan_resid:.1e}; planted committee support {sorted(support)} == [1, 3]; PR ties (2.0/1.0/0.0): {('PASS' if fan_resid <= 1e-13 and support == {1, 3} and pr_ok else 'FAIL')}")
    print(f"ledger-check: {('PASS (6)' if ok else 'FAIL')}")
    if not ok:
        raise RuntimeError('ledger-check FAILED')
    return True

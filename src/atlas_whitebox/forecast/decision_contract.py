"""forecast/decision_contract.py -- THE LAST-LAYER DECISION CONTRACT: ITS ROWS, ITS FEASIBILITY, ITS LEAST CHANGE, ITS
WRITE-SPACE COST, ITS TYPED RETURN AND ITS TWO ENDPOINTS (A19, lane ROW12, 2026-11-19; row 1 of
relic/docs/working/edit-calculus-a17/DERIVATION_PLAN_V4.md section 2, E1, V3's A1.1 to A1.10 with V4's re-typings).

THE OBJECT. A change Delta of the LAST MLP's write rows on a support J (|J| x D; the down projection's columns j in J) on
a decoder whose readout has no final-norm shift and no head bias. By FM.54 and FM.130 every comparison of the greedy read at
a listed position p is affine in Delta: g_vu . (R_p + a_p|J Delta) = b_{p,vu} + <a_p|J^T g_vu, Delta>_F, with g_vu =
P_f(gamma_f (.) (U_v - U_u)) (P_f = I for RMSNorm, the centring for a LayerNorm with zero shift) and b_{p,vu} = g_vu . R_p;
the normalization's positive scale leaves every sign (Lean first_max_positive_scale, NormalizedObservation.lean 186). An
event holds exactly when its rows do (FM.116: strict against lower indices): a TARGET (p, v), a PROTECTION (p, w_p), a
CLASS (p, C) through ONE declared witness branch v in C against every u outside C (the shape of Codex's
chess_editor_math.class_comparison_rows; one branch, A1.8). A reserve kappa >= 0 per comparison; a row is strict exactly
when u < v and kappa = 0. Each row's typed form is the affine owner's {coefficients, bias, strict}.

THE PARTS (V4 row 1):
  1a read_last_layer / declared   R_p and a_p from ONE backend.recon; U, gamma_f, beta through recovered/readout.Readout.
                                  from_backend; the no-head-bias premise through backends.unembed_bias (None, else a
                                  refusal); comparisons and exact_rows: the typed rows in exact dyadics, the Hadamard Gram
                                  G_kl = (a_pk|J . a_pl|J)(g_k . g_l) of A1.2, budget_screen (A1.3 (ii)).
  1b feasibility                  geometry/exact_affine_feasibility.certify on the K-dimensional reduced system (small K
                                  only: Fourier-Motzkin), its EMPTY multipliers replayed by exact_affine_feasibility.verify
                                  on the FULL rows (dimension |J| D; the receipt route conditional_source_rows.certify
                                  takes); a FEASIBLE witness mapped to Delta and re-checked against EVERY rival (A1.3 (i)).
                                  ABOVE fm_limit (Plan 3 S-C4.3, lane P3C, 2026-11-22; WALL19 W3, NOT A WALL): the reduced
                                  rows homogenized with a scale row and decided by the owned Gordan loop
                                  construct/exact_cell_sign.nominate (a float LP proposes a strict point or a Gordan
                                  support; the support is solved exactly by geometry/exact_homogeneous_feasibility.
                                  _exact_gordan_on_support), its answer re-typed as the affine owner's receipt and replayed
                                  by verify (`_nominated`); what that does not settle stays UNRESOLVED, never infeasible.
  1c least change                 forecast/least_euclidean (the lift of Codex's derive_output_geometry.certify loop body and
                                  continuation_moving_bundle.inequality_step) on the reduced Gram, thresholds -b'.
  1d write_space                  the write-space cost c(Delta) = sum_{q in Ref} ||a_q Delta||^2: rows mapped by Q^+
                                  (A1.5), G^Q_kl = P_{pk pl} (g_k . g_l), P = A_Ref Q^+ A_Ref^T the projector onto
                                  range(A_Ref), Q^+ A_Ref^T = A_Ref^T (A_Ref A_Ref^T)^+, one exact factorization of the
                                  smaller Gram. WHAT IS PROVED WHERE (corrected A19, lane REPLAN5's reading, checked at
                                  the lines): full-model-topology-recovery/SHARED_ROUTE_CONSUMER_DERIVATION.md SR5
                                  (lines 125-159, 2026-10-30) proves the least-norm preimage eta_min = D C Gamma^+ p and
                                  its energy p^T Gamma^+ p for a POSITIVE-DEFINITE metric D^-1 (D = diag(l, 1/delta) > 0,
                                  its lines 67 and 104; Gamma = C^T D C, line 97, may be singular, the metric may not),
                                  and the inverse-free test of an energy bound, [[K, p^T], [p, G]] positive
                                  semidefinite exactly when p is in range(G) and p^T G^+ p <= K (a generalized Schur
                                  complement, valid for a singular G). So SR5 covers the Frobenius metric (Q = I) and a
                                  nonsingular Q only. The SINGULAR write-space metric (|Ref| < |J|, or dependent
                                  reference activations), its range premise (every listed a_p in range(Q), true because
                                  each listed position is in Ref) and the projector P = A_Ref A_Ref^+ are V3's own
                                  (DERIVATION_PLAN_V3.md A1.5 (ii) to (iv')), checked by REPLAN19's planted check P
                                  (399 cases) and by this gate's cells R3 and R5. Here the pseudoinverse is
                                  F (F^T S F)^-1 F^T on an exact basis F of range(S), solved by atlas.linear_packets.
                                  LinearSystem (no float pseudoinverse).
  1e the return (record)          the solve verdict (FEASIBLE / EMPTY / UNRESOLVED), the editor review's status (one of
                                  the fifteen, chess-mundane-mastery/NFE_PROPOSAL_REVIEW.md line 184), the proof book's
                                  disposition (one of FM 10.15.5's nine) and FM 10.15.5's seven parts; UNRESOLVED is never
                                  reported as impossible (relic/core/proofs/repair-loop.md line 40). The first owner that
                                  returns that record (FM 13.12 item 9).
  1f served                       construct/native_llama_cache.NativeLlama on the stored words: the only new code is the
                                  adapter that writes the edited down_proj words into its weight map (served_weights).
                                  An event's row is served at its TOKEN position in its own prompt, one call a prompt,
                                  on one sequence and on a stacked or from_records read (Plan 3, lane P3I).
  endpoint                        V4 E1 (t): the change as a graft list [(L, j, Delta_j)] under harness.loop.grafted_write,
                                  the edited copy re-read by backend.recon; every listed event recomputed there; every write
                                  below the edited layer and the edited layer's activation byte-identical (the bit-identity
                                  half of control/cancellation.injection_certificate's clause (C), as a check; that
                                  function is NOT called: its clauses (A) and (C) assert the margin and argmax HELD).
  S-C4.2 stack, split,            (Plan 3, lane P3C, 2026-11-22) many prompts: per-prompt reads of one readout stacked
         endpoint_each            into one LastLayer (a row is a (prompt, position) pair; the float logits stacked with
                                  them, so the working set never falls back to V exact products a row), a stacked contract
                                  cut into per-prompt contracts, the endpoint run per prompt on its own recon.
  S-C4.8 from_records,            (Plan 3, lane P3C; WALL19 W4 and W5; P3PASS4 rows 4 and 5) the 8B's route, no resident
         edited_getter,           model and no hook: one LastLayer a prompt from backends/llama_stream.LayerOuterExecutor's
         getter_endpoint,         clean records; the edited copy as a GETTER serving W + DS for the edited down projection;
         executor_endpoint,       re-read by backends.llama._recon_core one prompt at a time (getter_endpoint: W5's tie to
         stored_columns           `endpoint`'s grafted_write run) or by a second executor over a family (executor_endpoint);
                                  the stored words through geometry/stored_word (stored_columns).
REFUSALS (raises, ContractRefusal): a head bias, a final-norm shift (kappa_vu != 0), a layer that is not the last, a
support outside the MLP, a malformed event. GPT-2 is refused by its final shift.
NONCLAIMS. Exact decisions of the declared float64 account (real arithmetic on the stored floats), never of the served
float32 or bfloat16 arithmetic, which 1f computes from the weights at the listed positions only; protection beyond the
listed positions is E3's (a ball at R_p), not claimed here; one class branch, never the least over the union. A
nominated EMPTY above fm_limit is the affine owner's replayed obstruction; a Gordan combination of the strict relaxation
that puts no weight on the scale row or on a strict row is refused by that replay and stays UNRESOLVED. The executor
route's reads (from_records) tie _recon_core's within float tolerance (its gate, G-603), not bit for bit: its decisions
are exact on ITS float64 read. The write-space reference holds the design's positions only: a held-out family's rows
are refused (held_out).
Gate: --decision-contract-check.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from fractions import Fraction as Q
import numpy as np
AF = _wb_from_optional_one('atlas_whitebox.geometry', 'exact_affine_feasibility', extra='optional')
LinearSystem = _wb_from_optional_one('atlas_whitebox.atlas.linear_packets', 'LinearSystem', extra='optional')
from . import least_euclidean as LE
LAW = 'last-layer-decision-contract/v1'
STATUSES = ('already-satisfied', 'no-applicable-class-comparison', 'unsupported-contact', 'retention-required', 'read-contract-infeasible', 'exact-affine-family-infeasible', 'ray-infeasible', 'numerical-unresolved', 'bounded-search-exhausted', 'rounded-away', 'forecast-target-failed', 'forecast-protection-failed', 'native-mismatch', 'native-constraint-failed', 'accepted-finite-native')
DISPOSITIONS = ('INFEASIBLE', 'ILL_CONDITIONED', 'TANGENT_ONLY', 'BOUND_SAFE', 'EXACT_FORECAST', 'BRACKETED', 'REALIZED', 'RIGHT_CENSORED', 'VOID')

class ContractRefusal(ValueError):
    """A refused premise of the contract (typed by its code)."""

    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')

def _q(x):
    if isinstance(x, Q):
        return x
    if isinstance(x, (int, np.integer)):
        return Q(int(x))
    if isinstance(x, (float, np.floating)):
        if not np.isfinite(x):
            raise ContractRefusal('non-finite', 'a stored float is not finite')
        return Q(float(x))
    return Q(x)

def _dot(a, b):
    return sum((x * y for x, y in zip(a, b)), Q(0))

class LastLayer:
    """The unedited read the contract is built on: U [V, D], gamma [D], center, eps, the final residual R [T, D], the last
    MLP's activation A [T, M] and its layer index. Float64 arrays (a backend read; their exact values are used) or
    nested lists of Fractions (an exact plant). Exact accessors are cached; floats are kept for enclosures only."""

    def __init__(self, U, gamma, R, A, *, center, eps, layer, readout=None, logits=None, ids=None, name='declared', positions=None, segments=None):
        self.exact_plant = not isinstance(U, np.ndarray)
        self.U, self.gamma, self.R, self.A = (U, gamma, R, A)
        self.center, self.eps, self.layer, self.readout = (bool(center), eps, int(layer), readout)
        self.logits, self.ids, self.name = (logits, ids, name)
        self.V, self.D = (len(U), len(gamma))
        self.T, self.M = (len(R), len(A[0]))
        if len(U[0]) != self.D or len(R[0]) != self.D or len(A) != self.T:
            raise ContractRefusal('shape', 'U [V, D], gamma [D], R [T, D], A [T, M]')
        self.positions = list(range(self.T)) if positions is None else [int(p) for p in positions]
        if len(self.positions) != self.T:
            raise ContractRefusal('shape', 'one prompt position a row')
        self.segments = segments
        self._g = [_q(x) for x in gamma]
        self._U, self._R, self._A = ({}, {}, {})

    def segment_of(self, row):
        """S-C4.2: (part, the part's own row) of a row; a read that is not stacked is its own part 0."""
        row = int(row)
        if not 0 <= row < self.T:
            raise ContractRefusal('position', f"row {row} outside the read's {self.T}")
        for i, s in enumerate(self.segments or [{'offset': 0, 'rows': self.T}]):
            if s['offset'] <= row < s['offset'] + s['rows']:
                return (i, row - s['offset'])
        raise ContractRefusal('position', f'row {row} is in no part')

    def at(self, part, position):
        """S-C4.2: the row holding prompt `part`'s position `position`; refuses a position the read does not hold."""
        s = (self.segments or [{'offset': 0, 'rows': self.T, 'positions': self.positions}])[int(part)]
        if int(position) not in s['positions']:
            raise ContractRefusal('position', f'part {part} holds no row at position {position}')
        return s['offset'] + s['positions'].index(int(position))

    def U_q(self, k):
        if k not in self._U:
            self._U[k] = [_q(x) for x in self.U[k]]
        return self._U[k]

    def R_q(self, p):
        if p not in self._R:
            self._R[p] = [_q(x) for x in self.R[p]]
        return self._R[p]

    def A_q(self, p, J):
        key = (p, tuple(J))
        if key not in self._A:
            self._A[key] = [_q(self.A[p][j]) for j in J]
        return self._A[key]

    def g(self, v, u):
        """g_vu = P_f(gamma (.) (U_v - U_u)), exact."""
        Uv, Uu, ga = (self.U_q(v), self.U_q(u), self._g)
        w = [gi * (a - b) for gi, a, b in zip(ga, Uv, Uu)]
        if self.center:
            m = sum(w, Q(0)) / len(w)
            w = [x - m for x in w]
        return w

    def y(self, x):
        """The numerator point gamma (.) P_f x of a residual x (exact): every logit's sign-carrying part."""
        x = [_q(t) for t in x]
        if self.center:
            m = sum(x, Q(0)) / len(x)
            x = [t - m for t in x]
        return [gi * t for gi, t in zip(self._g, x)]

def read_last_layer(backend, model, ids, *, layer=None, name=None):
    """1a's read: ONE backend.recon; the readout through recovered/readout.Readout.from_backend; the premise kappa_vu = 0
    as beta None (Readout.declared turns an all-zero beta into None) AND backends.unembed_bias(model) None."""
    from ..recovered.readout import Readout
    ub = backend.unembed_bias(model)
    if ub is not None:
        raise ContractRefusal('head-bias', 'the readout carries a head bias: kappa_vu != 0 (backends.unembed_bias)')
    ro = Readout.from_backend(backend, model)
    if ro.beta is not None:
        raise ContractRefusal('final-norm-shift', 'the final norm has a shift beta: kappa_vu != 0 (C99; GPT-2 refused)')
    logits, resid, writes, internals = backend.recon(model, list(ids))
    last = max(internals)
    if layer is not None and int(layer) != last:
        raise ContractRefusal('not-last-layer', f"the contract is the LAST MLP's (layer {last}); {layer} was asked")
    A = np.asarray(internals[last]['act'], np.float64)
    R = np.asarray(resid, np.float64)
    return LastLayer(ro.U, ro.gamma, R, A, center=ro.center, eps=ro.eps, layer=last, readout=ro, logits=np.asarray(logits, np.float64), ids=list(ids), name=name or getattr(backend, 'name', 'model'))

def declared(U, gamma, R, A, *, center=False, eps=Q(1, 10 ** 6), layer=0, name='planted'):
    """An exact plant (Fractions or ints): the readout and the read the contract needs, nothing else."""
    q = lambda M: [[_q(x) for x in row] for row in M]
    return LastLayer(q(U), [_q(x) for x in gamma], q(R), q(A), center=center, eps=_q(eps), layer=layer, name=name)

def first_max(LL, x, *, exact_all=None):
    """The greedy read at a residual x (exact Fractions), decided exactly: the first index of the maximum of U y,
    y = gamma (.) P_f x (FM.116's tie rule). On a float64 readout a float enclosure (recovered/readout.logit_box over an
    outward box of y, recovered/native_bounds.float_dn / float_up) names the candidates and exact Fractions decide among
    them; on an exact plant (or exact_all=True) every token is evaluated exactly. Returns {"token", "candidates",
    "top_value", "runner_gap" (exact top minus the best other among the candidates, or the enclosure's lower gap)}."""
    y = LL.y(x)
    if exact_all is None:
        exact_all = LL.exact_plant or LL.readout is None
    if exact_all:
        vals = [_dot(LL.U_q(k), y) for k in range(LL.V)]
        top = max(vals)
        tok = vals.index(top)
        others = [v for k, v in enumerate(vals) if k != tok]
        return {'token': tok, 'candidates': LL.V, 'top_value': top, 'runner_gap': top - max(others) if others else None}
    from ..recovered.readout import logit_box
    float_dn = _wb_from_optional_one('atlas_whitebox.recovered.native_bounds', 'float_dn', extra='optional')
    float_up = _wb_from_optional_one('atlas_whitebox.recovered.native_bounds', 'float_up', extra='optional')
    ylo = np.array([float_dn(t) for t in y], np.float64)
    yhi = np.array([float_up(t) for t in y], np.float64)
    lo, hi = logit_box(LL.readout, ylo, yhi, engine='fixed')
    lo, hi = (np.asarray(lo).reshape(-1), np.asarray(hi).reshape(-1))
    cand = np.flatnonzero(hi >= lo.max())
    vals = {int(k): _dot(LL.U_q(int(k)), y) for k in cand}
    top = max(vals.values())
    tok = min((k for k, v in vals.items() if v == top))
    rest = [v for k, v in vals.items() if k != tok]
    out_gap = float(lo[tok] - np.max(np.where(np.isin(np.arange(LL.V), cand), -np.inf, hi))) if len(cand) < LL.V else None
    gaps = ([top - max(rest)] if rest else []) + ([Q(out_gap)] if out_gap is not None and np.isfinite(out_gap) else [])
    return {'token': tok, 'candidates': int(len(cand)), 'top_value': top, 'runner_gap': min(gaps) if gaps else None}

def edited_residual(LL, p, J, Delta):
    """R_p + a_p|J Delta, exact (Delta: |J| rows of D Fractions)."""
    a = LL.A_q(p, J)
    Rp = LL.R_q(p)
    return [r + sum((a[i] * Delta[i][c] for i in range(len(J))), Q(0)) for c, r in enumerate(Rp)]

def contract(*, targets=(), protections=(), classes=(), support, reserve=0, reserves=None, name='contract'):
    """A declared contract. targets [(p, v)]; protections [(p, w)] (w None: the base greedy output at p, read exactly);
    classes [(p, C, witness)]; support J; reserve kappa (default for every comparison) and reserves {(p, v, u): kappa}."""
    J = [int(j) for j in support]
    if not J or len(set(J)) != len(J):
        raise ContractRefusal('support', 'a nonempty support of distinct neurons')
    kap = _q(reserve)
    if kap < 0:
        raise ContractRefusal('reserve', 'a reserve is nonnegative')
    ev = []
    for p, v in targets:
        ev.append({'kind': 'target', 'pos': int(p), 'token': int(v)})
    for p, w in protections:
        ev.append({'kind': 'protect', 'pos': int(p), 'token': None if w is None else int(w)})
    for p, C, wit in classes:
        C = sorted({int(c) for c in C})
        if int(wit) not in C:
            raise ContractRefusal('class-witness', 'the witness branch is a member of its class')
        ev.append({'kind': 'class', 'pos': int(p), 'token': int(wit), 'class': C})
    if not ev:
        raise ContractRefusal('events', 'a contract lists at least one event')
    return {'law': LAW + '/contract', 'name': name, 'events': ev, 'support': J, 'reserve': kap, 'reserves': {tuple(map(int, k)): _q(x) for k, x in (reserves or {}).items()}}

def admit(LL, C):
    """Bind a contract to a read: positions, tokens and support in range; protections without a token read exactly."""
    J = C['support']
    if min(J) < 0 or max(J) >= LL.M:
        raise ContractRefusal('support', f"neurons outside the last MLP's width {LL.M}")
    out = []
    for e in C['events']:
        if not 0 <= e['pos'] < LL.T:
            raise ContractRefusal('position', f"position {e['pos']} outside the read's {LL.T}")
        e = dict(e)
        if e['kind'] == 'protect' and e['token'] is None:
            e['token'] = first_max(LL, LL.R_q(e['pos']))['token']
        if not 0 <= e['token'] < LL.V or any((not 0 <= c < LL.V for c in e.get('class', ()))):
            raise ContractRefusal('token', 'a token outside the vocabulary')
        out.append(e)
    return dict(C, events=out)

def comparisons(LL, C, *, rivals=None, extra=()):
    """The comparisons (p, v, u, strict, kappa, event index) of every event against its rivals: every token (rivals None)
    or a working set (rivals = k: the k best rivals by the unedited read's float logits, plus `extra`)."""
    comps, seen = ([], set())
    for ei, e in enumerate(C['events']):
        p, v = (e['pos'], e['token'])
        outside = set(e['class']) if e['kind'] == 'class' else {v}
        if rivals is None:
            pool = [u for u in range(LL.V) if u not in outside]
        else:
            if LL.logits is not None:
                order = np.argsort(-np.asarray(LL.logits[p], np.float64), kind='stable')
            else:
                order = np.argsort([-float(_dot(LL.U_q(k), LL.y(LL.R_q(p)))) for k in range(LL.V)], kind='stable')
            pool = [int(u) for u in order if int(u) not in outside][:int(rivals)]
            pool += [u for ee, u in extra if ee == ei and u not in pool and (u not in outside)]
        for u in pool:
            if (ei, u) in seen:
                continue
            seen.add((ei, u))
            kap = C['reserves'].get((p, v, u), C['reserve'])
            comps.append({'event': ei, 'pos': p, 'v': v, 'u': int(u), 'kappa': kap, 'strict': u < v and kap == 0})
    return comps

def exact_rows(LL, C, comps):
    """1a's rows: for each comparison g_vu (D), b' = g_vu . R_p - kappa, strict; and the activation table on J."""
    J = C['support']
    rows = []
    for c in comps:
        g = LL.g(c['v'], c['u'])
        b = _dot(g, LL.R_q(c['pos']))
        rows.append(dict(c, g=g, b=b, bprime=b - c['kappa']))
    return rows

def position_kernel_euclid(LL, J, positions):
    """K[p][q] = a_p|J . a_q|J, exact, and the maps m_p = a_p|J (the Frobenius cost's)."""
    acts = {p: LL.A_q(p, J) for p in positions}
    K = {(p, q): _dot(acts[p], acts[q]) for p in positions for q in positions}
    return (K, acts)

def hadamard_gram(rows, K):
    """A1.2: G_kl = K[p_k][p_l] (g_k . g_l), exact (the Frobenius product of two rank-one rows when K is Euclidean)."""
    n = len(rows)
    gg = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            v = K[rows[i]['pos'], rows[j]['pos']]
            x = v * _dot(rows[i]['g'], rows[j]['g']) if v != 0 else Q(0)
            gg[i][j] = gg[j][i] = x
    return gg

def full_rows(rows, LL, J):
    """The FULL typed rows over vec(Delta) (dimension |J| D, row-major by neuron), for the affine owner's verify."""
    out = []
    for r in rows:
        a = LL.A_q(r['pos'], J)
        out.append(dict(coefficients=[ai * gc for ai in a for gc in r['g']], bias=r['bprime'], strict=r['strict']))
    return out

def budget_screen(rows, budgets):
    """A1.3 (ii): with a write budget ||a_p Delta||_2 <= rho_p, a comparison HOLDS for every change within budget
    exactly when b' > rho ||g|| (strict) or >= (weak), and FAILS for every one exactly when b' + rho ||g|| <= 0 (strict)
    or < 0 (weak); decided without a square root. Returns the per-row class: "holds", "fails" or "band"."""
    out = []
    for r in rows:
        rho = budgets.get(r['pos'])
        if rho is None:
            out.append('band')
            continue
        rho = _q(rho)
        b, n2, s = (r['bprime'], _dot(r['g'], r['g']), r['strict'])
        rr = rho * rho * n2
        if b > 0 and b * b > rr if s else b >= 0 and b * b >= rr:
            out.append('holds')
        elif b <= 0 and b * b >= rr if s else b < 0 and b * b > rr:
            out.append('fails')
        else:
            out.append('band')
    return out

def _receipt(rows_admitted, n, status, certificate):
    r = dict(schema=AF.LAW, source=AF.source_id(rows_admitted, n), dimension=n, rows=rows_admitted, status=status, certificate=certificate)
    r['id'] = 'affine-feasibility-' + AF.digest(r)
    return r

def _nominated(red, K):
    """S-C4.3 (Plan 3, lane P3C, 2026-11-22; WALL19 W3, NOT A WALL; P3PASS4 items 1 and 2): the reduced rows above
    fm_limit, decided through owned engines and replayed by the affine owner. The rows (G z + b')_k (> or >=) 0 are
    homogenized over y = (z, t): row k -> (G_k, b'_k), with the scale row t > 0, every row strict. The owned loop
    construct/exact_cell_sign.nominate (G-305) decides that strict homogeneous system: a float LP proposes a strict point
    or a Gordan support (at most K + 2 rows), the support is solved EXACTLY in Fractions (geometry/
    exact_homogeneous_feasibility._exact_gordan_on_support: the rows sum to zero, the weights to one, all nonnegative) and
    replayed; a float never carries a verdict. Its answer is re-typed as exact_affine_feasibility's receipt and replayed by
    that owner's verify on the reduced rows:
      a strict point (z, t), t > 0    FEASIBLE with the witness z / t (every row holds strictly);
      a Gordan combination lam        EMPTY when sum_k lam_k b'_k < 0 (the scale row carries weight: Farkas) or = 0 with
                                      weight on a strict row (Motzkin). A combination of weak rows alone at sum lam b' = 0
                                      refutes only the strict relaxation (the weak system may hold on a lower-dimensional
                                      set): verify refuses it ("Combination is not contradictory") and the verdict stays
                                      UNRESOLVED, never infeasible.
    A row 0 >= 0 (zero coefficients and bias, weak) holds everywhere and is left out of the homogenized system; 0 > 0 is its
    own obstruction. z has no box here, so conditional_source_rows.certify's priced form (a defect charged to a box;
    Lean priced_weak_duality) does not apply: the zero-defect exact support solve is the route. Lean: the certificate's
    exclusion is weighted_exclusion (P3R-FARKAS-WEIGHTED, CLOSED); Helly (no_common_iff_small_obstruction) bounds its
    support. Returns (receipt, info) or (None, info)."""
    from ..construct import exact_cell_sign as ECS
    H = _wb_from_optional_one('atlas_whitebox.geometry', 'exact_homogeneous_feasibility', extra='optional')
    adm = AF.admitted(red, K)
    info = {'engine': 'construct/exact_cell_sign.nominate', 'rows': K}
    keep = []
    for k, r in enumerate(red):
        if not any(r['coefficients']) and _q(r['bias']) == 0:
            if r['strict']:
                rec = _receipt(adm, K, 'EMPTY', dict(nonnegative_original_combination=[[k, '1']], constant='0', strict=True))
                AF.verify(adm, K, rec)
                return (rec, dict(info, status='EMPTY', support=1, scale_weight='0'))
            continue
        keep.append(k)
    info['tautologies_left_out'] = K - len(keep)
    if not keep:
        rec = _receipt(adm, K, 'FEASIBLE', dict(witness=['0'] * K))
        AF.verify(adm, K, rec)
        return (rec, dict(info, status='FEASIBLE'))
    homog = [tuple((_q(x) for x in red[k]['coefficients'])) + (_q(red[k]['bias']),) for k in keep]
    homog.append((Q(0),) * K + (Q(1),))
    packet, events = ECS.nominate(homog)
    cert = ECS.restore(packet)
    if not H.replay_strict_homogeneous_cone_certificate(homog, cert):
        raise ArithmeticError('the nominated certificate did not replay on the homogenized rows: a defect')
    info.update(status=cert.status, events=[e['kind'] for e in events])
    if cert.status == 'FEASIBLE':
        y = cert.witness
        if not y[-1] > 0:
            raise ArithmeticError('a strict point with a nonpositive scale: a defect')
        rec = _receipt(adm, K, 'FEASIBLE', dict(witness=[str(x / y[-1]) for x in y[:-1]]))
        AF.verify(adm, K, rec)
        return (rec, info)
    if cert.status != 'EMPTY':
        return (None, info)
    comb, scale = ([], Q(0))
    for li, w in zip(cert.gordan_row_indices, cert.gordan_coefficients):
        if li == len(keep):
            scale = w
        else:
            comb.append((keep[li], w))
    comb.sort()
    info.update(support=len(comb), scale_weight=str(scale))
    if not comb:
        return (None, info)
    const = sum((w * _q(red[k]['bias']) for k, w in comb), Q(0))
    rec = _receipt(adm, K, 'EMPTY', dict(nonnegative_original_combination=[[k, str(w)] for k, w in comb], constant=str(const), strict=any((red[k]['strict'] for k, _ in comb))))
    try:
        AF.verify(adm, K, rec)
    except ValueError as e:
        info['refused'] = str(e)
        return (None, info)
    return (rec, info)

def feasibility(G, rows, *, fm_limit=12, row_budget=20000, pair_budget=200000, LL=None, J=None, full_limit=2000000, nominate=True):
    """1b. The reduced system (G z + b')_k (> or >=) 0 in z in Q^K, decided by the affine owner when K <= fm_limit; an
    EMPTY receipt's multipliers are replayed by the owner's verify on the reduced rows (by certify itself) and then on the
    FULL rows (when |J| D K <= full_limit); a FEASIBLE witness z maps to Delta = sum z_k r_k. Above fm_limit, or when
    Fourier-Motzkin's budgets run out, `_nominated` decides it (S-C4.3: the owned Gordan loop, its receipt replayed by the
    same verify, and the same full-row replay after an EMPTY); what that does not settle is UNRESOLVED (the least-change
    solve can still witness FEASIBLE), never infeasible. nominate=False keeps Fourier-Motzkin alone."""
    K = len(rows)
    red = [dict(coefficients=list(G[k]), bias=rows[k]['bprime'], strict=rows[k]['strict']) for k in range(K)]
    nom = None
    if K > fm_limit:
        if not nominate:
            return {'status': 'UNRESOLVED', 'dimension': K, 'reason': f'K = {K} above the declared Fourier-Motzkin limit {fm_limit}'}
        rec, nom = _nominated(red, K)
        route = 'nominated'
        if rec is None:
            return {'status': 'UNRESOLVED', 'dimension': K, 'route': route, 'nomination': nom, 'reason': f"K = {K} above the declared Fourier-Motzkin limit {fm_limit}; the nominated certificate did not settle it ({nom.get('refused') or nom.get('status')})"}
    else:
        rec = AF.certify(red, K, row_budget=row_budget, pair_budget=pair_budget)
        route = 'fourier-motzkin'
        if rec['status'] == 'UNRESOLVED' and nominate:
            alt, nom = _nominated(red, K)
            if alt is not None:
                rec, route = (alt, 'fourier-motzkin budget, then nominated')
    out = {'status': rec['status'], 'reduced_receipt': rec['id'], 'dimension': K, 'route': route}
    if nom is not None:
        out['nomination'] = nom
    if rec['status'] == 'FEASIBLE':
        out['z'] = [Q(x) for x in rec['certificate']['witness']]
    elif rec['status'] == 'EMPTY':
        comb = rec['certificate']['nonnegative_original_combination']
        out['multipliers'] = {int(i): Q(w) for i, w in comb}
        if LL is not None and J is not None and (len(J) * LL.D * K <= full_limit):
            fr = AF.admitted(full_rows(rows, LL, J), len(J) * LL.D)
            n = len(J) * LL.D
            tot = [Q(0)] * (n + 1)
            strict = False
            for i, w in comb:
                vals = [Q(x) for x in fr[i]['coefficients']] + [Q(fr[i]['bias'])]
                tot = [a + Q(w) * b for a, b in zip(tot, vals)]
                strict |= fr[i]['strict']
            full = _receipt(fr, n, 'EMPTY', dict(nonnegative_original_combination=[[int(i), str(w)] for i, w in comb], constant=str(tot[-1]), strict=strict))
            out['full_replay'] = AF.verify(fr, n, full)
            out['full_dimension'] = n
        else:
            out['full_replay'] = None
    else:
        out['reason'] = rec.get('reason')
    return out

def delta_from(rows, coef, maps, J):
    """Delta = sum_k coef_k m_{p_k} (x) g_k, exact (|J| rows of D)."""
    D = len(rows[0]['g']) if rows else 0
    Delta = [[Q(0)] * D for _ in J]
    for c, r in zip(coef, rows):
        if c == 0:
            continue
        m = maps[r['pos']]
        for i in range(len(J)):
            if m[i] == 0:
                continue
            s = c * m[i]
            row = Delta[i]
            for d_, gv in enumerate(r['g']):
                if gv:
                    row[d_] += s * gv
    return Delta

def _pivots(S):
    """An exact basis of the column space of a square rational matrix: its columns joined greedily while independent."""
    n = len(S)
    kept = []
    for c in range(n):
        trial = kept + [c]
        system = LinearSystem(len(trial))
        for r in range(n):
            system.add_row({a: S[r][cc] for a, cc in enumerate(trial)}, Q(0))
        if not system.solve().kernel_basis:
            kept = trial
    return kept

def _pinv_apply(S, piv, e):
    """S^+ e for a symmetric positive-semidefinite S, as F (F^T S F)^-1 F^T e with F = S's columns at piv (exact)."""
    n, r = (len(S), len(piv))
    F = [[S[i][c] for c in piv] for i in range(n)]
    B = [[sum((F[i][a] * S[i][j] * F[j][b] for i in range(n) for j in range(n) if F[i][a] and F[j][b]), Q(0)) for b in range(r)] for a in range(r)]
    rhs = [sum((F[i][a] * e[i] for i in range(n)), Q(0)) for a in range(r)]
    system = LinearSystem(r)
    for a in range(r):
        system.add_row({b: B[a][b] for b in range(r)}, rhs[a])
    sol = system.solve()
    if not sol.solvable or sol.kernel_basis:
        raise ArithmeticError('F^T S F is singular on a basis of range(S)')
    z = list(sol.particular)
    return [sum((F[i][a] * z[a] for a in range(r)), Q(0)) for i in range(n)]

def held_out_rows(LL, held_out, rows):
    """The rows among `rows` that belong to a part named in `held_out` (a stacked read's segment names; a read that is
    not stacked is one part, its own name). Runbook 3.12's kept part, PLAN_3R S-C4.5': the design (its events and its
    write-space reference) may read the protection-DISCOVERY families' positions and NEVER a held-out family's."""
    names = set(held_out or ())
    if not names:
        return []
    segs = LL.segments or [{'offset': 0, 'rows': LL.T, 'name': LL.name}]
    return sorted({int(r) for r in rows if segs[LL.segment_of(r)[0]]['name'] in names})

def write_space(LL, J, reference, listed, *, held_out=()):
    """1d (A1.5 (ii)-(iv')). Reference positions Ref (each listed position among them). Returns the position kernel
    P[(p, q)] = a_p Q^+ a_q^T over the listed positions (the projector onto range(A_Ref) at those coordinates), the maps
    m_p = Q^+ a_p^T (|J|), the rank, and the route (the smaller Gram: |Ref| x |Ref| or |J| x |J|). WALL19 W1: Ref may hold
    the protection-discovery positions (the least change then writes zero there up to the support's rank); a row of a part
    named in `held_out` refuses (`held-out`)."""
    ref = [int(q) for q in reference]
    if any((p not in ref for p in listed)):
        raise ContractRefusal('reference', 'every listed position belongs to the reference set (A1.5 (ii))')
    bad = held_out_rows(LL, held_out, ref)
    if bad:
        raise ContractRefusal('held-out', f'reference rows {bad[:8]} belong to a held-out family (runbook 3.12)')
    A = [LL.A_q(q, J) for q in ref]
    nJ = len(J)
    if len(ref) <= nJ:
        S = [[_dot(a, b) for b in A] for a in A]
        piv = _pivots(S)
        maps = {}
        for p in listed:
            e = [Q(int(q == p)) for q in ref]
            s = _pinv_apply(S, piv, e)
            maps[p] = [sum((A[k][i] * s[k] for k in range(len(ref))), Q(0)) for i in range(nJ)]
        route = 'reference-gram'
    else:
        Qm = [[sum((A[k][i] * A[k][j] for k in range(len(ref))), Q(0)) for j in range(nJ)] for i in range(nJ)]
        piv = _pivots(Qm)
        maps = {p: _pinv_apply(Qm, piv, LL.A_q(p, J)) for p in listed}
        route = 'support-gram'
    P = {(p, q): _dot(LL.A_q(p, J), maps[q]) for p in listed for q in listed}
    return {'P': P, 'maps': maps, 'rank': len(piv), 'route': route, 'reference': ref}

def write_cost(LL, J, reference, Delta):
    """c(Delta) = sum_{q in Ref} ||a_q|J Delta||^2, exact, and the part charged at each reference position."""
    per = {}
    for q in reference:
        a = LL.A_q(q, J)
        w = [sum((a[i] * Delta[i][c] for i in range(len(J))), Q(0)) for c in range(LL.D)]
        per[q] = _dot(w, w)
    return (sum(per.values(), Q(0)), per)

def events_at(LL, C, Delta):
    """Every listed event decided at Delta by the exact greedy read (a path that does not use the rows)."""
    J = C['support']
    out = []
    for e in C['events']:
        x = edited_residual(LL, e['pos'], J, Delta) if Delta is not None else LL.R_q(e['pos'])
        fm = first_max(LL, x)
        ok = fm['token'] in e['class'] if e['kind'] == 'class' else fm['token'] == e['token']
        out.append({'kind': e['kind'], 'pos': e['pos'], 'token': e['token'], 'read': fm['token'], 'holds': ok, 'runner_gap': fm['runner_gap']})
    return out

def _violated_rivals(LL, C, Delta):
    """For A1.3 (i): at Delta, the (event, rival) pairs that break an event (exact; every token)."""
    J = C['support']
    bad = []
    for ei, e in enumerate(C['events']):
        x = edited_residual(LL, e['pos'], J, Delta)
        y = LL.y(x)
        v = e['token']
        sv = _dot(LL.U_q(v), y)
        outside = set(e['class']) if e['kind'] == 'class' else {v}
        if LL.exact_plant or LL.readout is None:
            cand = range(LL.V)
        else:
            from ..recovered.readout import logit_box
            float_dn = _wb_from_optional_one('atlas_whitebox.recovered.native_bounds', 'float_dn', extra='optional')
            float_up = _wb_from_optional_one('atlas_whitebox.recovered.native_bounds', 'float_up', extra='optional')
            lo, hi = logit_box(LL.readout, np.array([float_dn(t) for t in y]), np.array([float_up(t) for t in y]), engine='fixed')
            lo, hi = (np.asarray(lo).reshape(-1), np.asarray(hi).reshape(-1))
            kmax = max([C['reserve']] + [k for (pp, vv, _), k in C['reserves'].items() if pp == e['pos'] and vv == v])
            cand = [int(u) for u in np.flatnonzero(hi >= lo[v] - float(kmax) - abs(float(kmax)) * 1e-12)]
        for u in cand:
            if u in outside:
                continue
            su = _dot(LL.U_q(u), y)
            kap = C['reserves'].get((e['pos'], v, u), C['reserve'])
            d = sv - su - kap
            if d < 0 or (d == 0 and u < v and (kap == 0)):
                bad.append((ei, u))
    return bad

def solve(LL, C, *, cost='frobenius', reference=None, rivals=None, fm_limit=12, max_steps=10000, max_working_rounds=8, tol=1e-07, held_out=()):
    """Row 1 on one read: the rows, feasibility (1b), the least change under the declared cost (1c; 1d for
    cost="write-space" with its reference set), the all-rival re-check (A1.3 (i)), and the typed record (1e). On a
    stacked read (S-C4.2) `held_out` names the parts the design must never read: an event or reference row there refuses."""
    if cost not in ('frobenius', 'write-space'):
        raise ContractRefusal('cost', 'frobenius or write-space')
    bad = held_out_rows(LL, held_out, [e['pos'] for e in C['events']] + [int(q) for q in reference or ()])
    if bad:
        raise ContractRefusal('held-out', f'rows {bad[:8]} of the design belong to a held-out family (runbook 3.12)')
    C = admit(LL, C)
    J = C['support']
    listed = sorted({e['pos'] for e in C['events']})
    base = events_at(LL, C, None)
    if all((e['holds'] for e in base)):
        return _record(LL, C, verdict='FEASIBLE', status='already-satisfied', disposition='EXACT_FORECAST', Delta=None, base=base, solve={'reason': 'Delta = 0 meets every listed event'}, cost=cost)
    extra, history = ([], [])
    for wround in range(1, max_working_rounds + 1):
        comps = comparisons(LL, C, rivals=rivals, extra=extra)
        rows = exact_rows(LL, C, comps)
        K_e, maps_e = position_kernel_euclid(LL, J, listed)
        G = hadamard_gram(rows, K_e)
        feas = feasibility(G, rows, fm_limit=fm_limit, LL=LL, J=J)
        step = {'working_round': wround, 'rows': len(rows), 'feasibility': {k: v for k, v in feas.items() if k not in ('z', 'multipliers')}}
        if feas['status'] == 'EMPTY':
            history.append(step)
            return _record(LL, C, verdict='EMPTY', status='exact-affine-family-infeasible', disposition='INFEASIBLE', Delta=None, base=base, solve={'feasibility': feas, 'history': history, 'rows': len(rows)}, cost=cost)
        if any((r['strict'] for r in rows)):
            history.append(step)
            Delta = delta_from(rows, feas['z'], maps_e, J) if feas['status'] == 'FEASIBLE' else None
            return _record(LL, C, verdict=feas['status'], status=None if feas['status'] == 'FEASIBLE' else 'numerical-unresolved', disposition=None, Delta=Delta, base=base, solve={'feasibility': feas, 'history': history, 'least': 'not attained: a strict comparison (kappa = 0 against a lower index) leaves the set open; declare a positive reserve'}, cost=cost)
        if cost == 'frobenius':
            Gm, maps = (G, maps_e)
            ws = None
        else:
            ws = write_space(LL, J, reference if reference is not None else listed, listed, held_out=held_out)
            Gm, maps = (hadamard_gram(rows, ws['P']), ws['maps'])
        h = [-r['bprime'] for r in rows]
        least = LE.least_change(Gm, h, max_steps=max_steps, tol=tol)
        step['least'] = {k: least.get(k) for k in ('status', 'rounds', 'reason')}
        history.append(step)
        if least['status'] != 'certified minimum':
            return _record(LL, C, verdict=feas['status'] if feas['status'] == 'FEASIBLE' else 'UNRESOLVED', status='numerical-unresolved', disposition=None, Delta=None, base=base, solve={'feasibility': feas, 'least': least, 'history': history}, cost=cost)
        LE.verify_least(Gm, h, least)
        Delta = delta_from(rows, least['multipliers'], maps, J)
        if feas['status'] == 'UNRESOLVED':
            red = AF.admitted([dict(coefficients=list(G[k]), bias=rows[k]['bprime'], strict=False) for k in range(len(rows))], len(rows))
            z = [x for x in least['multipliers']] if cost == 'frobenius' else None
            if z is not None:
                AF.verify(red, len(rows), _receipt(red, len(rows), 'FEASIBLE', dict(witness=list(map(str, z)))))
                feas = dict(feas, status='FEASIBLE', witness='the certified least point (verify on the reduced rows)')
        bad = _violated_rivals(LL, C, Delta)
        if not bad:
            ev = events_at(LL, C, Delta)
            if not all((e['holds'] for e in ev)):
                raise ArithmeticError('the rows hold against every rival but an event fails: a defect')
            return _record(LL, C, verdict='FEASIBLE', status=None, disposition=None, Delta=Delta, base=base, events=ev, solve={'feasibility': feas, 'least': least, 'history': history, 'write_space': ws, 'rows': rows, 'gram': Gm}, cost=cost, reference=reference)
        extra = sorted(set(extra) | set(bad))
        if rivals is None:
            raise ArithmeticError('every rival was a row and a rival still breaks an event: a defect')
    return _record(LL, C, verdict='UNRESOLVED', status='numerical-unresolved', disposition=None, Delta=None, base=base, solve={'history': history, 'reason': 'working-set rounds exhausted'}, cost=cost)

def _record(LL, C, *, verdict, status, disposition, Delta, base, solve, cost, events=None, reference=None):
    if verdict not in ('FEASIBLE', 'EMPTY', 'UNRESOLVED'):
        raise ValueError('verdict')
    if status is not None and status not in STATUSES:
        raise ValueError('status')
    if disposition is not None and disposition not in DISPOSITIONS:
        raise ValueError('disposition')
    J = C['support']
    value = None
    if Delta is not None:
        value = {'frobenius_squared': sum((x * x for row in Delta for x in row), Q(0))}
        if reference is not None or cost == 'write-space':
            ref = reference if reference is not None else sorted({e['pos'] for e in C['events']})
            c, per = write_cost(LL, J, ref, Delta)
            value.update(write_space=c, write_space_per_position=per)
    affected = None if Delta is None else [t for t in range(LL.T) if any(LL.A_q(t, J))]
    return {'law': LAW, 'verdict': verdict, 'status': status, 'disposition': disposition, 'stage': 'solved', 'reported_impossible': verdict == 'EMPTY', 'Delta': Delta, 'support': J, 'layer': LL.layer, 'cost': cost, 'value': value, 'events_base': base, 'events': events, 'solve': solve, 'parts': {'1_execution_authority': {'read': LL.name, 'layer': LL.layer, 'ids': LL.ids, 'support': J, 'numerical_context': 'exact rationals on the float64 read (the declared account)', 'tie_rule': 'FM.116 first index', 'readout': 'RMSNorm' if not LL.center else 'LayerNorm with zero shift'}, '2_physical_edit': {'logical': f'last MLP (layer {LL.layer}) write rows on J', 'effective_delta': "the design (Delta); the STORED change is row 2's (stage 'stored')"}, '3_solve': {'type': 'matrix-edit on J, affine rows (FM.54, FM.130)', 'verdict': verdict, 'metric': cost, 'kkt_residual': '0' if (solve.get('least') or {}).get('status') == 'certified minimum' else None}, '4_causal_forecast': {'earliest_affected_node': ('mlp', LL.layer), 'cached_prefix': 'unchanged below the edited write (FM.121)', 'exact': True, 'suffix_route': 'none (last layer)', 'affected_positions': affected}, '5_selector_safety': {'listed_events': C['events'], 'reserve': C['reserve']}, '6_verification': None, '7_restoration': None}}

def record_from_refusal(refusal):
    """A refused premise typed as the review's unsupported-contact and the proof book's VOID."""
    return {'law': LAW, 'verdict': None, 'status': 'unsupported-contact', 'disposition': 'VOID', 'refusal': str(refusal), 'code': getattr(refusal, 'code', None), 'reported_impossible': False}

def after_store(rec, LL, C, DS, *, stored):
    """Row 2's stage: every listed event re-decided on the STORED change DS (A2.2). `stored` is
    geometry/stored_word.stored_changes' record (its rounded-away count)."""
    C = admit(LL, C)
    ev = events_at(LL, C, DS)
    out = dict(rec, stage='stored', events_stored=ev, stored={k: stored[k] for k in ('format', 'rounded_away', 'changed', 'premise')})
    if stored['changed'] == 0 and (not all((e['holds'] for e in ev))):
        out.update(status='rounded-away', disposition=None)
    elif not all((e['holds'] for e in ev if e['kind'] != 'protect')):
        out.update(status='forecast-target-failed', disposition=None)
    elif not all((e['holds'] for e in ev if e['kind'] == 'protect')):
        out.update(status='forecast-protection-failed', disposition=None)
    else:
        out.update(disposition='EXACT_FORECAST')
    out['parts'] = dict(rec['parts'], **{'2_physical_edit': dict(rec['parts']['2_physical_edit'], effective_delta='the stored change DS (exact dyadics)', format=stored['format'])})
    return out

def _bits(a):
    return np.ascontiguousarray(np.asarray(a, np.float64)).view(np.uint64)

def endpoint(backend, model, LL, C, rows64, *, layer=None, keep=False):
    """The edited copy re-read from its weights by backend.recon under harness.loop.grafted_write with the graft list
    [(L, j, rows64[i]) for j in J] (rows64: |J| float64 d_model vectors). Reads the stored words inside the graft (DS =
    the edited row's float64 words less the unedited, exact), recomputes every listed event on the recon, decides them on
    DS exactly, and checks every write below the edited layer, the edited layer's attention writes and its activation
    byte-identical, and the weights restored bit-exact on exit. `layer` other than the last is the MUST-FAIL plant.
    keep=True also returns the edited recon ("recon"), for getter_endpoint's tie (W5)."""
    torch = _wb_import_optional('torch', extra='torch')
    grafted_write = _wb_from_optional_one('atlas_whitebox.harness.loop', 'grafted_write', extra='optional')
    _write_module = _wb_from_optional_one('atlas_whitebox.harness.loop', '_write_module', extra='optional')
    C = admit(LL, C)
    J = C['support']
    L = LL.layer if layer is None else int(layer)
    ids = LL.ids
    base = backend.recon(model, ids)
    W, ax = _write_module(model, L)
    before = W.detach().clone()
    grafts = [(L, j, np.asarray(rows64[i], np.float64)) for i, j in enumerate(J)]
    with grafted_write(model, grafts):
        Wn = W.detach().to(torch.float64).numpy()
        Wb = before.to(torch.float64).numpy()
        DS = [[Q(float(Wn[c, j] if ax == 1 else Wn[j, c])) - Q(float(Wb[c, j] if ax == 1 else Wb[j, c])) for c in range(LL.D)] for j in J]
        ed = backend.recon(model, ids)
    restored = bool(torch.equal(W.detach(), before))
    return _close(LL, C, J, base, ed, DS, restored, layer=L, keep=keep, path='backend.recon under harness.loop.grafted_write (from the weights; no hook)')

def _close(LL, C, J, base, ed, DS, restored, *, layer, path, keep=False):
    """The endpoint's checks on two re-derivations from the weights, each _recon_core's (logits, x_final, writes,
    internals): `base` the unedited copy, `ed` the edited one. Every write below the edited layer and the edited layer's
    attention writes and activation byte-identical; every listed event read on the edited copy's logits (np.argmax:
    FM.116's first index) and on the account of the stored change DS (events_at), and their agreement; the final-residual
    gap to the exact account reported, never zero by fiat; `restored` the caller's (the weights, or the base getter's
    tensor, unchanged)."""
    logits0, x0, w0, in0 = base
    logits1, x1, w1, in1 = ed
    below = []
    for key in w0:
        lay = 0 if key == 'embed' else key[1]
        upstream = key == 'embed' or lay < LL.layer or (key[0] == 'h' and lay == LL.layer)
        if upstream:
            below.append((key, bool(np.array_equal(_bits(w0[key]), _bits(w1[key])))))
    act_same = bool(np.array_equal(_bits(in0[LL.layer]['act']), _bits(in1[LL.layer]['act'])))
    acc = events_at(LL, C, DS)
    reads = []
    for e in C['events']:
        z = np.asarray(logits1[e['pos']], np.float64)
        tok = int(np.argmax(z))
        ok = tok in e['class'] if e['kind'] == 'class' else tok == e['token']
        reads.append({'pos': e['pos'], 'read': tok, 'holds': ok})
    resid = max((float(np.max(np.abs(np.asarray(x1[p], np.float64) - np.array([float(t) for t in edited_residual(LL, p, J, DS)])))) for p in sorted({e['pos'] for e in C['events']})))
    agree = all((a['read'] == r['read'] for a, r in zip(acc, reads)))
    closes = agree and all((r['holds'] for r in reads)) and all((s for _, s in below)) and act_same and restored
    out = {'law': LAW + '/endpoint', 'layer': layer, 'closes': closes, 'events_recon': reads, 'events_account_DS': acc, 'account_equals_recon': agree, 'writes_below_identical': all((s for _, s in below)), 'writes_checked': len(below), 'edited_layer_activation_identical': act_same, 'restored_bit_exact': restored, 'max_final_residual_gap': resid, 'DS': DS, 'path': path}
    if keep:
        out['recon'] = ed
    return out

def after_endpoint(rec, ep):
    out = dict(rec, stage='realized-recon' if ep['closes'] else rec.get('stage'), endpoint={k: v for k, v in ep.items() if k not in ('DS', 'recon')})
    out['parts'] = dict(rec['parts'], **{'6_verification': {'recon_endpoint_closes': ep['closes'], 'max_final_residual_gap': ep['max_final_residual_gap']}, '7_restoration': {'restored_bit_exact': ep['restored_bit_exact'], 'unchanged_prefix': ep['writes_below_identical']}})
    return out

def served_weights(weights, layer, down_words):
    """The adapter (V3 row 1f's only new code): a copy of an admitted float32 weight map with layer `layer`'s
    mlp.down_proj.weight replaced by `down_words` (a float32 tensor [D, M]); every other tensor is the same object."""
    torch = _wb_import_optional('torch', extra='torch')
    name = f'model.layers.{int(layer)}.mlp.down_proj.weight'
    if name not in weights:
        raise ContractRefusal('served-layer', f'no {name} in the weight map')
    old = weights[name]
    if type(down_words) is not torch.Tensor or down_words.dtype != torch.float32 or tuple(down_words.shape) != tuple(old.shape) or (not down_words.is_contiguous()) or (down_words.device.type != 'cpu'):
        raise ContractRefusal('served-words', 'the edited words are a contiguous CPU float32 tensor of the old shape')
    out = dict(weights)
    out[name] = down_words
    return out

def stored_down_words(old_f32, J, S_rows):
    """The edited down_proj words as a float32 tensor: column j in J replaced by the stored values S_rows[i] (Fractions,
    each a float32 word: bfloat16 or binary32 values), refused if a value is not float32-exact."""
    torch = _wb_import_optional('torch', extra='torch')
    new = old_f32.detach().clone().contiguous()
    for i, j in enumerate(J):
        col = np.array([float(s) for s in S_rows[i]], np.float32)
        if any((Q(float(c)) != Q(s) for c, s in zip(col.tolist(), S_rows[i]))):
            raise ContractRefusal('served-words', 'a stored value is not a float32 word')
        new[:, j] = torch.from_numpy(col)
    return new

def served(native, C, tokens=None, LL=None):
    """The served float32 decision of a NativeLlama at the listed events, ONE call a prompt (the declared call
    partition: each prompt whole as one chunk); first maximum by torch.argmax. An event's `pos` is a ROW of the read it
    was admitted on, and its served logits are read at that row's TOKEN position in that row's prompt (Plan 3, lane P3I:
    the form before read logits[0, row], which on a from_records read, one row a prompt at n - 1, is position 0, and on a
    stacked read is a row of the stack): with LL the prompt is LL.segment_of(row)[0] and the position LL.positions[row].
    A read that is not stacked is one prompt, `tokens` (None: its ids); read_last_layer's rows ARE its positions, so its
    reads are the form before's. A stacked read takes `tokens` as one sequence a part, in the stack's order, or None for
    the parts' own ids; only the parts holding an event are read. Without LL the events' `pos` are token positions of
    the one sequence `tokens` (the form R1EDIT re-keyed its contracts to). Refuses a missing sequence or one that is not
    its part's prompt where the read knows its ids (`served-tokens`) and a position past its prompt
    (`served-position`). "partition" is [n] for one sequence and, for a stacked read, [[n_i]] a part read, in part
    order ("parts_read")."""
    torch = _wb_import_optional('torch', extra='torch')
    if LL is None:
        if tokens is None:
            raise ContractRefusal('served-tokens', 'a served read without LL names its one sequence')
        seqs = [tuple((int(t) for t in tokens))]
        where = [(0, int(e['pos'])) for e in C['events']]
    else:
        C = admit(LL, C)
        segs = LL.segments or [{'ids': LL.ids}]
        if tokens is None:
            given = [s['ids'] for s in segs]
        elif LL.segments is None:
            given = [tokens]
        else:
            given = list(tokens)
        if len(given) != len(segs) or any((x is None for x in given)):
            raise ContractRefusal('served-tokens', f'one token sequence a part of the read ({len(segs)})')
        seqs = [tuple((int(t) for t in x)) for x in given]
        for i, (s, x) in enumerate(zip(segs, seqs)):
            if s['ids'] is not None and list(x) != [int(t) for t in s['ids']]:
                raise ContractRefusal('served-tokens', f'the sequence served for part {i} is not its prompt')
        where = [(LL.segment_of(e['pos'])[0], LL.positions[int(e['pos'])]) for e in C['events']]
    for i, p in where:
        if not 0 <= p < len(seqs[i]):
            raise ContractRefusal('served-position', f"position {p} past part {i}'s {len(seqs[i])} tokens")
    need = sorted({i for i, _ in where})
    logits = {i: native.read_chunk(native.empty(), seqs[i])[1] for i in need}
    out = []
    for e, (i, p) in zip(C['events'], where):
        z = logits[i][0, p]
        tok = int(torch.argmax(z).item())
        ok = tok in e['class'] if e['kind'] == 'class' else tok == e['token']
        out.append({'pos': e['pos'], 'part': i, 'position': p, 'read': tok, 'holds': ok})
    stacked = LL is not None and LL.segments is not None
    return {'law': LAW + '/served', 'events': out, 'partition': [[len(seqs[i])] for i in need] if stacked else [len(seqs[0])], 'parts_read': need, 'all_hold': all((e['holds'] for e in out))}

def after_served(rec, sv):
    ok = sv['all_hold']
    out = dict(rec, stage='served', served=sv, status='accepted-finite-native' if ok else 'native-mismatch')
    closed = (rec.get('endpoint') or {}).get('closes') and rec.get('disposition') == 'EXACT_FORECAST'
    out['disposition'] = 'REALIZED' if ok and closed else rec.get('disposition')
    return out

def _same(a, b):
    if a is b:
        return True
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return bool(np.array_equal(np.asarray(a, np.float64), np.asarray(b, np.float64)))
    return a == b

def stack(parts, *, name='stacked'):
    """S-C4.2 (Plan 3, lane P3C, 2026-11-22): per-prompt reads of ONE readout and ONE layer stacked into one LastLayer.
    LastLayer is position-agnostic (a row is a (prompt, position) pair, and a write at one position reaches only that
    position's logits), so a family's contract is one contract on the stacked rows. R, A and the float logits are stacked
    in the parts' order. The logits come with every part or with none: comparisons' working set (rivals = k) orders each
    row's rivals by that row's own float logits and, without them, by an exact dot over all V tokens a row. `segments`
    keeps each part's offset, rows, ids, name and prompt positions; `at(part, position)` is a stacked row and
    `segment_of(row)` its inverse. Refuses an empty list, parts of another readout, norm, eps, width or layer
    (`stack`), and mixed logits (`stack-logits`)."""
    parts = list(parts)
    if not parts:
        raise ContractRefusal('stack', 'at least one part')
    f = parts[0]
    for P in parts[1:]:
        if P.exact_plant != f.exact_plant or P.layer != f.layer or P.center != f.center or (_q(P.eps) != _q(f.eps)) or ((P.V, P.D, P.M) != (f.V, f.D, f.M)) or (not _same(P.U, f.U)) or (not _same(P.gamma, f.gamma)):
            raise ContractRefusal('stack', 'the parts are reads of one readout and one layer')
    if len({P.logits is None for P in parts}) != 1:
        raise ContractRefusal('stack-logits', 'the float logits come with every part or with none')
    if f.exact_plant:
        R = [list(r) for P in parts for r in P.R]
        A = [list(a) for P in parts for a in P.A]
        logits = None if f.logits is None else [list(z) for P in parts for z in P.logits]
    else:
        R = np.concatenate([np.asarray(P.R, np.float64) for P in parts])
        A = np.concatenate([np.asarray(P.A, np.float64) for P in parts])
        logits = None if f.logits is None else np.concatenate([np.asarray(P.logits, np.float64) for P in parts])
    segs, off = ([], 0)
    for P in parts:
        segs.append({'offset': off, 'rows': P.T, 'ids': None if P.ids is None else list(P.ids), 'name': P.name, 'positions': list(P.positions)})
        off += P.T
    LL = LastLayer(f.U, f.gamma, R, A, center=f.center, eps=f.eps, layer=f.layer, readout=f.readout, logits=logits, name=name, positions=[p for P in parts for p in P.positions], segments=segs)
    LL._U = f._U
    return LL

def split(LL, C):
    """S-C4.2: a contract on a stacked read cut into one contract a part. It is admitted on the stacked read first (a
    protection's base token is read there); each event's row becomes the part's own row and the reserves are re-keyed with
    it. Returns [(part, contract, the stacked contract's event indices)] for the parts holding an event, in part order."""
    if LL.segments is None:
        raise ContractRefusal('stack', 'split cuts a stacked read (stack)')
    C = admit(LL, C)
    by = {}
    for ei, e in enumerate(C['events']):
        i, r = LL.segment_of(e['pos'])
        by.setdefault(i, []).append((ei, dict(e, pos=r)))
    out = []
    for i in sorted(by):
        s = LL.segments[i]
        res = {(p - s['offset'], v, u): k for (p, v, u), k in C['reserves'].items() if s['offset'] <= p < s['offset'] + s['rows']}
        out.append((i, dict(C, events=[e for _, e in by[i]], reserves=res, name=f"{C['name']}/{s['name']}"), [ei for ei, _ in by[i]]))
    return out

def _parts_are(LL, parts):
    segs = LL.segments
    if segs is None or len(parts) != len(segs):
        return False
    for P, s in zip(parts, segs):
        o, n = (s['offset'], s['rows'])
        if P.T != n or P.name != s['name'] or (s['ids'] is not None and list(P.ids or ()) != s['ids']):
            return False
        if P.exact_plant:
            if [list(r) for r in P.R] != [list(r) for r in LL.R[o:o + n]] or [list(a) for a in P.A] != [list(a) for a in LL.A[o:o + n]]:
                return False
        elif not (np.array_equal(_bits(P.R), _bits(LL.R[o:o + n])) and np.array_equal(_bits(P.A), _bits(LL.A[o:o + n]))):
            return False
    return True

def endpoint_each(backend, model, LL, parts, C, rows64, *, layer=None):
    """S-C4.2's per-prompt endpoint loop: `endpoint` on each part that holds an event (its own ids and its own recon,
    under the one graft list), its reads returned in the stacked contract's event order with their stacked rows. `parts`
    are the reads `stack` joined, in its order, row for row (refused otherwise: `stack-parts`). Closes when every part's
    endpoint closes; every part must read the same stored change DS (a raise otherwise)."""
    if not _parts_are(LL, parts):
        raise ContractRefusal('stack-parts', "the parts are the stacked read's, in its order, row for row")
    C = admit(LL, C)
    n = len(C['events'])
    reads, acc, per, DS = ([None] * n, [None] * n, [], None)
    for i, Ci, idx in split(LL, C):
        ep = endpoint(backend, model, parts[i], Ci, rows64, layer=layer)
        if DS is None:
            DS = ep['DS']
        elif ep['DS'] != DS:
            raise ArithmeticError('two parts read different stored changes under one graft list: a defect')
        for k, ei in enumerate(idx):
            reads[ei] = dict(ep['events_recon'][k], pos=C['events'][ei]['pos'], part=i)
            acc[ei] = dict(ep['events_account_DS'][k], pos=C['events'][ei]['pos'], part=i)
        per.append(dict({k: v for k, v in ep.items() if k != 'DS'}, part=i))
    return {'law': LAW + '/endpoint-each', 'closes': all((p['closes'] for p in per)), 'parts': per, 'events_recon': reads, 'events_account_DS': acc, 'account_equals_recon': all((a['read'] == r['read'] for a, r in zip(acc, reads))), 'max_final_residual_gap': max((p['max_final_residual_gap'] for p in per)), 'DS': DS, 'path': 'endpoint per prompt (backend.recon under harness.loop.grafted_write)'}

def stored_columns(format, W, J, Delta, *, inner=None):
    """S-C4.6 through its owner (geometry/stored_word; never a reserve padded by a rounding slack). For each neuron j of J,
    its write column W[:, j] (W the down projection's stored words, [D, M]) and the designed change Delta_i: the stored
    words S = RNE_F(W + Delta_i) by stored_word.stored_changes (one correct rounding: the words written as bits), or, with
    `inner`, stored_word.two_store's S = RNE_F(RNE_inner(W + Delta_i)) (a save path that rounds twice: torch's float64
    to bfloat16 cast goes through binary32); DS = S - W, exact. Returns {"S", "DS" (|J| rows of D), "new_bits" (|J| rows of
    D: each stored word's bits in the outer format, stored_changes' own "new_bits" or two_store's outer word's; Plan 3,
    lane P3I: the form before dropped them and R1EDIT recomputed them by bits_of), "stored" (after_store's record:
    format, rounded_away, changed, premise)}."""
    SW = _wb_from_optional_one('atlas_whitebox.geometry', 'stored_word', extra='optional')
    W = np.asarray(W, np.float64)
    S_rows, DS_rows, B_rows, away, changed = ([], [], [], 0, 0)
    fmt = format if inner is None else {'outer': format, 'inner': inner}
    premise = None
    for i, j in enumerate(J):
        old = [Q(float(W[c, int(j)])) for c in range(W.shape[0])]
        if inner is None:
            st = SW.stored_changes(format, old, Delta[i])
            S, DS, B = (st['S'], st['DS'], list(st['new_bits']))
            away += st['rounded_away']
            premise = st['premise']
        else:
            S, B = ([], [])
            for w, d in zip(old, Delta[i]):
                SW.bits_of(format, w)
                o = SW.two_store(format, inner, w + _q(d))['outer']
                S.append(o['value'])
                B.append(o['bits'])
            DS = [s - w for s, w in zip(S, old)]
            away += sum((s == w for s, w in zip(S, old)))
            premise = 'two correct roundings per entry, inner then outer (stored_word.two_store)'
        changed += sum((d != 0 for d in DS))
        S_rows.append(S)
        DS_rows.append(DS)
        B_rows.append(B)
    return {'S': S_rows, 'DS': DS_rows, 'new_bits': B_rows, 'stored': {'format': fmt, 'rounded_away': away, 'changed': changed, 'premise': premise}}

def from_records(executor, outs, ids, *, names=None):
    """S-C4.8 (Plan 3, lane P3C; P3PASS4 rows 4 and 5): one LastLayer a prompt from the clean records of
    backends/llama_stream.LayerOuterExecutor.run (each prompt with record_clean=True), the owner written because
    _recon_core "cannot run" hundreds of prompts at the 8B's width (its docstring). R = [x["clean"]], the final residual
    at the read position p = n - 1; A = [rec["clean"]["act"][L - 1]], the last MLP's activation there (a write at p
    reaches only p's logits, so the one row is the whole read at p); the readout (U, gamma, eps: the Llama family's RMSNorm,
    no shift, no head bias) read ONCE through the executor's getter as one recovered/readout.Readout every part shares; the
    float logits through the executor's own readout (`logits`). `stack` joins a family. Refuses a record without its
    clean run (`record`) and one whose length is not its prompt's (`record-length`)."""
    from ..recovered.readout import Readout
    outs, ids = (list(outs), [[int(t) for t in x] for x in ids])
    if not outs or len(outs) != len(ids):
        raise ContractRefusal('record', 'one clean record a prompt')
    L = int(executor.L) - 1
    for o, x in zip(outs, ids):
        if 'clean' not in o.get('rec', {}):
            raise ContractRefusal('record', 'a clean record is needed (run with record_clean=True)')
        if int(o['n']) != len(x) or int(o['p']) != len(x) - 1:
            raise ContractRefusal('record-length', f"a record of {o['n']} positions read at {o['p']} for a prompt of {len(x)} tokens")
    un = 'model.embed_tokens.weight' if executor.cfg['tie'] else 'lm_head.weight'
    ro = Readout.declared(executor.get(un), executor.get('model.norm.weight'), None, False, executor.eps, 'executor')
    X = np.stack([np.asarray(o['x']['clean'], np.float64) for o in outs])
    Z = np.asarray(executor.logits(X), np.float64)
    parts = []
    for i, (o, x) in enumerate(zip(outs, ids)):
        A = np.asarray(o['rec']['clean']['act'][L], np.float64)[None, :]
        parts.append(LastLayer(ro.U, ro.gamma, X[i:i + 1].copy(), A, center=False, eps=ro.eps, layer=L, readout=ro, logits=Z[i:i + 1].copy(), ids=x, name=names[i] if names is not None else f'prompt{i}', positions=[len(x) - 1]))
    return parts

def edited_getter(get, layer, J, DS):
    """W5 (Plan 3 S-C4.8): THE EDITED COPY AS A GETTER, re-derived from the weights with no hook and no resident model.
    `get` is any getter (a resident one, recovered/streaming.SafetensorsStore.get, recovered/record_store.CachedGetter);
    the getter returned serves model.layers.{layer}.mlp.down_proj.weight ([D, M], column j neuron j's write) with its
    columns J replaced by W + DS (DS the stored change, |J| rows of D exact dyadics, S - W), formed exactly and refused
    unless every entry is a float64 word (`overlay-inexact`), and every other name as `get` serves it; `get`'s own
    tensor is never written. A name `get` does not hold refuses here (`overlay-name`). The identity grafted_write uses
    (FM.224's object), held in a getter."""
    L = int(layer)
    name = f'model.layers.{L}.mlp.down_proj.weight'
    try:
        W = np.asarray(get(name), np.float64)
    except Exception as e:
        raise ContractRefusal('overlay-name', f'the getter holds no {name}: {e}') from e
    J = [int(j) for j in J]
    if W.ndim != 2 or len(DS) != len(J) or any((not 0 <= j < W.shape[1] for j in J)) or any((len(r) != W.shape[0] for r in DS)):
        raise ContractRefusal('overlay-shape', 'DS is |J| rows of D for the columns J of a [D, M] down projection')
    E = np.array(W, np.float64, copy=True, order='C')
    for i, j in enumerate(J):
        exact = [Q(float(W[c, j])) + _q(DS[i][c]) for c in range(W.shape[0])]
        col = np.array([float(x) for x in exact], np.float64)
        if any((Q(float(v)) != x for v, x in zip(col.tolist(), exact))):
            raise ContractRefusal('overlay-inexact', f'W + DS is not a float64 word at every entry of column {j}')
        E[:, j] = col
    E.setflags(write=False)

    def served(nm):
        return E if nm == name else get(nm)
    served.edited, served.columns, served.layer = (name, J, L)
    return served

def getter_endpoint(get, cfg, LL, C, DS, *, qkv_bias=False, layer=None, keep=False):
    """W5 (Plan 3 S-C4.8): the endpoint of one prompt (LL.ids) with the edited copy as a GETTER: backends.llama._recon_core
    run on `get` and on edited_getter(get, layer, J, DS), then `endpoint`'s checks (_close); `restored` reads that
    `get` still serves the unedited tensor. With `get` a store's getter and `cfg` backends.llama._cfg_from of the
    snapshot's config.json (the untied readout and the llama3 rope scaling admitted) it needs no resident model (WALL19
    W4: _recon_core keeps the per-head writes at every position, about 0.4 GB at 12 tokens on the 8B). On the same float64
    words it IS endpoint's grafted_write run, bit for bit: one _recon_core on equal tensors (W5's prediction; gate cell
    R14 on the planted Llama). `layer` other than the last is the MUST-FAIL plant (DS served one layer early)."""
    from ..backends.llama import _recon_core
    C = admit(LL, C)
    J = C['support']
    L = LL.layer if layer is None else int(layer)
    if LL.ids is None:
        raise ContractRefusal('ids', 'the endpoint re-reads one prompt: a read with its ids')
    eg = edited_getter(get, L, J, DS)
    W0 = np.array(get(eg.edited), np.float64, copy=True)
    base = _recon_core(get, cfg, list(LL.ids), qkv_bias)
    ed = _recon_core(eg, cfg, list(LL.ids), qkv_bias)
    restored = bool(np.array_equal(_bits(get(eg.edited)), _bits(W0)))
    DSq = [[_q(x) for x in row] for row in DS]
    out = _close(LL, C, J, base, ed, DSq, restored, layer=L, keep=keep, path='backends.llama._recon_core on the edited getter (W + DS served; from the weights; no hook)')
    out['law'] = LAW + '/getter-endpoint'
    return out

def executor_endpoint(executor, clean, LL, C, DS, *, layer=None):
    """S-C4.8's endpoint for a family at the 8B's width (P3PASS4 row 5: no graft arm is needed, the executor takes any
    getter): a second backends/llama_stream.LayerOuterExecutor over edited_getter(executor.get, layer, J, DS), run on the
    family's prompts (each layer read once for all of them), against `clean`, the clean records LL was built from
    (from_records, then stack; a record whose final residual or activation is not LL's row refuses: `records-differ`).
    For each prompt: every record below the edited layer (the embedding, each layer's head writes, MLP write and
    activation at p) and the edited layer's head writes byte-identical; the edited layer's activation at p byte-identical;
    every listed event read on the edited copy's float logits (np.argmax: FM.116's first index) and on the account of DS
    (events_at), and their agreement; the final-residual gap to the exact account reported; the base getter's tensor
    unchanged. `layer` other than the last is the MUST-FAIL plant."""
    from ..backends.llama_stream import LayerOuterExecutor
    C = admit(LL, C)
    J = C['support']
    Lr = LL.layer
    L = Lr if layer is None else int(layer)
    segs = LL.segments or [{'offset': 0, 'rows': LL.T, 'ids': LL.ids, 'name': LL.name, 'positions': LL.positions}]
    clean = list(clean)
    if len(clean) != len(segs):
        raise ContractRefusal('records', 'one clean record a part')
    for s, o in zip(segs, clean):
        if s['rows'] != 1 or s['ids'] is None or s['positions'] != [len(s['ids']) - 1]:
            raise ContractRefusal('records', 'one row a prompt, at its read position (from_records)')
        if not (np.array_equal(_bits(o['x']['clean']), _bits(LL.R[s['offset']])) and np.array_equal(_bits(o['rec']['clean']['act'][Lr]), _bits(LL.A[s['offset']]))):
            raise ContractRefusal('records-differ', f"part {s['name']}: the clean record is not the read's row")
    eg = edited_getter(executor.get, L, J, DS)
    W0 = np.array(executor.get(eg.edited), np.float64, copy=True)
    ed = LayerOuterExecutor(eg, executor.cfg, executor.qkv_bias, rows=executor.rows_fn, slices=executor.slices_fn, cos_sin=executor.cos_sin, chunk=executor.chunk, vocab=executor.vocab)
    outs = ed.run([{'ids': list(s['ids']), 'record_clean': True} for s in segs])
    restored = bool(np.array_equal(_bits(executor.get(eg.edited)), _bits(W0)))
    same = lambda a, b: bool(np.array_equal(_bits(a), _bits(b)))
    below, act_same = ([], [])
    for o0, o1 in zip(clean, outs):
        r0, r1 = (o0['rec']['clean'], o1['rec']['clean'])
        below.append(same(r0['embed'], r1['embed']))
        below += [same(r0[k][i], r1[k][i]) for i in range(Lr) for k in ('heads', 'mlp', 'act')]
        below.append(same(r0['heads'][Lr], r1['heads'][Lr]))
        act_same.append(same(r0['act'][Lr], r1['act'][Lr]))
    X1 = np.stack([np.asarray(o['x']['clean'], np.float64) for o in outs])
    Z1 = np.asarray(ed.logits(X1), np.float64)
    DSq = [[_q(x) for x in row] for row in DS]
    acc = events_at(LL, C, DSq)
    reads = []
    for e in C['events']:
        i = LL.segment_of(e['pos'])[0]
        tok = int(np.argmax(Z1[i]))
        ok = tok in e['class'] if e['kind'] == 'class' else tok == e['token']
        reads.append({'pos': e['pos'], 'part': i, 'read': tok, 'holds': ok})
    resid = max((float(np.max(np.abs(X1[LL.segment_of(p)[0]] - np.array([float(t) for t in edited_residual(LL, p, J, DSq)])))) for p in sorted({e['pos'] for e in C['events']})))
    agree = all((a['read'] == r['read'] for a, r in zip(acc, reads)))
    closes = agree and all((r['holds'] for r in reads)) and all(below) and all(act_same) and restored
    return {'law': LAW + '/executor-endpoint', 'layer': L, 'closes': closes, 'events_recon': reads, 'events_account_DS': acc, 'account_equals_recon': agree, 'writes_below_identical': all(below), 'writes_checked': len(below), 'edited_layer_activation_identical': all(act_same), 'restored_bit_exact': restored, 'max_final_residual_gap': resid, 'final_residuals': X1, 'layer_reads': ed.layer_reads, 'path': 'backends/llama_stream.LayerOuterExecutor on the edited getter (W + DS served; no hook)'}

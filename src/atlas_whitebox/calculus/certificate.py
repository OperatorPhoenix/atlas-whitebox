"""The next-token certificate reader (THE_EXACT_READ §3) — and the memorize/generalize discriminator.

> accuracy = 1 − Σ (boundary mass at the model's own deciding ties)

On a genesis-trained tiny with a KNOWN first-order source `spec` (the source `P` is the answer key, so the
DECIDING TIES = the thin per-state top-2 margins, and the source argmax, are EXACT), the certificate
accounts every next-token error at the source's deciding ties: `eps_total = Σ_bins err_rate·density` (an
exhaustive partition, so `Σ boundary mass == eps_total` by construction), and the error CONCENTRATES at the
thin-margin ties [THE_EXACT_READ §3.3]. The **completeness** (§3.2 — the off-tie residual + the
share-of-error-at-the-tie) is a from-weights **MEMORIZE/GENERALIZE DISCRIMINATOR**: a GENERALIZED net
computes the source function → its error lives ONLY at the ties (share → 1, off-tie → 0); a MEMORIZED net
fit the training data, not the structure → its error LEAKS off-tie (share ↓). So the read tells you, from
the weights + the source, whether a net memorized or generalized, before a held-out eval.

`next_token_certificate(model, spec, ids_eval)` — the certificate + the discriminator (uncarved forward
argmax; the deciding-tie DECOMPOSITION at thin sites is the caller's `deciding_set` on `single_logit_fan`).
`margin_spread_source(...)` — a genesis source with a SPECTRUM of margins (the default `markov_corpus` has
a CONSTANT margin → a degenerate, tie-free certificate).

§3.6 the MULTI-SCALE (2nd-order) form: `two_scale_source`/`sample_pairs`/`certificate_2scale` extend the law to
`accuracy = 1 − Σ_scales (boundary mass at that scale's deciding ties)` — a single-channel (scale-1/marginal key)
vs two-channel (scale-2/conditional key) reader on a P(next|prev,prev2) source, closing to machine zero on planted
PERFECT/PREVONLY/THICK-ONLY models (the prev2-flip "missing-scale" excess is the second-order residual).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')

def margin_spread_source(vocab=48, content_mass=0.7, g_min=0.02, g_max=0.5, n_noise=4, p_floor=0.02, seed=0):
    """A first-order Markov source whose per-state top-2 margin spans [g_min, g_max] (the deciding-tie
    SPECTRUM the certificate accounts). Per state i: top-2 = (succ(i), self i), gap g_i = P[i,succ]−P[i,i];
    source.argmax = succ(i); source deciding margin = g_i — all derivable from P. Returns a genesis spec."""
    entropy_floor = _wb_from_optional_one('atlas_whitebox.harness.genesis', 'entropy_floor', extra='optional')
    V = int(vocab)
    rng = np.random.default_rng(seed)
    order = rng.permutation(V)
    succ = np.zeros(V, int)
    succ[order] = order[np.arange(1, V + 1) % V]
    pred = np.zeros(V, int)
    pred[succ] = np.arange(V)
    g = np.linspace(g_min, g_max, V).copy()
    rng.shuffle(g)
    a = (content_mass + g) / 2.0
    b = (content_mass - g) / 2.0
    f = p_floor / V
    p_nz = (1.0 - content_mass - p_floor) / n_noise
    if not ((b > p_nz + f + 1e-09).all() and (a > b).all()):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/calculus/certificate.py')
    P = np.full((V, V), f, np.float64)
    noise = np.zeros((V, n_noise), int)
    for i in range(V):
        cand = np.setdiff1d(np.arange(V), [i, succ[i]])
        noise[i] = rng.choice(cand, n_noise, replace=False)
        P[i, i] += b[i]
        P[i, succ[i]] += a[i]
        P[i, noise[i]] += p_nz
    pi = np.full(V, 1.0 / V)
    for _ in range(2000):
        pi = pi @ P
    pi = pi / pi.sum()
    return {'P': P, 'succ': succ, 'pred': pred, 'noise': noise, 'pi': pi, 'entropy': entropy_floor(P, pi), 'g': g, 'a': a, 'b': b, 'meta': {'vocab': V, 'content_mass': content_mass, 'g_min': g_min, 'g_max': g_max, 'n_noise': n_noise, 'p_floor': p_floor, 'seed': seed}}

def next_token_certificate(model, spec, ids_eval, n_bins=10, tau_frac=0.4):
    """accuracy = 1 − Σ boundary mass at the source's deciding ties, + the completeness discriminator.
    `spec` a genesis source (P = the answer key → per-state argmax + top-2 margin). Returns
    {accuracy, eps_total, boundary_mass, closure_residual (==|Σbmass − eps|, 0 by construction), profile,
    completeness{share_of_error_at_tie (→1 generalized / ↓ memorized), residual_off_tie (→0 generalized),
    tau, frac_pos_in_tie, err_rate_at_tie, err_rate_off_tie_NULL}}."""
    P = np.asarray(spec['P'], np.float64)
    srt = np.sort(P, axis=1)
    g_state = srt[:, -1] - srt[:, -2]
    sargmax = P.argmax(axis=1)
    ids = np.asarray(ids_eval)
    with torch.no_grad():
        marg = model(torch.as_tensor(ids, dtype=torch.long)).logits.double().argmax(-1).numpy()
    last = ids[:, :-1].reshape(-1)
    m_pred = marg[:, :-1].reshape(-1)
    s_pred = sargmax[last]
    pos_g = g_state[last]
    agree = m_pred == s_pred
    A = float(agree.mean())
    eps_total = float((~agree).mean())
    edges = np.linspace(g_state.min() - 1e-09, g_state.max() + 1e-09, n_bins + 1)
    which = np.clip(np.digitize(pos_g, edges) - 1, 0, n_bins - 1)
    prof = []
    for bnd in range(n_bins):
        mm = which == bnd
        n = int(mm.sum())
        err = float((~agree[mm]).mean()) if n else 0.0
        dens = n / agree.size
        prof.append({'g_lo': float(edges[bnd]), 'g_hi': float(edges[bnd + 1]), 'n': n, 'err_rate': err, 'density': dens, 'boundary_mass': err * dens})
    bmass = float(sum((p['boundary_mass'] for p in prof)))
    tau = float(g_state.min() + tau_frac * (g_state.max() - g_state.min()))
    tie = pos_g <= tau
    mass_at_tie = float((~agree & tie).mean())
    mass_off = float((~agree & ~tie).mean())
    completeness = {'tau': tau, 'frac_pos_in_tie': float(tie.mean()), 'err_rate_at_tie': float((~agree[tie]).mean()) if tie.any() else 0.0, 'err_rate_off_tie_NULL': float((~agree[~tie]).mean()) if (~tie).any() else 0.0, 'boundary_mass_at_tie': mass_at_tie, 'residual_off_tie': mass_off, 'share_of_error_at_tie': mass_at_tie / eps_total if eps_total else 1.0}
    return {'accuracy': A, 'eps_total': eps_total, 'boundary_mass': bmass, 'closure_residual': abs(bmass - eps_total), 'profile': prof, 'completeness': completeness}

def _row_entropy(P):
    """H(row) in nats for the last axis of P (P >= 0, rows sum to 1). Shape[...,V] -> shape[...]."""
    P = np.asarray(P, np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        plogp = np.where(P > 0, P * np.log(np.where(P > 0, P, 1.0)), 0.0)
    return -plogp.sum(-1)

def two_scale_source(V=48, content_mass=0.7, g_min=0.02, g_max=0.5, g_star=0.12, n_noise=4, p_floor=0.02, seed=0):
    """A 2nd-order Markov source P(next | prev, prev2).

    Scale-1 skeleton P1 (copied EXACTLY from margin_spread_source): per state i the top-2 are (succ(i) winner
    mass a_i, self i runner mass b_i), gap g_i = a_i - b_i spanning [g_min,g_max], n_noise noise cells at p_nz,
    floor f everywhere.

    THIN = {i : g_i <= g_star}. Scale-2 rule: balanced bit h(k)=k%2 over prev2=k. THICK i: P2[i,k,:]=P1[i,:]
    for all k. THIN i: P2[i,k,:]=P1[i,:] if h(k)==0 else P1[i,:] with the succ (a_i) and self (b_i) masses
    SWAPPED (self becomes the winner) -- noise + floor unchanged. So the scale-1 (marginal) argmax and the
    scale-2 (conditional) argmax DISAGREE exactly at thin states on the odd-parity prev2 (the prev2-flip sites)."""
    V = int(V)
    rng = np.random.default_rng(seed)
    order = rng.permutation(V)
    succ = np.zeros(V, int)
    succ[order] = order[np.arange(1, V + 1) % V]
    pred = np.zeros(V, int)
    pred[succ] = np.arange(V)
    g = np.linspace(g_min, g_max, V).copy()
    rng.shuffle(g)
    a = (content_mass + g) / 2.0
    b = (content_mass - g) / 2.0
    f = p_floor / V
    p_nz = (1.0 - content_mass - p_floor) / n_noise
    if not (b > p_nz + f + 1e-09).all():
        raise RuntimeError('self must stay the runner-up (b > noise cell)')
    if not (a > b).all():
        raise RuntimeError('succ must stay the winner')
    P1 = np.full((V, V), f, np.float64)
    noise = np.zeros((V, n_noise), int)
    for i in range(V):
        cand = np.setdiff1d(np.arange(V), [i, succ[i]])
        noise[i] = rng.choice(cand, n_noise, replace=False)
        P1[i, i] += b[i]
        P1[i, succ[i]] += a[i]
        P1[i, noise[i]] += p_nz
    thin_mask = g <= g_star
    thin = np.where(thin_mask)[0]
    thick = np.where(~thin_mask)[0]
    P2 = np.broadcast_to(P1[:, None, :], (V, V, V)).copy()
    for i in thin:
        sw = P1[i].copy()
        sw[succ[i]], sw[i] = (P1[i, i], P1[i, succ[i]])
        P2[i, 1::2, :] = sw
    cond_argmax = P2.argmax(2)
    P2sort = np.sort(P2, axis=2)
    cond_margin = P2sort[:, :, -1] - P2sort[:, :, -2]
    VV = V * V
    Tpair = np.zeros((VV, VV), np.float64)
    cols_j = np.arange(V) * V
    for i in range(V):
        for k in range(V):
            Tpair[i * V + k, cols_j + i] = P2[i, k, :]
    pi2 = np.full(VV, 1.0 / VV)
    stat_res = 1.0
    for it in range(1, 20001):
        pi2 = pi2 @ Tpair
        if it % 500 == 0:
            stat_res = float(np.abs(pi2 - pi2 @ Tpair).max())
            if it >= 2000 and stat_res < 1e-14:
                break
    pi2 = pi2 / pi2.sum()
    stat_res = float(np.abs(pi2 - pi2 @ Tpair).max())
    pi2m = pi2.reshape(V, V)
    if not (pi2m >= 0).all():
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/calculus/certificate.py')
    pi_prev = pi2m.sum(1)
    marginal = (pi2m[:, :, None] * P2).sum(1) / pi_prev[:, None]
    marg_argmax = marginal.argmax(1)
    ent_floor2 = float((pi2m * _row_entropy(P2)).sum())
    floor_1ch = float((pi_prev * _row_entropy(marginal)).sum())
    return {'V': V, 'P1': P1, 'P2': P2, 'g': g, 'a': a, 'b': b, 'succ': succ, 'pred': pred, 'noise': noise, 'thin_mask': thin_mask, 'thin': thin, 'thick': thick, 'n_thin': int(thin_mask.sum()), 'g_star': float(g_star), 'g_min': float(g_min), 'g_max': float(g_max), 'Tpair': Tpair, 'pi2': pi2m, 'pi_prev': pi_prev, 'marginal': marginal, 'cond_argmax': cond_argmax, 'marg_argmax': marg_argmax, 'cond_margin': cond_margin, 'entropy_floor': ent_floor2, 'floor_1ch': floor_1ch, 'stat_res': stat_res, 'meta': {'V': V, 'content_mass': content_mass, 'g_min': g_min, 'g_max': g_max, 'g_star': g_star, 'n_noise': n_noise, 'p_floor': p_floor, 'seed': seed, 'n_pow_it': it}}

def sample_pairs(spec, n, T, seed=0):
    """[n, T] id sequences from the 2nd-order source: token0 = prev2 (arbitrary/uniform), token1 = prev
    (~ pi_prev), then token_t ~ P2[prev=id_{t-1}, prev2=id_{t-2}, :].  Deterministic in (spec, seed)."""
    rng = np.random.default_rng(seed)
    P2, pi_prev, V = (spec['P2'], spec['pi_prev'], spec['V'])
    cum = np.cumsum(P2, axis=2)
    ids = np.zeros((n, T), np.int64)
    ids[:, 0] = rng.integers(0, V, n)
    ids[:, 1] = rng.choice(V, n, p=pi_prev / pi_prev.sum())
    for t in range(2, T):
        c = cum[ids[:, t - 1], ids[:, t - 2]]
        u = rng.random(n)
        ids[:, t] = np.minimum((u[:, None] > c).sum(1), V - 1)
    return ids

def certificate_2scale(argmax_fn, spec, ids_eval, n_bins=10, tau2_frac=0.0):
    """The single-channel (scale-1 / marginal key) + two-channel (scale-2 / conditional key) certificate.

    At each read position t>=2: prev i=ids[t-1], prev2 k=ids[t-2], m = the model's argmax at t (from argmax_fn).
      single-channel: agree1 = (m == marg_argmax[i]);  eps_1ch = 1 - mean; boundary mass binned by scale-1 g_i.
      two-channel:    agree2 = (m == cond_argmax[i,k]); eps_2ch = 1 - mean; scale-2 tie = conditional top-2 close.
    Returns every residual + the identity closures + the depletion + the prev2-flip (sameness) set + its mass.
    tau2_frac=0 => the scale-2 tie threshold sits below g_min (no genuine conditional argmax ambiguity), so the
    conditional floor-tie mass is 0 and a perfect predictor's from-spec accuracy is exactly 1."""
    V = spec['V']
    marg_argmax = spec['marg_argmax']
    cond_argmax = spec['cond_argmax']
    g = spec['g']
    g_star = spec['g_star']
    g_min = spec['g_min']
    g_max = spec['g_max']
    cond_margin = spec['cond_margin']
    ids = np.asarray(ids_eval)
    n, T = ids.shape
    preds = np.asarray(argmax_fn(ids))
    i_arr = ids[:, 1:T - 1].reshape(-1)
    k_arr = ids[:, 0:T - 2].reshape(-1)
    m_arr = preds[:, 2:T].reshape(-1)
    N = m_arr.size
    key1 = marg_argmax[i_arr]
    key2 = cond_argmax[i_arr, k_arr]
    pos_g = g[i_arr]
    pos_cm = cond_margin[i_arr, k_arr]
    agree1 = m_arr == key1
    agree2 = m_arr == key2
    A_1ch = float(agree1.mean())
    A_2ch = float(agree2.mean())
    eps_1ch = 1.0 - A_1ch
    eps_2ch = 1.0 - A_2ch
    edges = np.linspace(g_min - 1e-09, g_max + 1e-09, n_bins + 1)
    which = np.clip(np.digitize(pos_g, edges) - 1, 0, n_bins - 1)
    prof1 = []
    for bnd in range(n_bins):
        mm = which == bnd
        cnt = int(mm.sum())
        err = float((~agree1[mm]).mean()) if cnt else 0.0
        dens = cnt / N
        prof1.append({'g_lo': float(edges[bnd]), 'g_hi': float(edges[bnd + 1]), 'n': cnt, 'err_rate': err, 'density': dens, 'bmass': err * dens})
    bmass1 = float(sum((p['bmass'] for p in prof1)))
    closure1 = abs(bmass1 - eps_1ch)
    tau2 = g_min + tau2_frac * (g_max - g_min) - 1e-12
    tie2 = pos_cm <= tau2
    bmass2_tie = float((~agree2 & tie2).mean())
    bmass2_off = float((~agree2 & ~tie2).mean())
    closure2 = abs(bmass2_tie + bmass2_off - eps_2ch)
    pi2m = spec['pi2']
    floor_tie_mass = float(pi2m[spec['cond_margin'] <= 1e-09].sum())
    A_2ch_pred = 1.0 - floor_tie_mass
    flip = marg_argmax[i_arr] != cond_argmax[i_arr, k_arr]
    sameness_mass_emp = float(flip.mean())
    mass_flip_largeg = float((flip & (pos_g > g_star)).mean())
    depletion = eps_1ch / eps_2ch if eps_2ch > 0 else float('inf')
    return {'N': N, 'A_1ch': A_1ch, 'A_2ch': A_2ch, 'eps_1ch': eps_1ch, 'eps_2ch': eps_2ch, 'A_2ch_pred': A_2ch_pred, 'floor_tie_mass': floor_tie_mass, 'bmass1': bmass1, 'closure1': closure1, 'profile1': prof1, 'bmass2_tie': bmass2_tie, 'bmass2_off': bmass2_off, 'closure2': closure2, 'tau2': tau2, 'sameness_mass_emp': sameness_mass_emp, 'mass_flip_largeg': mass_flip_largeg, 'depletion': depletion}

def certificate_2scale_prob(prob_fn, spec, ids_eval, n_bins=10):
    """The PROBABILITY-MARGIN two-scale certificate — the §3.1 boundary mass in PROB space (not argmax).

    `certificate_2scale` accounts the HARD indicator 1[argmax(q) != key] at each deciding tie. On a thin-margin
    source the model's argmax flips on tiny softmax perturbations, so that indicator is swamped by ranking NOISE
    (eps_2ch floors well above the flip signal). But §3.1 boundary mass is a PROBABILITY —
    `∫ P(wrong|margin)·density(margin)` — where P(wrong) is the model's own chance of emitting the wrong token,
    not a 0/1. This reader accounts that probability directly.

    THE MEASURE. At each read position (prev i, prev2 k) the deciding tie is the source's top-2 pair
    D_i = {w=succ(i), r=self i} (the same pair for both scales — the scale-2 flip only swaps which is the
    winner). The scale-s correct token key_s ∈ D_i (s=1 marginal key `marg_argmax[i]`, s=2 conditional key
    `cond_argmax[i,k]`); the WRONG side is the other pair token. The boundary mass at that tie is the model's
    MISALLOCATED probability on the wrong side:

        b_s(pos) = q[ D_i \\ key_s ]              eps_Sch_prob = mean_pos b_s

    with q = the model's next-token softmax (from the weights). This is a faithful §3.1 boundary mass:
    P(wrong|margin) is E[q_wrong | margin], integrated over the empirical deciding-margin density; it is the
    SOFT lift of the argmax indicator (b_s = 1[wrong] exactly when q is a point mass, so it REDUCES to
    `certificate_2scale` in the hard limit — verified in the gate). Off-channel noise mass sits at the
    structurally-thick succ-vs-noise tie (a_i ≫ p_nz → ~0 boundary mass), so the deciding pair captures the
    accountable error. The excess over floor `eps_Sch - floor_S` is the model's directional deciding-channel
    misallocation (a signed TV to P_source on the pair; 0 for a perfect reader).

    WHY IT DE-SWAMPS. q_wrong is SMOOTH in a softmax perturbation, so thin-margin ranking noise that flips the
    argmax (and inflates `certificate_2scale`'s eps_2ch to the noise floor) moves b_s only by O(noise). A PERFECT
    reader (q==P2) closes the two-channel to the source's IRREDUCIBLE floor `floor2 = E[min(P_w,P_r)]` (== E[b_i],
    machine-zero excess) while the single-channel leaves the prev2 residual `eps_1ch - eps_2ch` (== the flip
    mass in prob space); a noisy-but-faithful reader still reads excess2 ≈ 0 where the argmax form reads the
    full ranking-noise floor.

    `prob_fn(ids) -> [n,T,V]`: probs[:,t,:] = the model next-token softmax predicting token t
    (== softmax(logits[:, t-1, :]); the one-position shift matching `certificate_2scale`'s argmax_fn convention).
    Native: q is recomputed from the weights, P from the source (the answer key) — no hooks.

    Returns every residual + the partition closures (machine-zero) + the floors, excesses, depletion, and the
    prev2 flip mass (== eps_1ch - eps_2ch, an independent cross-check)."""
    V = spec['V']
    succ = np.asarray(spec['succ'])
    marg_argmax = np.asarray(spec['marg_argmax'])
    cond_argmax = np.asarray(spec['cond_argmax'])
    g = np.asarray(spec['g'])
    g_min = spec['g_min']
    g_max = spec['g_max']
    g_star = spec['g_star']
    P2 = np.asarray(spec['P2'])
    marginal = np.asarray(spec['marginal'])
    cond_margin = np.asarray(spec['cond_margin'])
    ids = np.asarray(ids_eval)
    n, T = ids.shape
    probs = np.asarray(prob_fn(ids), dtype=np.float64)
    if not probs.shape == (n, T, V):
        raise RuntimeError('prob_fn must return [n,T,V]')
    i_arr = ids[:, 1:T - 1].reshape(-1)
    k_arr = ids[:, 0:T - 2].reshape(-1)
    q = probs[:, 2:T, :].reshape(-1, V)
    N = i_arr.size
    rows = np.arange(N)
    w = succ[i_arr]
    r = i_arr
    key1 = marg_argmax[i_arr]
    key2 = cond_argmax[i_arr, k_arr]
    wrong1 = np.where(key1 == w, r, w)
    wrong2 = np.where(key2 == w, r, w)
    b1 = q[rows, wrong1]
    b2 = q[rows, wrong2]
    eps_1ch = float(b1.mean())
    eps_2ch = float(b2.mean())
    pos_g = g[i_arr]
    edges = np.linspace(g_min - 1e-09, g_max + 1e-09, n_bins + 1)
    which = np.clip(np.digitize(pos_g, edges) - 1, 0, n_bins - 1)
    prof1, prof2 = ([], [])
    for bnd in range(n_bins):
        mm = which == bnd
        cnt = int(mm.sum())
        dens = cnt / N
        m1 = float(b1[mm].sum() / N)
        m2 = float(b2[mm].sum() / N)
        prof1.append({'g_lo': float(edges[bnd]), 'g_hi': float(edges[bnd + 1]), 'n': cnt, 'density': dens, 'err_rate': float(b1[mm].mean()) if cnt else 0.0, 'bmass': m1})
        prof2.append({'g_lo': float(edges[bnd]), 'g_hi': float(edges[bnd + 1]), 'n': cnt, 'density': dens, 'err_rate': float(b2[mm].mean()) if cnt else 0.0, 'bmass': m2})
    bmass1 = float(sum((p['bmass'] for p in prof1)))
    closure1 = abs(bmass1 - eps_1ch)
    bmass2 = float(sum((p['bmass'] for p in prof2)))
    closure2 = abs(bmass2 - eps_2ch)
    Pw = P2[i_arr, k_arr, w]
    Pr = P2[i_arr, k_arr, r]
    floor2 = float(np.minimum(Pw, Pr).mean())
    Mw = marginal[i_arr, w]
    Mr = marginal[i_arr, r]
    floor1 = float(np.minimum(Mw, Mr).mean())
    excess1 = eps_1ch - floor1
    excess2 = eps_2ch - floor2
    flip = key1 != key2
    depletion_diff = eps_1ch - eps_2ch
    depletion_ratio = eps_1ch / eps_2ch if eps_2ch > 0 else float('inf')
    flip_mass_prob = float((b1[flip] - b2[flip]).sum() / N)
    depletion_identity = abs(depletion_diff - flip_mass_prob)
    mass_flip_largeg = float((flip & (pos_g > g_star)).sum() / N)
    return {'N': N, 'eps_1ch': eps_1ch, 'eps_2ch': eps_2ch, 'floor1': floor1, 'floor2': floor2, 'excess1': excess1, 'excess2': excess2, 'bmass1': bmass1, 'closure1': closure1, 'profile1': prof1, 'bmass2': bmass2, 'closure2': closure2, 'profile2': prof2, 'depletion_diff': depletion_diff, 'depletion_ratio': depletion_ratio, 'flip_mass_prob': flip_mass_prob, 'depletion_identity': depletion_identity, 'mass_flip_largeg': mass_flip_largeg, 'sameness_frac': float(flip.mean())}

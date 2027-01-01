"""characterize/label.py — NL LABELING of located structure (FRONTIER_PLAN §E4 / field-parity M6a: the auto-interp
counterpart, but exact-read-SCORED).

`locate` finds + reads loci EXACTLY but leaves them UNLABELED. This drawer adds a labeling pass whose label is a
DESCRIPTION, NEVER evidence. An INJECTED LLM interface reads a locus's EXACT from-weights read — the top-k vocab of its
write/OV image through the unembed (pure weights, NO corpus), plus its controller/copy class — and proposes a NAME + a
set of claimed tokens. The name is then VALIDATED by a PREDICTIVE CHECK: do the `claimed_tokens` actually sit at the top
of the locus's exact read? That is a from-weights verification (a signed MARGIN, the residual→0 / deciding-set
discipline), NOT NL-agreement scoring. The label is accepted only if the exact read BACKS it.

The two disciplines this preserves (docs/ATLAS_TOOLS.md — the one rule of evidence):
  1. The SCORE stays exact. `locus_evidence` recomputes the locus's vocab image from the weights (`write_row @ Uᵀ`,
     `head_ov_image` → `Uᵀ`); no forward is mutated, no corpus is consulted. The delivered channel (ii) uses the ONE
     sanctioned removal (`recon(remove=…)`, a from-weights re-forward), never a hook. The confidence is a margin READ
     off that image, not an agreement statistic.
  2. The LABEL is NON-LOAD-BEARING. The name is a string attached ALONGSIDE the record; running the labeling pass
     mutates neither the model nor `locate`'s output, so every core read (`locus_evidence`, a `locate` run) is
     BIT-IDENTICAL with vs without the pass. Delete the label and no read changes.

The `llm` is an INJECTED callable `llm(evidence_record) -> {"name": str, "claimed_tokens": [token_ids]}` (the interface
a real Claude-API caller implements; the gate injects a DETERMINISTIC STUB, so no API is needed to gate). Gated by
`_check_label.py` (a SMOKE gate): plant a locus with a KNOWN concept T, assert the evidence recovers T, the correct
label PASSES the predictive check, a MISLABEL FAILS it (the null — the whole point), and the pass is non-load-bearing.

⚑ SCOPE FLAG (2026-07-05, session-14; steps (ii)/(iii) CLOSED session-20, 2026-07-06): the v1 evidence object was
the RAW weight-space vocab image (`write_row @ Uᵀ` — no γ_f fold). Banked evidence bounds a token-set label's SEMANTIC
reach on LATE-layer loci: 078-r7 (napkin 19b, third purchase) showed even the γ-folded push table `(W·γ_f)@U` can be
ANTI-informative for the DELIVERED push through the final LN (the organ's '
'-selected coefficients delivered a
bottom-25-of-vocab push), and C29 says late writes are FORM/CLASS operators — token identity is composition with
context. THREE evidence channels now stand, selected by `image_mode` / `form_profile`:
  (i)   `image_mode="folded"` (DEFAULT) — the LN-LINEAR image `(γ_f ∘ (w − w̄)) @ Uᵀ`: the final-LN γ folded +
        feature-centered (the delivered map's POSITION-INDEPENDENT part; cheap; the common-mode logit-invisible). On a
        γ_f=1, ⊥𝟙 plant it is BIT-IDENTICAL to raw. step (i), session 14.
  (ii)  `image_mode="delivered"` — the 19b-NATIVE object: the per-instance recon-DIFFERENCED delivered push
        (Δlogit = full recon − recon(remove=locus)) averaged/median over caller-supplied operating `states`, the
        instance count disclosed (`n_states`). NO silent fallback to the folded image — absent states it RAISES.
        SCOPE NOTE: the delivered channel is STATE-CONDITIONAL — its evidence is only as representative as the supplied
        states (which is exactly why the count is disclosed). step (ii), session 20.
  (iii) `form_profile=True` — the FORM-CLASS channel: `nulls.token_form_profile` over the image's top-k gives a
        form-kind FINGERPRINT (leading-space / cap / char-class / length-band SHARES) + a `form_dominance` scalar (the
        dominant joint form-cell's top-k share against its vocab base rate), so a consumer sees AT EXTRACTION whether
        an image is FORM-CARRIED before any semantic reading (a form operator per C29 is a real, labelable thing — the
        fingerprint is the signal, not a failure). step (iii), session 20.
The predictive check's margin is shift-invariant (the common-mode cancels) and the label stays non-load-bearing across
all three channels.
"""
import numpy as np
_TOL = 1e-09

def _neuron_class(k):
    """The controller class of a neuron from its `neuron_controller` constants — the same sign test `locate`'s NEURONS
    angle uses: a DAMPER self-suppresses (k_write<0, cos_folded<0), an AMPLIFIER self-reinforces (both>0), else it
    writes OUTWARD (off its own read axis). Descriptive only; it enters the record, never the predictive check."""
    if k['k_write'] < -_TOL and k['cos_folded'] < -_TOL:
        return 'damper'
    if k['k_write'] > _TOL and k['cos_folded'] > _TOL:
        return 'amplifier'
    return 'outward'

def _top(logits, top_k):
    """The top-`top_k` vocab tokens of a logit image (argsort descending) + their logits — the exact-read summary the
    label describes. Pure ranking of a from-weights vector."""
    logits = np.asarray(logits, np.float64)
    k = int(min(top_k, logits.shape[0]))
    order = np.argsort(logits)[::-1][:k]
    return ([int(t) for t in order], [float(logits[t]) for t in order])

def _ln_linear_image(vec, gamma):
    """The LN-LINEAR write image: feature-center the write (the final LN's centering kills the 𝟙-component —
    the common-mode is logit-invisible, `--common-mode-check`) then fold the final-LN γ. This is the
    position-INDEPENDENT part of the delivered map — closer to the delivered push than the raw row, still NOT
    the delivered push itself (078-r7 binds: the realized per-position LN scale + context composition are only
    in the recon-differenced delivered channel, `image_mode="delivered"`)."""
    v = np.asarray(vec, np.float64)
    return np.asarray(gamma, np.float64) * (v - v.mean())

def _remove_key(locus):
    """The `recon(remove=…)` component key for a locus: a NEURON ("neuron", L, j) zeros that neuron's write column
    at every position; a HEAD ("head", L, h) → the recon's per-head write key ("h", L, h). The sanctioned removal
    (a from-weights re-forward, not a hook — docs/ATLAS_TOOLS.md), which `--loop-check` ties to `zeroed_writes`."""
    kind = locus[0]
    if kind == 'neuron':
        return ('neuron', int(locus[1]), int(locus[2]))
    if kind == 'head':
        return ('h', int(locus[1]), int(locus[2]))
    raise ValueError(f"locus_evidence: unknown locus kind {kind!r} (expected 'neuron' or 'head')")

def _parse_state(st):
    """Parse one operating state for the delivered channel. Accepts a dict {ids, positions|position[, recon_out]} or
    a tuple/list (ids, positions[, recon_out]). `positions` may be an int or a list; omitted → the LAST position (the
    next-token read). `recon_out` (optional) is a precomputed FULL recon tuple for `ids` — napkin 24 (one full recon
    serves every position). Returns (ids [list], positions [list of int], recon_out or None)."""
    if isinstance(st, dict):
        ids = list(st['ids'])
        positions = st.get('positions', st.get('position'))
        recon_out = st.get('recon_out')
    elif isinstance(st, (tuple, list)):
        ids = list(st[0])
        positions = st[1] if len(st) > 1 else None
        recon_out = st[2] if len(st) > 2 else None
    else:
        raise TypeError(f'locus_evidence delivered: a state must be a dict or (ids, positions[, recon_out]) tuple, got {type(st).__name__}')
    if positions is None:
        positions = [len(ids) - 1]
    if isinstance(positions, (int, np.integer)):
        positions = [int(positions)]
    return (ids, [int(p) for p in positions], recon_out)

def _delivered_image(locus, model, backend, states, reduce):
    """The DELIVERED-image channel (⚑ step (ii)) — the per-instance recon-DIFFERENCED delivered push (the 19b-native
    object), averaged/median over the supplied operating `states`, with the instance count disclosed. NATIVE: for each
    state, Δlogit = (full recon − recon(remove=locus)) at each requested position — the ONE sanctioned removal, a
    from-weights re-forward (never a hook). Returns (image [V], n_instances)."""
    if reduce not in ('mean', 'median'):
        raise ValueError(f"locus_evidence: reduce must be 'mean' or 'median', got {reduce!r}")
    rk = _remove_key(locus)
    imgs = []
    for st in states:
        ids, positions, recon_out = _parse_state(st)
        full = np.asarray(recon_out[0] if recon_out is not None else backend.recon(model, ids)[0], np.float64)
        removed = np.asarray(backend.recon(model, ids, remove={rk})[0], np.float64)
        delta = full - removed
        T = delta.shape[0]
        for p in positions:
            if not 0 <= p < T:
                raise ValueError(f'locus_evidence delivered: position {p} out of range for a length-{T} sequence')
            imgs.append(delta[p])
    if not imgs:
        raise ValueError("locus_evidence: image_mode='delivered' got no operating instances (empty `states` or no positions) — supply at least one (ids, position)")
    stack = np.stack([np.asarray(v, np.float64) for v in imgs], 0)
    img = np.median(stack, 0) if reduce == 'median' else np.mean(stack, 0)
    return (np.asarray(img, np.float64), int(stack.shape[0]))

def _resolve_strings(token_strings, tokenizer, V):
    """The [V] FORM reference (decoded token text — model-native vocabulary metadata, NOT an external corpus) for the
    form channel: an explicit `token_strings` [V] list, or a HF `tokenizer=` decoded via `nulls.decode_vocab`."""
    if token_strings is not None:
        strings = list(token_strings)
        if len(strings) != V:
            raise ValueError(f'locus_evidence form_profile: len(token_strings) {len(strings)} != vocab size {V}')
        return strings
    if tokenizer is not None:
        from ..nulls import decode_vocab
        return decode_vocab(tokenizer, V)
    raise ValueError('locus_evidence: form_profile=True needs the token TEXT — pass token_strings=[V] or tokenizer= (the model-native FORM reference; not an external corpus)')

def _form_profile_over(top_tokens, token_strings, length_edges):
    """The FORM-CLASS fingerprint (⚑ step (iii)) of an image's top-k, built on `nulls.token_form_profile` — the
    form-kind SHARES over the top-k (leading-space / cap / char-class / length-band) so a consumer sees whether the
    image is FORM-CARRIED at extraction, plus a scalar `form_dominance`.

    `form_dominance` = the dominant JOINT form-cell's top-k share ÷ its vocab-wide base rate — an ENRICHMENT ratio:
    ≈ 1 when the top-k's forms are vocab-representative, ≫ 1 when the top-k concentrates on a form kind that is rare
    in the vocabulary (a pure form operator). Returns (form_profile dict, form_dominance float)."""
    from ..nulls import token_form_profile, FORM_FEATURES, DEFAULT_LENGTH_EDGES
    from collections import Counter
    edges = DEFAULT_LENGTH_EDGES if length_edges is None else length_edges
    strings = list(token_strings)
    V = len(strings)
    top = [int(t) for t in top_tokens]
    profiles = [token_form_profile(strings[t], edges) for t in top]
    k = max(1, len(profiles))
    shares = {}
    for fi, f in enumerate(FORM_FEATURES):
        counts = Counter((p[fi] for p in profiles))
        shares[f] = {kk: cc / k for kk, cc in counts.items()}
    cnt = Counter(profiles)
    dominant_cell, dom_n = cnt.most_common(1)[0]
    dominant_share = dom_n / k
    vocab_profiles = [token_form_profile(s, edges) for s in strings]
    base_n = sum((1 for p in vocab_profiles if p == dominant_cell))
    base_rate = base_n / V if V else 0.0
    form_dominance = float(dominant_share / base_rate) if base_rate > 0 else float('inf')
    return ({'top_tokens': top, 'profiles': [tuple(p) for p in profiles], 'shares': shares, 'dominant_cell': tuple(dominant_cell), 'dominant_share': float(dominant_share), 'dominant_base_rate': float(base_rate)}, form_dominance)

def locus_evidence(locus, model, backend=None, top_k=8, image_mode='folded', states=None, reduce='mean', form_profile=False, token_strings=None, tokenizer=None, length_edges=None):
    """The EXACT read of a locus as a structured record — pure from-weights, NO corpus, NO forward mutated.

    For a NEURON ("neuron", L, j): its write row w_j = `mlp_neuron_writes`[j], the vocab image of that write, the
    top-`top_k` tokens of the image, and the `neuron_controller` class (damper/amplifier/outward) + constants.
    For a HEAD ("head", L, h): its OV image over the vocab probes E (`head_ov_image`), the DOMINANT probe's [d]
    write image unembedded, its top-`top_k` tokens, and the copy/invert/rotate class (from the OV `cos` at the
    dominant probe). The image through the unembed is the locus's "what it writes toward" surface — the object a
    NL label names, and the object the predictive check scores against.

    `image_mode` selects the evidence OBJECT (the ⚑ flag's three channels):
      "folded" (default) — the LN-LINEAR image `(γ_f ∘ (w − w̄)) @ Uᵀ`: the final-LN γ folded + feature-centered
        (the delivered map's position-independent part; on a γ_f=1, ⊥𝟙 plant it is BIT-IDENTICAL to raw).
      "raw" — the bare weight-space image `w @ Uᵀ` (the v1 object; kept for comparison/provenance).
      "delivered" — the per-instance recon-DIFFERENCED delivered push (Δlogit = full recon − recon(remove=locus))
        averaged/median (`reduce`) over the supplied operating `states`, count disclosed as `n_states`. This is the
        19b-native late-layer-honest object; it REQUIRES `states` (no silent fallback — absent states it RAISES) and
        is STATE-CONDITIONAL (its evidence is only as representative as the supplied states — the count is disclosed).
        `states` is a list, each a dict {ids, positions|position[, recon_out]} or a tuple (ids, positions[, recon_out]);
        `positions` omitted → the last (next-token) position.

    `form_profile=True` adds the FORM-CLASS channel (⚑ step (iii)): the `form_profile` dict (per-feature form-kind
    shares over the top-k + the dominant joint form-cell) and the `form_dominance` scalar are attached to the record.
    It needs the token TEXT — pass `token_strings=[V]` or a HF `tokenizer=` (the model-native FORM reference).

    Returns {locus, kind, logits [V], top_tokens [k], top_logits [k], cls, cls_stats, top_k, image_mode
    [, n_states, reduce] [, form_profile, form_dominance]}. The `logits` vector is the full exact read (the predictive
    check reads it); `top_tokens` is the summary the `llm` labels.
    """
    from ..backends.gpt2 import GPT2
    from ..readers import neuron_controller, head_ov_image
    backend = backend or GPT2
    if image_mode not in ('folded', 'raw', 'delivered'):
        raise ValueError(f"locus_evidence: image_mode must be 'folded', 'raw' or 'delivered', got {image_mode!r}")
    kind = locus[0]
    base_img = None
    if kind == 'neuron':
        _k, L, j = locus
        kc = neuron_controller(model, L, int(j), backend=backend)
        cls = _neuron_class(kc)
        cls_stats = {'k_write': float(kc['k_write']), 'cos_folded': float(kc['cos_folded']), 'write_norm': float(kc['write_norm']), 'k_read': float(kc['k_read'])}
        if image_mode != 'delivered':
            W = np.asarray(backend.mlp_neuron_writes(model, L)[0], np.float64)
            base_img = W[int(j)]
    elif kind == 'head':
        _k, L, h = locus
        E = np.asarray(backend.embed_matrix(model), np.float64)
        ov = head_ov_image(model, E, backend=backend, layers=[int(L)])['heads'][int(L), int(h)]
        gain = np.atleast_1d(np.asarray(ov['gain'], np.float64))
        cos = np.atleast_1d(np.asarray(ov['cos'], np.float64))
        jmax = int(gain.argmax())
        c = float(cos[jmax])
        cls = 'copy' if c > 0.5 else 'invert' if c < -0.5 else 'rotate'
        cls_stats = {'copy_cos': c, 'ov_gain': float(gain[jmax]), 'dominant_probe': jmax}
        if image_mode != 'delivered':
            base_img = np.asarray(head_ov_image(model, E[jmax], backend=backend, layers=[int(L)])['heads'][int(L), int(h)]['image'], np.float64)
    else:
        raise ValueError(f"locus_evidence: unknown locus kind {kind!r} (expected 'neuron' or 'head')")
    extra = {}
    if image_mode == 'delivered':
        if states is None:
            raise ValueError("locus_evidence: image_mode='delivered' requires operating `states` (a list of (ids, positions) or {ids, positions[, recon_out]}). There is NO silent fallback to the folded image — the delivered push is STATE-CONDITIONAL (napkin 19b / CANON §III): its evidence is only as representative as the states you supply.")
        logits, n_states = _delivered_image(locus, model, backend, states, reduce)
        extra = {'n_states': int(n_states), 'reduce': str(reduce)}
    else:
        U = np.asarray(backend.unembed(model), np.float64)
        gamma_f = np.asarray(backend.final_norm(model)[0], np.float64)
        img = _ln_linear_image(base_img, gamma_f) if image_mode == 'folded' else base_img
        logits = img @ U.T
    top_tokens, top_logits = _top(logits, top_k)
    record = {'locus': tuple(locus), 'kind': kind, 'logits': np.asarray(logits, np.float64), 'top_tokens': top_tokens, 'top_logits': top_logits, 'cls': cls, 'cls_stats': cls_stats, 'top_k': int(top_k), 'image_mode': image_mode, **extra}
    if form_profile:
        strings = _resolve_strings(token_strings, tokenizer, np.asarray(logits, np.float64).shape[0])
        fp, dom = _form_profile_over(top_tokens, strings, length_edges)
        record['form_profile'] = fp
        record['form_dominance'] = dom
    return record

def predictive_check(evidence, claimed_tokens):
    """THE PREDICTIVE CHECK — score a label's `claimed_tokens` against the locus's EXACT read (from weights, no fit).

    The label claims "this locus writes toward tokens C". The exact read is `evidence['logits']` [V]. The certificate
    is a signed MARGIN — the deciding-set / head's-wall discipline applied to the label:

        margin = min_{t∈C} logits[t]  −  max_{t∉C} logits[t]

    i.e. the weakest CLAIMED token minus the strongest UNCLAIMED token. `passed = margin > 0` says exactly "the claimed
    set IS the top-writing set of the locus" (a positive signed distance to the gate). A correct label (C = the loci's
    high-image tokens) clears it; a MISLABEL (C = tokens the locus does not write) puts a high unclaimed token above a
    low claimed one → margin < 0 → the exact read REJECTS the label. `in_topk` (all claimed within the reported top-k)
    is a secondary descriptor. Returns {passed, margin, claimed_min, best_unclaimed, in_topk, n_claimed}."""
    logits = np.asarray(evidence['logits'], np.float64)
    V = logits.shape[0]
    claimed = sorted({int(t) for t in claimed_tokens})
    if not claimed:
        return {'passed': False, 'margin': float('-inf'), 'claimed_min': float('-inf'), 'best_unclaimed': float('inf'), 'in_topk': False, 'n_claimed': 0}
    claimed_set = set(claimed)
    unclaimed = [t for t in range(V) if t not in claimed_set]
    claimed_min = float(min((logits[t] for t in claimed)))
    best_unclaimed = float(max((logits[t] for t in unclaimed))) if unclaimed else float('-inf')
    margin = claimed_min - best_unclaimed
    top_set = set(evidence['top_tokens'])
    return {'passed': bool(margin > 0.0), 'margin': float(margin), 'claimed_min': claimed_min, 'best_unclaimed': best_unclaimed, 'in_topk': bool(all((t in top_set for t in claimed))), 'n_claimed': len(claimed)}

def label_locus(locus, model, backend=None, llm=None, top_k=8, image_mode='folded', states=None, reduce='mean', form_profile=False, token_strings=None, tokenizer=None, length_edges=None):
    """Label ONE locus: read its EXACT evidence, ask the injected `llm` for a NAME + claimed tokens, then VALIDATE the
    label by the predictive check. `llm` is a callable `llm(evidence_record) -> {"name": str, "claimed_tokens": [ids]}`
    (the injected interface — a real Claude-API caller, or the gate's deterministic stub). The evidence is computed
    from the weights BEFORE the llm is called, so the llm never sees the model — only the exact read. Returns
    {locus, name, evidence, confidence}, where `confidence` = `predictive_check`'s record (passed + margin). The name
    is NON-LOAD-BEARING: it is attached to the record and changes no read. `image_mode` selects the evidence object
    (see `locus_evidence`; default the γ_f-folded LN-linear image); `states`/`reduce` feed the delivered channel and
    `form_profile`/`token_strings`/`tokenizer` the form channel."""
    if llm is None:
        raise ValueError('label_locus: an `llm` callable must be injected (evidence_record -> {name, claimed_tokens})')
    ev = locus_evidence(locus, model, backend=backend, top_k=top_k, image_mode=image_mode, states=states, reduce=reduce, form_profile=form_profile, token_strings=token_strings, tokenizer=tokenizer, length_edges=length_edges)
    proposal = llm(ev) or {}
    name = str(proposal.get('name', ''))
    claimed = proposal.get('claimed_tokens', [])
    conf = predictive_check(ev, claimed)
    return {'locus': tuple(locus), 'name': name, 'evidence': ev, 'confidence': conf}

def label_loci(locate_out, model, backend=None, llm=None, top_k=8, angles=('neurons', 'heads'), max_per_angle=None, image_mode='folded', states=None, reduce='mean', form_profile=False, token_strings=None, tokenizer=None, length_edges=None):
    """Batch labeling pass over `locate`'s ranked loci. Walks the requested `angles` of a `locate` output (default the
    NEURONS + HEADS angles — the loci whose write image the unembed reads), labels each addressable locus, and returns
    the LIST of label records. Does NOT mutate `locate_out` (it only reads the ranked addresses) and does NOT mutate
    the model — the whole pass is non-load-bearing (the gate asserts bit-identity of the core reads before vs after).
    `max_per_angle` optionally caps the loci labeled per angle (the ranked order is `locate`'s screen order). The
    channel selectors (`image_mode`/`states`/`reduce`/`form_profile`/`token_strings`/`tokenizer`) forward to
    `locus_evidence` for every labeled locus."""
    from ..backends.gpt2 import GPT2
    backend = backend or GPT2
    records = []
    for angle in angles:
        ranked = (locate_out.get(angle) or {}).get('ranked', [])
        if max_per_angle is not None:
            ranked = ranked[:int(max_per_angle)]
        for it in ranked:
            addr = it['addr']
            if addr[0] in ('neuron', 'head'):
                records.append(label_locus(addr, model, backend=backend, llm=llm, top_k=top_k, image_mode=image_mode, states=states, reduce=reduce, form_profile=form_profile, token_strings=token_strings, tokenizer=tokenizer, length_edges=length_edges))
    return records

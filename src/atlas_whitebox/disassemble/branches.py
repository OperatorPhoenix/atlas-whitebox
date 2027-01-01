"""disassemble/branches.py — DISASSEMBLY-AS-A-READER (FRONTIER_PLAN §D1; the [089] lift).

`locate`/`characterize` say WHERE structure is; DISASSEMBLY says WHAT DISCRETE OPERATION a locus computes.
A model makes a discrete BRANCH DECISION per input — a MUX routes a payload to token A vs B by sign(control u);
a router selects which source a copy head fetches by the argmax of its pattern. The decision is read EXACTLY
from the weights at the operating point (the sign of a pre-activation, the argmax of a pattern), never by a hook
(docs/ATLAS_TOOLS.md, the one rule of evidence). Disassembly DECODES that decision over a SET of inputs and ties
it to a GROUND-TRUTH event about the input via mutual information + a KL→0 confusion — the §2.1 decoder
discipline: recover a KNOWN operation on a PLANTED circuit first, before trusting it on an unknown one.

The two reads, both NATIVE (recompute-from-weights, signed, residual→0):

  - `branch_decision(model, ids, locus, ...)` — the DISCRETE decision the locus makes on THIS input, read exact.
    The discrete label + the exact SIGNED SCALAR it thresholds (the head's-wall/residual→0 discipline, so the
    decision is a CERTIFIED sign, not a guess). Three locus kinds:
        ("gate",   layer, (n_a, n_b))  — a MUX/2-way gate: margin = u_a − u_b (the two branch pre-activations,
                                          read off `preact_account`'s exact fan); sign(margin) = the branch, and
                                          for a signed control it EQUALS sign(control).
        ("neuron", layer, j)           — a single gate (fire vs silent): margin = u_j, threshold 0.
        ("router", layer, head[, (k0,k1)]) — a copy head's source select: margin = `pattern_margin` (the (top,
                                          runner) score margin, the head's signed distance to its gate); label =
                                          the argmax source position (or, with a designated pair, the winning key).
    The read is CERTIFIED by the underlying identity residual (`preact_account`'s err / the A31 fan's err) → 0.

  - `disassemble_branch(model, input_set, locus, ground_truth, ...)` — over a SET of inputs, collect the model's
    branch decision d(x) and the ground-truth event g(x); build the confusion, report the mutual information
    I(d;g), H(g), and the KL of p(g|d) from a deterministic (diagonal) decode. The operation is RECOVERED when
    the decode is deterministic: I(d;g)==H(g) and KL→0 (the branch IS the ground-truth event).

Backend-parametric (consumes only the reader contract via `preact_account` / `pattern_margin`); exact reads only.
"""
import numpy as np
from ..atoms import mutual_information
from ..readers import preact_account
from ..score_fan.pattern_margin import pattern_margin

def _last(ids):
    return len(ids) - 1
UNDECIDED = -1

def branch_decision(model, ids, locus, backend=None, read_pos=None, recon_out=None, wall_eps=1e-09):
    """The DISCRETE branch decision `locus` makes on `ids`, read EXACTLY from the weights at the operating point.

    `locus` is a tuple whose first element names the kind:
      ("gate",   layer, (n_a, n_b))         — a 2-way MUX/gate. Reads both branch pre-activations off the exact
                                              read-side fan (`preact_account`); margin = u[n_a] − u[n_b]; the
                                              branch is sign(margin): label 0 (branch A / n_a wins) if margin > 0
                                              else 1 (branch B / n_b). For a signed control on the read axis,
                                              margin ∝ control, so the label EQUALS sign(control).
      ("neuron", layer, j)                  — a single gate: margin = u[j], the neuron fires (label 1) iff u[j] > 0.
      ("router", layer, head[, (k0, k1)])   — a copy head's source select. margin = the (top, runner) SCORE margin
                                              (`pattern_margin`, the head's signed distance to its gate). With no
                                              designated pair the label is the ARGMAX SOURCE POSITION; with a pair
                                              (k0, k1) the label is the winning key (k0 if margin > 0 else k1).

    A CERTIFIED sign requires the margin to clear the read precision: when |margin| ≤ max(`wall_eps`, err) the
    locus is ON ITS WALL and the label is `UNDECIDED` (−1) — the reader reports the wall, it does NOT force the
    sign of numerical dust (the residual→0/head's-wall discipline; a broken/on-the-wall gate decodes to a single
    constant UNDECIDED label → no operation, never a hallucinated one).

    Returns dict(kind, label, margin, err, decided, certified, extra). `margin` is the exact signed scalar
    thresholded; `err` is the underlying identity residual (`preact_account`'s err / the A31 margin-fan err);
    `certified` = err < 1e-9 (the read is exact); `decided` = the sign cleared the wall. `read_pos` defaults to
    the last position."""
    read_pos = _last(ids) if read_pos is None else read_pos
    kind = locus[0]
    if kind == 'gate':
        _, layer, (n_a, n_b) = locus
        _acct, _c0, pre, err = preact_account(model, ids, read_pos, layer, backend=backend, recon_out=recon_out)
        u_a, u_b = (float(pre[n_a]), float(pre[n_b]))
        margin = u_a - u_b
        decided = abs(margin) > max(wall_eps, err)
        label = (0 if margin > 0.0 else 1) if decided else UNDECIDED
        return dict(kind=kind, label=label, margin=margin, err=float(err), decided=bool(decided), certified=err < 1e-09, extra=dict(u_a=u_a, u_b=u_b, n_a=n_a, n_b=n_b, layer=layer))
    if kind == 'neuron':
        _, layer, j = locus
        _acct, _c0, pre, err = preact_account(model, ids, read_pos, layer, backend=backend, recon_out=recon_out)
        u = float(pre[j])
        decided = abs(u) > max(wall_eps, err)
        label = (1 if u > 0.0 else 0) if decided else UNDECIDED
        return dict(kind=kind, label=label, margin=u, err=float(err), decided=bool(decided), certified=err < 1e-09, extra=dict(u=u, j=j, layer=layer))
    if kind == 'router':
        layer, head = (locus[1], locus[2])
        keys = locus[3] if len(locus) > 3 else None
        info = pattern_margin(model, ids, read_pos, layer, head, keys=keys, backend=backend, recon_out=recon_out)
        err = max(info['err_sum'], info['err_pat'], info['err_margin'])
        margin = float(info['margin'])
        decided = abs(margin) > max(wall_eps, err)
        if not decided:
            label = UNDECIDED
        elif keys is None:
            label = int(info['top'])
        else:
            label = int(keys[0]) if margin > 0.0 else int(keys[1])
        return dict(kind=kind, label=label, margin=margin, err=float(err), decided=bool(decided), certified=err < 1e-09, extra=dict(top=int(info['top']), runner=int(info['runner']), layer=layer, head=head, keys=keys))
    raise ValueError(f"branch_decision: unknown locus kind {kind!r} (expected 'gate'/'neuron'/'router')")

def _entropy_bits(counts):
    """Shannon entropy (bits) of a count/weight vector, ignoring zeros."""
    c = np.asarray(counts, np.float64)
    p = c / c.sum()
    p = p[p > 0.0]
    return float(-(p * np.log2(p)).sum())

def decode_confusion(d, g):
    """The confusion + information decode between a decision array `d` and a ground-truth array `g` (both integer-
    labeled). Returns the confusion matrix C[g_row, d_col], the marginal entropies, the mutual information I(d;g)
    (bits, via `atoms.mutual_information` — the house decode metric), and TWO residuals that BOTH → 0 exactly iff
    the decode is deterministic (each observed d maps to a single g):

      mi_gap = H(g) − I(d;g) = H(g|d)          — the information the decision leaves UNRESOLVED about g.
      kl     = −Σ_d p(d) log2 max_g p(g|d)      — the KL of the observed conditional p(g|d) from the deterministic
               (diagonal) decode: a genuine divergence (the point-mass decode's surprisal under the true
               conditional), always finite, 0 iff every column of p(g|d) is a point mass. The §2.1 KL→0 object.

    RECOVERED when I(d;g) == H(g) AND kl → 0 (the branch IS the ground-truth event — a diagonal/permutation
    confusion). Returns dict(confusion, labels_d, labels_g, I, H_g, H_d, mi_gap, kl, p_g_given_d, recovered)."""
    d = np.asarray(d)
    g = np.asarray(g)
    ud, di = np.unique(d, return_inverse=True)
    ug, gi = np.unique(g, return_inverse=True)
    C = np.zeros((len(ug), len(ud)), np.float64)
    np.add.at(C, (gi, di), 1.0)
    col = C.sum(0, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        p_g_given_d = np.where(col > 0, C / col, 0.0)
        max_col = p_g_given_d.max(0)
    p_d = col.ravel() / C.sum()
    I = mutual_information(d, g)
    H_g = _entropy_bits(C.sum(1))
    H_d = _entropy_bits(C.sum(0))
    mi_gap = H_g - I
    with np.errstate(divide='ignore', invalid='ignore'):
        kl = float(-(p_d * np.where(max_col > 0, np.log2(max_col), 0.0)).sum())
    recovered = bool(abs(I - H_g) < 1e-09 and kl < 1e-09)
    return dict(confusion=C, labels_d=ud, labels_g=ug, I=float(I), H_g=float(H_g), H_d=float(H_d), mi_gap=float(mi_gap), kl=kl, p_g_given_d=p_g_given_d, recovered=recovered)

def disassemble_branch(model, input_set, locus, ground_truth, backend=None, read_pos=None):
    """DISASSEMBLE a `locus` into the OPERATION it computes. Over `input_set` (a list of token-id sequences),
    read the model's branch decision d(x) exact (`branch_decision`) and pair it with the ground-truth event
    g(x); build the confusion and report I(d;g), H(g), and the deterministic-decode residuals (mi_gap, kl).

    `ground_truth` is either a sequence of labels aligned with `input_set`, or a callable ids -> label. The
    OPERATION IS RECOVERED when the decode is deterministic: I(d;g)==H(g) and kl→0 (the branch IS the event).
    The per-input reads are CERTIFIED — `max_err` is the worst identity residual over the set (→ 0). Returns
    dict(decisions, margins, gtruth, errs, max_err, all_certified, + every field of `decode_confusion`)."""
    decisions, margins, errs, gtruth = ([], [], [], [])
    gt_call = callable(ground_truth)
    for i, ids in enumerate(input_set):
        bd = branch_decision(model, ids, locus, backend=backend, read_pos=read_pos)
        decisions.append(bd['label'])
        margins.append(bd['margin'])
        errs.append(bd['err'])
        gtruth.append(int(ground_truth(ids)) if gt_call else int(ground_truth[i]))
    stats = decode_confusion(decisions, gtruth)
    out = dict(decisions=np.asarray(decisions), margins=np.asarray(margins, np.float64), gtruth=np.asarray(gtruth), errs=np.asarray(errs, np.float64), max_err=float(max(errs)) if errs else 0.0, all_certified=bool(all((e < 1e-09 for e in errs))))
    out.update(stats)
    return out

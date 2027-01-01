"""escape/switch.py — the switch-differential readers (F17's exact reader; B3C2-N10 / B3C10-N26).

`Switch Δ = E[∂(alternative_output)/∂(relevant_input)]` read EXACTLY: the alternative-vs-incumbent logit
MARGIN's input-embedding gradient, by fp64 autograd through the model's own forward (`inputs_embeds` — a
native recompute-from-weights read; no hook, no mutation). Sign semantics per the source (B3C2-N11/N12,
B3C10-N27–N29): positive = escape route, negative = anti-escape/co-option, near-zero = atrophy — where
"near-zero" REQUIRES a declared band (B3C10-K02: without a tolerance the three-way classification is
undefined); `calibration_band` derives it from matched-random directions through the identical machinery
(the [139]-P5 calibration-class discipline). The relevant-input direction is derived NON-IMAGE-wise
(`class_contrast_direction`: embedding-space class contrast — napkin 4: forward-image-derived directions
carry the propagator's expansion bias). The discrete sibling (`switch_contrast`, two exact forwards) is
committed beside the continuous form; their split is a finding, not an error.

Grain statement (the escape-geometry derivation page §1): the read is an INFERENCE-TIME expected input
derivative at fixed weights; its OBJECT is the training-installed route structure. It is not [178]'s
symmetric PSD consumption Gram and not the momentum page's trajectory summaries.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
__all__ = ['switch_gradient', 'switch_differential', 'switch_contrast', 'switch_census', 'class_contrast_direction', 'calibration_band', 'classify_route']

def _embeds(model, ids):
    """The model's own input-embedding rows for an id sequence — [1, T, d], the model's dtype/device.
    Uses `get_input_embeddings()` (gpt2 wte / neox embed_in), so the lookup is the model's own."""
    ids = torch.as_tensor(ids, dtype=torch.long).reshape(1, -1)
    return model.get_input_embeddings()(ids)

def _margin_from_embeds(model, E, alt_id, inc_id, q_pos=-1):
    """The alternative-vs-incumbent logit margin z_alt − z_inc at q_pos, forwarded from input embeddings.
    HF adds any absolute position embedding internally, so this equals the input_ids forward exactly
    (gate cell 1 certifies the equality per arch)."""
    z = model(inputs_embeds=E).logits[0, q_pos]
    return z[alt_id] - z[inc_id]

def switch_gradient(model, ids, in_pos, alt_id, inc_id, q_pos=-1):
    """The switch differential's VECTOR form: ∂[z_alt − z_inc](q_pos) / ∂ e_(in_pos) — the exact
    input-embedding gradient of the margin, by autograd through the model's own forward. Returns
    (grad [d], margin float). Causality is the model's own: in_pos beyond q_pos gives exactly 0."""
    E = _embeds(model, ids).detach().clone().requires_grad_(True)
    m = _margin_from_embeds(model, E, alt_id, inc_id, q_pos)
    g, = torch.autograd.grad(m, E)
    return (g[0, in_pos].detach(), float(m.detach()))

def switch_differential(model, ids, in_pos, direction, alt_id, inc_id, q_pos=-1):
    """The switch differential along a declared relevant-input direction (unit vectors recommended):
    grad · direction. Returns (value float, margin float)."""
    g, m = switch_gradient(model, ids, in_pos, alt_id, inc_id, q_pos)
    d = torch.as_tensor(direction, dtype=g.dtype)
    return (float(g @ d), m)

def switch_contrast(model, ids, in_pos, tok_a, tok_b, alt_id, inc_id, q_pos=-1):
    """The exact DISCRETE sibling: margin with tok_a at in_pos minus margin with tok_b — two exact
    forwards, no linearization. Antisymmetric in (tok_a, tok_b) by construction."""
    ids = np.asarray(ids).copy().reshape(-1)
    out = []
    for t in (tok_a, tok_b):
        ids2 = ids.copy()
        ids2[in_pos] = t
        with torch.no_grad():
            z = model(torch.as_tensor(ids2, dtype=torch.long).reshape(1, -1)).logits[0, q_pos]
        out.append(float(z[alt_id] - z[inc_id]))
    return out[0] - out[1]

def class_contrast_direction(model, alt_ids, inc_ids, normalize=True):
    """The NON-IMAGE relevant-input direction: mean embedding of the alternative class minus mean embedding
    of the incumbent class, in the model's own input-embedding space (napkin 4's non-image derivation —
    no forward image, no propagator bias). Returns a [d] vector (unit-norm when normalize)."""
    W = model.get_input_embeddings().weight.detach()
    d = W[torch.as_tensor(list(alt_ids), dtype=torch.long)].mean(0) - W[torch.as_tensor(list(inc_ids), dtype=torch.long)].mean(0)
    return d / d.norm() if normalize else d

def switch_census(model, cells, direction, alt_id, inc_id):
    """E[·] made explicit (B3C2-F01 leaves the distribution unspecified — here it is the argument):
    `cells` = [(ids, in_pos, q_pos), ...]; returns (mean, per-cell list)."""
    vals = [switch_differential(model, ids, in_pos, direction, alt_id, inc_id, q_pos)[0] for ids, in_pos, q_pos in cells]
    return (float(np.mean(vals)), vals)

def calibration_band(model, cells, alt_id, inc_id, n_dirs=32, seed=0, orth_to=None, q=(5.0, 95.0)):
    """The K02 near-zero band: census means of matched-random UNIT directions through the IDENTICAL
    machinery (the calibration class that must run in every fan). `orth_to`: optionally project every
    random direction orthogonal to a vector (plants exact zeros — the gate's atrophy cell). Returns
    (lo, hi, per-direction means)."""
    d = model.get_input_embeddings().weight.shape[1]
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(int(n_dirs)):
        v = torch.as_tensor(rng.standard_normal(d), dtype=torch.float64)
        if orth_to is not None:
            u = torch.as_tensor(orth_to, dtype=torch.float64)
            v = v - v @ u / (u @ u) * u
        v = v / v.norm()
        means.append(switch_census(model, cells, v, alt_id, inc_id)[0])
    lo, hi = (np.percentile(means, q[0]), np.percentile(means, q[1]))
    return (float(lo), float(hi), means)

def classify_route(value, band):
    """{'escape' | 'anti-escape' | 'atrophy-band'} — the three-way sign classification WITH the declared
    band (B3C10-N29 + K02: no band, no classification)."""
    lo, hi = band
    if lo <= value <= hi:
        return 'atrophy-band'
    return 'escape' if value > hi else 'anti-escape'

def switch_layer_fan(model, ids, in_pos, direction, alt_id, inc_id, q_pos=-1):
    """The EXACT per-block fan of the switch differential (the B3C10-B08 layerwise read; the drawer's
    named successor, built 2026-07-12 second pass). With x_{l+1} = x_l + w_l(x_l) the residual stream
    at the model's own block boundaries (`output_hidden_states` — native HF output, no hook), the
    margin gradient TELESCOPES:

        dm/de[in_pos]·d  =  sum_{l=0}^{L-2} (g_l − g_{l+1})[in_pos]·d  +  g_{L-1}[in_pos]·d,

    g_l = dm/dx_l, all from ONE backward pass. term_l (l ≤ L−2) is block l's Jacobian-transpose
    contribution at in_pos; the LAST term carries block L−1 plus the direct path (final norm +
    unembedding — nonzero at in_pos == q_pos only through ln_f/readout, which is exactly the
    self-position direct-path geometry the [193] pilot suspected: now a readable fan component).
    HF gotcha (the J-lens lesson): hidden_states[-1] is POST-final-norm — the fan uses the L raw
    block-input entries hs[0..L-1] only. Returns (terms [L], total, closure_residual) — the closure
    |sum(terms) − total| is the residual→0 verification; causality: in_pos beyond q_pos gives an
    all-zero fan."""
    E = _embeds(model, ids).detach().clone().requires_grad_(True)
    out = model(inputs_embeds=E, output_hidden_states=True)
    z = out.logits[0, q_pos]
    m = z[alt_id] - z[inc_id]
    hs = out.hidden_states[:-1]
    grads = torch.autograd.grad(m, [E] + list(hs))
    d = torch.as_tensor(direction, dtype=grads[0].dtype)
    total = float(grads[0][0, in_pos] @ d)
    g = [gr[0, in_pos] for gr in grads[1:]]
    terms = [float((g[l] - g[l + 1]) @ d) for l in range(len(g) - 1)] + [float(g[-1] @ d)]
    return (terms, total, abs(sum(terms) - total))

"""diagnostics/reads.py — small exact reads promoted from AFFECT-ATLAS: per-neuron axis contribution + the comparator signature.

  neuron_axis_contrib   the per-neuron contribution to an ARBITRARY read direction (the composition read as the neurons
                        SUMMING on a shared axis) — AFFECT e75 `val_neurons`.
  comparator_strength   the SECOND-ORDER signature — does a readout read the DIFFERENCE (outcome − expect)? — AFFECT e79.

The fan the comparator composes is backend-parametric; `neuron_axis_contrib` is now backend-parametric too (via the
read-contract's `mlp_neuron_writes` + `recon` internals).

NOT the same read as `readers.neuron_decompose` (the cleanup-pass check is resolved — they measure different quantities):
`neuron_decompose` reads per-neuron contributions to a target−foil LOGIT margin routed THROUGH the final norm (centered
write rows · γ/σ · (U[t]−U[f])); `neuron_axis_contrib` reads the RAW per-neuron write onto an arbitrary residual-space
axis (pre-final-norm, no γ/σ, no centering). Pre-norm-residual-axis vs post-norm-logit-margin — kept separate on purpose.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
from ..readers import from_weights_fan, _default_backend
from ..native_compiler import recon_forward

def neuron_axis_contrib(model, ids, read_pos, layer, direction, backend=None):
    """Per-neuron contribution to `direction` from mlp `layer`'s raw write (pre-final-norm): actⱼ · (write_rowⱼ · direction),
    read from the exact activations (AFFECT e75 `val_neurons`). Their SUM is the mlp write onto `direction` minus the mlp
    output bias's component — so a composed write reads as its neurons summing on the shared axis. Backend-parametric via
    the read-contract (`recon` internals `act` + `mlp_neuron_writes`); the gpt2 default reproduces the original numbers.
    Returns a numpy array [n_inner]."""
    backend = backend or _default_backend()
    _l, _R, _w, internals = backend.recon(model, ids)
    act = np.asarray(internals[layer]['act'], float)[read_pos]
    rows, _bias = backend.mlp_neuron_writes(model, layer)
    dirv = np.asarray(direction, float)
    return act * (np.asarray(rows, float) @ dirv)

def comparator_strength(model, outcome_dir, expect_dir, target, foil, *, base_inject=None, dev=50, s_in=2.0, delta=0.6, backend=None):
    """The SECOND-ORDER signature read (AFFECT e79): does the readout toward (target − foil) read the DIFFERENCE
    (outcome − expect)? Finite-difference the EXACT fan: d(fan)/d(expect) at outcome=0 and d(fan)/d(outcome) at expect=0.
    A true COMPARATOR differences → dV_expect ≈ −dV_outcome; a first-order reader (reads outcome alone) has dV_expect ≈ 0.
    `base_inject` is an optional constant vector added to every injection (e.g. a background + a code direction). Returns
    (dV_expect, dV_outcome, worst_residual)."""
    base = np.zeros(model.config.n_embd) if base_inject is None else np.asarray(base_inject, float)
    od = np.asarray(outcome_dir, float)
    xd = np.asarray(expect_dir, float)

    def fan_at(outcome, expect):
        with torch.no_grad():
            model.transformer.wte.weight[dev] = torch.tensor(base + s_in * outcome * od + s_in * expect * xd)
        _con, ld, res = from_weights_fan(model, [dev], 0, target, foil, backend=backend)
        return (float(ld), abs(float(res)))
    vlo, r1 = fan_at(0.0, -delta)
    vhi, r2 = fan_at(0.0, +delta)
    olo, r3 = fan_at(-delta, 0.0)
    ohi, r4 = fan_at(+delta, 0.0)
    dV = (vhi - vlo) / (2 * delta)
    do = (ohi - olo) / (2 * delta)
    return (dV, do, max(r1, r2, r3, r4))

def _build_substrate(seed=0):
    GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
    GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=64, n_positions=8, n_embd=32, n_layer=2, n_head=4, n_inner=64, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    return GPT2LMHeadModel(cfg).double().eval()

def _plant(kind, good=51, bad=52):
    """Plant on mlp0: 'comparator' = the e74/e79 ±-pairs (outcome->+val, expect->-val) so the readout reads outcome−expect;
    'first_order' = only outcome->+val (expect is an idle input). Readout GOOD=+val, BAD=-val. c_proj.bias zeroed (so the
    per-neuron contributions sum EXACTLY to the mlp write onto a direction). Returns (model, E)."""
    from ..construct.basis import orthonormal_1ortho
    model = _build_substrate()
    d = model.config.n_embd
    E = dict(zip(['outcome', 'expect', 'val', 'bg'], orthonormal_1ortho(d, 4)))
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.weight[good] = torch.tensor(E['val'])
        model.lm_head.weight[bad] = torch.tensor(-E['val'])
        h0 = model.transformer.h[0]
        h0.attn.c_attn.weight.zero_()
        h0.attn.c_attn.bias.zero_()
        h0.attn.c_proj.weight.zero_()
        h0.attn.c_proj.bias.zero_()
        for L in range(model.config.n_layer):
            m = model.transformer.h[L].mlp
            m.c_fc.weight.zero_()
            m.c_fc.bias.zero_()
            m.c_proj.weight.zero_()
            m.c_proj.bias.zero_()
        mlp = h0.mlp
        mlp.c_fc.weight[:, 0] = torch.tensor(E['outcome'])
        mlp.c_proj.weight[0, :] = torch.tensor(E['val'])
        mlp.c_fc.weight[:, 1] = torch.tensor(-E['outcome'])
        mlp.c_proj.weight[1, :] = torch.tensor(-E['val'])
        if kind == 'comparator':
            mlp.c_fc.weight[:, 2] = torch.tensor(E['expect'])
            mlp.c_proj.weight[2, :] = torch.tensor(-E['val'])
            mlp.c_fc.weight[:, 3] = torch.tensor(-E['expect'])
            mlp.c_proj.weight[3, :] = torch.tensor(E['val'])
    return (model, E)

def gate():
    print('=== reads gate: neuron_axis_contrib (per-neuron sum identity) + comparator_strength (2nd-order signature) ===\n')
    ok = True
    model, E = _plant('comparator')
    with torch.no_grad():
        model.transformer.wte.weight[50] = torch.tensor(8.0 * E['bg'] + 2.0 * E['outcome'] + 2.0 * E['expect'])
    contrib = neuron_axis_contrib(model, [50], 0, 0, E['val'])
    _l, _R, writes, _i = recon_forward(model, [50])
    mlp_write = float(np.asarray(writes['mlp', 0])[0] @ np.asarray(E['val'], float))
    id_err = abs(float(contrib.sum()) - mlp_write)
    g1 = id_err < 1e-12
    ok = ok and g1
    print(f"  (1) neuron_axis_contrib: Σ per-neuron {contrib.sum():+.3f} == mlp write onto e_val {mlp_write:+.3f} (|d| {id_err:.1e})   {('OK' if g1 else 'XX')}")
    mc, Ec = _plant('comparator')
    dVc, doc, r1 = comparator_strength(mc, Ec['outcome'], Ec['expect'], 51, 52, base_inject=8.0 * np.asarray(Ec['bg'], float))
    mf, Ef = _plant('first_order')
    dVf, dof, r2 = comparator_strength(mf, Ef['outcome'], Ef['expect'], 51, 52, base_inject=8.0 * np.asarray(Ef['bg'], float))
    g2 = dVc < -0.3 and doc > 0.3 and (abs(dVc + doc) < 0.1) and (abs(dVf) < 0.05)
    ok = ok and g2 and (max(r1, r2) < 1e-09)
    print(f"  (2) comparator: dV/d(expect) {dVc:+.2f} ~ −dV/d(outcome) {doc:+.2f} (differences) ; first-order dV {dVf:+.2f} ~ 0 (no comparator)   {('OK' if g2 else 'XX')}")
    print(f'  worst fan residual {max(r1, r2):.1e}')
    print(f"\n  -> reads gate: {('PASS' if ok else 'FAIL')} (the per-neuron contributions sum exactly to the axis write; the comparator signature distinguishes a difference-reader from a first-order reader; residuals → 0)")
    return ok
if __name__ == '__main__':
    raise SystemExit(0 if gate() else 1)

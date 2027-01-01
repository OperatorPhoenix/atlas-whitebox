"""construct/field.py — the CONTAINMENT FIELD: an outward · conditional · monotone exclusion on a carried possibility space.

The deepest control primitive (CHIDI-T principles 12–14). A self-restoring constraint READS a combination and RESTORES that
same combination toward a setpoint (read-target == write-target). A containment field is different in kind — it has four
properties at once:
  (A) OUTWARD      reads A (perception), writes an elimination onto a DIFFERENT variable B (read_dir ⊥ write_dir) — it walls
                   off OTHERS, it does not pull itself.
  (B) CONDITIONAL  fires ONLY when A is in the recognized condition (a GELU gate on the perception), not unconditionally.
  (C) MONOTONE     the write is an EXCLUSION accumulated into a carried Ψ that only contracts — once eliminated, kept eliminated.
  (·) Ψ CARRIED    the loop carries the possibility space as a first-class object, not point-state with Ψ re-derived.
And its action is SOLVED, not searched: the emission is predicted analytically (gelu_new of the exact ln_forward read) before
the forward — predict==realize to machine zero.

Promoted from LIVING-ATLAS e90. The affect/CSP SEMANTICS (which direction is which condition, the variable domains) stay in the
application; here the mechanism is general — the gains and the layer are args, the possibility space is passed in. Lives in
`construct/` because a field is a PLANTED circuit read exact (the reasoner drawer composes it — reachability, per-context banks).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
inject_and_read = _wb_from_optional_one('atlas_whitebox.construct.world', 'inject_and_read', extra='optional')
BG = _wb_from_optional_one('atlas_whitebox.construct.world', 'BG', extra='optional')
from atlas_whitebox.atoms import ln_forward
S_ON = 3.0
S_OFF = 0.0

def gelu_new(x):
    """GPT-2's activation (gelu_new, the tanh form) — so a DERIVED emission matches the native activation exactly."""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))

def _resid0(world, inject, layer_pos=0):
    """The EXACT residual into the block's ln_2 at [DEV]: injected wte[DEV] + wpe[0] (attn zeroed). Read wpe[0], don't drop it."""
    vec = np.zeros(world.d)
    for name, sc in inject.items():
        vec = vec + sc * world.dir(name)
    wpe0 = world.model.transformer.wpe.weight[layer_pos].detach().numpy().astype(float)
    return vec + wpe0

def ln2_read(world, inject, name, *, layer=0):
    """The EXACT pre-mlp(layer) read of `name`: ln_2(resid0)·dir(name), via the engine's ln_forward (the σ-shadow, exact)."""
    ln2 = world.model.transformer.h[layer].ln_2
    lr = ln_forward(_resid0(world, inject), ln2.weight.detach().numpy().astype(float), ln2.bias.detach().numpy().astype(float))
    return float(lr @ world.dir(name))

def calibrate_theta(world, cond_name, *, read_gain=2.0, s_on=S_ON, s_off=S_OFF, layer=0):
    """Read-tuned threshold: preact = read_gain·read(cond) − theta crosses 0 at the MIDPOINT read between the condition present
    and absent (the σ-shadow handled exactly by ln_forward). Fires on A=X, silent on A≠X — calibrated against the read, not guessed."""
    r_on = ln2_read(world, {'bg': BG, cond_name: s_on}, cond_name, layer=layer)
    r_off = ln2_read(world, {'bg': BG, cond_name: s_off}, cond_name, layer=layer)
    return read_gain * 0.5 * (r_on + r_off)

def plant_field(world, var, value, cond_name, excl_name, *, layer=0, read_gain=2.0, write_gain=4.0, unconditional=False, self_name=None):
    """Plant a containment-field emitter in mlp[layer]: a GELU neuron that READS `cond_name` (perception), gates on
    read_gain·read − theta, and WRITES write_gain·`excl_name` (the exclusion of `value` at variable `var`). read_dir ⊥ write_dir
    by the 1-orthogonal registry → OUTWARD by construction. Controls: `unconditional` drops the gate (a +bias that always fires);
    `self_name` makes read==write dir (a self-restoring constraint, not a field). Returns a field handle."""
    n = world.neuron(layer)
    mlp = world.model.transformer.h[layer].mlp
    read_name = self_name if self_name is not None else cond_name
    write_name = self_name if self_name is not None else excl_name
    theta = 0.0 if unconditional else calibrate_theta(world, read_name, read_gain=read_gain, layer=layer)
    with torch.no_grad():
        mlp.c_fc.weight[:, n] = torch.as_tensor(read_gain * world.dir(read_name))
        mlp.c_fc.bias[n] = 3.0 if unconditional else -theta
        mlp.c_proj.weight[n, :] = torch.as_tensor(write_gain * world.dir(write_name))
    rt = world.readout('rd_' + write_name, world.dir(write_name))
    return {'n': n, 'layer': layer, 'var': var, 'value': value, 'cond': cond_name, 'read': read_name, 'write': write_name, 'theta': theta, 'rtok': rt, 'read_gain': read_gain, 'write_gain': write_gain}

def field_inject(conditions, *, s_on=S_ON, s_off=S_OFF):
    """Build the inject dict for a set of conditions ({name: bool}) — bg background + s_on/s_off per condition."""
    inj = {'bg': BG}
    for c, on in conditions.items():
        inj[c] = s_on if on else s_off
    return inj

def read_field(world, inject, field, foil_tok):
    """One native pass. emission = the field's write onto its EXCLUSION dir (off `writes`, pre-ln_f, machine-exact). onto_read =
    the write onto the READ dir (the OUTWARD check: ~0 for a field). Returns (emission, onto_read, act, fan, residual)."""
    ld, writes, internals, res = inject_and_read(world, inject, field['rtok'], foil_tok)
    w = np.asarray(writes['mlp', field['layer']])[0]
    emission = float(w @ world.dir(field['write']))
    onto_read = float(w @ world.dir(field['read']))
    act = float(internals[field['layer']]['act'][0, field['n']])
    return (emission, onto_read, act, float(ld), res)

def predict_emission(world, inject, field):
    """The emission DERIVED before running: gelu_new(read_gain·ln_read(cond) − theta) · write_gain. ln via ln_forward; gelu_new is
    GPT-2's activation → predict==realize to machine zero (the field's action is SOLVED, not searched)."""
    r = ln2_read(world, inject, field['read'], layer=field['layer'])
    return gelu_new(field['read_gain'] * r - field['theta']) * field['write_gain']

def run_sequence(world, cond_seq, fields, foil_tok, fire_thresh, var_domains, *, monotone=True):
    """Run a SEQUENCE of condition-sets, carrying Ψ across them (monotone: an eliminated value never re-enters) or RE-DERIVING Ψ
    each step (the corrective foil → an exclusion reverses when its condition drops, Ψ grows). `var_domains` = {var: [values]}.
    Returns (Ψ, trace, worst_residual)."""
    Psi = {v: set(vals) for v, vals in var_domains.items()}
    worst, trace = (0.0, [])
    for conditions in cond_seq:
        inj = field_inject(conditions)
        if not monotone:
            Psi = {v: set(vals) for v, vals in var_domains.items()}
        for f in fields:
            emission, _or, _a, _ld, res = read_field(world, inj, f, foil_tok)
            worst = max(worst, res)
            if emission > fire_thresh and f['value'] in Psi[f['var']]:
                Psi[f['var']].discard(f['value'])
        trace.append({v: set(s) for v, s in Psi.items()})
    return (Psi, trace, worst)

def fate(Psi):
    """The fate from the carried possibility space: any empty domain → CONTRADICT; else QUIESCE."""
    return 'CONTRADICT' if any((len(s) == 0 for s in Psi.values())) else 'QUIESCE'

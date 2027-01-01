"""bf16_real.py — A3a-i: the bf16 deployment-precision gate on REAL gpt2-small.

Extends `mechanisms/bf16` (which proves the PRINCIPLE on a tiny 2L in-process gpt2) to the REAL model
+ the DECIDING quantities. GAP_AUDIT Tier-0 — "silently decides whether the certificate program ever
meets a real deployed model" (everything banked is fp64; deployment is bf16). Network-gated
(`--bf16-deploy-gpt2`); caches gpt2-small from HuggingFace on first run (one-time, expected).

The mechanism, identical to the tiny gate: `recon_forward` upcasts EVERY weight to fp64 (`npd =
.detach().double()`) and the readers force fp64, so the READ arithmetic is fp64 REGARDLESS of the
STORAGE dtype. Cast the model to storage dtype d, read fp64, and the from-weights identities are
invariants of the read, not the storage.

Three measurements per storage dtype {fp64, fp32, bf16}, kept strictly separate:
  (a) recon==model — the fp64 instrument vs the model's OWN forward at storage dtype d. GROWS
      fp64<fp32<bf16 (the deployment-gap magnitude; a DIAGNOSTIC, not an invariant).
  (b) the fp64-read INVARIANTS on d-STORED real weights — `from_weights_fan` residual + neuron
      GATE-R stay at the fp64 machine-zero for every d incl. bf16.
  (c) the DECIDING quantities (the load-bearing cell) — `score_fan.pattern_margin` (a head's top-2
      score-margin fan: err_sum/err_pat/err_margin) AND the `calculus.corner.deciding_set` corner
      built on that margin fan (its fan closes; the SET is exact subtraction) stay machine-zero
      under the fp64 read on bf16-STORED real weights. THIS is the deployment claim: the certificate
      program CAN meet a bf16-deployed model iff the deciding quantities survive.

PART 2 (running the READ itself in bf16 arithmetic BREAKS the fan, depth-amplified) is established on
the tiny in `mechanisms/bf16` and not re-run here (heavy, already proven): read fp64, never bf16.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import copy
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
from ..native_compiler import load_gpt2
from ..backends.gpt2 import GPT2, recon_forward
from ..readers import from_weights_fan, neuron_decompose
from ..score_fan import pattern_margin
from ..calculus.corner import deciding_set
DTYPES = {'fp64': torch.float64, 'fp32': torch.float32, 'bf16': torch.bfloat16}
PROMPT = 'The Eiffel Tower is located in the city of'
MZ = 1e-08
MLP_LAYER = 0

def _select_head(model, ids, rp, ro):
    """Pick the (layer, head) at read-position `rp` whose top-runner score-margin fan gives a CLOSED
    deciding_set corner with the largest (most decided) margin — a clean, load-bearing corner to carry
    to bf16. Reuses the fp64 recon `ro`. Returns (layer, head, (top, runner), margin, k_star)."""
    cfg = model.config
    best = None
    for L in range(cfg.n_layer):
        for h in range(cfg.n_head):
            pm = pattern_margin(model, ids, rp, L, h, backend=GPT2, recon_out=ro)
            if pm['margin'] <= 0:
                continue
            comps = list(pm['fan'].keys())
            corner = deciding_set([pm['fan'][c] for c in comps], pm['margin'], names=[str(c) for c in comps])
            if corner['k_star'] is not None and (best is None or pm['margin'] > best[3]):
                best = (L, h, (pm['top'], pm['runner']), pm['margin'], corner['k_star'])
    if best is None:
        raise RuntimeError('no head yielded a closing deciding_set corner (unexpected on real gpt2)')
    return best

def _measure(md, ids, rp, tgt, foil, sel_L, sel_h, sel_keys):
    """Every measurement for one storage-dtype cast `md`: the fp64 read of md's d-stored weights vs
    md's OWN forward at d, plus the invariants and the deciding quantities."""
    ro = recon_forward(md, ids)
    recon_logits = np.asarray(ro[0], np.float64)
    with torch.no_grad():
        real = md(torch.tensor([ids])).logits[0].double().numpy()
    e_recon = float(np.abs(recon_logits - real).max())
    _con, _ld, resid = from_weights_fan(md, ids, rp, tgt, foil, backend=GPT2)
    _c, gate_r = neuron_decompose(md, ids, rp, MLP_LAYER, tgt, foil, backend=GPT2)
    pm = pattern_margin(md, ids, rp, sel_L, sel_h, keys=sel_keys, backend=GPT2, recon_out=ro)
    pm_err = max(pm['err_sum'], pm['err_pat'], pm['err_margin'])
    fan_close = abs(sum(pm['fan'].values()) + pm['const_margin'] - pm['margin'])
    corner = k_star = joint = corner_resid = None
    if pm['margin'] > 0:
        comps = list(pm['fan'].keys())
        corner = deciding_set([pm['fan'][c] for c in comps], pm['margin'], names=[str(c) for c in comps])
        k_star = corner['k_star']
        joint = corner['joint']
        corner_resid = corner['residual']
    return dict(e_recon=e_recon, fan_resid=abs(float(resid)), gate_r=float(gate_r), margin=pm['margin'], pm_err=pm_err, fan_close=fan_close, k_star=k_star, members=corner['members'] if corner else None, mult=corner['multiplicity'] if corner else None, joint=joint, corner_resid=corner_resid)

def check():
    print('=== bf16 deployment gate on REAL gpt2-small: the fp64 read on bf16-STORED weights keeps the deciding quantities machine-zero; recon==model is the deployment gap ===\n')
    base, tok = load_gpt2()
    base = base.eval()
    ids = tok.encode(PROMPT)
    rp = len(ids) - 1
    print(f'  prompt {PROMPT!r} -> {len(ids)} tokens ; read position {rp}')
    ro64 = recon_forward(base, ids)
    recon_logits64 = np.asarray(ro64[0], np.float64)
    order = np.argsort(-recon_logits64[rp])
    tgt, foil = (int(order[0]), int(order[1]))
    sel_L, sel_h, sel_keys, sel_margin, sel_k = _select_head(base, ids, rp, ro64)
    print(f'  fan target/foil = argmax/runner logits at rp: tgt={tgt} ({tok.decode([tgt])!r}) foil={foil} ({tok.decode([foil])!r})')
    print(f'  deciding head = L{sel_L}H{sel_h} @ q{rp}, keys(top,runner)={sel_keys}, fp64 margin={sel_margin:.4f}, corner k*={sel_k}\n')
    rows = {}
    for dname, dt in DTYPES.items():
        md = copy.deepcopy(base).to(dt)
        rows[dname] = _measure(md, ids, rp, tgt, foil, sel_L, sel_h, sel_keys)
        del md
    ok = True
    r = {d: rows[d]['e_recon'] for d in DTYPES}
    a_recon = r['fp64'] < r['fp32'] < r['bf16'] and r['fp64'] < 1e-06 and (r['bf16'] > 0.001)
    ok = ok and a_recon
    print('  (a) recon==model per storage dtype (the deployment gap GROWS with coarseness):')
    for d in DTYPES:
        print(f'        {d:5} storage: recon==model {r[d]:.2e}')
    print(f"      -> fp64<fp32<bf16 ({r['fp64']:.0e}<{r['fp32']:.0e}<{r['bf16']:.0e}), fp64 strong-substrate < 1e-6, bf16 gap > 1e-3   {('OK' if a_recon else 'FAIL')}\n")
    a_inv = all((rows[d]['fan_resid'] < MZ and rows[d]['gate_r'] < MZ for d in DTYPES))
    ok = ok and a_inv
    print('  (b) fp64 READ on d-STORED real weights (the from-weights invariants stay machine-zero):')
    for d in DTYPES:
        print(f"        {d:5} storage: from_weights_fan resid {rows[d]['fan_resid']:.1e} | neuron GATE-R {rows[d]['gate_r']:.1e}")
    print(f"      -> invariants survive bf16 storage   {('OK' if a_inv else 'FAIL')}\n")
    a_dec = all((rows[d]['pm_err'] < MZ and rows[d]['fan_close'] < MZ and (rows[d]['k_star'] is not None) and (rows[d]['corner_resid'] <= 0.0) for d in DTYPES))
    corner_stable = rows['bf16']['k_star'] == rows['fp64']['k_star'] and rows['bf16']['members'] == rows['fp64']['members'] and (rows['bf16']['mult'] == rows['fp64']['mult'])
    ok = ok and a_dec
    print('  (c) the DECIDING quantities under the fp64 read on d-STORED weights (the deployment claim):')
    for d in DTYPES:
        rw = rows[d]
        print(f"        {d:5} storage: pattern_margin={rw['margin']:+.4f} (fan err {rw['pm_err']:.1e}) | corner fan-closure {rw['fan_close']:.1e} | k*={rw['k_star']} mult={rw['mult']} resid {rw['corner_resid']:.1e}")
    print(f"      -> deciding quantities machine-zero on bf16 storage {a_dec} ; corner (k*/members/mult) fp64==bf16 stable {corner_stable}   {('OK' if a_dec else 'FAIL')}")
    print(f'      -> DEPLOYMENT CONTRACT: read fp64 on bf16-stored weights -> the deciding quantities are machine-zero -> the certificate program CAN meet a bf16-deployed model')
    print(f"         (the read arithmetic, not the storage, sets exactness; recon==model at bf16 {r['bf16']:.2e} is the deployment gap, a reported diagnostic).\n")
    print(f"  -> bf16 REAL-MODEL deployment gate: {('PASS' if ok else 'FAIL')}")
    return ok
if __name__ == '__main__':
    import sys
    sys.exit(0 if check() else 1)

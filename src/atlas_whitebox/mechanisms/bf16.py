"""bf16-contract — the deployment-precision debt (the run-3 lift): do the from-weights identities survive
bf16? GAP_AUDIT Tier-0 ("silently decides whether the certificate program ever meets a real deployed
model" — everything banked is fp64, deployment is bf16).

The answer, gated on a tiny in-process gpt2 (no download). TWO measurements, kept strictly separate:
  PART 1 — the fp64 INSTRUMENT reading a model cast to storage dtype d. `recon_forward` upcasts every
    weight to fp64 (npd = .double()) and the readers force fp64, so the read arithmetic is fp64 REGARDLESS
    of storage dtype. Result: the fan residual + neuron GATE-R stay at the fp64 machine-zero for fp64/fp32/
    BF16 STORAGE alike — they are invariants of the READ arithmetic, not the storage dtype — while
    `recon==model` (vs the model's OWN forward at d) GROWS (the deployment gap). So recon==model is a
    DIAGNOSTIC, not an invariant.
  PART 2 — the instrument ITSELF at precision d (a faithful torch port of recon+fan+GATE-R, GATED against
    the repo at fp64). Running the READ in bf16 arithmetic BREAKS the fan residual (depth-amplified). So:
    read the deciding quantities in fp64 on the bf16-stored weights; never run the read itself in bf16.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import math
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
from ..backends.gpt2 import GPT2, recon_forward
from ..readers import from_weights_fan, neuron_decompose
IDS = [3, 1, 4, 1, 5, 9, 2]
TGT, FOIL = (7, 2)
RP = len(IDS) - 1
EPS = 1e-05
DTYPES = {'fp64': torch.float64, 'fp32': torch.float32, 'bf16': torch.bfloat16}

def _build_tiny():
    GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
    GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
    torch.manual_seed(0)
    cfg = GPT2Config(n_layer=2, n_head=2, n_embd=8, n_positions=8, vocab_size=16, n_inner=16, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    return GPT2LMHeadModel(cfg).eval()

def _part1(model_at_d):
    """The fp64 read (recon + fan + GATE-R) vs the model's OWN forward at its storage dtype."""
    logits, _r, _w, _ = recon_forward(model_at_d, IDS)
    with torch.no_grad():
        real = np.asarray(model_at_d(torch.tensor([IDS])).logits[0].double().numpy())
    e_recon = float(np.abs(np.asarray(logits, np.float64) - real).max())
    _con, _ld, resid = from_weights_fan(model_at_d, IDS, RP, TGT, FOIL, backend=GPT2)
    _c, ngr = neuron_decompose(model_at_d, IDS, RP, 0, TGT, FOIL, backend=GPT2)
    return (e_recon, abs(float(resid)), float(ngr))

def _p(t, dt):
    return t.detach().to(dt)

def _gelu_t(x):
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * x ** 3)))

def _ln_t(x, gamma, beta, eps=EPS):
    xc = x - x.mean(-1, keepdim=True)
    return xc / torch.sqrt((xc ** 2).mean(-1, keepdim=True) + eps) * gamma + beta

def _torch_recon(model, dt):
    m = model.to(dt)
    cfg = m.config
    L, NH, D = (cfg.n_layer, cfg.n_head, cfg.n_embd)
    DH = D // NH
    wte = _p(m.transformer.wte.weight, dt)
    wpe = _p(m.transformer.wpe.weight, dt)
    U = _p(m.lm_head.weight, dt)
    lnfw = _p(m.transformer.ln_f.weight, dt)
    lnfb = _p(m.transformer.ln_f.bias, dt)
    n = len(IDS)
    x = wte[torch.tensor(IDS)] + wpe[torch.arange(n)]
    writes = {'embed': x.clone()}
    act0 = pjW0 = pjb0 = None
    mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
    for i in range(L):
        h_ = m.transformer.h[i]
        ln1w, ln1b = (_p(h_.ln_1.weight, dt), _p(h_.ln_1.bias, dt))
        ln2w, ln2b = (_p(h_.ln_2.weight, dt), _p(h_.ln_2.bias, dt))
        caW, cab = (_p(h_.attn.c_attn.weight, dt), _p(h_.attn.c_attn.bias, dt))
        apW, apb = (_p(h_.attn.c_proj.weight, dt), _p(h_.attn.c_proj.bias, dt))
        fcW, fcb = (_p(h_.mlp.c_fc.weight, dt), _p(h_.mlp.c_fc.bias, dt))
        pjW, pjb = (_p(h_.mlp.c_proj.weight, dt), _p(h_.mlp.c_proj.bias, dt))
        h = _ln_t(x, ln1w, ln1b)
        qkv = h @ caW + cab
        Q, Kk, V = (qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:])
        z = torch.zeros((n, D), dtype=dt)
        for hd in range(NH):
            sl = slice(hd * DH, (hd + 1) * DH)
            s = (Q[:, sl] @ Kk[:, sl].T / math.sqrt(DH)).masked_fill(mask, float('-inf'))
            full = torch.softmax(s, dim=-1) @ V[:, sl]
            writes['h', i, hd] = full @ apW[sl, :]
            z[:, sl] = full
        writes['ab', i] = apb.unsqueeze(0).expand(n, D).clone()
        x = x + (z @ apW + apb.unsqueeze(0).expand(n, D))
        act = _gelu_t(_ln_t(x, ln2w, ln2b) @ fcW + fcb)
        if i == 0:
            act0, pjW0, pjb0 = (act.clone(), pjW.clone(), pjb.clone())
        mout = act @ pjW + pjb
        writes['mlp', i] = mout
        x = x + mout
    logits = _ln_t(x, lnfw, lnfb) @ U.T
    return (logits, x, writes, act0, (pjW0, pjb0, lnfw, lnfb, U))

def _fan_gate_at_d(model, dt):
    """The fan residual + layer-0 neuron GATE-R computed ENTIRELY in dtype dt from the torch recon."""
    logits, resid_final, writes, act0, (pjW, pjb, lnfw, lnfb, U) = _torch_recon(model, dt)
    dvec = U[TGT] - U[FOIL]
    rc = resid_final[RP] - resid_final[RP].mean()
    sigma = torch.sqrt((rc * rc).mean() + EPS)

    def through(w):
        wc = w - w.mean()
        return (wc * lnfw / sigma * dvec).sum()
    con = {k: through(w[RP]) for k, w in writes.items()}
    con['ln_f_bias'] = (lnfb * dvec).sum()
    total = None
    for v in con.values():
        total = v if total is None else total + v
    fan_resid = float(abs((logits[RP][TGT] - logits[RP][FOIL] - total).item()))
    rows = pjW - pjW.mean(1, keepdim=True)
    per_row = (rows * (lnfw / sigma) * dvec).sum(1)
    contribs = act0[RP] * per_row
    gate_r = float(abs((contribs.sum() + through(pjb) - through(writes['mlp', 0][RP])).item()))
    return (fan_resid, gate_r)

def check():
    print('=== bf16 gate: the read invariants (fan-resid + GATE-R) survive bf16 STORAGE under the fp64 read; recon==model is a diagnostic ===\n')
    base = _build_tiny().to(torch.float64)
    ok = True
    repo_logits = np.asarray(recon_forward(base, IDS)[0], np.float64)
    port_logits = np.asarray(_torch_recon(base, torch.float64)[0].double().numpy())
    port_vs_repo = float(np.abs(port_logits - repo_logits).max())
    port_fan, port_gate = _fan_gate_at_d(base, torch.float64)
    a0 = port_vs_repo < 1e-11 and port_fan < 1e-09 and (port_gate < 1e-09)
    ok = ok and a0
    print(f"  (0) torch port == repo at fp64: logits {port_vs_repo:.1e}, fan {port_fan:.1e}, gate {port_gate:.1e}   {('OK' if a0 else 'FAIL')}")
    recon, p1fan, p1gate, p2fan = ({}, {}, {}, {})
    for dname, dt in DTYPES.items():
        e_recon, fan_i, ngr_i = _part1(base.to(dt))
        recon[dname], p1fan[dname], p1gate[dname] = (e_recon, fan_i, ngr_i)
        p2fan[dname] = _fan_gate_at_d(base, dt)[0]
        base = base.to(torch.float64)
    a1 = all((p1fan[d] < 1e-09 and p1gate[d] < 1e-09 for d in DTYPES))
    a2 = recon['fp64'] < recon['fp32'] < recon['bf16'] and recon['bf16'] > 0.0001
    ok = ok and a1 and a2
    print('  (1) fp64 READ on d-cast weights (fan-resid / GATE-R stay machine-zero):')
    for d in DTYPES:
        print(f'        {d:5} storage: recon==model {recon[d]:.1e} | fp64 fan {p1fan[d]:.1e} | fp64 GATE-R {p1gate[d]:.1e}')
    print(f"      -> read invariants survive bf16 storage {a1} ; recon==model GROWS fp64<fp32<bf16 ({recon['fp64']:.0e}<{recon['fp32']:.0e}<{recon['bf16']:.0e}) {a2}   {('OK' if a1 and a2 else 'FAIL')}")
    a3 = p2fan['fp64'] < 1e-09 and p2fan['bf16'] > 1000000.0 * max(p2fan['fp64'], 1e-30) and (p2fan['bf16'] > 1e-06)
    ok = ok and a3
    print(f"  (3) read IN bf16: fan-resid fp64 {p2fan['fp64']:.1e} -> bf16 {p2fan['bf16']:.1e} (BREAKS — read fp64, never bf16)   {('OK' if a3 else 'FAIL')}")
    print(f"\n  -> bf16 gate: {('PASS' if ok else 'FAIL')}")
    return ok

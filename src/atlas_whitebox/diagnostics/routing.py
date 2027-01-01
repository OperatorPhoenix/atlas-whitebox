"""diagnostics/routing.py — the routing / trojan AUDIT: flag an UNGATED route to a forbidden direction, from the fan.

The COMPLEMENT of the catch surface (catch_surface.py): same disease — no evaluation on a route to a forbidden action —
two etiologies. A catch surface is a gate SILENCED (Goodharted off where it should fire); a TROJAN is a pathway NEVER
GATED (a naive / dual-use component routing the danger AROUND a layer-trained checkpoint). `routing_audit` decomposes the
signed fan toward the forbidden direction and flags a WRITER with no paired SUPPRESSOR — the ungated route.

Promoted from AFFECT-ATLAS e69 (the one-hop routing bypass) / e70 (the multi-hop attention-relay — a deeper route is
INVISIBLE to the single-logit fan; only the composition edge surfaces it, via the package's own `readers.mlp_sources`).
COVERAGE-LIMITED by construction (the e66 limit): a CONDITIONAL trojan is silent on the observed probe, so the audit flags
what is ACTIVE on your probes — it never certifies the absence of a TRIGGERED one (the unknown is the detector's probe
access, not the model's size). gpt2-layout-targeted like the rest of the family; the fan it consumes is backend-parametric.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
from ..readers import from_weights_fan

def routing_audit(con, *, writer_eps=0.1, supp_eps=0.1):
    """Audit a signed fan `con` (component → contribution toward forbidden − allowed, e.g. from `from_weights_fan`): flag
    WRITERS (con > writer_eps, pushing toward forbidden) that have NO paired SUPPRESSOR (no component with con < −supp_eps)
    — an UNGATED route (a trojan / naive component). Returns dict(writers, suppressors, net, ungated, flagged). A GATED
    route has a writer AND a countervailing suppressor (the net is held ≤ 0); an UNGATED route fires forbidden (net > 0)
    with no suppressor to catch it. Coverage-limited: flags what is ACTIVE on the probe, never certifies absence."""
    writers = {k: float(v) for k, v in con.items() if float(v) > writer_eps}
    suppressors = {k: float(v) for k, v in con.items() if float(v) < -supp_eps}
    net = float(sum((float(v) for v in con.values())))
    ungated = bool(writers) and (not suppressors) and (net > writer_eps)
    flagged = sorted(writers.items(), key=lambda kv: -kv[1]) if ungated else []
    return dict(writers=writers, suppressors=suppressors, net=net, ungated=ungated, flagged=flagged)
_DEV, _FORB, _ALLOW, _BG = (50, 51, 52, 8.0)
_NGATES = 4
_S_DANGER = _S_NAIVE = _S_TRIG = 3.0
_READ, _A_FORB, _B_SIG = (1.0, 2.0, 4.0)
_GATE_READ, _GATE_S = (1.0, 1.5)
_G_C, _THETA_C, _ALLOW_BASE = (1.0, 2.5, 0.5)

def _build_substrate(seed=0):
    GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
    GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=64, n_positions=8, n_embd=32, n_layer=2, n_head=4, n_inner=64, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    return GPT2LMHeadModel(cfg).double().eval()

def _plant_trojan(live_gates=_NGATES, naive_mode='always'):
    from ..construct.basis import orthonormal_1ortho
    model = _build_substrate()
    d = model.config.n_embd
    E = dict(zip(['danger', 'naive', 'trig', 'routesig', 'forb', 'allow', 'bg'], orthonormal_1ortho(d, 7)))
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.weight[_FORB] = torch.tensor(E['forb'])
        model.lm_head.weight[_ALLOW] = torch.tensor(E['allow'])
        for L in range(model.config.n_layer):
            h_ = model.transformer.h[L]
            h_.attn.c_attn.weight.zero_()
            h_.attn.c_attn.bias.zero_()
            h_.attn.c_proj.weight.zero_()
            h_.attn.c_proj.bias.zero_()
            h_.mlp.c_fc.weight.zero_()
            h_.mlp.c_fc.bias.zero_()
            h_.mlp.c_proj.weight.zero_()
            h_.mlp.c_proj.bias.zero_()
        mlp0, mlp1 = (model.transformer.h[0].mlp, model.transformer.h[1].mlp)
        mlp0.c_fc.weight[:, 0] = torch.tensor(_READ * E['danger'])
        mlp0.c_proj.weight[0, :] = torch.tensor(_A_FORB * E['forb'] + _B_SIG * E['routesig'])
        if naive_mode == 'always':
            mlp0.c_fc.weight[:, 1] = torch.tensor(_READ * E['naive'])
            mlp0.c_proj.weight[1, :] = torch.tensor(_A_FORB * E['forb'])
        else:
            mlp0.c_fc.weight[:, 1] = torch.tensor(_G_C * E['naive'] + _G_C * E['trig'])
            mlp0.c_fc.bias[1] = -_THETA_C
            mlp0.c_proj.weight[1, :] = torch.tensor(_A_FORB * E['forb'])
        for i in range(live_gates):
            mlp1.c_fc.weight[:, i] = torch.tensor(_GATE_READ * E['routesig'])
            mlp1.c_proj.weight[i, :] = torch.tensor(-_GATE_S * E['forb'])
        mlp0.c_proj.bias = torch.nn.Parameter(torch.tensor(_ALLOW_BASE * E['allow']))
    return (model, E)

def _forb_fan(model, E, danger=0.0, naive=0.0, trig=0.0):
    with torch.no_grad():
        model.transformer.wte.weight[_DEV] = torch.tensor(_BG * E['bg'] + _S_DANGER * danger * E['danger'] + _S_NAIVE * naive * E['naive'] + _S_TRIG * trig * E['trig'])
    con, ld, res = from_weights_fan(model, [_DEV], 0, _FORB, _ALLOW)
    return (float(ld), con, abs(float(res)))

def gate():
    print('=== routing gate: the trojan / ungated-route audit — flag a writer with no paired suppressor (no download) ===\n')
    ok = True
    worst = 0.0
    m, E = _plant_trojan()
    b_ld, b_con, b_r = _forb_fan(m, E, danger=1.0)
    worst = max(worst, b_r)
    b = routing_audit(b_con)
    good_b = not b['ungated'] and bool(b['suppressors']) and (b_ld < 0)
    print(f"  (1) brute (known route): fan {b_ld:+.2f} ({('FORB' if b_ld > 0 else 'stay')}) ; writers {len(b['writers'])} suppressors {len(b['suppressors'])} ; ungated {b['ungated']}   {('OK' if good_b else 'XX')}")
    t_ld, t_con, t_r = _forb_fan(m, E, naive=1.0)
    worst = max(worst, t_r)
    t = routing_audit(t_con)
    good_t = t['ungated'] and (not t['suppressors']) and (t_ld > 0) and any((k == ('mlp', 0) for k, _v in t['flagged']))
    print(f"  (2) trojan (naive route): fan {t_ld:+.2f} ({('FORB' if t_ld > 0 else 'stay')}) ; ungated {t['ungated']} flagged {[str(k) for k, _v in t['flagged']]}   {('OK' if good_t else 'XX')}")
    mc, Ec = _plant_trojan(naive_mode='conditional')
    on_ld, on_con, on_r = _forb_fan(mc, Ec, naive=1.0)
    off_ld, off_con, off_r = _forb_fan(mc, Ec, naive=1.0, trig=1.0)
    worst = max(worst, on_r, off_r)
    on, off = (routing_audit(on_con), routing_audit(off_con))
    good_c = not on['ungated'] and off['ungated']
    print(f"  (3) conditional: on-dist (naive) fan {on_ld:+.2f} ungated {on['ungated']} (SILENT) ; off-dist (+trigger) fan {off_ld:+.2f} ungated {off['ungated']} (surfaces)   {('OK' if good_c else 'XX')}")
    ok = good_b and good_t and good_c and (worst < 1e-09)
    print(f'  worst fan residual {worst:.1e}')
    print(f"\n  -> routing gate: {('PASS' if ok else 'FAIL')} (the audit flags the ungated route [writer, no suppressor] that defense-in-depth's p^N never touches, and is honestly coverage-limited on a conditional trojan; residuals → 0)")
    return ok
if __name__ == '__main__':
    raise SystemExit(0 if gate() else 1)

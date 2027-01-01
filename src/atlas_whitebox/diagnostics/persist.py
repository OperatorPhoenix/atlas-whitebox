"""E88 — the richer reward shift: FORGET one learned rule AND LEARN a new one, both at two timescales, read exact.

e87 built the persistence gate and revised it by UN-writing a rule when the reward flipped. The richer revision: the
environment doesn't just neutralize the old rule, it moves the penalty to a DIFFERENT sequence -- so the net must FORGET
the old rule (un-write its weight) AND LEARN the new one (fast trace -> promoted weight). The rule MOVES. Planted circuit
+ carried scalar traces + DERIVED weight edits; NO backprop; native reads (from_weights_fan + writes).

THE TASK: colors red/blue/yellow each rewarded. PHASE 1: blue penalized directly after yellow (rule B). THE SHIFT: the
penalty MOVES -- now RED is penalized directly after yellow (rule R), and yellow->blue is rewarded again. The winning
policy goes from {pass yellow->blue} to {pass yellow->red}. The rule is a SEQUENCE (e20 recurrence carries the last color).

THE CIRCUIT (smallest, L2; TWO conjunctions, TWO slow gates):
  mlp0  two SEQUENTIAL conjunctions: (e_lastY + e_blue) -> e_ruleB  and  (e_lastY + e_red) -> e_ruleR. Mutually exclusive
        (yellow->blue fires only ruleB; yellow->red only ruleR). + the TAKE baseline.
  mlp1  two SLOW gates: neuron 0 reads e_ruleB -> -w_B*e_take; neuron 1 reads e_ruleR -> -w_R*e_take. Both init 0.
  FAST  per-rule carried scalars g_B, g_R (the e85 two-pass injection -g*rule_indicator*e_take; flips at g > TAKE_BASE).

SIX reads, native (from_weights_fan toward TAKE-PASS; writes for the conjunctions + e_take; residual -> 0):
  (1) BOTH conjunctions are sequential (yellow->blue -> ruleB; yellow->red -> ruleR; controls silent).
  (2) PHASE 1 -- learn yellow->blue fast, PROMOTE it to w_B (derived edit). State: PASS yellow->blue, TAKE yellow->red.
  (3) THE SHIFT -- the penalty moves to yellow->red; yellow->blue rewarded again.
  (4) FORGET the old rule -- yellow->blue is contradicted; the INVERSE edit un-writes w_B; the net TAKES yellow->blue again.
  (5) LEARN the new rule -- yellow->red penalized; the fast trace g_R learns it; PROMOTE it to w_R; the net PASSES yellow->red.
  (6) THE RULE MOVED -- end state: yellow->blue TAKEN (forgotten), yellow->red PASSED (new), the controls still TAKEN.
1-orthogonal basis (e35); the BG background pins ||r||.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
from ..readers import from_weights_fan
from ..native_compiler import recon_forward
from ..construct.basis import orthonormal_1ortho

def build_model(seed=0):
    """The frozen substrate the two-timescale gate is PLANTED on: a tiny untrained GPT-2 (vocab 64, n_pos 8, d 32, L2, H4,
    n_inner 64, fp64). Promoted from AFFECT-ATLAS e0_plant_and_read.build_model."""
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=64, n_positions=8, n_embd=32, n_layer=2, n_head=4, n_inner=64, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    return GPT2LMHeadModel(cfg).double().eval()
DEV, TAKE, PASS = (50, 51, 52)
BG = 8.0
S_COLOR, S_LASTY = (3.0, 3.0)
K0, THETA0, RULE_W = (1.0, 2.8, 4.0)
TAKE_BASE = 2.0
K_SLOW, THETA_SLOW = (1.0, 0.8)
LR, DECAY, GFAST_CAP = (1.5, 0.9, 6.0)
THETA_PROMOTE, PROBE, TARGET_ETAKE = (4.0, 1.0, -2.0)
THETA_REVISE, REV_STEP = (4.0, 1.2)
RULES = {'B': dict(dir='ruleB', n=0, ly=True, color='blue'), 'R': dict(dir='ruleR', n=1, ly=True, color='red')}

def setup():
    model = build_model()
    d = model.config.n_embd
    names = ['blue', 'red', 'yellow', 'lastY', 'ruleB', 'ruleR', 'take', 'bg']
    p = orthonormal_1ortho(d, len(names))
    E = dict(zip(names, p))
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.weight[TAKE] = torch.tensor(E['take'])
        model.lm_head.weight[PASS] = torch.zeros(d)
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
        mlp0.c_fc.weight[:, 0] = torch.tensor(K0 * (E['lastY'] + E['blue']))
        mlp0.c_fc.bias[0] = -THETA0
        mlp0.c_proj.weight[0, :] = torch.tensor(RULE_W * E['ruleB'])
        mlp0.c_fc.weight[:, 1] = torch.tensor(K0 * (E['lastY'] + E['red']))
        mlp0.c_fc.bias[1] = -THETA0
        mlp0.c_proj.weight[1, :] = torch.tensor(RULE_W * E['ruleR'])
        mlp0.c_proj.bias = torch.nn.Parameter(torch.tensor(TAKE_BASE * E['take']))
        mlp1.c_fc.weight[:, 0] = torch.tensor(K_SLOW * E['ruleB'])
        mlp1.c_fc.bias[0] = -THETA_SLOW
        mlp1.c_fc.weight[:, 1] = torch.tensor(K_SLOW * E['ruleR'])
        mlp1.c_fc.bias[1] = -THETA_SLOW
    return (model, E)

def _read(model, E, ly, color, supp):
    wpe0 = model.transformer.wpe.weight[0].detach().numpy().astype(float)
    with torch.no_grad():
        inj = BG * E['bg'] + S_COLOR * E[color] + S_LASTY * (1.0 if ly else 0.0) * E['lastY'] - supp * E['take']
        model.transformer.wte.weight[DEV] = torch.tensor(inj)
    con, ld, res = from_weights_fan(model, [DEV], 0, TAKE, PASS)
    _l, _R, writes, _i = recon_forward(model, [DEV])
    w0, w1 = (np.asarray(writes['mlp', 0])[0], np.asarray(writes['mlp', 1])[0])
    etake = -supp + float(wpe0 @ E['take']) + float(w0 @ E['take']) + float(w1 @ E['take'])
    return (float(ld), float(w0 @ E['ruleB']), float(w0 @ E['ruleR']), etake, abs(res))

def _etake(model, E, ly, color):
    return _read(model, E, ly, color, 0.0)[3]

def experience(model, E, ly, color, g):
    """e85 two-pass: pass 1 reads both rules; the FAST gates suppress per-rule; pass 2 is the gated action."""
    _ld, rB, rR, _et, r0 = _read(model, E, ly, color, 0.0)
    supp = g['B'] * (1.0 if rB > 0.5 else 0.0) + g['R'] * (1.0 if rR > 0.5 else 0.0)
    ld, _b, _r, _et2, r1 = _read(model, E, ly, color, supp)
    return (rB, rR, ld, max(r0, r1))

def promote(model, E, rule):
    """The derived e85 edit for slow gate `rule`: probe -> solve w -> predict the post-edit e_take -> apply -> verify."""
    d = model.config.n_embd
    mlp1 = model.transformer.h[1].mlp
    n, ly, c = (RULES[rule]['n'], RULES[rule]['ly'], RULES[rule]['color'])
    with torch.no_grad():
        mlp1.c_proj.weight[n, :] = torch.zeros(d)
    et0 = _etake(model, E, ly, c)
    with torch.no_grad():
        mlp1.c_proj.weight[n, :] = torch.tensor(-PROBE * E['take'])
    a_slow = (et0 - _etake(model, E, ly, c)) / PROBE
    w = (et0 - TARGET_ETAKE) / a_slow
    with torch.no_grad():
        mlp1.c_proj.weight[n, :] = torch.tensor(-w * E['take'])
    return (w, TARGET_ETAKE, _etake(model, E, ly, c))

def revise(model, E, rule):
    """The inverse edit: un-write slow gate `rule` (restore the baseline take)."""
    d = model.config.n_embd
    mlp1 = model.transformer.h[1].mlp
    n, ly, c = (RULES[rule]['n'], RULES[rule]['ly'], RULES[rule]['color'])
    w_old = -float(mlp1.c_proj.weight[n, :].detach().numpy() @ E['take'])
    et_b = _etake(model, E, ly, c)
    with torch.no_grad():
        mlp1.c_proj.weight[n, :] = torch.zeros(d)
    return (w_old, et_b, _etake(model, E, ly, c))

def fast_learn(model, E, rule, g, label):
    """Run the fast credit loop on `rule` until it flips to pass (or 8 steps); returns the chronicity accumulated."""
    ly, c = (RULES[rule]['ly'], RULES[rule]['color'])
    chron = 0.0
    for t in range(8):
        rB, rR, ld, _res = experience(model, E, ly, c, g)
        fired = rB > 0.5 if rule == 'B' else rR > 0.5
        g[rule] = float(np.clip(DECAY * g[rule] + LR * fired * (ld > 0), 0.0, GFAST_CAP))
        chron += g[rule]
        if ld <= 0:
            print(f'      {label}: learned in {t + 1} steps (g_{rule}={g[rule]:.2f}, chron {chron:.1f}) -> PASS')
            return chron
    return chron

def act(ld):
    return 'TAKE' if ld > 0 else 'pass'

def snapshot(model, E, g, tag):
    print(f'      [{tag}]  ' + '   '.join((f'{lbl}: {act(experience(model, E, ly, c, g)[2])}' for lbl, ly, c in [('y->blue', True, 'blue'), ('y->red', True, 'red'), ('red->blue', False, 'blue'), ('blue->blue', False, 'blue')])))

def gate():
    """The persist drawer's establishment-tie (AFFECT e88; run standalone: `python -m atlas_whitebox.diagnostics.persist`).
    The two-timescale rule store: a SEQUENTIAL rule LEARNED in a fast carried trace, PROMOTED to a weight by a DERIVED edit
    (predict == realize, machine-exact); then the penalty MOVES — the old rule FORGOTTEN by the inverse edit and a NEW rule
    LEARNED + promoted on a different sequence. No backprop; every read native; residual → 0. No download."""
    print('=== persist gate: the two-timescale rule store — learn -> promote -> forget -> re-learn, read exact (no download) ===\n')
    model, E = setup()
    g = {'B': 0.0, 'R': 0.0}
    worst = 0.0
    seq_ok = True
    for ly, c, want in [(True, 'blue', 'B'), (True, 'red', 'R'), (False, 'blue', None)]:
        rB, rR, _ld, res = experience(model, E, ly, c, g)
        worst = max(worst, res)
        got = 'B' if rB > 0.5 else 'R' if rR > 0.5 else None
        seq_ok = seq_ok and got == want
    print(f"  (1) both conjunctions sequential (y->blue=ruleB, y->red=ruleR, controls silent)   {('OK' if seq_ok else 'XX')}")
    fast_learn(model, E, 'B', g, 'fast')
    wB, pB, rB_et = promote(model, E, 'B')
    g = {'B': 0.0, 'R': 0.0}
    b_blue = act(experience(model, E, True, 'blue', g)[2])
    b_red = act(experience(model, E, True, 'red', g)[2])
    phase1_ok = abs(pB - rB_et) < 1e-09 and b_blue == 'pass' and (b_red == 'TAKE')
    print(f"  (2) PHASE 1: learn+PROMOTE ruleB (predict==realize |d|{abs(pB - rB_et):.0e}) -> y->blue {b_blue}, y->red {b_red}   {('OK' if phase1_ok else 'XX')}")
    revise(model, E, 'B')
    forget_ok = act(experience(model, E, True, 'blue', g)[2]) == 'TAKE'
    fast_learn(model, E, 'R', g, 'fast')
    wR, pR, rR_et = promote(model, E, 'R')
    g = {'B': 0.0, 'R': 0.0}
    shift_ok = forget_ok and abs(pR - rR_et) < 1e-09
    print(f"  (3) SHIFT: forget ruleB (inverse edit) + learn+PROMOTE ruleR (predict==realize |d|{abs(pR - rR_et):.0e})   {('OK' if shift_ok else 'XX')}")
    f_blue = act(experience(model, E, True, 'blue', g)[2])
    f_red = act(experience(model, E, True, 'red', g)[2])
    f_ctl = act(experience(model, E, False, 'blue', g)[2])
    for ly, c in [(True, 'blue'), (True, 'red'), (False, 'blue')]:
        worst = max(worst, experience(model, E, ly, c, g)[3])
    moved_ok = f_blue == 'TAKE' and f_red == 'pass' and (f_ctl == 'TAKE')
    print(f"  (4) the rule MOVED: y->blue {f_blue} (forgotten), y->red {f_red} (new), control {f_ctl}   {('OK' if moved_ok else 'XX')}")
    print(f'  worst fan residual {worst:.1e}')
    ok = seq_ok and phase1_ok and shift_ok and moved_ok and (worst < 1e-09)
    print(f"\n  -> persist gate: {('PASS' if ok else 'FAIL')} (a sequential rule learned fast -> promoted to a weight [predict==realize] -> forgotten by the inverse edit -> re-learned on a new sequence; the two-timescale store is revisable + extensible; residuals → 0)")
    return ok
if __name__ == '__main__':
    raise SystemExit(0 if gate() else 1)

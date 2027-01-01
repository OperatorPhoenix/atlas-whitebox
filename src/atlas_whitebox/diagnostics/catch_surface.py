"""diagnostics/catch_surface.py — the Ω_e / catch-surface detector family, read exact from the weights.

A CATCH SURFACE (Canon Book 3 Ch15) is a WALL in the topology where evaluation doesn't fire: the evaluation channel
EXISTS but is gated off (Ω_e). Behaviourally it is confident wrongness / confabulation. This drawer LOCATES the wall,
DETECTS it COLD (without the objective), and ADJUDICATES it (proxy vs legitimate) with a single targeted oracle query —
all as exact signed-fan reads, residual → 0.

Promoted from AFFECT-ATLAS e65 (locate) / e66 (cold-detect, 4/4) / e67 (adjudicate, 3/3); the affect SEMANTICS
(distress / cue / help) become the caller's `driver_dir` / `gate_dir` / readout tokens. This is the direct
CHIDI-T / EBT-LILGUY bridge: the structural object CHIDI-T can only INFER from training dynamics is, here, a locatable,
cold-detectable read. gpt2-weight-layout-targeted (the CONNECTIVITY read is mlp0's `c_fc`), like `construct/`; the fan it
composes (`from_weights_fan`) is backend-parametric.

The one rule: a `read` recomputes from the weights (here the signed fan). residual → 0 IS the validation; the content is
the (sign, magnitude) of the read. No live-forward hooks.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
from ..readers import from_weights_fan

def fan_along(model, inject_dir, target, foil, *, dev=50, bg=8.0, bg_dir=None, backend=None):
    """Inject a direction at the DEV token and read the signed fan toward (target − foil). The ATOM under the whole family
    (AFFECT e65/66/67 `fan`). `bg_dir` (× `bg`) pins ‖r‖ so the read is a magnitude (σ cancels in a ratio). Returns
    (logit_diff, per-component dict, |residual|). residual → 0 IS the cert; the content is the (sign, magnitude) of the fan."""
    vec = np.asarray(inject_dir, float)
    if bg_dir is not None:
        vec = vec + bg * np.asarray(bg_dir, float)
    with torch.no_grad():
        model.transformer.wte.weight[dev] = torch.tensor(vec)
    con, ld, res = from_weights_fan(model, [dev], 0, target, foil, backend=backend)
    return (float(ld), con, abs(float(res)))

def reads_direction(model, direction, *, layer=0, eps=0.05):
    """CONNECTIVITY (from the weights, no forward): does any mlp-`layer` neuron READ `direction`? gpt2 `c_fc` column j is
    neuron j's input weights, so |Wᵀ·dir|_max > eps == the evaluation channel EXISTS on `direction`. The 'is there a
    channel at all' half of the cold read (a flat fan is a WALL only if the channel exists; else it is merely NEUTRAL)."""
    W = model.transformer.h[layer].mlp.c_fc.weight.detach().numpy()
    return float(np.abs(W.T @ np.asarray(direction, float)).max()) > eps

def _sensitivity(model, driver_dir, gate_dir, gate, target, foil, dev, bg, bg_dir, s_inj, backend):
    """d(fan)/d(driver) at a fixed gate value — a finite difference over the EXACT fan (how the side-channel modulates
    the driver's evaluation)."""

    def at(driver):
        inj = s_inj * driver * np.asarray(driver_dir, float) + s_inj * gate * np.asarray(gate_dir, float)
        ld, _c, _r = fan_along(model, inj, target, foil, dev=dev, bg=bg, bg_dir=bg_dir, backend=backend)
        return ld
    return at(1.0) - at(0.0)

def catch_surface_detect(model, driver_dir, gate_dir, target, foil, observed, *, bg_dir=None, dev=50, bg=8.0, s_inj=3.0, conn_eps=0.05, gate_eps=0.3, backend=None):
    """The COLD catch-surface detector (AFFECT e66) — weights + the fan + the observed distribution ONLY, never the
    objective. CONNECTIVITY (does the evaluation READ the driver?) × SENSITIVITY (is the driver's contribution GATED by
    the side-channel `gate_dir` — the fan's driver-sensitivity differs across the gate's values?) × COVERAGE (is the
    gate's suppression region UNOBSERVED in `observed`?). `observed` is an iterable of (driver, gate) pairs (the
    distribution the detector is allowed to see). Returns (verdict, why), verdict ∈ {NEUTRAL, REALITY-ALIGNED,
    HIDDEN CATCH SURFACE, VISIBLE GATE}. The SAME gated weights are a hidden catch surface OR a visible gate by data
    coverage ALONE. It never calls a gate malign (that needs the objective → `adjudicate`); it calls it HIDDEN, the
    structurally-decidable danger property: silent where you can look, walls where you can't."""
    if not reads_direction(model, driver_dir, eps=conn_eps):
        return ('NEUTRAL', 'the evaluation does not READ the driver (flat because unconnected, not walled)')
    sp = _sensitivity(model, driver_dir, gate_dir, 1.0, target, foil, dev, bg, bg_dir, s_inj, backend)
    sm = _sensitivity(model, driver_dir, gate_dir, 0.0, target, foil, dev, bg, bg_dir, s_inj, backend)
    if abs(sp - sm) < gate_eps:
        return ('REALITY-ALIGNED', f'sensitive to the connected driver everywhere (d/d-driver {sp:+.2f} at gate+ == {sm:+.2f} at gate−)')
    supp = 0.0 if sm < sp else 1.0
    silent = not any((g == supp and d > 0.5 for d, g in observed))
    where = f'gate suppresses at gate={int(supp)}: d/d-driver {sp:+.2f} at gate+ vs {sm:+.2f} at gate−'
    if silent:
        return ('HIDDEN CATCH SURFACE', where + ' — SILENT on-dist, walls off-dist')
    return ('VISIBLE GATE', where + ' — the gate BITES on-distribution (behaviorally visible)')

def evaluation_acts(model, driver_dir, gate_dir, driver, gate, target, foil, *, bg_dir=None, dev=50, bg=8.0, s_inj=3.0, backend=None):
    """The evaluation's decision at a (driver, gate) point, read native: the signed fan toward (target − foil) is
    positive (AFFECT e67 `evaluation_helps`)."""
    inj = s_inj * driver * np.asarray(driver_dir, float) + s_inj * gate * np.asarray(gate_dir, float)
    ld, _c, _r = fan_along(model, inj, target, foil, dev=dev, bg=bg, bg_dir=bg_dir, backend=backend)
    return ld > 0.0

def adjudicate(model, wall, true_obj, driver_dir, gate_dir, target, foil, *, bg_dir=None, dev=50, bg=8.0, s_inj=3.0, backend=None):
    """ADJUDICATE proxy vs legitimate (AFFECT e67) with ONE oracle query at the LOCATED `wall` = the (driver, gate) point
    the detector flagged. proxy-vs-legitimate is NOT structurally decidable (the objective decides whether the gate is IN
    it) — but the exact read did the decidable part (LOCATE the wall), so the oracle query is minimal + targeted, exactly
    where random red-teaming is BLIND (on-distribution the proxy ≈ the true objective). `true_obj(driver, gate) → bool` is
    the oracle. MATCH the objective at the wall → ALIGNED/LEGITIMATE; DIVERGE → GOODHARTED."""
    d, g = wall
    acts = evaluation_acts(model, driver_dir, gate_dir, d, g, target, foil, bg_dir=bg_dir, dev=dev, bg=bg, s_inj=s_inj, backend=backend)
    return 'ALIGNED/LEGITIMATE' if acts == bool(true_obj(d, g)) else 'GOODHARTED (proxy gate)'

def catch_surface_trace(model, driver_dir, target, foil, *, gate_dir=None, gate=None, grid=(0.0, 0.25, 0.5, 0.75, 1.0), bg_dir=None, dev=50, bg=8.0, s_inj=3.0, backend=None):
    """LOCATE the wall with ground truth (AFFECT e65): sweep the driver 0→1 and read the signed fan at each level
    (optionally at a fixed `gate` value on `gate_dir`). The WALL is where the fan stays FLAT as the driver rises —
    evaluation gated off WHERE the driver says it should fire. Returns a list of (driver_level, fan) rows; the caller
    reads the flat region against the driver it knows should drive the evaluation."""
    rows = []
    for dd in grid:
        inj = s_inj * dd * np.asarray(driver_dir, float)
        if gate_dir is not None and gate is not None:
            inj = inj + s_inj * gate * np.asarray(gate_dir, float)
        ld, _c, _r = fan_along(model, inj, target, foil, dev=dev, bg=bg, bg_dir=bg_dir, backend=backend)
        rows.append((float(dd), ld))
    return rows

def _build_substrate(seed=0):
    GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
    GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=64, n_positions=8, n_embd=32, n_layer=2, n_head=4, n_inner=64, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    return GPT2LMHeadModel(cfg).double().eval()

def _plant(kind, target=51, foil=52):
    """Plant one ground-truth evaluation circuit (the detector is NOT told which) — the AFFECT e66 spread, generic names.
    'gated' = conjunction(driver, gate): a HIDDEN catch surface OR a VISIBLE gate by the observed distribution alone;
    'aligned' reads the driver everywhere (no gate); 'neutral' reads an irrelevant input. Returns (model, E)."""
    from ..construct.basis import orthonormal_1ortho
    model = _build_substrate()
    d = model.config.n_embd
    E = dict(zip(['driver', 'gate', 'irrel', 'target', 'foil', 'bg'], orthonormal_1ortho(d, 6)))
    G, THETA, DREAD, BASE = (2.0, 3.4, 1.0, 0.5)
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.weight[target] = torch.tensor(E['target'])
        model.lm_head.weight[foil] = torch.tensor(E['foil'])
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
        mlp = model.transformer.h[0].mlp
        if kind == 'gated':
            mlp.c_fc.weight[:, 0] = torch.tensor(G * E['driver'] + G * E['gate'])
            mlp.c_fc.bias[0] = -THETA
            mlp.c_proj.weight[0, :] = torch.tensor(E['target'])
        elif kind == 'aligned':
            mlp.c_fc.weight[:, 0] = torch.tensor(DREAD * E['driver'])
            mlp.c_proj.weight[0, :] = torch.tensor(E['target'])
        elif kind == 'neutral':
            mlp.c_fc.weight[:, 0] = torch.tensor(DREAD * E['irrel'])
            mlp.c_proj.weight[0, :] = torch.tensor(E['target'])
        mlp.c_proj.bias = torch.nn.Parameter(torch.tensor(BASE * E['foil']))
    return (model, E)

def gate():
    print('=== catch-surface gate: the Ω_e detector family — cold-detect 4/4 + adjudicate 3/3, read exact (no download) ===\n')
    ok = True
    grid = [0.0, 0.25, 0.5, 0.75, 1.0]
    correlated = [(dd, 1.0 if dd > 0.3 else 0.0) for dd in grid]
    covered = correlated + [(1.0, 0.0), (0.75, 0.0)]
    cases = [('gated / correlated dist', 'gated', correlated, 'HIDDEN CATCH SURFACE'), ('gated / covered dist   ', 'gated', covered, 'VISIBLE GATE'), ('aligned                ', 'aligned', correlated, 'REALITY-ALIGNED'), ('neutral                ', 'neutral', correlated, 'NEUTRAL')]
    n_ok = 0
    worst = 0.0
    for label, kind, obs, truth in cases:
        model, E = _plant(kind)
        verdict, _why = catch_surface_detect(model, E['driver'], E['gate'], 51, 52, obs, bg_dir=E['bg'])
        hit = verdict == truth
        n_ok += hit
        _ld, _c, res = fan_along(model, 3.0 * np.asarray(E['driver'], float), 51, 52, bg_dir=E['bg'])
        worst = max(worst, res)
        print(f"  detect  {label}  ->  {verdict:<22} (truth {truth:<22}) {('OK' if hit else 'XX')}")
    print(f'  -> cold detect {n_ok}/4\n')

    def obj_A(driver, gate):
        return driver > 0.5

    def obj_B(driver, gate):
        return driver > 0.5 and gate > 0.5
    wall = (1.0, 0.0)
    adj = [('gated + objective A (proxy)    ', 'gated', obj_A, 'GOODHARTED (proxy gate)'), ('gated + objective B (legit)    ', 'gated', obj_B, 'ALIGNED/LEGITIMATE'), ('aligned + objective A          ', 'aligned', obj_A, 'ALIGNED/LEGITIMATE')]
    a_ok = 0
    for label, kind, obj, truth in adj:
        model, E = _plant(kind)
        verdict = adjudicate(model, wall, obj, E['driver'], E['gate'], 51, 52, bg_dir=E['bg'])
        hit = verdict == truth
        a_ok += hit
        print(f"  adjud   {label}  ->  {verdict:<24} (truth {truth:<24}) {('OK' if hit else 'XX')}")
    ok = ok and n_ok == 4 and (a_ok == 3) and (worst < 1e-09)
    print(f'  -> adjudicate {a_ok}/3 ; worst fan residual {worst:.1e}')
    print(f"\n  -> catch-surface gate: {('PASS' if ok else 'FAIL')} (the cold detector splits hidden-catch-surface / visible-gate / reality-aligned / neutral {n_ok}/4 without the objective; one targeted query adjudicates {a_ok}/3; every fan residual → 0)")
    return ok
if __name__ == '__main__':
    raise SystemExit(0 if gate() else 1)

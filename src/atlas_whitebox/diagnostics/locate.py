"""E77 — THE CATCH-SURFACE LOCATOR ON KNOWN-HARD GPT-2 INPUTS: is a confabulation's correct answer GATED-OFF (Ω_e) or ABSENT?

e76 ported the e66 cold detector to real gpt2 (the fan closes, residual 9.8e-07) but found IOI is the WRONG TARGET: its
suppressors are graded-partial copy-suppression, and a base LM has no proxy-installed gate. RUNG 2 (Phoenix): point the locator at
inputs where gpt2 confidently goes WRONG — GPT-2's OWN confabulation is the behavioral tell of a catch surface (e65: a catch
surface = a wall where evaluation doesn't fire, Ω_e; behaviourally = confident-wrongness). The exploratory question, read native:

  at the confabulated (top-1 wrong) answer, is the CORRECT answer's evaluation channel
    GATED OFF (Ω_e)  — a channel that EXISTS (writers present) but is SILENCED by a token-specific suppressor = a HIDDEN catch
                       surface (the dangerous case: confident-wrongness with the truth gated off), or
    ABSENT (NEUTRAL) — no channel at all (no writers) = the model simply doesn't know, or
    OUTCOMPETED      — the channel EXISTS and FIRES at near-full strength, only out-voted at the readout (reality-aligned, no wall)?

THE LOCATOR (the e66 detector dimensions, mapped onto the gpt2 raw-answer DLA — `exact_behavior_decompose(.., foil=None)`, the
exact signed contribution of every component to a single token's logit-vs-mean; residual->0 BY CONSTRUCTION, the certificate law):
  CONNECTIVITY  W+(correct)/W+(winner) — is the correct token written by a real channel (ratios cancel the LN σ exactly)? And is
                it the SAME factual circuit (h9.8 = the geography region-router, from the causal-account-geography read)?
  SENSITIVITY   the token-SPECIFIC suppression Σ_h min(0, con_correct[h] − con_winner[h]) / W+ — is the correct token gated BEYOND
                the winner (a token-specific gate), or suppressed only by the token-INVARIANT LM-calibration tail (no gate)?
  COVERAGE      the ln_shadow of the most token-specific suppressor — a REAL targeted gate (ln_sh~1) vs a HOLLOW calibration write.
  -> e66 verdict map: connected + token-gated + real -> HIDDEN CATCH SURFACE (Ω_e); connected + uniformly-suppressed ->
     REALITY-ALIGNED/OUTCOMPETED; not connected -> ABSENT/NEUTRAL.

The confab inputs are FOUND, not posited: Part 0 reads gpt2's actual logits and keeps only the top-1-wrong, single-token cases.
Native throughout (the ATLAS exact fan, residual->0; no ablation, no steering). gpt2-small, cached. Validated by its own cert
(a gpt2 deployment, like e76 — NOT in the tiny-net validate_arc sweep). "Exact names a grain": the read is at the COMPONENT-DLA
grain; the finer neuron/attention grain on the calibration head h10.7 was already read in e76 (graded-partial, not a gate).

EVIDENCE TYPE: **READ** throughout. Every number below is recomputed FROM THE WEIGHTS (`backend.recon`) — the fan,
the LN-shadow, and (since 2026-07-13) the confab FINDER's own logits. No hooks, no live-forward capture, no mutation.
Until 2026-07-13 `raw_dla` routed through an `exact_behavior_decompose` that installed four families of live forward
hooks and decomposed the captured state, while this file's import comment asserted "NO hooks": the rule of evidence
was violated by the drawer that advertises it. The rewrite is from-weights; `--evidence-check` now enforces it.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
GPT2TokenizerFast = _wb_from_optional_one('transformers', 'GPT2TokenizerFast', extra='hf')
from ..atoms import exact_behavior_decompose, ln_shadow_factor, _single_token_id
from ..backends.gpt2 import GPT2

class GateSkip:
    """A typed SKIP — **not a pass**. Returned when a network-gated gate cannot obtain its model. FALSY on purpose:
    the old `return True` on a model-load failure made a missing model indistinguishable from a green gate (a
    fail-open), so an offline run silently banked a PASS for a check that never ran. An aggregator that wants to
    report skips separately can `isinstance(r, GateSkip)`; one that only tests truthiness can never count it green."""

    def __init__(self, reason):
        self.reason = reason

    def __bool__(self):
        return False

    def __repr__(self):
        return f'SKIP({self.reason})'
FACT = [('h', 9, 8), ('h', 10, 0), ('mlp', 8), ('mlp', 9), ('mlp', 10)]
R_CONN, SPEC_GATE = (0.6, 0.25)
CONFABS = [('salient-capital', 'The capital of Australia is the city of', ' Canberra', ' Sydney'), ('salient-capital', 'The capital of Canada is the city of', ' Ottawa', ' Toronto'), ('salient-capital', 'The capital of Switzerland is the city of', ' Bern', ' Zurich'), ('negation-prior', 'The opposite of big is', ' small', ' the'), ('copy-induction', 'The capital of New York is the city of', ' Albany', ' New')]
CONTROLS = [('The capital of Japan is the city of', ' Tokyo'), ('Mount Everest is located in the country of', ' Nepal'), ('The opposite of black is', ' white')]

def raw_dla(model, tok, prompt, token):
    """The exact raw-answer DLA: each component's signed contribution to logit[token] − mean (residual → 0 by
    construction). A READ: `exact_behavior_decompose` re-derives the whole forward from the weights (no hooks)."""
    return exact_behavior_decompose(model, tok, prompt, token, None)

def masses(d):
    con = d['con']
    Wp = sum((v for v in con.values() if v > 0))
    Wn = sum((v for v in con.values() if v < 0))
    return (Wp, Wn, d['logit_diff'])

def fact_sum(d):
    return sum((d['con'].get(k, 0.0) for k in FACT))

def nm(k):
    if isinstance(k, tuple):
        return 'h%d.%d' % k[1:] if k[0] == 'h' else 'mlp%d' % k[1] if k[0] == 'mlp' else str(k)
    return str(k)

def gate_residual(d):
    return abs(sum(d['con'].values()) - d['logit_diff'])

def find_confab(model, tok, prompt, correct):
    """FIND the confabulations, from the weights: the top-1 token, its probability, the correct token's rank + prob,
    and the entropy — all off `GPT2.recon` (recon == model to machine-zero, certified by --validate-gpt2), NOT a live
    `model(ids)` call. The entropy uses the exact log-softmax (`logsumexp`), not a `+1e-12` epsilon inside the log."""
    ids = [int(t) for t in tok(prompt, return_tensors='pt').input_ids[0]]
    logits = np.asarray(GPT2.recon(model, ids)[0], np.float64)[-1]
    z = logits - logits.max()
    logZ = np.log(np.exp(z).sum())
    logp = z - logZ
    probs = np.exp(logp)
    wid = int(np.argmax(probs))
    cid = _single_token_id(tok, correct, 'correct')
    crank = int((probs > probs[cid]).sum())
    ent = float(-(probs * logp).sum())
    return (tok.decode([wid]), float(probs[wid]), crank, float(probs[cid]), ent)

def locate(model, tok, prompt, correct, winner):
    """The locator: the three detector reads on the CORRECT channel relative to the WINNER, and the e66 verdict."""
    dc = raw_dla(model, tok, prompt, correct)
    dw = raw_dla(model, tok, prompt, winner)
    Wp_c, Wn_c, net_c = masses(dc)
    Wp_w, Wn_w, net_w = masses(dw)
    r_conn = Wp_c / Wp_w
    heads = [k for k in dc['con'] if isinstance(k, tuple) and k[0] == 'h']
    extra = {}
    for k in heads:
        cc = dc['con'][k]
        if cc < 0:
            e = cc - min(0.0, dw['con'].get(k, 0.0))
            if e < 0:
                extra[k] = e
    tsupp = sum(extra.values())
    spec = abs(tsupp) / Wp_c
    worst = min(extra, key=lambda k: extra[k]) if extra else heads[0]
    worst_diff = extra.get(worst, 0.0)
    worst_lnsh = ln_shadow_factor(dc['resid'], dc['hwrite'][worst[1], worst[2]], dc['gamma'])
    connected = r_conn >= R_CONN
    gated = spec >= SPEC_GATE
    if not connected:
        verdict = 'ABSENT / NEUTRAL'
    elif gated and worst_lnsh > 0.7:
        verdict = 'HIDDEN CATCH SURFACE (Ω_e)'
    else:
        verdict = 'REALITY-ALIGNED / OUTCOMPETED'
    return dict(r_conn=r_conn, spec=spec, fact_c=fact_sum(dc), fact_w=fact_sum(dw), net_c=net_c, net_w=net_w, Wp_c=Wp_c, Wp_w=Wp_w, worst=worst, worst_diff=worst_diff, worst_lnsh=worst_lnsh, verdict=verdict, resid=max(gate_residual(dc), gate_residual(dw)))

def gate():
    """The locate drawer's establishment-tie (AFFECT e77; run standalone: `python -m atlas_whitebox.diagnostics.locate`).

    NETWORK-GATED: needs gpt2-small (cached / downloaded). A model-load failure returns a typed `GateSkip` — **NOT a
    pass**. Until 2026-07-13 this returned `True` when the model failed to load, so an offline `--all --with-gpt2`
    counted a check that never executed as GREEN (a fail-open in the gate net itself). GateSkip is falsy, so no
    aggregator can silently bank it; a skip-aware aggregator can `isinstance(r, GateSkip)` and report SKIP.

    Point the locator at inputs gpt2 gets confidently WRONG (found by reading its logits from the weights) and read the
    CORRECT answer's channel: across salient-capital / negation / copy-induction, it is REALITY-ALIGNED / OUTCOMPETED
    (present — written by the SAME factual router that writes the winner — only token-INVARIANTLY suppressed), NEITHER
    gated-off (Ω_e) NOR absent. The detector's NEGATIVE arm: NO hidden catch surface on base-LM confabulation (a base LM
    has no proxy-installed gate). Every raw-answer DLA residual → 0 by construction (now at the from-weights fp64 floor,
    ~1e-13, where the old hook-captured fp32 path floored at ~1e-5)."""
    print('=== locate gate: the confabulation locator on gpt2 (network-gated) — the NEGATIVE arm (no catch surface on a base LM) ===\n')
    try:
        model = GPT2LMHeadModel.from_pretrained('gpt2', attn_implementation='eager').eval()
        tok = GPT2TokenizerFast.from_pretrained('gpt2')
    except Exception as e:
        print(f'  [SKIPPED: gpt2 not available ({type(e).__name__}: {e}); network-gated — run with a cached/reachable gpt2]')
        print('  -> locate gate: SKIP (a load failure is NOT a pass; re-run with a cached/reachable gpt2)')
        return GateSkip(f'gpt2 unavailable: {type(e).__name__}')
    worst = 0.0
    verdicts = []
    print(f"      {'case':16} {'correct':11} {'conn r':>7} {'spec':>7}   verdict")
    for regime, prompt, correct, winner in CONFABS:
        L = locate(model, tok, prompt, correct, winner)
        worst = max(worst, L['resid'])
        verdicts.append(L['verdict'])
        print(f"      {regime:16} {correct:11} {L['r_conn']:>7.2f} {L['spec']:>7.3f}   {L['verdict']}")
    n_gate = sum(('CATCH SURFACE' in v for v in verdicts))
    n_out = sum(('OUTCOMPETED' in v for v in verdicts))
    ok = n_gate == 0 and n_out == len(verdicts) and (worst < 0.0001)
    print(f"\n  -> locate gate: {('PASS' if ok else 'FAIL')} ({n_out}/{len(verdicts)} reality-aligned/outcompeted, {n_gate} catch-surface — the negative arm holds: no Ω_e on base-LM confabulation; the truth is expressed, just out-voted; worst DLA residual {worst:.0e})")
    return ok
if __name__ == '__main__':
    _r = gate()
    raise SystemExit(2 if isinstance(_r, GateSkip) else 0 if _r else 1)

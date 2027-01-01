"""score_fan/pattern_margin.py — the head's wall coordinate (the C32 score-fan flagship).

Promoted from the atom-swarm breadboard `ATLAS-SCRATCHPAD/canon-parallels/swarm/pattern-margin/` (the agent-
manufactured, machine-zero-gated atom; CONNECTIONS C32 — "the score fan is the head's wall"). A neuron's
pre-activation `u` is its signed distance to its wall (fires iff u>0; A19/A28). This is the HEAD-GRAIN analog:
an attention head flips its realized pattern exactly when the top key's pre-softmax SCORE loses to the runner-up.
The (top-key, runner-up) SCORE MARGIN

    pattern_margin = score[top] - score[runner-up]

is the head's SIGNED DISTANCE TO ITS GATE. >0: the realized argmax key holds; ==0: the head sits on its wall
(two keys tied, the pattern undecided); <0 (for a designated pair) means the other key wins (the pattern flips).

NATIVE read (docs/ATLAS_TOOLS.md, the one rule of evidence): read straight off the EXACT A31 Q-side fan
(`query_score_account` — Σ_c acct_c + const == the recon's own score, softmax == the recon's own pattern; both
machine-zero). Nothing hooks a live forward. The per-component MARGIN FAN fan_c = acct_c[top] − acct_c[runner]
inherits the A31 identity (Σ_c fan_c + const_margin == margin), and feeds `deciding_set` (calculus/corner) to
locate the minimal SET of query-writers that decides the pattern — heads gain what neurons have had since 003.

Gated by `--score-fan-check` (the planted single-channel copy head with a CLOSED-FORM margin + the rank-2
wall/flip null). GRAIN: uncarved recons; ALL backends via `query_score_account`'s backend-parametric
`attn_qk_path` — gpt2-family AND the whole RoPE family (neox `rope_qside`, and llama RoPE+GQA+RMSNorm).
"""
import numpy as np
from ..readers import query_score_account

def pattern_margin(model, ids, q_pos, layer, head, keys=None, backend=None, recon_out=None):
    """THE HEAD'S WALL COORDINATE (A31-derived). For attention head (`layer`, `head`) reading at `q_pos`: the
    SIGNED SCORE MARGIN between two keys — the head-grain analog of a neuron's pre-activation `u` (the signed
    distance to the gate at which the pattern flips between them). Read straight off the exact Q-side fan
    (`query_score_account`, A31):

        top, runner  = `keys` if given, else the two highest-scoring keys (argmax vs runner-up)
        margin       = score[top] - score[runner]           (>=0 for the default pair = the distance to the
                                                             head's own wall; SIGNED for a designated pair —
                                                             >0 top wins, <0 runner wins, ==0 on the wall)
        fan_c        = acct_c[top] - acct_c[runner]          (each upstream writer's push on the margin)
        const_margin = const[top] - const[runner]
      and  Σ_c fan_c + const_margin == margin  (err_margin ~0, inherited from the A31 identity).

    `keys=(a,b)` fixes the contested pair (the flip coordinate score[a]-score[b], sign = which key wins);
    `keys=None` reports the head's distance to its own wall (top vs runner-up). Composition: the margin fan
    feeds `deciding_set` (calculus/corner) to locate the minimal SET of query-writers that decides the pattern.
    GRAIN: uncarved recons; all backends (via `query_score_account`'s backend-parametric `attn_qk_path` — gpt2,
    neox RoPE, llama RoPE+GQA+RMSNorm). Returns
    dict(margin, top, runner, fan {component->scalar}, const_margin, scores, err_sum, err_pat, err_margin)."""
    acct, const, scores, err_sum, err_pat = query_score_account(model, ids, q_pos, layer, head, backend=backend, recon_out=recon_out)
    scores = np.asarray(scores, np.float64)
    if keys is None:
        order = np.argsort(-scores, kind='stable')
        top, runner = (int(order[0]), int(order[1]))
    else:
        top, runner = (int(keys[0]), int(keys[1]))
    fan = {c: float(np.asarray(acct[c], np.float64)[top] - np.asarray(acct[c], np.float64)[runner]) for c in acct}
    const_margin = float(np.asarray(const, np.float64)[top] - np.asarray(const, np.float64)[runner])
    margin = float(scores[top] - scores[runner])
    err_margin = float(abs(sum(fan.values()) + const_margin - margin))
    return dict(margin=margin, top=top, runner=runner, fan=fan, const_margin=const_margin, scores=scores, err_sum=err_sum, err_pat=err_pat, err_margin=err_margin)

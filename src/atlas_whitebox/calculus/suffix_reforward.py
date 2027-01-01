"""calculus/suffix_reforward.py — exact loss forecast at ANY layer via the SUFFIX re-forward (lifted from showcases/05).

A weight change at layer k does NOT need the full re-forward: layers 0..k-1 are UNCHANGED, so re-run only blocks
k+1..L-1 (+ final norm + unembed) from the (cached) residual entering block k+1, perturbed by exactly act_k @ dW. This
is EXACT at any layer (machine-zero vs the actual post-edit loss); the cost is the suffix depth (L-1-k blocks). The
closed_form last-MLP forecast is the cheapest special case (k=L-1, zero suffix blocks). Backend-parametric: consumes
`backend.block_forward` (the per-block forward, the GAP) + the contract (recon / final_norm / unembed) + norm_forward.
`suffix_logits` returns the logits at every position and the suffix block count; `suffix_loss_forecast` is the CE over
them (one body, split for the edit plan's row 3, A19; the callers' two-value contract unchanged).
"""
import numpy as np
from ..backends import norm_forward

def _default_backend():
    from ..backends.gpt2 import GPT2
    return GPT2

def _ce(z, targets):
    n = len(targets)
    zz = z[:n]
    mx = zz.max(1, keepdims=True)
    return float((mx[:, 0] + np.log(np.exp(zz - mx).sum(1)) - zz[np.arange(n), targets]).mean())

def suffix_logits(model, ids, layer, dW, backend=None):
    """The exact logits [T, V] at EVERY position after changing layer `layer`'s MLP OUTPUT weight by dW [d_mlp, d_model]
    (mlp_out = act @ W_out), via the suffix re-forward: blocks 0..layer are unchanged, so the residual after `layer` is
    the cached one plus exactly act_layer @ dW, and only blocks layer+1.. (+ final norm + unembed) are re-run. Returns
    (z, suffix_blocks_rerun). At layer = L-1 the loop is empty and z is `closed_form.last_layer_calculator`'s
    logits_of(dW). EXACT == the from-weights recon of the edited model at every position (gate --suffix-check)."""
    backend = backend or _default_backend()
    logits, resid, writes, internals = backend.recon(model, ids)
    gamma, beta, center, eps = backend.final_norm(model)
    U = np.asarray(backend.unembed(model), np.float64)
    L = max(internals.keys()) + 1
    act_k = np.asarray(internals[layer]['act'], np.float64)
    base_after = np.asarray(internals[layer + 1]['resid_in'] if layer + 1 < L else resid, np.float64)
    x = base_after + act_k @ dW
    for j in range(layer + 1, L):
        x = backend.block_forward(model, j, x)
    z = np.array([U @ norm_forward(x[t], gamma, beta, center, eps) for t in range(x.shape[0])])
    return (z, L - 1 - layer)

def suffix_loss_forecast(model, ids, layer, dW, targets, backend=None):
    """The exact LM CE after changing layer `layer`'s MLP OUTPUT weight by dW [d_mlp, d_model] (mlp_out = act @ W_out),
    via the suffix re-forward (re-run only blocks layer+1.. from the cached residual after `layer`, perturbed by
    act_layer @ dW). Returns (forecast_loss, suffix_blocks_rerun). EXACT == the actual post-edit model loss. targets
    [N=T-1] = the next-token ids. The CE over `suffix_logits`."""
    z, nb = suffix_logits(model, ids, layer, dW, backend=backend)
    return (_ce(z, np.asarray(targets)), nb)

def forward_from_blocks(model, ids, backend=None):
    """Re-derive the logits by CHAINING backend.block_forward over every layer from the embedding (the establishment-tie
    for the block_forward primitive): it must reproduce recon's own logits. Returns (logits, recon_logits)."""
    backend = backend or _default_backend()
    rlogits, resid, writes, internals = backend.recon(model, ids)
    gamma, beta, center, eps = backend.final_norm(model)
    U = np.asarray(backend.unembed(model), np.float64)
    L = max(internals.keys()) + 1
    x = np.asarray(internals[0]['resid_in'], np.float64)
    for j in range(L):
        x = backend.block_forward(model, j, x)
    z = np.array([U @ norm_forward(x[t], gamma, beta, center, eps) for t in range(x.shape[0])])
    return (z, np.asarray(rlogits, np.float64))

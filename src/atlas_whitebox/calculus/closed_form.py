"""calculus/closed_form.py — the instrument as a closed-form LAST-LAYER trainer (lifted from showcases/05).

The LM loss as a function of a change dW to the LAST MLP's OUTPUT weight is a CLOSED-FORM object: the last MLP's write
(mlp_out = act @ W_out) enters the final residual DIRECTLY (no further blocks), so logits(dW) = U @ norm_f(resid +
act@dW) — computable from the READ alone (the final norm + unembed), with NO full forward and NO backprop. The exact
loss AND the exact gradient w.r.t. W_out come from the read + the norm Jacobian:
    ∇_W L = (1/N) Σ_t outer(act_t, J_t^T (p_t·U − U[y_t])),   J_t = norm_jacobian(nr_t)   [exact]
Backend-parametric: consumes only the contract (recon / final_norm / unembed) + norm_forward / norm_jacobian, so it runs
on LayerNorm (gpt2/neox) AND RMSNorm (llama). `W_out` is [d_mlp, d_model] (gpt2 c_proj.weight; llama down_proj.weight.T;
neox dense_4h_to_h.weight.T) — the per-neuron write rows `backend.mlp_neuron_writes(...)[0]`.
"""
import numpy as np
from ..backends import norm_forward, norm_jacobian

def _default_backend():
    from ..backends.gpt2 import GPT2
    return GPT2

def last_layer_calculator(model, ids, targets, backend=None):
    """Returns closures over the READ for the last MLP's output-weight change dW [d_mlp, d_model] (mlp_out = act @ W_out):
    logits_of(dW) [T,V], ce(logits)->float, loss_and_grad(dW)->(loss, grad). targets [N=T-1] = the next-token ids. All
    from ln_f + unembed only (the last MLP write goes straight into the final residual)."""
    backend = backend or _default_backend()
    logits, resid, writes, internals = backend.recon(model, ids)
    gamma, beta, center, eps = backend.final_norm(model)
    U = backend.unembed(model)
    resid = np.asarray(resid, np.float64)
    gamma = np.asarray(gamma, np.float64)
    U = np.asarray(U, np.float64)
    last = max(internals.keys())
    act = np.asarray(internals[last]['act'], np.float64)
    T = resid.shape[0]
    targets = np.asarray(targets)
    N = len(targets)

    def logits_of(dW):
        nr = resid + act @ dW
        return np.array([U @ norm_forward(nr[t], gamma, beta, center, eps) for t in range(T)])

    def ce(z):
        zz = z[:N]
        mx = zz.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(zz - mx).sum(1))
        return float((lse - zz[np.arange(N), targets]).mean())

    def loss_and_grad(dW):
        nr = resid + act @ dW
        z = np.array([U @ norm_forward(nr[t], gamma, beta, center, eps) for t in range(T)])
        zz = z[:N]
        mx = zz.max(1, keepdims=True)
        ez = np.exp(zz - mx)
        p = ez / ez.sum(1, keepdims=True)
        loss = float((mx[:, 0] + np.log(ez.sum(1)) - zz[np.arange(N), targets]).mean())
        G = np.zeros_like(dW)
        for t in range(N):
            dpos = p[t] @ U - U[targets[t]]
            G += np.outer(act[t], norm_jacobian(nr[t], gamma, center, eps).T @ dpos)
        return (loss, G / N)
    return {'logits_of': logits_of, 'ce': ce, 'loss_and_grad': loss_and_grad, 'dW_shape': (act.shape[1], U.shape[1]), 'n_targets': N}

def optimal_step(calc, grad, etas=None):
    """Exact closed-form line search along −grad: pick η* minimizing the EXACT loss (no model run, just the read).
    Returns (eta_star, loss_star). Coarse geomspace then a local refine."""
    g = grad / (np.linalg.norm(grad) + 1e-12)
    etas = np.geomspace(0.3, 200.0, 28) if etas is None else np.asarray(etas, np.float64)
    losses = [calc['ce'](calc['logits_of'](-e * g)) for e in etas]
    j = int(np.argmin(losses))
    fine = np.linspace(etas[max(0, j - 1)], etas[min(len(etas) - 1, j + 1)], 21)
    fl = [calc['ce'](calc['logits_of'](-e * g)) for e in fine]
    jf = int(np.argmin(fl))
    return (float(fine[jf]), float(fl[jf]))

"""construct/learn.py — within-life learning on the frozen substrate (the Mode-3 primitive): a plant that CHANGES.

The rest of construct/ plants a FIXED circuit and reads it. Learning is the one place weights change WITHIN a life.
Two routes, both read back with the SAME `from_weights_fan` (the learned weights are read exactly, no special-casing):

  - THE CREDIT RULE (e21/e51/e58) — a three-factor eligibility-trace rule on a PLASTIC READOUT. A fixed random
    perception (`c_fc`) + a plastic readout (`c_proj`); an eligibility trace tags the chosen-action synapses by the
    hidden activation; when a delayed outcome lands, Δw_out = lr·eligibility·valence credits exactly the synapses that
    drove the action across the gap. **Init the readout at ZERO so the naive fan is exactly 0 — then the learned fan
    reads native (0 → ±).**

  - SGD-DISCOVERY (e63/e73) — a capacity-bounded learner DISCOVERS a circuit by autograd. A masked plastic MLP slice +
    a few `nn.Parameter` codes/gains, trained via `model(inputs_embeds=…)`, then the trained MLP read with the SAME
    `from_weights_fan`. **Init in the LINEAR regime** (e73's "gain confound" was a near-saturated-init artifact, caught
    read-don't-posit) and mask the non-plastic neurons after each step.

Promoted from AFFECT-ATLAS; the affect semantics (which cue is good/bad, the sign-flip task) stay. The primitives are
substrate-coupled (the plant is gpt2); the harnesses take the conventions as args. Gate (in `--construct-check`): the
credit rule learns a good/bad binding (naive fan 0 → learned ±, residual 0); the masked-plastic setup trains by autograd
and the trained MLP reads native.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
from atlas_whitebox.construct.plant import _t

def plant_plastic_readout(mlp, w_in, w_out, read_dirs, write_dirs):
    """Plant a FIXED perception + a PLASTIC readout on `mlp` (the e21 brain): hidden neuron h reads Σ w_in[h,j]·read_dirs[j]
    (c_fc[:, h]) and writes Σ w_out[h,k]·write_dirs[k] (c_proj[h, :]). w_in [H, n_cue] is the fixed random perception;
    w_out [H, n_act] is the plastic readout (init it at ZERO so the naive fan is exactly 0). read_dirs/write_dirs are lists
    of [d_model] basis directions. Re-call after each credit update to write the new w_out into the weights."""
    H, n_cue = w_in.shape
    n_act = w_out.shape[1]
    with torch.no_grad():
        for h in range(H):
            mlp.c_fc.weight[:, h] = _t(sum((w_in[h, j] * np.asarray(read_dirs[j], np.float64) for j in range(n_cue))))
            mlp.c_proj.weight[h, :] = _t(sum((w_out[h, k] * np.asarray(write_dirs[k], np.float64) for k in range(n_act))))

def eligibility_step(elig, act, cmd, decay):
    """The eligibility trace update (the OTHER fast trace, distinct from working memory): decay the tag, then tag the
    chosen action `cmd`'s synapses by the hidden activation (pre×post). elig [H, n_act], act [H]. Returns the new elig.
    Tag AFTER crediting the previous outcome so the trace still holds the last action's tag when its reward lands."""
    elig = elig * decay
    elig[:, cmd] += act
    return elig

def credit_update(w_out, elig, valence, lr):
    """The three-factor credit (the F-pulse, fired only after a completed action): Δw_out = lr·eligibility·valence — the
    delayed reward credits exactly the synapses the trace tagged. w_out/elig [H, n_act], valence a scalar. Returns w_out."""
    return w_out + lr * elig * float(valence)

def credit_run(forward_fn, world, n_cue, n_act, H, w_out0, seed=0, ticks=3000, lr=0.03, decay_e=0.5, eps=0.2, chosen=0):
    """The e21 harness: run the three-factor loop. `forward_fn(w_out, cue) -> (action_logits [n_act], hidden_act [H])`
    plants w_out and reads the action + hidden activations NATIVE (the caller wires the gpt2 inject + recon). `world(cue,
    action) -> reward` delivers the outcome NEXT tick (the credit gap). eps-greedy exploration. Returns the learned w_out.
    `chosen` is the action whose greedy-probability is tracked (returned alongside as a learning curve tail).

    Sibling: `harness.learn.learn_via_et_credit` is the SAME three-factor loop but learner-agnostic (a `world_fn(rng) ->
    (cue, correct_action)` contract, returns the correctness sequence). Use `credit_run` here — the plant-and-read drawer
    — when the gpt2 inject + recon IS the read; use the harness variant for a substrate-free loop."""
    rng = np.random.RandomState(seed)
    w_out = np.array(w_out0, np.float64)
    elig = np.zeros((H, n_act))
    pending = None
    greedy_hits = []
    for _ in range(ticks):
        if pending is not None:
            w_out = credit_update(w_out, elig, pending[1], lr)
        cue = int(rng.randint(n_cue))
        logits, act = forward_fn(w_out, cue)
        greedy = int(np.argmax(logits))
        cmd = int(rng.randint(n_act)) if rng.rand() < eps else greedy
        elig = eligibility_step(elig, np.asarray(act, np.float64), cmd, decay_e)
        greedy_hits.append(int(greedy == chosen))
        pending = (cue, world(cue, cmd))
    return (w_out, float(np.mean(greedy_hits[-400:])))

def set_plastic(model, n_plastic, layer=0, init_std=0.3, seed=0):
    """Make an MLP slice PLASTIC: freeze every parameter, then set the `layer` MLP's c_fc/c_proj weight+bias to require
    grad, and init the first `n_plastic` neurons' weights small (init_std) — in the LINEAR regime (e73: a near-saturated
    init traps the discovery). The rest of the MLP is masked to zero after each step by `mask_plastic`. Returns the MLP."""
    g = torch.Generator().manual_seed(int(seed))
    mlp = model.transformer.h[layer].mlp
    with torch.no_grad():
        mlp.c_fc.weight.zero_()
        mlp.c_fc.bias.zero_()
        mlp.c_proj.weight.zero_()
        mlp.c_proj.bias.zero_()
        mlp.c_fc.weight[:, :n_plastic] = torch.randn(mlp.c_fc.weight[:, :n_plastic].shape, generator=g, dtype=torch.float64) * init_std
        mlp.c_proj.weight[:n_plastic, :] = torch.randn(mlp.c_proj.weight[:n_plastic, :].shape, generator=g, dtype=torch.float64) * init_std
    for p in model.parameters():
        p.requires_grad_(False)
    for t in (mlp.c_fc.weight, mlp.c_fc.bias, mlp.c_proj.weight, mlp.c_proj.bias):
        t.requires_grad_(True)
    return mlp

def mask_plastic(model, n_plastic, layer=0):
    """Zero the NON-plastic neurons (c_fc[:, n_plastic:], c_proj[n_plastic:, :]) — call after each optimizer step so only
    the plastic slice trains (the e73 post-step mask)."""
    mlp = model.transformer.h[layer].mlp
    with torch.no_grad():
        mlp.c_fc.weight[:, n_plastic:] = 0.0
        mlp.c_fc.bias[n_plastic:] = 0.0
        mlp.c_proj.weight[n_plastic:, :] = 0.0

def sgd_discover(model, batch_embed, loss_fn, extra_params, n_plastic, layer=0, steps=2000, lr=0.03, wd=0.0003, seed=0):
    """The e63/e73 discovery harness: train the masked plastic MLP slice + the `extra_params` (codes/gains, a list of
    nn.Parameter) by Adam to minimize `loss_fn(logits)`, where logits = model(inputs_embeds=batch_embed(extra_params)).
    logits[:, 0]. `batch_embed(extra_params) -> inputs_embeds [B, 1, d]` builds the batch from the codes; `loss_fn(logits
    [B, vocab]) -> scalar`. Masks the non-plastic neurons after each step. The trained MLP is then read with the SAME
    `from_weights_fan` (the caller). Returns the final loss (float)."""
    set_plastic(model, n_plastic, layer, seed=seed)
    mlp = model.transformer.h[layer].mlp
    opt = torch.optim.Adam([{'params': [mlp.c_fc.weight, mlp.c_fc.bias, mlp.c_proj.weight, mlp.c_proj.bias], 'weight_decay': wd}, {'params': list(extra_params), 'weight_decay': 0.0}], lr=lr)
    loss = torch.tensor(0.0)
    for _ in range(steps):
        opt.zero_grad()
        logits = model(inputs_embeds=batch_embed(extra_params)).logits[:, 0]
        loss = loss_fn(logits)
        loss.backward()
        opt.step()
        mask_plastic(model, n_plastic, layer)
    return float(loss.detach())

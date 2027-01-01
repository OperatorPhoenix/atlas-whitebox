"""construct/attention.py — the copy-head plant (attention carries a value from one position to another).

A COPY HEAD reads a value at a SOURCE position and writes it at the READ position. Planted by a MAGNET: the read
token's query and the source token's key both carry a large magnet cue, so the softmax saturates onto the source (a
clean, value-independent copy), and the OV writes the source's payload onto an output direction. This is the
induction/relay motif (e34's efference head, e70's relay) — the FIRST multi-POSITION construct (attention is a no-op
on a single token; give it ids = [source, ..., read] and read the LAST position).

GPT-2 attention layout (Conv1D `c_attn` is `[d, 3d] = [Q | K | V]`; head h owns sub-dims `[h·DH : (h+1)·DH]`):
  - query sub-dim `h·DH`  := `magnet_gain · qcue`   (the read token's query magnet)
  - key   sub-dim `h·DH`  := `magnet_gain · kcue`   (the source token's key magnet — read attends source)
  - value sub-dim `h·DH`  := `payload`              (what gets copied)
  - `c_proj.weight[h·DH, :]` := `vscale · out_dir`   (the OV write — the copied value lands on out_dir)

Promoted from AFFECT-ATLAS (e34/e70); the affect semantics stay. Gate (in `--construct-check`): the read position's
attention pattern is a clean copy onto the source, and the OV write lands on out_dir. The deeper-route audit (a copy
head is invisible to the single-logit fan; only the `mlp_sources` composition edge surfaces it) reuses the package's
existing `readers.mlp_sources` — it is not re-implemented here.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
from atlas_whitebox.construct.plant import _t

def plant_copy_head(model, layer, head, qcue, kcue, payload, out_dir, magnet_gain=2.0, vscale=2.0):
    """Plant a COPY HEAD on (`layer`, `head`): the read position attends a SOURCE position via a magnet (the read token's
    query reads `qcue`, the source token's key reads `kcue`; `magnet_gain` large → the softmax saturates → a clean copy)
    and the OV copies the source's `payload` onto `out_dir`. The caller injects the magnet on BOTH the source key and the
    read query (so the read attends the source) and the payload on the source token, with ids = [source, ..., read]
    (read LAST). All directions are [d_model] arrays. Returns (layer, head)."""
    d = model.config.n_embd
    DH = d // model.config.n_head
    q0 = head * DH
    ca = model.transformer.h[layer].attn.c_attn.weight
    with torch.no_grad():
        ca[:, q0] = _t(magnet_gain * np.asarray(qcue, np.float64))
        ca[:, d + q0] = _t(magnet_gain * np.asarray(kcue, np.float64))
        ca[:, 2 * d + q0] = _t(np.asarray(payload, np.float64))
        model.transformer.h[layer].attn.c_proj.weight[q0, :] = _t(vscale * np.asarray(out_dir, np.float64))
    return (layer, head)

"""construct/plant.py — the core planting primitives (plant a known circuit on a frozen GPT-2 MLP, read it exact).

The CONSTRUCT half of the white-box method: write a KNOWN feature into the weights so the read has a ground truth to
recover. The gate model is the establishment-tie ATLAS already lives by — plant it, read it with `from_weights_fan`,
and the residual-0 fan recovers the planted answer (sign + magnitude match the planted gain).

GPT-2 weight layout (the substrate these target; Conv1D, so the axes differ from a plain Linear):
  - `mlp.c_fc.weight`   is [d_model, n_inner]  -> neuron n's READ direction is column  c_fc.weight[:, n]
  - `mlp.c_proj.weight` is [n_inner, d_model]  -> neuron n's WRITE direction is row    c_proj.weight[n, :]
  - `mlp.c_fc.bias`     is [n_inner]           -> neuron n's THRESHOLD offset is        c_fc.bias[n]  (= −threshold)

Promoted from AFFECT-ATLAS (e38/e39/e61 `setup` + e0 `build_model`'s inert-scaffold + inject conventions). The affect
SEMANTICS (which direction is fear/valence, DEV=50, BG=8.0) stay there as default args; here only the mechanism is
general. These primitives are GPT-2-weight-layout-specific by design (the reads are multi-arch; the planting is gpt2 —
the affect substrate is gpt2, so there is no consumer pressure for multi-arch planting yet).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')

def _t(v):
    return torch.tensor(np.asarray(v, np.float64))

def plant_neuron(mlp, n, read_dir, write_dir, read_gain=1.0, write_gain=1.0, threshold=None):
    """Plant ONE neuron `n` of a GPT-2 `mlp` (model.transformer.h[L].mlp): it READS `read_dir` (c_fc[:, n] =
    read_gain·read_dir), passes the GELU, and WRITES `write_dir` (c_proj[n, :] = write_gain·write_dir). `threshold`
    (if given) sets an LN-INDEPENDENT constant bias c_fc.bias[n] = −threshold (the neuron fires only above it). The
    in-place mutation of a frozen net is the F-pulse; the subsequent read is the D-pulse. read_dir/write_dir are
    [d_model] arrays (use an `orthonormal_1ortho` basis so the read is σ-clean)."""
    read_dir = np.asarray(read_dir, np.float64)
    write_dir = np.asarray(write_dir, np.float64)
    with torch.no_grad():
        mlp.c_fc.weight[:, n] = _t(read_gain * read_dir)
        mlp.c_proj.weight[n, :] = _t(write_gain * write_dir)
        if threshold is not None:
            mlp.c_fc.bias[n] = float(-threshold)
    return n

def inert_scaffold(model, layers=None):
    """Zero the attention (c_attn + c_proj) and BOTH MLPs of every layer (or just `layers`), so the forward reduces to
    the bare planting substrate: wte[dev] + wpe[0] → ln → mlp(planted) → ln_f → lm_head. The inert transformer
    scaffolding every plant starts from (e38/e61 `setup`). Leaves wte/wpe/ln/lm_head untouched (the read surface)."""
    L = model.config.n_layer
    layers = range(L) if layers is None else layers
    with torch.no_grad():
        for i in layers:
            h = model.transformer.h[i]
            h.attn.c_attn.weight.zero_()
            h.attn.c_attn.bias.zero_()
            h.attn.c_proj.weight.zero_()
            h.attn.c_proj.bias.zero_()
            m = h.mlp
            m.c_fc.weight.zero_()
            m.c_fc.bias.zero_()
            m.c_proj.weight.zero_()
            m.c_proj.bias.zero_()
    return model

def inject(model, dev, terms=None, bg=8.0, bg_dir=None, readouts=None):
    """Set the DEV token's embedding wte[dev] = bg·bg_dir + Σ scale·dir over `terms` (a list of (scale, dir) pairs).
    The BG background pins ‖r‖ so the reads are magnitudes (the σ in a ratio cancels — see construct.reading). The
    inject convention from e38/e61 (where dev=50, bg=8.0). `terms` directions are [d_model] arrays; bg_dir is a
    1-orthogonal background direction (an `orthonormal_1ortho` row). Returns the injected vector (numpy [d_model]).

    `readouts` (an int or an iterable of ints, optional) is the readout token(s) this injection must stay
    disjoint from — the same tied-channel invariant `set_readout` enforces, from the other side. Default
    `None` preserves the historical behavior exactly."""
    _refuse_tied_collision(dev, readouts, planting='inject')
    terms = terms or []
    d = model.config.n_embd
    v = np.zeros(d, np.float64)
    if bg_dir is not None:
        v = v + bg * np.asarray(bg_dir, np.float64)
    for scale, direction in terms:
        v = v + float(scale) * np.asarray(direction, np.float64)
    with torch.no_grad():
        model.transformer.wte.weight[dev] = _t(v)
    return v

class TiedChannelCollision(ValueError):
    """A readout token id and an injected input token id are THE SAME token under the tied wte/lm_head.

    Raised by `set_readout` / `inject` when the emit channel and the heard channel would collapse onto one
    embedding row. Typed rather than asserted so a caller can catch the one case it means to allow."""

def _refuse_tied_collision(token_id, dev, *, planting):
    """The napkin-0j3 disjointness, enforced at the mint instead of remembered in a comment.

    GPT-2 ties `wte` and `lm_head`, so ONE row is both what the net HEARS at a token and what it EMITS
    toward it. Collapse the two channels onto one token and the net's own output re-enters its input: the
    AFFECT donor worlds (`world/social_world.py`, `world/terrain.py`) both carry this as a comment beside
    their emit/heard channel allocation, having reproduced an infinite signal relay when the two collided.
    `construct.World` is STRUCTURALLY exempt — it reserves `DEV = 50` and allocates readout tokens from
    `FIRST_TOK = 51` upward, so its two channels cannot meet — and this is the same invariant for the RAW
    path, where the caller picks the integers."""
    if dev is None:
        return
    devs = (dev,) if isinstance(dev, int) else tuple(dev)
    if int(token_id) in {int(d) for d in devs}:
        raise TiedChannelCollision(f"{planting}: token {int(token_id)} is BOTH a readout token and an injected input token {devs!r}. GPT-2 ties wte and lm_head, so one embedding row would be the emit channel and the heard channel at once and the net would read its own output (the AFFECT donor worlds' infinite signal relay). Allocate the readout above every injected token -- construct.World reserves DEV=50 and allocates readouts from 51 up for exactly this reason.")

def set_readout(model, token_id, direction, gain=1.0, dev=None):
    """Plant a READOUT: set lm_head row `token_id` to gain·direction, so a residual write toward `direction` reads as
    a logit on `token_id`. The read side of the establishment-tie (paired with `plant_neuron`'s write_dir). GPT-2 ties
    wte and lm_head, so this also moves wte[token_id] — keep readout token ids distinct from any injected dev token.

    `dev` (an int or an iterable of ints, optional) is the injected input token(s) this readout must stay
    disjoint from; supplying it turns that last sentence from a warning into a typed refusal
    (`TiedChannelCollision`). Default `None` preserves the historical behavior exactly."""
    _refuse_tied_collision(token_id, dev, planting='set_readout')
    with torch.no_grad():
        model.lm_head.weight[token_id] = _t(gain * np.asarray(direction, np.float64))
    return token_id

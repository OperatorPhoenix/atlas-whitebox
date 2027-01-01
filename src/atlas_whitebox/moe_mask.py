"""THE MASK OF A ROUTED MODEL'S UNITS, ITS LABELLINGS AND ITS SIGN RULES: the outside article's top-320 mask on the
routed experts' gated units (Qwen3.6-35B-A3B's shapes), the multipliers on its ranking key under several labellings of the
same function, and the sign family of removals.

WHERE IT CAME FROM. Lifted (lane LIFT, A9, 2026-11-12) from lane MASK1's `mask1_lib.py`
(`tools/relic_bridge/a_line_consolidation/release/MASK1/mask1_lib.py`, as committed at `a22d53efc0`, A7, 2026-11-10).
From `silu_min_point` to `log_softmax` that module's code is here VERBATIM, with its constants and seeds, so every draw
of the release's runs reproduces. NOT lifted: the run's host paths (`SNAP`, `CAPTURE`) and the two import helpers
(`import_moe1`, `import_moe1_prefetch`), which put lane MOE1's directory on `sys.path`: an expert's units are now read by
the routed backend (`backends.qwen3_5_moe.expert_units`), and the prefetch stays with the release's streaming scripts.
The `release/` copy stays as the record of the runs that imported it; new code imports this owner. Imports: numpy only.

THE OBJECT (the source's words). A gated unit j of an expert writes act_j * down[:, j], act_j = silu(gate_j . h) *
(up_j . h). For any nonzero c_j, (up_j -> c_j up_j, down[:, j] -> down[:, j] / c_j) computes the same function and
multiplies act_j by c_j. So a mask that ranks |act| * routing weight ranks c_j |act_j| w under the relabelled network,
while every write is unchanged: a labelling is a positive multiplier on the ranking key, nothing else (the sign of c_j
drops out of |.|).

The mask (the article's rule): at every MoE block, each token keeps the KEEP = 320 routed cells with the largest key
among its 8 experts x 512 units = 4,096 cells; the rest are set to zero before the down projection; the shared expert is
untouched. The sign family: Q3 = gate < 0 and up < 0; under a sign relabelling s_j = +-1 the cells called Q3 are
gate < 0 and s_j up < 0; gate-closed = gate < 0 (Q3 and Q4), which no relabelling changes. A tie at the keep-th place is
kept by the lower flat index (slot-major) and COUNTED (`keep_top`).

NOT BUILT HERE (named): the mask as a removal inside the routed backend's re-forward (the release applied it in its own
pass scripts, `mask1_pass.py`; a `reforward(..., remove=...)` key for a set of units that differs by token is the
backend's next write key); the masked and the intact model as an agreement verdict at declared points (uncertified
today: 923 of 1,081 equal top tokens). Gate: `--moe-mask-check` (`atlas_tools/_check_moe_mask.py`).
"""
import numpy as np
NL, E, F, K, KEEP = (40, 256, 512, 8, 320)

def silu_min_point():
    """The gate value where silu has its minimum: 1 + e^-x + x e^-x = 0 (Newton from -1.28)."""
    x = -1.28
    for _ in range(60):
        e = np.exp(-x)
        f = 1.0 + e + x * e
        fp = -x * e
        x = x - f / fp
    return float(x)
SILU_MIN = silu_min_point()
POW2 = {'P1a': (101, 1), 'P1b': (102, 1), 'P3a': (301, 3), 'P3b': (302, 3)}
SIGN = {'Q3a': 401, 'Q3b': 402}
RELABEL_CHECK_SEED = 501

def pow2_exponents(name, layer):
    seed, kmax = POW2[name]
    return np.random.default_rng([seed, layer]).integers(-kmax, kmax + 1, size=(E, F))

def sign_draw(name, layer):
    return np.where(np.random.default_rng([SIGN[name], layer]).integers(0, 2, size=(E, F)) == 1, 1.0, -1.0)

def relabel_check_c(layer):
    """The relabelling actually applied to the weights in the check variant: c = s * 2^k, s a fair sign, k on -3..3, for
    every routed unit (E, F) and every shared unit (F)."""
    rng = np.random.default_rng([RELABEL_CHECK_SEED, layer])
    k = rng.integers(-3, 4, size=(E + 1, F))
    s = np.where(rng.integers(0, 2, size=(E + 1, F)) == 1, 1.0, -1.0)
    c = s * np.ldexp(1.0, k)
    return (c[:E], c[E])

def keep_top(key, keep=KEEP):
    """key [n, m, F] >= 0 -> (keep mask [n, m, F] bool, tie [n] bool: the keep-th and (keep+1)-th keys equal exactly,
    n_equal [n]: how many cells carry the keep-th key's value, threshold [n]: the keep-th key). Stable order: a tie at the
    boundary, if any, keeps the lower flat index (slot-major), and is COUNTED."""
    n = key.shape[0]
    flat = key.reshape(n, -1)
    order = np.argsort(-flat, axis=1, kind='stable')
    km = np.zeros(flat.shape, bool)
    np.put_along_axis(km, order[:, :keep], True, 1)
    s = np.take_along_axis(flat, order[:, keep - 1:keep + 1], 1)
    tie = s[:, 0] == s[:, 1]
    n_equal = (flat == s[:, :1]).sum(1)
    return (km.reshape(key.shape), tie, n_equal, s[:, 0])

def bands(gate, up, keep_mask):
    """What a dropped cell is made of, by its own gate and up values (counts, [n, 4]): gate < SILU_MIN (the falling branch
    of silu); SILU_MIN <= gate < 0; gate >= 0 with |up| below the median |up| of the token's KEPT cells (the gate open, the
    up value small); the rest (gate open, up not small: dropped for a small gate opening or a small routing weight). The
    three gate bands are properties of the function; the 'small up' split is a statement in the stored labelling."""
    n = gate.shape[0]
    g = gate.reshape(n, -1)
    u = np.abs(up.reshape(n, -1))
    km = keep_mask.reshape(n, -1)
    med_kept_up = np.array([np.median(u[t][km[t]]) for t in range(n)])
    drop = ~km
    b0 = drop & (g < SILU_MIN)
    b1 = drop & (g >= SILU_MIN) & (g < 0)
    b2 = drop & (g >= 0) & (u < med_kept_up[:, None])
    b3 = drop & (g >= 0) & ~(u < med_kept_up[:, None])
    return np.stack([b0, b1, b2, b3], 0)

def masked_expert_out(act, keep_mask, chosen, down):
    """Each slot's expert output with the dropped cells zeroed before the down projection: y[t, s] = (act * keep)[t, s] @
    down[e]^T, e = chosen[t, s] (act [n, k, F]; down {e: [d, F]}). The layer's routed write is then sum_s w[t, s] y[t, s],
    the same order of operations as lane MOE1's read (`w[:, :, None] * y` summed over slots), so keep = all reproduces it."""
    act = np.asarray(act)
    keep_mask = np.asarray(keep_mask)
    chosen = np.asarray(chosen)
    if act.ndim != 3 or act.size == 0:
        raise ValueError(f'act must be a non-empty 3D array [n, k, F], got shape {act.shape}')
    if keep_mask.shape != act.shape:
        raise ValueError(f'keep_mask shape {keep_mask.shape} must match act shape {act.shape}')
    n, k, F = act.shape
    if chosen.shape != (n, k):
        raise ValueError(f'chosen shape {chosen.shape} must match (n, k)={(n, k)}')
    if not down:
        raise ValueError('down projection mapping must be non-empty')
    d = next(iter(down.values())).shape[0]
    y = np.zeros((n, k, d))
    a = act * keep_mask
    for e in np.unique(chosen).tolist():
        de = np.asarray(down[e])
        if de.ndim != 2 or de.shape != (d, F):
            raise ValueError(f'down[{e!r}] shape {de.shape} must match (d, F)={(d, F)}')
        rows, slots = np.nonzero(chosen == e)
        y[rows, slots] = a[rows, slots] @ de.T
    return y
LABELLINGS = ['S', 'D', 'U', 'P1a', 'P1b', 'P3a', 'P3b']
REMOVALS = ['Q3S', 'Q3a', 'Q3b', 'GC']
VARIANTS = ['K', 'R'] + LABELLINGS + REMOVALS
INTACT_RULES = ['S', 'D', 'U', 'B', 'P1a', 'P1b', 'P3a', 'P3b'] + REMOVALS

def key_multiplier(name, layer, chosen, norms):
    """The labelling's multiplier c_j on the key at each cell [n, k, F] (None for the stored labelling). norms: 'colnorm'
    [E, F] the down columns' norms, 'upnorm' [E, F] the up rows' norms."""
    if name == 'S':
        return None
    if name == 'D':
        return norms['colnorm'][chosen]
    if name == 'U':
        return 1.0 / norms['upnorm'][chosen]
    if name == 'B':
        return np.sqrt(norms['colnorm'][chosen] / norms['upnorm'][chosen])
    if name in POW2:
        return np.ldexp(1.0, pow2_exponents(name, layer))[chosen]
    raise KeyError(name)

def variant_keep(name, layer, gate, up, act, w, chosen, norms, keep=KEEP):
    """The cells a variant keeps at one block [n, k, F] bool, and its tie record (None for the removals and the checks)."""
    if name in ('K', 'R'):
        return (np.ones(act.shape, bool), None)
    if name in LABELLINGS or name == 'B':
        key = np.abs(act) * w[:, :, None]
        mult = key_multiplier(name, layer, chosen, norms)
        if mult is not None:
            key = key * mult
        km, tie, neq, thr = keep_top(key, keep)
        return (km, {'tie': tie, 'n_equal': neq, 'threshold': thr})
    if name == 'Q3S':
        return (~((gate < 0) & (up < 0)), None)
    if name in SIGN:
        s = sign_draw(name, layer)[chosen]
        return (~((gate < 0) & (s * up < 0)), None)
    if name == 'GC':
        return (~(gate < 0), None)
    raise KeyError(name)

def log_softmax(z):
    m = z.max(-1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(-1, keepdims=True))

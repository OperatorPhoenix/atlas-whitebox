"""construct/world.py — the SHARED breadboard: a sized, additive, 1-orthogonal planting canvas + the certified instruments.

The CONSTRUCT half of the method needs somewhere to plant. `plant_neuron`/`inject`/`plant_copy_head` (this drawer) each
mutate a net; `World` is the net + the allocation registry they mutate INTO. It owns three additive allocators —
directions (the e35 1-orthogonal basis), readout tokens, mlp neuron slots — so several planted circuits co-plant into ONE
net and still read clean: a later plant's writes are ORTHOGONAL to an earlier plant's readout direction and contribute
EXACTLY ZERO to its fan. Composition stays exact BY CONSTRUCTION, not by careful wiring.

Promoted from LIVING-ATLAS `loop.py` (`World` + `inject_and_read`/`two_pass_gate`) and `e114.Canvas` (the sized variant).
The two were the same instrument at different dims — LIVING-ATLAS's `World` was hardwired to d=32/H4/8-pos, and the sudoku
line duplicated it as `Canvas(d, n_head, n_pos)` to get a bigger breadboard. Here `World(seed, d, n_head, n_pos, ...)`
sizes the canvas directly; the default reproduces LIVING-ATLAS's canonical substrate byte-for-byte. Sizing the breadboard
is NOT scaling the claim — residual→0 is an identity at ANY d — it is fitting the breadboard to the circuit.

Self-contained: the net is built in-process (no external substrate module), zeroed once, then only ADDED into. The reads
are the package's own (`recon_forward`/`from_weights_fan`), so a fix lands once.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
from atlas_whitebox.backends.gpt2 import recon_forward
from atlas_whitebox.readers import from_weights_fan
DEV = 50
FIRST_TOK = 51
BG = 8.0
CHARACTER_TOK_BASE = 61
"THE CHARACTER NAMESPACE'S DECLARED BLOCK BASE (V51-6 arm A, ruled 2026-08-25) — the first readout\ntoken id of the second namespace, sitting ABOVE the interpreter library's whole token range.\n\nWHY A DECLARED BASE AND NOT THE NEXT FREE TOKEN. `tok` hands out ids in REQUEST ORDER, so a character\nrow taken from the shared cursor consumes exactly the id the derived readout roster reserves for the\nNEXT library entry (`reasoner/reopen.independent_readout_roster`: entry `k` is `FIRST_TOK + 1 + k`).\nEntry id and token id are ONE fact there — the invariant `reopen._check_roster` exists to protect —\nand a contiguous character allocation would keep it true only for as long as the organism happened\nnever to acquire another library entry. A base above the range makes it a PROPERTY instead of a\npromise. The alternative (declare the library CLOSED and allocate contiguously) is one line and true\ntoday, but it makes a derived identity depend on a fact nobody declared.\n\nTHE VALUE IS DERIVED, not chosen, AND THE DERIVATION IS WHAT MADE IT RIGHT. The interpreter's library\nholds the FOIL row at `FIRST_TOK` plus at most one row per bound tuple —\n`prod(len(vocabulary) for each sensed channel)` of them (`reasoner/percept.plant_interpreter`'s own\n`cap`), which is 3 x 3 = 9 under the declared shape/colour alphabets. So the library can reach token\n`FIRST_TOK + 1 + 9 - 1 = 60`, and 61 is the first id it cannot claim.\n\n`_check_character.py` cell 1 RE-DERIVES that bound from `percept.CHANNEL_VOCABULARIES` rather than\ntrusting this comment, which is where the coupling to the reasoner's sizing belongs — this module is\nthe breadboard and knows nothing about libraries — and it is not decoration: the first value written\nhere was 58, taken from the design page's account of one RESIDENT's narrower alphabet (3 x 2 = 6), and\nthe re-derivation is what caught it sitting two ids INSIDE the library's own range. That is exactly the\ncollision fork V51-6 exists to prevent, arriving through a transcribed number instead of through a\ncontiguous allocation.\n\nWHAT THE BASE COSTS AT THE DEFAULT WIDTH, stated rather than discovered later: with `vocab_size` 64 the\nblock holds `64 - 61 = 3` keys. A cast needing more character keys than that widens the interpreter's\nvocabulary (`percept.interpreter_world(vocab=...)`) or declares its own base — `reserve` refuses a base\nat or below the live cursor, so a wrong one is caught rather than silently overlapping."

class BlockRefusal(Exception):
    """A token-block reservation the allocator cannot honour: a base below the live cursor (those ids
    are already issuable), a block running past the vocabulary, a block overlapping one already
    reserved, a second reservation of one name at different coordinates, an allocation inside a block
    that is not reserved or is full, or a name that already holds a token outside the block.

    DECLARED HERE, AND THE REASON IS STRUCTURAL RATHER THAN STYLISTIC. Every other drawer raises a
    subclass of `atlas/refusal.py`'s `AtlasRefusal`. This module cannot: `gates.py::kernel_check`
    copies it VERBATIM into the standalone `atlas_kernel` spine and imports it in a process where
    `atlas_tools` is absent, so a relative import of a non-spine package would turn that gate RED. The
    breadboard imports nothing outside the spine, so its refusal is its own."""

class DirectionRefusal(Exception):
    """THE 1-ORTHOGONAL BASIS IS FULL: a NEW direction name was asked for after the world's `d - 1`
    orthogonal directions have all been issued.

    WHY `d - 1` AND NOT `d`. Every direction this allocator hands out has the all-ones component
    removed (the e35 LayerNorm law: `sum(dir) = 0` kills the LN-mean read artifact), so the basis does
    not live in R^d at all — it lives in the (d-1)-dimensional subspace orthogonal to the ones vector.
    Once `d - 1` of them are issued that subspace is spanned, and there is no `d`-th direction to have.

    AND THE OLD BEHAVIOUR WAS A SILENT WRONG ANSWER, which is why this is a refusal rather than a
    comment. Past the cap the Gram-Schmidt residual `v` is zero up to rounding, and `v / norm(v)` then
    NORMALIZES THE ROUNDING NOISE: the call returned a finite, unit-norm vector that was grossly
    non-orthogonal to the basis it claimed to extend. Exact to ~1e-16 up to the cap and quietly wrong
    one call later, with nothing in the return value to say which side of the boundary it came from —
    a success returned for something never established, and a direct violation of the
    additive-planting invariant the whole breadboard rests on (a later plant's writes are supposed to
    contribute EXACTLY ZERO to an earlier plant's fan; past the cap they contribute noise).

    THE PUBLIC FIELDS ARE THE VERDICT'S CONTENT: `name` (what was asked for), `allocated` (how many
    directions this world has issued), `cap` (`d - 1`) and `d`. A caller that wants more directions
    widens the canvas — `World(d=...)` sizes it directly — and sizing the breadboard is not scaling
    the claim, because residual -> 0 is an identity at any `d`.

    DECLARED HERE, AND FOR `BlockRefusal`'s OWN STRUCTURAL REASON: `gates.py::kernel_check` copies this
    module VERBATIM into the standalone `atlas_kernel` spine and imports it in a process where
    `atlas_tools` is absent, so a relative import of `atlas/refusal.py` would turn that gate RED. The
    breadboard imports nothing outside the spine, so its refusals are its own."""

    def __init__(self, message, *, name=None, allocated=None, cap=None, d=None):
        super().__init__(message)
        self.name = name
        self.allocated = allocated
        self.cap = cap
        self.d = d

class ReadRefusal(Exception):
    """`inject_and_read` was handed a `recon` that is neither the two booleans nor a supplied
    `(writes, internals)` pair. Declared here for `DirectionRefusal`'s reason (the spine copy).

    The public fields are `offered` and `offered_type`."""

    def __init__(self, message, *, offered=None, offered_type=None):
        super().__init__(message)
        self.offered = offered
        self.offered_type = offered_type

def _block_span(base, size):
    return (int(base), int(base) + int(size))

def build_model(seed=0, d=32, n_head=4, n_pos=8, n_inner=64, vocab=64, n_layer=2, layer_norm_epsilon=1e-05):
    """A tiny, untrained, ground-truth GPT-2 (fp64, eval) — nothing fitted, so any structure read back was PLANTED. The
    defaults are LIVING-ATLAS's canonical substrate (vocab 64 / d=32 / L2 / H4 / 8 pos / n_inner 64); a rung needing a
    bigger CANVAS (the sudoku capstone) passes the dims explicitly. The net stays fully planted + read-exact at any d.

    `layer_norm_epsilon` (s141, exact-rounding B1-F2) is the config's LayerNorm epsilon, carried to every LayerNorm of the net
    (`ln_1`, `ln_2`, `ln_f`); the default is GPT-2's `1e-5`, so every existing model is byte-identical, and a v2 layer
    declares `0`. The reconstruction reads it back from `model.config.layer_norm_epsilon` (`backends/gpt2.py`)."""
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=vocab, n_positions=n_pos, n_embd=d, n_layer=n_layer, n_head=n_head, n_inner=n_inner, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0, layer_norm_epsilon=layer_norm_epsilon)
    return GPT2LMHeadModel(cfg).double().eval()

class World:
    """The shared breadboard: one frozen base net, zeroed ONCE, plus three additive allocators (directions / readout
    tokens / neuron slots). Rungs plant additively; nothing a rung does zeroes another rung's plant. A standalone rung
    makes its own World; a composition makes ONE World and calls each rung's build(world) — they coexist, orthogonal.

    Direction allocation is INCREMENTAL 1-orthogonal Gram-Schmidt: `dir(name)` hands out the next vector of an
    orthonormal set, each made ⊥ the all-ones vector (the e35 LayerNorm law: sum(dir)=0 kills the LN-mean read artifact),
    with a single running seed counter and running orthogonal set. So a rung that allocates its names in one order gets a
    reproducible basis; a SECOND rung keeps counting, so its directions are orthogonal to the first's (clean composition).
    """

    def __init__(self, seed=0, d=32, n_head=4, n_pos=8, n_inner=64, vocab=64, n_layer=2, layer_norm_epsilon=1e-05):
        self.model = build_model(seed, d=d, n_head=n_head, n_pos=n_pos, n_inner=n_inner, vocab=vocab, n_layer=n_layer, layer_norm_epsilon=layer_norm_epsilon)
        self.d = self.model.config.n_embd
        self.DEV = DEV
        self._ones = np.ones(self.d) / np.sqrt(self.d)
        self._onb = []
        self._pdirs = []
        self._dirs = {}
        self._toks = {}
        self._next_tok = FIRST_TOK
        self._blocks = {}
        self._nfree = {L: 0 for L in range(self.model.config.n_layer)}
        self._zero_base()

    def _zero_base(self):
        """Zero the whole net ONCE: lm_head + every layer's attention and mlp (weights + biases). After this, a plant
        only ADDS into its allocated slots — the additive-planting invariant the whole design rests on."""
        with torch.no_grad():
            self.model.lm_head.weight.zero_()
            for L in range(self.model.config.n_layer):
                h = self.model.transformer.h[L]
                h.attn.c_attn.weight.zero_()
                h.attn.c_attn.bias.zero_()
                h.attn.c_proj.weight.zero_()
                h.attn.c_proj.bias.zero_()
                h.mlp.c_fc.weight.zero_()
                h.mlp.c_fc.bias.zero_()
                h.mlp.c_proj.weight.zero_()
                h.mlp.c_proj.bias.zero_()

    def dir(self, name):
        """The 1-orthogonal direction for `name` (stable within this world). Same name -> same vector; a new name extends
        the orthogonal basis (Gram-Schmidt against the previous vectors, then remove the all-ones component — the e35 law).

        THE CAPACITY IS `d - 1` AND PAST IT THIS REFUSES. The e35 law puts every direction in the subspace orthogonal to
        the ones vector, so the basis is (d-1)-dimensional and a `d`-th direction does not exist to be handed out. Before
        the refusal the allocator returned one anyway — normalized rounding noise, finite and unit-norm and grossly
        non-orthogonal — which is exactly the class of defect this repository types rather than tolerates. An ALREADY-HELD
        name is returned unchanged whatever the census (the lookup above the check), because a stable name is a promise
        the cap does not revoke."""
        if name in self._dirs:
            return self._dirs[name]
        if len(self._pdirs) >= self.d - 1:
            raise DirectionRefusal(f"this world's 1-orthogonal basis is FULL: {len(self._pdirs)} of {self.d - 1} directions issued at d={self.d}, so {name!r} has no direction to be given. The e35 law removes the all-ones component, so the basis spans the (d-1)-dimensional subspace orthogonal to it and there is no d-th direction; past this point Gram-Schmidt leaves rounding noise and normalizing it would return a finite, unit-norm vector that is NOT orthogonal to the basis it claims to extend. Widen the canvas (`World(d=...)`) -- residual -> 0 is an identity at any d, so sizing the breadboard is not scaling the claim", name=name, allocated=len(self._pdirs), cap=self.d - 1, d=self.d)
        s = len(self._onb) + 1
        x = torch.randn(self.d, generator=torch.Generator().manual_seed(s), dtype=torch.float64)
        for u in self._onb:
            x = x - x @ u * u
        x = x / x.norm()
        self._onb.append(x)
        v = x.numpy() - x.numpy() @ self._ones * self._ones
        for u in self._pdirs:
            v = v - v @ u * u
        v = v / np.linalg.norm(v)
        self._dirs[name] = v
        self._pdirs.append(v)
        return v

    def dirs(self, names):
        """Allocate several directions in order; returns {name: dir}. Order sets the seeds — allocate a ported rung's
        names in its ORIGINAL order to reproduce its vectors exactly."""
        return {n: self.dir(n) for n in names}

    def tok(self, name):
        """A unique readout token id for `name` (allocated 51, 52, ... in request order). Does NOT touch lm_head — pair
        with `readout` to set the head, or set it yourself for a visible plant.

        THE SEQUENTIAL CURSOR STEPS OVER RESERVED BLOCKS. With no reservation the loop below never runs and this is
        byte-for-byte the allocator it has always been — which is the property that keeps every existing derived
        binding (`FIRST_TOK + i`, `FIRST_TOK + 1 + k`) exactly where it was. With a block reserved, the cursor SKIPS
        it rather than stopping at it, so a reservation taken above the live range costs the sequential namespace
        nothing at all."""
        if name not in self._toks:
            t = self._next_tok
            while self._in_block(t):
                t += 1
            self._toks[name] = t
            self._next_tok = t + 1
        return self._toks[name]

    def _in_block(self, tok_id):
        return any((lo <= int(tok_id) < hi for lo, hi in (_block_span(b, s) for b, s in self._blocks.values())))

    def reserve(self, block, base, size):
        """RESERVE `size` CONTIGUOUS READOUT TOKEN IDS AT A DECLARED `base`, under the name `block`.

        A reservation is a DECLARATION, not an allocation: no token is issued, no name is bound and lm_head is not
        touched. What it does is carve `[base, base + size)` out of the sequential cursor's reach (see `tok`) and
        open a second, independently addressed namespace over it (`tok_in`). That is the whole mechanism V51-6
        arm A names — reaching into `_next_tok` from outside would be the re-deriving-a-reader-in-a-script failure,
        and a declared number of reserving `tok()` calls would consume ids the sequential derivations still own.

        Idempotent at the SAME coordinates (a re-declaration is the same declaration); a second `block` name at
        different coordinates is a refusal, because one name naming two spans is the defect the block exists to
        prevent. Returns `(base, size)`."""
        lo, hi = _block_span(base, size)
        if int(size) < 1:
            raise BlockRefusal(f'a reserved block holds at least one token id -- {block!r} asked for {int(size)}')
        if block in self._blocks:
            if self._blocks[block] == (lo, int(size)):
                return self._blocks[block]
            raise BlockRefusal(f'block {block!r} is already reserved at {self._blocks[block]!r} and cannot also be {(lo, int(size))!r} -- one name naming two spans is exactly what a declared block prevents')
        if lo < int(self._next_tok):
            raise BlockRefusal(f'block {block!r} would start at {lo}, at or below the live cursor {int(self._next_tok)} -- those ids are already issuable by `tok` and a reservation cannot reclaim what the sequential namespace may have handed out')
        if hi > int(self.model.config.vocab_size):
            raise BlockRefusal(f"block {block!r} spans [{lo}, {hi}) but this world's vocabulary holds {int(self.model.config.vocab_size)} rows -- a readout row outside the head is not a row")
        for other, (obase, osize) in sorted(self._blocks.items()):
            olo, ohi = _block_span(obase, osize)
            if lo < ohi and olo < hi:
                raise BlockRefusal(f'block {block!r} at [{lo}, {hi}) overlaps {other!r} at [{olo}, {ohi}) -- two namespaces sharing a token id are one namespace with two names for some of its rows')
        self._blocks[block] = (lo, int(size))
        return self._blocks[block]

    def tok_in(self, block, name):
        """A readout token id for `name` INSIDE the reserved `block`, allocated `base, base + 1, ...` in request
        order within the block alone.

        The block's cursor is DERIVED rather than carried: it is `base` plus however many names already hold ids in
        the block's span. So a world whose `_toks` map is restored from a checkpoint (`reasoner/reopen`'s step 3)
        resumes the block at the right place without a fourth register to save, restore and disagree with."""
        if block not in self._blocks:
            raise BlockRefusal(f'block {block!r} is not reserved in this world -- {sorted(self._blocks)!r} are; a namespace allocates inside a DECLARED block or it is not a namespace')
        lo, hi = _block_span(*self._blocks[block])
        if name in self._toks:
            held = int(self._toks[name])
            if lo <= held < hi:
                return held
            raise BlockRefusal(f"{name!r} already holds token {held}, outside block {block!r}'s span [{lo}, {hi}) -- a name has one token id and moving it would break every row derived from the old one")
        used = sum((1 for t in self._toks.values() if lo <= int(t) < hi))
        if lo + used >= hi:
            raise BlockRefusal(f'block {block!r} is full: {used} of {hi - lo} ids issued from [{lo}, {hi}) -- widening the block would move a base that other derivations read, so a full namespace refuses rather than spills')
        self._toks[name] = lo + used
        return self._toks[name]

    def blocks(self):
        """The DECLARED reservations as `((block, base, size), ...)`, ordered by base — the form a growth record
        and a manifest carry. A read: it allocates nothing."""
        return tuple(((str(b), int(base), int(size)) for b, (base, size) in sorted(self._blocks.items(), key=lambda kv: kv[1][0])))

    def neuron(self, layer):
        """The next free neuron slot in `layer`'s mlp. Per-layer, so each layer starts at 0 — and two rungs never
        overwrite each other's slots."""
        n = self._nfree[layer]
        self._nfree[layer] += 1
        return n

    def readout(self, name, vec):
        """Allocate a readout token for `name` and set lm_head[tok] = vec (the answer token reads `vec` from the stream).
        Returns the token id. Heads stack: each rung sets only its own rows."""
        t = self.tok(name)
        with torch.no_grad():
            self.model.lm_head.weight[t] = torch.as_tensor(vec, dtype=torch.float64)
        return t

    def add_bias(self, layer, vec):
        """Add `vec` into mlp[layer].c_proj.bias (a per-layer shared resource — accumulate, never replace, so a baseline
        lean composes additively with another rung's)."""
        with torch.no_grad():
            self.model.transformer.h[layer].mlp.c_proj.bias.data += torch.as_tensor(vec, dtype=torch.float64)

def inject_and_read(world, inject, target, foil, dev=None, recon=True):
    """One native pass. `inject` = {dir_name: scale} set on wte[dev] (include the BG background as {"bg": BG}); read the
    signed fan toward (target - foil) AND the full writes/internals (so the caller can read its own dirs off the writes).
    Returns (logit_diff, writes, internals, residual). residual -> 0 IS the certificate.

    `recon` IS AN OPT-IN SPARE AND ITS DEFAULT IS TODAY'S BEHAVIOUR, BYTE FOR BYTE:

        True                  run `recon_forward` and return its writes/internals — THE DEFAULT, unchanged
        False                 skip it; `writes` and `internals` come back as None
        (writes, internals)   use a recon the caller already paid for — napkin 24's one-recon-serves-every-read

    THE TEXTURE THIS SPARES, TYPED RATHER THAN PAPERED OVER. This function runs TWO native reads per call — one
    `from_weights_fan` for the logit difference and one `recon_forward` for the writes — and a caller that wants only the
    fan pays for both. The recon is not waste: it is here so a caller can read ITS OWN directions off the writes, which
    is what makes one instrument serve every rung. But a recall path that discards the writes spends two native passes
    per slot where one would do, and THE CONSEQUENCE IS THAT THE TWO COST REGISTERS RANK STATIONS DIFFERENTLY —
    `DRAFT_T3M_M11_COMPOSITE_CUE_S107.md` §3.3 measures a station cheaper in native passes and dearer in
    position-passes, on the same pair. So any claim about what a recall COSTS has to name which register it is in, and
    that is a fact about this function rather than about whoever quotes it.

    WHAT THE SPARE DOES NOT DO: it changes no default, moves no existing caller, and alters no banked read count. Every
    derivation whose arithmetic counts recons keeps counting exactly what it counted, because the arm that would change
    it has to be asked for by name."""
    dev = world.DEV if dev is None else dev
    vec = np.zeros(world.d)
    for name, scale in inject.items():
        vec = vec + scale * world.dir(name)
    with torch.no_grad():
        world.model.transformer.wte.weight[dev] = torch.as_tensor(vec, dtype=torch.float64)
    _con, ld, res = from_weights_fan(world.model, [dev], 0, target, foil)
    if recon is True:
        _l, _R, writes, internals = recon_forward(world.model, [dev])
    elif recon is False:
        writes, internals = (None, None)
    elif isinstance(recon, (tuple, list)) and len(recon) == 2:
        writes, internals = (recon[0], recon[1])
    else:
        raise ReadRefusal(f'`recon` is True (run it -- the default), False (skip it) or a supplied (writes, internals) pair; {recon!r} is none of those, and guessing which was meant is how a spared read becomes a wrong one', offered=repr(recon), offered_type=type(recon).__name__)
    return (float(ld), writes, internals, abs(res))

def two_pass_gate(world, base_inject, target, foil, gate_dir, supp_fn):
    """The e85 σ-ROBUST gate (the recurring lesson: an in-net `rule and g` conjunction won't flip because g inflates its
    own σ). Pass 1 reads the rule(s); `supp_fn(writes1) -> suppression` computes how much to suppress; pass 2 re-reads
    with `-suppression` injected on `gate_dir` (σ-INDEPENDENT). Returns (logit_diff, writes2, worst_resid). `supp_fn`
    closes over the caller's gate weight + the way it reads its rule indicator(s) from the writes — so one rule or several
    both go through this one proven gate."""
    _ld1, writes1, _i1, r1 = inject_and_read(world, base_inject, target, foil)
    supp = supp_fn(writes1)
    inj2 = dict(base_inject)
    inj2[gate_dir] = inj2.get(gate_dir, 0.0) - supp
    ld2, writes2, _i2, r2 = inject_and_read(world, inj2, target, foil)
    return (ld2, writes2, max(r1, r2))

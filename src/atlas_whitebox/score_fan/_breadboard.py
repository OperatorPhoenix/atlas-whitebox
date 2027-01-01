"""score_fan/_breadboard.py — the pattern_margin ground-truth plants (gate fixtures, not public reads).

The planted tiny GPT-2s the `--score-fan-check` gate re-builds and reads to certify `pattern_margin`, promoted
verbatim from the atom-swarm breadboard `swarm/pattern-margin/atom.py`. Two nets:

  - build_main  — a single-channel copy head at layer 1 whose (top,runner) score margin is CLOSED FORM; two
                  extra layer-0 constant query-writers (attn-bias +2·m, mlp-bias −1·m) split the query so the
                  MARGIN FAN is a nontrivial multi-component object with a known closed form g·[b_embed,b_ab,b_mlp].
  - build_null  — a rank-2 head with two keys TIED on the read axis m but OPPOSITE on a second axis n: at the
                  wall the query reads only m → margin 0 (undecided); a query perturbation δ·n flips the pattern
                  and sign(pattern_margin) predicts the winner; δ along an un-read axis (the blind control) or
                  δ with the discriminating content removed (the broken plant) never flips.

Nothing here is a reader; these are fixtures (cf. dynamics/_breadboard.py). The closed-form constants below are
the answer key the gate reads against (plant → read → residual-0)."""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
from ..construct.plant import inert_scaffold
from ..construct.attention import plant_copy_head
from ..construct.basis import orthonormal_1ortho
EPS = 1e-05
D = 8
NH = 1
BG = 8.0
MG = 2.0
B_EMB = {0: 5.0, 1: 4.0, 2: 0.0, 3: 3.0}
BETA_AB = 2.0
BETA_MLP = -1.0
IDS = [0, 1, 2, 3]
Q_POS = 3
B_TOTAL = {k: B_EMB[k] + BETA_AB + BETA_MLP for k in B_EMB}

def a_of(B, bg=BG, d=D, eps=EPS):
    """The closed-form LayerNorm projection onto a 1-orthogonal magnet direction m. For x = B·m + bg·bg_dir
    (m, bg_dir orthonormal AND sum-zero): mean(x)=0, so σ = sqrt((B²+bg²)/d + eps) and LN(x)·m = B/σ."""
    return B / np.sqrt((bg * bg + B * B) / d + eps)

def _set_lns_identity(model):
    with torch.no_grad():
        for nm, p in model.named_parameters():
            if nm.endswith(('ln_1.weight', 'ln_2.weight', 'ln_f.weight')):
                p.fill_(1.0)
            if nm.endswith(('ln_1.bias', 'ln_2.bias', 'ln_f.bias')):
                p.zero_()

def build_main():
    """The single-channel copy head at layer 1; layer-0 attn-bias (+2·m) + mlp-bias (−1·m) are two extra EXACT
    constant query-writers along m, so the margin fan is a nontrivial multi-component object. Returns (model, m,
    bg_dir). The closed-form margin at Q_POS is scale·MG²·a_of(B_TOTAL[q])·(a_of(B_TOTAL[top])−a_of(B_TOTAL[runner]))."""
    cfg = GPT2Config(vocab_size=16, n_positions=64, n_embd=D, n_layer=2, n_head=NH, n_inner=D, tie_word_embeddings=False, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    model = GPT2LMHeadModel(cfg).double().eval()
    dirs = np.asarray(orthonormal_1ortho(D, 2, seeds=[11, 12]), np.float64)
    m, bg_dir = (dirs[0], dirs[1])
    with torch.no_grad():
        model.transformer.wpe.weight.zero_()
        for pos, tok in enumerate(IDS):
            model.transformer.wte.weight[tok] = torch.tensor(B_EMB[pos] * m + BG * bg_dir)
    _set_lns_identity(model)
    inert_scaffold(model)
    with torch.no_grad():
        model.transformer.h[0].attn.c_proj.bias.copy_(torch.tensor(BETA_AB * m))
        model.transformer.h[0].mlp.c_proj.bias.copy_(torch.tensor(BETA_MLP * m))
    plant_copy_head(model, 1, 0, qcue=m, kcue=m, payload=bg_dir, out_dir=bg_dir, magnet_gain=MG, vscale=1.0)
    return (model, m, bg_dir)

def build_null(delta, along='n', eta=2.0):
    """Rank-2 head at layer 0. keys: key0 = p·m + eta·n + bg, key1 = p·m − eta·n + bg (tied on m, opposite on n).
    query = p_q·m + delta·(n or bg_dir) + bg, with p > p_q so the contested pair dominates the self-key.
    `along="n"` = the discriminating axis (flips); "bg" = a matched control axis the head does NOT read (never
    flips); eta=0 = a broken plant (the two keys are identical → no discriminating content → never flips).
    Returns (model, m, n, bg_dir); ids = [key0, key1, query], the query at position 2, the contested pair (0,1)."""
    p, p_q = (5.0, 1.0)
    cfg = GPT2Config(vocab_size=16, n_positions=64, n_embd=D, n_layer=1, n_head=NH, n_inner=D, tie_word_embeddings=False, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    model = GPT2LMHeadModel(cfg).double().eval()
    dirs = np.asarray(orthonormal_1ortho(D, 3, seeds=[21, 22, 23]), np.float64)
    m, n, bg_dir = (dirs[0], dirs[1], dirs[2])
    pert = n if along == 'n' else bg_dir
    with torch.no_grad():
        model.transformer.wpe.weight.zero_()
        model.transformer.wte.weight[0] = torch.tensor(p * m + eta * n + BG * bg_dir)
        model.transformer.wte.weight[1] = torch.tensor(p * m - eta * n + BG * bg_dir)
        model.transformer.wte.weight[2] = torch.tensor(p_q * m + delta * pert + BG * bg_dir)
    _set_lns_identity(model)
    inert_scaffold(model)
    with torch.no_grad():
        ca = model.transformer.h[0].attn.c_attn.weight
        ca[:, 0] = torch.tensor(MG * m)
        ca[:, 1] = torch.tensor(MG * n)
        ca[:, D + 0] = torch.tensor(MG * m)
        ca[:, D + 1] = torch.tensor(MG * n)
    return (model, m, n, bg_dir)

def build_rope_net(rotary_pct=1.0, seed=1):
    """A tiny GENERIC untied GPT-NeoX (rotary) net for the RoPE Q-side sub-check — the `rope_qside` atom lift
    (`swarm/rope-qside/`). No plant needed: the A31 identity closes on generic weights, and FULL rotary
    (rotary_pct=1.0) makes the per-position rotation maximally load-bearing (a clean control). Returns the model;
    the natural read sequence is [3, 7, 2, 5, 1, 6]."""
    GPTNeoXForCausalLM = _wb_from_optional_one('transformers', 'GPTNeoXForCausalLM', extra='hf')
    GPTNeoXConfig = _wb_from_optional_one('transformers', 'GPTNeoXConfig', extra='hf')
    cfg = GPTNeoXConfig(vocab_size=16, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, rotary_pct=rotary_pct, max_position_embeddings=64, tie_word_embeddings=False, hidden_act='gelu', hidden_dropout=0.0, attention_dropout=0.0)
    torch.manual_seed(seed)
    return GPTNeoXForCausalLM(cfg).double().eval()

def build_llama_net(num_heads=4, num_kv_heads=2, d=8, inter=16, n_layer=2, seed=1):
    """A tiny GENERIC llama net (RoPE + GQA + RMSNorm + SwiGLU) for the llama Q-side sub-check — closes the
    `query_score_account` accessor's stated 'llama deferred'. No plant needed: the A31 identity closes on generic
    weights, and setting `num_kv_heads < num_heads` makes all THREE llama wrinkles maximally load-bearing at once —
    FULL rotary (RoPE is per-position), the GQA Q-head→KV-group mapping (query head h reads kv group h·num_kv//num_head
    = h // rep, rep = num_heads//num_kv_heads), and the RMSNorm fold (γ/rms, NO mean-subtraction, NO β). head_dim =
    d // num_heads (kept even so rotary is well-formed). Returns the model; the natural read sequence is [3,7,2,5,1,6].
    Deterministic (torch.manual_seed)."""
    LlamaConfig = _wb_from_optional_one('transformers', 'LlamaConfig', extra='hf')
    LlamaForCausalLM = _wb_from_optional_one('transformers', 'LlamaForCausalLM', extra='hf')
    cfg = LlamaConfig(hidden_size=d, intermediate_size=inter, num_hidden_layers=n_layer, num_attention_heads=num_heads, num_key_value_heads=num_kv_heads, vocab_size=16, max_position_embeddings=64, rms_norm_eps=1e-06, tie_word_embeddings=False, hidden_act='silu', attention_bias=False)
    torch.manual_seed(seed)
    return LlamaForCausalLM(cfg).double().eval()

def brute_deciding_set(contribs, margin):
    """Independent min-cardinality closing-set + degeneracy by full 2^n enumeration (the corner-gate's own tie —
    the answer key for deciding_set on the margin fan)."""
    from itertools import combinations
    c = np.asarray(contribs, float)
    n = len(c)
    for k in range(1, n + 1):
        closers = [set(s) for s in combinations(range(n), k) if c[list(s)].sum() >= margin - 1e-15]
        if closers:
            return (k, len(closers), closers)
    return (None, 0, [])
ET_MG_Q, ET_MM, ET_R, ET_C_S = (1.0, 7.0, 4.0, 3.0)
ET_MGM, ET_MGR = (6.0, 1.0)
ET_CNORM = 25.0
ET_K0_TOK, ET_K1_TOK, ET_QT = (1, 2, 3)
ET_K0_POS, ET_K1_POS = (0, 1)
ET_IDS0 = [ET_K0_TOK, ET_K1_TOK, ET_QT]
ET_T0 = len(ET_IDS0) - 1
ET_N_STEPS = 9
ET_BASE, ET_RAMP = (-6.3, 1.0)
ET_BASE_FLAT = -2.0

def _et_scale():
    return 1.0 / np.sqrt(D // NH)

def et_sigma_key():
    return np.sqrt((BG * BG + ET_MM * ET_MM + ET_R * ET_R) / D + EPS)

def et_sigma_query():
    """CONSTANT across the roll (the balancer u pins the norm): norm² = bg² + mg_q² + CNORM (independent of t)."""
    return np.sqrt((BG * BG + ET_MG_Q * ET_MG_Q + ET_CNORM) / D + EPS)

def et_affine_A():
    """The closed-form slope: pattern_margin(t) = A·(base + ramp·t), A = scale·mg_r²·(2R/σ_K)/σ_q."""
    return _et_scale() * ET_MGR * ET_MGR * (2.0 * ET_R / et_sigma_key()) / et_sigma_query()

def et_closed_form_margin(step):
    return et_affine_A() * (ET_BASE + ET_RAMP * (ET_T0 + step))

def et_predicted_escape_step():
    """The arithmetic first-crossing step: smallest s where base+ramp·(t0+s) flips sign vs s=0."""
    v0 = ET_BASE + ET_RAMP * ET_T0
    for s in range(1, ET_N_STEPS):
        if np.sign(ET_BASE + ET_RAMP * (ET_T0 + s)) != np.sign(v0):
            return s
    return None

def build_escape(ramp, base, disc='r'):
    """The 1-layer/1-head escape-time net. disc='r' (MAIN/FLAT): keys carry ±R on r, the query's r-content is the
    wpe RAMP → the margin drifts and crosses 0 (ramp=0 → the FLAT null). disc='s' (BLIND): keys carry ±R on s, the
    query's s-content is constant → the head does NOT read the ramped axis → the margin is constant. In both, wpe
    lays the r-ramp + the balancer u so sigma_q is EXACTLY constant. Returns (model, dirs)."""
    cfg = GPT2Config(vocab_size=8, n_positions=64, n_embd=D, n_layer=1, n_head=NH, n_inner=D, tie_word_embeddings=False, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    model = GPT2LMHeadModel(cfg).double().eval()
    m, r, s, u, bg_dir = np.asarray(orthonormal_1ortho(D, 5, seeds=[1, 2, 3, 4, 5]), np.float64)
    disc_axis = r if disc == 'r' else s
    _set_lns_identity(model)
    inert_scaffold(model)
    with torch.no_grad():
        wte = model.transformer.wte.weight
        wte.zero_()
        wte[ET_K0_TOK] = torch.tensor(BG * bg_dir + ET_MM * m + ET_R * disc_axis)
        wte[ET_K1_TOK] = torch.tensor(BG * bg_dir + ET_MM * m - ET_R * disc_axis)
        wte[ET_QT] = torch.tensor(BG * bg_dir + ET_MG_Q * m + (ET_C_S * s if disc == 's' else 0.0 * s))
        wpe = model.transformer.wpe.weight
        wpe.zero_()
        for p in range(2, ET_T0 + ET_N_STEPS + 1):
            rr = base + ramp * p
            comp = np.sqrt(max(0.0, ET_CNORM - rr * rr))
            wpe[p] = torch.tensor(rr * r + comp * u)
        ca = model.transformer.h[0].attn.c_attn.weight
        ca[:, 0] = torch.tensor(ET_MGM * m)
        ca[:, 1] = torch.tensor(ET_MGR * disc_axis)
        ca[:, D + 0] = torch.tensor(ET_MGM * m)
        ca[:, D + 1] = torch.tensor(ET_MGR * disc_axis)
        model.lm_head.weight.zero_()
        model.lm_head.weight[ET_QT] = torch.tensor(100.0 * bg_dir)
    return (model, (m, r, s, u, bg_dir))

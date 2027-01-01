"""prior/_breadboard.py — the β-floor ground-truth plant (gate fixture, not a public read).

The planted tiny untied GPT-2 the `--prior-check` gate re-builds to certify `beta_floor`, promoted from the
atom-swarm breadboard `swarm/beta-floor/`. β (ln_f.bias) and U (lm_head) are planted so U@β = log(prior) for a
CHOSEN prior p, and one token's embedding is constant (x−μ=0) so its residual reads the floor directly. Nothing
here is a reader; this is a fixture (cf. dynamics/_breadboard.py)."""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
from ..construct.plant import inert_scaffold
PR_V, PR_D = (12, 24)

def build_atom(prior, beta_dir=None, rng=None, const_token=0):
    """inert_scaffold on a tiny untied GPT-2; plant β (ln_f.bias) and U (lm_head) so U@β = log(prior). Every token
    v's readout row = (t[v]/‖β‖²)·β + r_v with r_v ⊥ β, so row·β = t[v] EXACTLY. wpe=0 and wte[const_token]=𝟙 so
    that token's residual is constant (x−μ=0) — it reads the floor directly. Returns (model, t=log prior)."""
    rng = rng or np.random.default_rng(0)
    t = np.log(np.asarray(prior, np.float64))
    cfg = GPT2Config(vocab_size=PR_V, n_positions=32, n_embd=PR_D, n_layer=1, n_head=1, tie_word_embeddings=False, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    model = GPT2LMHeadModel(cfg).double().eval()
    inert_scaffold(model)
    b = np.asarray(beta_dir if beta_dir is not None else rng.standard_normal(PR_D), np.float64)
    b2 = float(b @ b)
    U = np.zeros((PR_V, PR_D), np.float64)
    for v in range(PR_V):
        g = rng.standard_normal(PR_D)
        r = g - float(g @ b) / b2 * b
        U[v] = t[v] / b2 * b + r
    wte = 0.3 * rng.standard_normal((PR_V, PR_D))
    wte[const_token] = np.ones(PR_D)
    with torch.no_grad():
        model.transformer.wpe.weight.zero_()
        model.transformer.wte.weight.copy_(torch.tensor(wte))
        model.lm_head.weight.copy_(torch.tensor(U))
        model.transformer.ln_f.weight.fill_(1.0)
        model.transformer.ln_f.bias.copy_(torch.tensor(b))
    return (model, t)

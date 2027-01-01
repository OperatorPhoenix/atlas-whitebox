"""prior/ — the β-prior stationary floor drawer (atom-swarm lift).

The stationary-prior reader the flat readers.py never assembled, promoted from the atom-swarm run
(`ATLAS-SCRATCHPAD/canon-parallels/swarm/`, agent-built + machine-zero-gated + adversarially re-verified). NATIVE
reads (recompute from the weights; no hook — docs/ATLAS_TOOLS.md):

  - beta_floor            — the context-free STATIONARY logit floor U@β [V] the choice surface sits on.
  - beta_floor_prior      — softmax(U@β) [V], the whole-vocab stationary PRIOR distribution.
  - floor_identity_residual — the structural LN identity |recon − (γ-centered term) − floor| (closes on any net).

Gate: `--prior-check` (`check_prior`) re-plants a net whose floor is known in closed form (U@β = log p) and reads
it exact (plant → read → residual-0), the same discipline as `--dynamics-check`.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from .beta_floor import beta_floor, beta_floor_prior, floor_identity_residual
__all__ = ['beta_floor', 'beta_floor_prior', 'floor_identity_residual', 'check_prior']

def check_prior():
    """The prior/ drawer establishment-tie — the β-prior floor reader, re-planted on a frozen tiny untied GPT-2 whose
    floor is KNOWN in closed form (the atom-swarm `beta-floor` breadboard as the answer key). Two headlines, each a
    plant→read→residual-0 (no download): (1) the FLOOR — recon==model, the structural LN identity closes over several
    id-sequences (recon − the γ-centered term == U@β), the planted closed form U@β == log p with softmax(U@β) == p,
    and the constant-residual token reads the floor directly; (2) the NULLS — β=0 gives an identically-zero floor
    (uniform prior) with the identity still holding, a readout row ⊥ β leaks exactly 0 into the floor, and a
    random-β net still closes the identity (structural) yet its floor carries NO stationary law (softmax ≠ p)."""
    import numpy as np
    torch = _wb_import_optional('torch', extra='torch')
    from ..backends.gpt2 import GPT2
    from .beta_floor import beta_floor, beta_floor_prior, floor_identity_residual
    from ._breadboard import build_atom, PR_V, PR_D
    be = GPT2
    print('=== prior gate: the β-prior stationary floor reader, planted + read exact (no download) ===\n')
    ok = True
    prior = np.array([0.4, 0.2, 0.12, 0.08, 0.05, 0.04, 0.03, 0.025, 0.02, 0.015, 0.012, 0.008], np.float64)
    if not (abs(prior.sum() - 1.0) < 1e-12 and len(prior) == PR_V):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/prior/__init__.py')
    model, t = build_atom(prior, rng=np.random.default_rng(7), const_token=0)
    ids = [3, 0, 5, 9, 2, 7]
    with torch.no_grad():
        sanity = float(np.abs(model(torch.tensor([ids])).logits[0].double().numpy() - np.asarray(be.recon(model, ids)[0], np.float64)).max())
    read = beta_floor(model, be)
    g_id = max((floor_identity_residual(model, s, be) for s in (ids, [1, 4, 8, 11], [0, 0, 6], [10, 2, 5, 1, 9, 3])))
    g_cf = max(float(np.abs(read - t).max()), float(np.abs(beta_floor_prior(model, be) - prior).max()))
    lg = np.asarray(be.recon(model, ids)[0], np.float64)
    g_const = float(np.abs(lg[ids.index(0)] - read).max())
    a1 = sanity < 1e-09 and g_id < 1e-09 and (g_cf < 1e-09) and (g_const < 1e-09)
    ok = ok and a1
    print(f"  (1) the floor: recon {sanity:.0e} ; LN identity {g_id:.0e} ; U@β==log p / softmax==p {g_cf:.0e} ; const-residual reads floor {g_const:.0e}   {('OK' if a1 else 'FAIL')}")
    m0, _ = build_atom(prior, rng=np.random.default_rng(1))
    with torch.no_grad():
        m0.transformer.ln_f.bias.zero_()
    ca_floor = float(np.abs(beta_floor(m0, be)).max())
    ca_unif = float(np.abs(beta_floor_prior(m0, be) - np.full(PR_V, 1.0 / PR_V)).max())
    ca_ident = floor_identity_residual(m0, [3, 1, 4, 0], be)
    b = np.asarray(be.final_norm(model)[1], np.float64)
    gg = np.random.default_rng(3).standard_normal(PR_D)
    leak = abs(float((gg - float(gg @ b) / float(b @ b) * b) @ b))
    mr, _ = build_atom(prior, rng=np.random.default_rng(99))
    with torch.no_grad():
        mr.transformer.ln_f.bias.copy_(torch.tensor(np.random.default_rng(123).standard_normal(PR_D)))
    cc_ident = floor_identity_residual(mr, [2, 6, 0, 8], be)
    cc_prior = float(np.abs(beta_floor_prior(mr, be) - prior).max())
    a2 = ca_floor < 1e-12 and ca_unif < 1e-12 and (ca_ident < 1e-09) and (leak < 1e-12) and (cc_ident < 1e-09) and (cc_prior > 0.1)
    ok = ok and a2
    print(f"  (2) the nulls: β=0 floor {ca_floor:.0e}/uniform {ca_unif:.0e} ; ⊥-readout leak {leak:.0e} ; random-β identity {cc_ident:.0e} closes but softmax≠p ({cc_prior:.2f}≫0)   {('OK' if a2 else 'FAIL')}")
    print(f"\n  -> prior gate: {('PASS' if ok else 'FAIL')}")
    return ok

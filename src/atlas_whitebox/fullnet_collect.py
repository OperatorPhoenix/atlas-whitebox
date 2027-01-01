"""fullnet_collect.py — automated full-net exact-read data collection (the tiered scheme).

Per RUN = (model, input_ids, [readouts]):
  - THE REGENERATION KEY — model fingerprint (sha256 of the weights) + engine commit + tokenizer id + input_ids.
    Everything below is deterministically regenerable from this; the per-input SUBSTRATE is NEVER persisted (it is a
    transient intermediate `recon_forward` re-derives from the weights to machine-zero, identically, every time).
  - THE FAN-SUBSTRATE SLAB (~1 MB/run) — the read-position component WRITES + the final-LN params (gamma, beta, sigma).
    From the slab the signed fan toward ANY readout (any target/foil, or the whole-vocab fan) is a pure matmul, NO
    forward pass. The slab math reproduces `readers.from_weights_fan` (re-exported by native_compiler) EXACTLY (the same `dla_dir_through_lnf`
    kernel) -- self-checked, residual -> 0 by construction.
  - THE EAGER PROJECTIONS (the knowledge) — the signed fan + coverage decomposition + dla-trajectory per readout, all
    computed FROM the slab (no extra forward). Heavier Axis-3 reads (composition, redundancy, mlp_sources, per-neuron,
    the full edge graph) are recompute-on-demand from the key, not persisted.

Storage scales (projections + a 1 MB slab per run), the substrate does not; and a 1 MB slab makes any output-side
question of any past run free. gpt2-small default. Native throughout (`docs/ATLAS_TOOLS.md`).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import hashlib
import json
import math
import os
import subprocess
import sys
import numpy as np
if __package__ in (None, ''):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = 'atlas_tools'
from .native_compiler import recon_forward, from_weights_fan, _readout, _name, npd, account
from .readers import decision_redundancy, _default_backend
from .backends import norm_sigma, fan_through_norm
from .atoms import exact_coverage_decompose, dla_trajectory, component_roles, carrier_concentration
ENG = os.path.dirname(os.path.abspath(__file__))
_FP_CACHE = {}

def engine_commit():
    try:
        return subprocess.check_output(['git', '-C', ENG, 'rev-parse', 'HEAD'], text=True).strip()[:12]
    except Exception:
        return 'unknown'

def model_fingerprint(model):
    """sha256 of the weights (the content hash that pins the checkpoint). Cached per model object."""
    if id(model) in _FP_CACHE:
        return _FP_CACHE[id(model)]
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd.keys()):
        h.update(k.encode())
        h.update(np.ascontiguousarray(sd[k].detach().cpu().numpy()).tobytes())
    fp = h.hexdigest()[:16]
    _FP_CACHE[id(model)] = fp
    return fp

def run_key(model, tok, ids):
    ids_list = [int(t) for t in (ids[0] if hasattr(ids, 'shape') else ids)]
    rk = hashlib.sha256((model_fingerprint(model) + '|' + ','.join(map(str, ids_list))).encode()).hexdigest()[:16]
    return {'run_id': rk, 'model_fingerprint': model_fingerprint(model), 'engine_commit': engine_commit(), 'tokenizer': tok.__class__.__name__, 'input_ids': ids_list}

def capture_slab(model, ids, read_pos, backend=None):
    """ONE forward -> the read-position component writes + the final-norm params. The persisted ~1 MB substrate.
    Backend-parametric + norm-aware: stores `center` (LayerNorm centers + has a final bias; RMSNorm neither)."""
    backend = backend or _default_backend()
    logits, resid_final, writes, _ = backend.recon(model, ids)
    gamma, beta, center, eps = backend.final_norm(model)
    sigma = norm_sigma(np.asarray(resid_final, np.float64)[read_pos], center, eps)
    keys = list(writes.keys())
    W = np.stack([np.asarray(writes[k][read_pos], dtype=np.float64) for k in keys])
    slab = {'keys': keys, 'W': W, 'gamma': np.asarray(gamma, np.float64), 'beta': np.asarray(beta, np.float64) if beta is not None else np.zeros(W.shape[1]), 'sigma': float(sigma), 'read_pos': int(read_pos), 'center': bool(center)}
    return (slab, np.asarray(logits[read_pos], np.float64))

def fan_from_slab(slab, d):
    """The signed fan toward direction `d` [d], from the slab alone (NO model). == from_weights_fan's kernel. Norm-aware:
    LayerNorm centers the write + adds a final-norm bias; RMSNorm does neither (slab["center"], default True for legacy slabs)."""
    center = slab.get('center', True)
    W = slab['W']
    Wc = (W - W.mean(1, keepdims=True) if center else W) * slab['gamma'] / slab['sigma']
    vals = Wc @ np.asarray(d, np.float64)
    con = {slab['keys'][i]: float(vals[i]) for i in range(len(slab['keys']))}
    if center:
        con['ln_f_bias'] = float(slab['beta'] @ np.asarray(d, np.float64))
    return con

def fan_toward(slab, U, target_id, foil_id=None):
    """The fan toward a (target − foil) logit (foil_id=None -> target vs vocab mean). U = the unembed [vocab, d]."""
    d = U[target_id] - U[foil_id] if foil_id is not None else U[target_id] - U.mean(0)
    return fan_from_slab(slab, d)

def whole_vocab_fan(slab, U):
    """THE WHOLE-VOCAB FAN (Axis-2 frontier, free from the slab): each component's contribution to EVERY token's
    raw logit. Returns (keys, M[n_components, vocab]); + the bias row (beta@U.T for LayerNorm, zeros for RMSNorm). No model."""
    center = slab.get('center', True)
    W = slab['W']
    Wc = (W - W.mean(1, keepdims=True) if center else W) * slab['gamma'] / slab['sigma']
    M = Wc @ U.T
    bias_row = slab['beta'] @ U.T if center else np.zeros(U.shape[0])
    return (slab['keys'], M, bias_row)

def component_vocab(slab, U, comp_name, topk=8):
    """A component's OUTPUT-VOCABULARY (from the slab, no forward): the tokens it writes TOWARD (+) and AWAY (−), via
    its scaled write dotted with the whole unembed. Reveals what a component 'means' in output terms (e.g. a region
    router pushes region-tokens). Returns (push[(token_id, val)], suppress[(token_id, val)])."""
    i = slab['keys'].index(_unname(comp_name))
    w = slab['W'][i]
    wc = w - w.mean() if slab.get('center', True) else w
    vals = wc * slab['gamma'] / slab['sigma'] @ U.T
    order = np.argsort(vals)
    return ([(int(t), float(vals[t])) for t in order[::-1][:topk]], [(int(t), float(vals[t])) for t in order[:topk]])

def token_fan(slab, U, token_id, topk=8):
    """Which components push a given TOKEN (the fan toward that token vs vocab mean, from the slab) — any token, free."""
    con = fan_toward(slab, U, token_id, None)
    return sorted(con.items(), key=lambda kv: -kv[1])[:topk]

def _layer_of(key):
    if key == 'embed':
        return -1
    if key == 'ln_f_bias':
        return 999
    return int(key[1]) if isinstance(key, tuple) else 999

def projections(slab, logits, U, readouts):
    """The per-readout eager projection set, all from the slab: the signed fan, the coverage decomposition, the
    dla-trajectory (commit layer). readouts = [(target_id, foil_id), ...]. residual -> 0 is the cert."""
    out = []
    for tid, fid in readouts:
        con = fan_toward(slab, U, tid, fid)
        logit_diff = float(logits[tid] - (logits[fid] if fid is not None else logits.mean()))
        residual = logit_diff - sum(con.values())
        cov = exact_coverage_decompose(con, logit_diff)
        conc = carrier_concentration({_name(k): v for k, v in con.items() if k != 'ln_f_bias'})
        bylayer = {}
        for k, v in con.items():
            bylayer[_layer_of(k)] = bylayer.get(_layer_of(k), 0.0) + v
        layer_contribs = [(lyr, bylayer[lyr]) for lyr in sorted(bylayer)]
        traj = dla_trajectory(layer_contribs, logit_diff)
        out.append({'target': int(tid), 'foil': int(fid) if fid is not None else None, 'logit_diff': logit_diff, 'fan_residual': residual, 'fan': {_name(k): round(v, 6) for k, v in con.items()}, 'concentration': conc, 'coverage': {'minimal_k': cov['minimal_k'], 'overproduction': round(cov['overproduction'], 4), 'n_writers': len(cov['writers']), 'n_suppressors': len(cov['suppressors']), 'minimal_set': [_name(k) for k, _ in cov['minimal_set']], 'residual': cov['residual']}, 'trajectory': {'commit_layer': traj['commit_layer'], 'cumulative': [(int(l), round(c, 4)) for l, c in traj['cumulative']]}})
    return out

def redundancy_demo():
    """The COUNT-vs-REDUNDANCY read on gpt2 behaviors (the demonstration/calibration): factual recall (Eiffel→Paris) and
    IOI. Shows that writer-COUNT (n_carriers) and REDUNDANCY (effective-carriers + removal depth) are DIFFERENT reads, at
    both the component and the neuron grain — the e82/e84 lesson, now a collector capability over any net/readout."""
    from .native_compiler import load_gpt2
    print('=== fullnet_collect --redundancy-demo: COUNT vs REDUNDANCY (carrier_concentration + causal_redundancy_depth) ===\n')
    model, tok = load_gpt2()
    cases = [('The Eiffel Tower is located in the city of', ' Paris', None), ('When Mary and John went to the store, John gave a drink to', ' Mary', ' John')]
    for prompt, tgt, foil in cases:
        ids = tok(prompt, return_tensors='pt').input_ids[0].tolist()
        rp = len(ids) - 1
        tid = tok(tgt, add_special_tokens=False).input_ids[0]
        fid = tok(foil, add_special_tokens=False).input_ids[0] if foil else None
        print(f"  '{prompt[:42]}...' -> {tgt.strip()}{(' vs ' + foil.strip() if foil else ' (vs vocab-mean)')}")
        for grain in ('component', 'neuron'):
            r = decision_redundancy(model, ids, rp, tid, fid, grain=grain)
            c = r['concentration']
            cz = r['causal']
            depth = cz['depth'] if cz else None
            rb = cz['rand_break'] if cz else None
            ntop = cz['n_significant'] if cz else 0
            print(f"      {grain:<10} count {c['n_carriers']:>5}  effective-carriers {c['pr']:>6.1f}  max-share {c['max_share']:.2f}  | removal depth {depth} (rand-break {rb}) over top {ntop}")
        print()
    print('  -> COUNT (n_carriers) and REDUNDANCY (effective-carriers / removal-depth) are DIFFERENT reads. The collector')
    print('     now emits carrier_concentration in EVERY projection (component grain, free per run) and decision_redundancy')
    print('     on demand (component or neuron grain, additive + causal). The e82/e84 one-offs are now a tool capability.')

def _to_json(o):
    """Recursively make an engine read JSON-serializable: np scalars -> python, arrays/tuples -> lists, tuple dict-keys
    -> the component name (_name)."""
    if isinstance(o, dict):
        return {_name(k) if isinstance(k, tuple) else str(k): _to_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_json(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    if isinstance(o, np.ndarray):
        return _to_json(o.tolist())
    return o

def structure_projection(model, tok, ids, prompt, read_pos, tid, fid):
    """The CIRCUIT structure for one readout (extra forwards): the account() bundle (per-component LN-shadow + attends +
    faithfulness, coverage, redundancy, composition edges, mlp_sources) + the role taxonomy (component_roles)."""
    acc = account(model, ids, read_pos, tid, fid)
    tstr = tok.decode([tid])
    fstr = tok.decode([fid]) if fid is not None else None
    roles = component_roles(model, tok, (prompt, tstr, fstr))
    keep = ('coverage', 'faith_fixed_match_err', 'redundancy', 'composition', 'mlp_sources', 'rows', 'deep_read')
    return {'account': {k: _to_json(acc[k]) for k in keep if k in acc}, 'account_residual': float(acc['residual']), 'roles': _to_json(roles['roles'])}

def collect_run(model, tok, prompt, readouts=None, read_pos=None, heavy=False, backend=None):
    """Collect ONE run: the key + the slab + the eager projections. readouts default = (argmax, vocab-mean) — decompose
    what the model actually predicts. ONE forward gives the slab + every Axis-2 projection (fan/coverage/trajectory, no
    re-forward). heavy=True adds the Axis-3 circuit STRUCTURE (account + roles) per readout. Backend-parametric (the slab
    + projections run on any arch); the heavy/structure tier is gpt2-oriented (component_roles)."""
    backend = backend or _default_backend()
    ids = tok(prompt, return_tensors='pt').input_ids[0].tolist()
    if read_pos is None:
        read_pos = len(ids) - 1
    slab, logits = capture_slab(model, ids, read_pos, backend=backend)
    U = backend.unembed(model)
    if readouts is None:
        readouts = [(int(np.argmax(logits)), None)]
    projs = projections(slab, logits, U, readouts)
    if heavy:
        for pr, (tid, fid) in zip(projs, readouts):
            pr['structure'] = structure_projection(model, tok, ids, prompt, read_pos, tid, fid)
    return {'key': run_key(model, tok, ids), 'prompt': prompt, 'read_pos': read_pos, 'slab': slab, 'projections': projs}

def save_run(record, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rid = record['key']['run_id']
    slab = record['slab']
    np.savez_compressed(os.path.join(out_dir, f'{rid}.slab.npz'), W=slab['W'], gamma=slab['gamma'], beta=slab['beta'], sigma=slab['sigma'], read_pos=slab['read_pos'], center=bool(slab.get('center', True)), keys=np.array([_name(k) for k in slab['keys']]))
    meta = {'key': record['key'], 'prompt': record['prompt'], 'read_pos': record['read_pos'], 'projections': record['projections'], 'slab_file': f'{rid}.slab.npz'}
    with open(os.path.join(out_dir, 'runs.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps(meta) + '\n')
    return rid

def load_slab(out_dir, run_id):
    z = np.load(os.path.join(out_dir, f'{run_id}.slab.npz'), allow_pickle=True)
    keys = [_unname(s) for s in z['keys']]
    return {'keys': keys, 'W': z['W'], 'gamma': z['gamma'], 'beta': z['beta'], 'sigma': float(z['sigma']), 'read_pos': int(z['read_pos']), 'center': bool(z['center']) if 'center' in z else True}

def _unname(s):
    s = str(s)
    if s.startswith('h') and '.' in s:
        a, b = s[1:].split('.')
        return ('h', int(a), int(b))
    if s.startswith('mlp'):
        return ('mlp', int(s[3:]))
    if s.startswith('ab'):
        return ('ab', int(s[2:]))
    return s

def load_run_meta(out_dir, run_id=None):
    metas = [json.loads(ln) for ln in open(os.path.join(out_dir, 'runs.jsonl'), encoding='utf-8')]
    return metas if run_id is None else next((m for m in metas if m['key']['run_id'] == run_id))

def query_fan(out_dir, run_id, U, target_id, foil_id=None):
    """Ask a NEW output-side question of a STORED run — the fan toward (target−foil) from the persisted slab, NO forward
    (the slab IS the fan-substrate). U = the unembed [vocab, d]."""
    return fan_toward(load_slab(out_dir, run_id), U, target_id, foil_id)

def regenerate(out_dir, run_id, model, backend=None):
    """Regenerate a run from its KEY and CONFIRM the live slab == the persisted slab to machine-zero — the design's
    premise that the substrate is deterministically regenerable (so it need never be stored). Returns (ids, read_pos, worst|Δ|)."""
    meta = load_run_meta(out_dir, run_id)
    ids = meta['key']['input_ids']
    rp = meta['read_pos']
    live, _ = capture_slab(model, ids, rp, backend=backend)
    stored = load_slab(out_dir, run_id)
    return (ids, rp, float(np.max(np.abs(live['W'] - stored['W']))))

def on_demand_account(out_dir, run_id, model, target_id, foil_id=None, backend=None):
    """An Axis-3 read NOT captured at collection — regenerated from the key on demand (the recompute-on-demand tier)."""
    meta = load_run_meta(out_dir, run_id)
    ids = meta['key']['input_ids']
    rp = meta['read_pos']
    return account(model, ids, rp, target_id, foil_id, backend=backend)

def vocab_demo():
    """The whole-vocab fan as a query: a component's output-vocabulary, and which components push a token — all from
    the ~1 MB slab, no forward. The Axis-2 completion (the entire output decomposed, any token queryable)."""
    from .native_compiler import load_gpt2
    import tempfile
    print('=== fullnet_collect --vocab-demo: the whole-vocab fan as a query (component output-vocabulary), from the slab ===\n')
    model, tok = load_gpt2()
    U = npd(model.lm_head.weight)
    d = tempfile.mkdtemp()
    rid = save_run(collect_run(model, tok, 'The Eiffel Tower is located in the city of'), d)
    slab = load_slab(d, rid)
    for comp in ['h9.8', 'mlp10', 'h8.11']:
        push, _supp = component_vocab(slab, U, comp, topk=8)
        toks = ', '.join((repr(tok.decode([t]).strip()) for t, _ in push))
        print(f'  {comp:<7} writes TOWARD: {toks}')
    print()
    for word in [' Paris', ' London', ' Rome']:
        tid = tok(word, add_special_tokens=False).input_ids[0]
        top = token_fan(slab, U, tid, topk=5)
        print(f"  '{word.strip()}' <- {[(_name(k), round(v, 2)) for k, v in top]}")
    keys, M, _ = whole_vocab_fan(slab, U)
    print(f'\n  -> the whole-vocab fan [{M.shape[0]} components × {M.shape[1]} tokens] is one matmul from the slab — ANY')
    print("     output-side question (any token's writers, any component's vocabulary) is free, no forward, no re-collection.")

def _fan_of_forward(resid_final, writes, gamma, beta, center, eps, read_pos, d):
    """The signed fan from an already-computed (possibly removal-perturbed) forward — same kernel as from_weights_fan,
    norm-aware (LayerNorm centers + adds beta; RMSNorm neither)."""
    sigma = norm_sigma(np.asarray(resid_final, np.float64)[read_pos], center, eps)
    con = {k: fan_through_norm(np.asarray(w, np.float64)[read_pos], gamma, sigma, d, center) for k, w in writes.items()}
    if beta is not None:
        con['ln_f_bias'] = float(np.asarray(beta, np.float64) @ d)
    return con

def causal_edge_graph(out_dir, run_id, model, target_id, foil_id=None, components=None, topj=6, backend=None):
    """THE AXIS-3 CAUSAL EDGE GRAPH (regenerated from the key, on demand — the circuit graph), BACKEND-AGNOSTIC. For each
    upstream component: the EXACT from-weights removal (backend.recon(remove=), a deterministic re-forward — direct AND
    downstream effects gone, NO hook) and the resulting change in (a) the behavior logit, (b) EVERY other component's
    contribution = the PROPAGATED edge c→j (removing an early component changes later components' contributions through
    the residual stream). components default = the behavior's significant writers + suppressors."""
    backend = backend or _default_backend()
    meta = load_run_meta(out_dir, run_id)
    ids = meta['key']['input_ids']
    rp = meta['read_pos']
    gamma, beta, center, eps = backend.final_norm(model)
    U = backend.unembed(model)
    d = U[target_id] - U[foil_id] if foil_id is not None else U[target_id] - U.mean(0)
    bl, br, bw, _ = backend.recon(model, ids)
    bl = np.asarray(bl, np.float64)
    base = _fan_of_forward(br, bw, gamma, beta, center, eps, rp, d)
    base_ld = float(bl[rp][target_id] - (bl[rp][foil_id] if foil_id is not None else bl[rp].mean()))
    if components is None:
        cov = exact_coverage_decompose(base, base_ld)
        components = [k for k, _ in cov['writers'][:12] + cov['suppressors'][:4] if isinstance(k, tuple)]
    edges = []
    for c in components:
        rl, rr, rw, _ = backend.recon(model, ids, remove={c})
        rl = np.asarray(rl, np.float64)
        rem = _fan_of_forward(rr, rw, gamma, beta, center, eps, rp, d)
        rem_ld = float(rl[rp][target_id] - (rl[rp][foil_id] if foil_id is not None else rl[rp].mean()))
        deltas = sorted(((j, base.get(j, 0) - rem.get(j, 0)) for j in base if j != c and isinstance(j, tuple)), key=lambda kv: -abs(kv[1]))
        edges.append({'component': _name(c), 'effect_on_behavior': round(base_ld - rem_ld, 3), 'downstream': [(_name(j), round(dl, 3)) for j, dl in deltas[:topj] if abs(dl) > 0.05]})
    return {'behavior_logit': round(base_ld, 3), 'edges': edges}

def edge_demo():
    """The causal edge graph on the Eiffel run (regenerated from the key): each significant component's removal effect
    on the behavior + its propagated edges to downstream components."""
    from .native_compiler import load_gpt2
    import tempfile
    print('=== fullnet_collect --edge-demo: the Axis-3 causal edge graph (regenerated from the key, on demand) ===\n')
    model, tok = load_gpt2()
    d = tempfile.mkdtemp()
    rid = save_run(collect_run(model, tok, 'The Eiffel Tower is located in the city of'), d)
    paris = tok(' Paris', add_special_tokens=False).input_ids[0]
    g = causal_edge_graph(d, rid, model, paris, None)
    print(f"  behavior (Paris vs vocab-mean) logit {g['behavior_logit']}; per significant component: removal effect + propagated edges\n")
    print(f"  {'component':<9}{'Δbehavior':>11}   propagated edges  c -> downstream (Δ that component's contribution)")
    for e in g['edges']:
        ds = ', '.join((f'{n}{v:+.2f}' for n, v in e['downstream'][:5]))
        print(f"  {e['component']:<9}{e['effect_on_behavior']:>+11.2f}   {ds}")
    print("\n  -> the circuit GRAPH (not just the fan): removing an early component PROPAGATES — e.g. an early MLP's removal")
    print("     changes the late factual stack's contributions. Exact from-weights removal (no hook), regenerated from the key.")

def query_demo():
    """The full round-trip: collect a run (slab only) -> ask a NEW readout offline from the slab -> regenerate from the
    key and confirm machine-zero -> run an Axis-3 read on demand. Shows the substrate need never be persisted."""
    from .native_compiler import load_gpt2
    import tempfile
    print('=== fullnet_collect --query-demo: collect -> offline new-readout -> regenerate-confirm -> on-demand deep read ===\n')
    model, tok = load_gpt2()
    U = npd(model.lm_head.weight)
    prompt = 'The Eiffel Tower is located in the city of'
    d = tempfile.mkdtemp()
    rid = save_run(collect_run(model, tok, prompt), d)
    paris = tok(' Paris', add_special_tokens=False).input_ids[0]
    london = tok(' London', add_special_tokens=False).input_ids[0]
    con = query_fan(d, rid, U, paris, london)
    top = sorted(((k, v) for k, v in con.items()), key=lambda kv: -kv[1])[:4]
    print(f'  (1) OFFLINE NEW READOUT (Paris−London) from the stored slab, no forward: top writers {[(_name(k), round(v, 2)) for k, v in top]}')
    ids, rp, worst = regenerate(d, rid, model)
    print(f'  (2) REGENERATE from the key: live slab == stored slab, worst |Δ| {worst:.0e} (the substrate is deterministically regenerable)')
    acc = on_demand_account(d, rid, model, paris, london)
    print(f"  (3) ON-DEMAND Axis-3 read (account, NOT collected): residual {acc['residual']:.0e}, {acc['redundancy']['n_writers']} writers, minimal {acc['coverage']['minimal_k']}, composition {('fallback' if acc['composition'].get('fallback') else len(acc['composition']['heads']))}")
    print('\n  -> the collected run answers ANY output-side question offline (slab), and ANY deeper read on demand')
    print('     (regenerated from the key) — the substrate was never persisted, yet nothing is lost.')

def aggregate_corpus(out_dir, eps=0.1):
    """The cross-run read over the STORED fans (the point of collecting a corpus): per component, its contribution
    distribution ACROSS runs — the engine's aggregate CONTRACT (NO mean as the verdict; report the FRACTIONS +
    [min, median, max]; a sign-flipping component reads CONDITIONAL, not averaged to zero). Computed from the persisted
    projections — no model, no re-running. Returns the components sorted by (present_frac × sign_consistency × |median|)."""
    metas = load_run_meta(out_dir)
    bykey = {}
    for m in metas:
        for k, v in m['projections'][0]['fan'].items():
            bykey.setdefault(k, []).append(float(v))
    n = len(metas)
    rows = []
    for k, vals in bykey.items():
        present = [v for v in vals if abs(v) > eps]
        if not present:
            continue
        pos = sum((1 for v in present if v > 0))
        sign_cons = max(pos, len(present) - pos) / len(present)
        srt = sorted(vals)
        med = srt[len(srt) // 2]
        rows.append({'component': k, 'present_frac': round(len(present) / n, 3), 'sign_consistency': round(sign_cons, 3), 'min': round(min(vals), 2), 'median': round(med, 2), 'max': round(max(vals), 2)})
    rows.sort(key=lambda r: -(r['present_frac'] * r['sign_consistency'] * abs(r['median'])))
    return {'n_runs': n, 'components': rows}

def aggregate_demo(out_dir):
    agg = aggregate_corpus(out_dir)
    print(f"=== fullnet_collect --aggregate: cross-run structure over {agg['n_runs']} STORED runs (no re-running) ===\n")
    print(f"  {'component':<10}{'present':>9}{'sign_cons':>11}{'[min':>8}{'median':>9}{'max]':>8}   reading")
    for r in agg['components'][:14]:
        rec = 'RECURRING (consistent)' if r['present_frac'] >= 0.8 and r['sign_consistency'] >= 0.8 else 'CONDITIONAL (sign-flips)' if r['sign_consistency'] < 0.7 else 'occasional'
        print(f"  {r['component']:<10}{r['present_frac']:>9.2f}{r['sign_consistency']:>11.2f}{r['min']:>8.2f}{r['median']:>9.2f}{r['max']:>8.2f}   {rec}")
    print('\n  -> the corpus-recurring circuit = high present_frac + high sign_consistency; a sign-flipping component is named')
    print('     CONDITIONAL (not averaged to ~0). The aggregate reads the STORED fans — the payoff of collecting every run.')
IOI26 = {(9, 6), (9, 9), (10, 0), (9, 0), (9, 7), (10, 1), (10, 2), (10, 6), (10, 10), (11, 2), (11, 9), (11, 10), (10, 7), (8, 6), (8, 10), (7, 9), (7, 3), (5, 5), (6, 9), (5, 8), (5, 9), (3, 0), (2, 2), (4, 11), (0, 1), (0, 10)}
GEO_FAMILY = [('The Eiffel Tower is located in the city of', ' Paris'), ('The Colosseum is located in the city of', ' Rome'), ('Big Ben is located in the city of', ' London'), ('The Brandenburg Gate is located in the city of', ' Berlin'), ('The Kremlin is located in the city of', ' Moscow')]

def _top_head_writers(con, k=8):
    heads = [(kk, vv) for kk, vv in con.items() if vv > 0 and isinstance(kk, tuple) and (kk[0] == 'h')]
    return [(i, h) for (_, i, h), _ in sorted(heads, key=lambda kv: -kv[1])[:k]]

def calibrate():
    """RUNG 2 — grade the collector's BLIND recovery against HELD independent keys (it is never fed the key): the published
    IOI-26 circuit (Wang 2022) and the geography region-router h9.8 (the causal-account finding). The fan closes (the read
    is exact) AND the blind top writers hit the held circuit = the instrument is true, ready to deploy where no key exists."""
    from .native_compiler import load_gpt2
    print('=== fullnet_collect --calibrate (RUNG 2): blind recovery of HELD independent keys (instrument NOT fed the key) ===\n')
    model, tok = load_gpt2()
    U = npd(model.lm_head.weight)
    passed = total = 0
    worst = 0.0
    print('  [1] IOI — key = the published IOI-26 (26 heads, Wang 2022). Behavior IO−S, blind; grade top-8 head writers ∩ IOI-26.')
    ids = tok('When Mary and John went to the store, John gave a drink to', return_tensors='pt').input_ids[0].tolist()
    io = tok(' Mary', add_special_tokens=False).input_ids[0]
    s = tok(' John', add_special_tokens=False).input_ids[0]
    slab, logits = capture_slab(model, ids, len(ids) - 1)
    con = fan_toward(slab, U, io, s)
    ld = float(logits[io] - logits[s])
    res = abs(ld - sum(con.values()))
    worst = max(worst, res)
    hit = [(i, h) for i, h in _top_head_writers(con, 8) if (i, h) in IOI26]
    ok = res < 1e-06 and ld > 0 and (len(hit) >= 3)
    passed += ok
    total += 1
    print(f"      IO−S {ld:+.2f} (recovered {ld > 0}), residual {res:.0e}; top-8 head writers ∩ IOI-26 = {len(hit)}/8 {['h%d.%d' % t for t in hit]}  -> {('PASS' if ok else 'FAIL')}")
    print('\n  [2] GEOGRAPHY family — key = h9.8 the region-router (causal-account). Blind; grade h9.8 ∈ top writers across landmarks.')
    n98 = 0
    for p, city in GEO_FAMILY:
        ids = tok(p, return_tensors='pt').input_ids[0].tolist()
        cid = tok(city, add_special_tokens=False).input_ids[0]
        slab, logits = capture_slab(model, ids, len(ids) - 1)
        con = fan_toward(slab, U, cid, None)
        res = abs(float(logits[cid] - logits.mean()) - sum(con.values()))
        worst = max(worst, res)
        has98 = (9, 8) in _top_head_writers(con, 6)
        n98 += has98
        print(f'      {p[:34]:34} -> {city.strip():8} | h9.8 a top writer: {str(has98):5} residual {res:.0e}')
    ok = n98 >= 4 and worst < 1e-06
    passed += ok
    total += 1
    print(f"      h9.8 (region-router) recovered BLIND in {n98}/{len(GEO_FAMILY)} landmarks  -> {('PASS' if ok else 'FAIL')}")
    print(f'\n  -> CALIBRATION {passed}/{total} held keys recovered blind; worst fan residual {worst:.0e}. The collector, NOT fed the')
    print('     key, recovers the published circuits — RUNG 2 (the instrument is true), between --self-check (rung 1, the planted')
    print('     unit test) and the deploys (rung 3, discovery where no key is held). Calibration earns the trust a deploy spends.')
    return passed == total

def conservation_map(out_dir, frame='{w}', topn=12):
    """Read which components are CONSERVED (input-invariant machinery) vs VARIABLE (input-specific content) over the
    collected corpus, from the stored slabs (no re-running). Per component: write-invariance = ||mean_w||^2 / mean(||w||^2)
    (the conserved fraction of its output) + the mean write-norm (how loud it is). Returns components sorted by invariance."""
    metas = load_run_meta(out_dir)
    acc = {}
    keys = None
    for m in metas:
        slab = load_slab(out_dir, m['key']['run_id'])
        keys = keys or slab['keys']
        for i, k in enumerate(slab['keys']):
            acc.setdefault(k, []).append(slab['W'][i])
    rows = []
    for k, ws in acc.items():
        W = np.stack(ws)
        mean_w = W.mean(0)
        e_sq = float((W ** 2).sum(1).mean())
        inv = float((mean_w ** 2).sum()) / e_sq if e_sq > 1e-12 else 0.0
        rows.append({'component': _name(k), 'invariance': round(inv, 3), 'write_norm': round(float(np.sqrt(e_sq)), 2)})
    rows.sort(key=lambda r: -r['invariance'])
    return {'n_runs': len(metas), 'components': rows}

def dictionary_words(tok, every=40):
    """An UNCURATED dictionary: gpt2's own whole-word vocabulary (leading-space + lowercase-alpha, len>3), 19388 words,
    sampled SYSTEMATICALLY every Nth (a random sweep — we don't choose which words go in, the whole point). A few are
    merge fragments, but nothing is hand-picked. Returns the sampled word list."""
    G = chr(288)
    vocab = sorted((t[1:] for t in tok.get_vocab() if t.startswith(G) and t[1:].isalpha() and t[1:].islower() and (len(t) > 3)))
    return vocab[::every]

def conservation_over_time(out_dir, track=('h3.0', 'mlp10', 'h0.3', 'h11.0')):
    """Does the conserved set STABILIZE as the corpus grows ('what emerges over time')? Recompute write-invariance over
    the first n words for n = 20,40,...; report the size of the stable-conserved set (invariance>0.9) + a few tracked
    components. The 'essential sequences' = the set conserved from early and staying conserved. From the slabs, no model."""
    metas = load_run_meta(out_dir)
    slabs = [load_slab(out_dir, m['key']['run_id']) for m in metas]
    keys = slabs[0]['keys']
    sizes = [n for n in (20, 40, 80, 160, len(slabs)) if n <= len(slabs)]
    track_key = {t: _unname(t) for t in track}
    rows = {'_conserved_set': []}
    for t in track:
        rows[t] = []
    for n in sizes:
        cons_n = {}
        for i, k in enumerate(keys):
            W = np.stack([slabs[r]['W'][i] for r in range(n)])
            mw = W.mean(0)
            esq = float((W ** 2).sum(1).mean())
            cons_n[k] = float((mw ** 2).sum()) / esq if esq > 1e-12 else 0.0
        rows['_conserved_set'].append(sum((1 for v in cons_n.values() if v > 0.9)))
        for t in track:
            rows[t].append(round(cons_n.get(track_key[t], 0.0), 3))
    return (sizes, rows)

def neuron_conservation(out_dir, layer, model, topn=8, max_n=300):
    """The FINER grain (Phoenix: ATLAS demands granularity): inside one MLP, per-NEURON activation-invariance across the
    corpus = (mean act)^2 / mean(act^2). Regenerated from the keys (the slab holds only the MLP total write; capped at
    max_n re-forwards). A conserved neuron fires the same for every word (machinery); a variable one is word-gated
    (content) — decode its c_proj row to see WHAT content it writes."""
    metas = load_run_meta(out_dir)[:max_n]
    A = []
    for m in metas:
        _l, _r, _w, internals = recon_forward(model, m['key']['input_ids'])
        A.append(np.asarray(internals[layer]['act'][m['read_pos']]))
    A = np.stack(A)
    mean = A.mean(0)
    meansq = (A ** 2).mean(0)
    cons = np.where(meansq > 1e-12, mean ** 2 / meansq, 1.0)
    active = [j for j in range(len(cons)) if meansq[j] > 0.05]
    active.sort(key=lambda j: cons[j])
    cproj = npd(model.transformer.h[layer].mlp.c_proj.weight)
    U = npd(model.lm_head.weight)
    return (active, cons, cproj, U)

def conservation_stream(every=1, out_json=None, progress=2000):
    """The FULL dictionary, STREAMING — the conservation metric is an online statistic (running ΣW, Σ‖W‖² per component;
    Σact, Σact² per neuron), so one forward at a time, ~2 MB RAM, NO slabs persisted (persisting 19388 slabs would be
    ~18 GB; pointless for one aggregate). Reads the whole gpt2 word vocab (every Nth; every=1 = all 19388). Same three
    grains (component / over-time / per-neuron), no curation, no frame, single words."""
    from .native_compiler import load_gpt2
    model, tok = load_gpt2()
    d = model.config.n_embd
    L = model.config.n_layer
    n_inner = model.config.n_inner or 4 * d
    U = npd(model.lm_head.weight)
    words = dictionary_words(tok, every)
    print(f'=== STREAMING conservation over {len(words)} UNCURATED dictionary words (gpt2 vocab every {every}, no persist) ===')
    sw, ssq = ({}, {})
    nact, nact2 = ([np.zeros(n_inner) for _ in range(L)], [np.zeros(n_inner) for _ in range(L)])
    snaps = [n for n in (40, 160, 640, 2560, 10240, len(words)) if n <= len(words)]
    track = ('h3.0', 'mlp10', 'h0.3', 'h11.0', 'mlp2')
    ot = {t: [] for t in track}
    for n, w in enumerate(words, 1):
        ids = tok(w, return_tensors='pt').input_ids[0].tolist()
        rp = len(ids) - 1
        _l, _r, writes, internals = recon_forward(model, ids)
        for k, wr in writes.items():
            v = np.asarray(wr[rp], np.float64)
            if k not in sw:
                sw[k] = np.zeros(d)
                ssq[k] = 0.0
            sw[k] += v
            ssq[k] += float((v * v).sum())
        for i in range(L):
            a = np.asarray(internals[i]['act'][rp], np.float64)
            nact[i] += a
            nact2[i] += a * a
        if n in snaps:
            for t in track:
                k = _unname(t)
                cv = float((sw[k] / n) ** 2 @ np.ones(d)) / (ssq[k] / n) if ssq.get(k) else 0.0
                ot[t].append(round(cv, 3))
        if n % progress == 0:
            print(f'    {n}/{len(words)} ...')
    nrun = len(words)
    cons = {_name(k): float(sw[k] / nrun @ (sw[k] / nrun)) / (ssq[k] / nrun) for k in sw if ssq[k] > 1e-12}
    rows = sorted(cons.items(), key=lambda kv: kv[1])
    print(f'\n  CONSERVED set (>0.9): {sum((1 for v in cons.values() if v > 0.9))}/{len(cons)} components')
    heads = [v for k, v in cons.items() if k.startswith('h')]
    mlps = [v for k, v in cons.items() if k.startswith('mlp')]
    print(f'  heads median invariance {np.median(heads):.3f}; MLPs median {np.median(mlps):.3f}')
    print('  MOST VARIABLE (word-specific content):')
    for k, v in rows[:10]:
        wn = float(np.sqrt(ssq[_unname(k)] / nrun))
        print(f'    {k:<10} invariance {v:.3f}   write-norm {wn:.1f}')
    print('  MOST CONSERVED (input-invariant machinery):')
    for k, v in rows[::-1][:8]:
        print(f'    {k:<10} invariance {v:.3f}')
    print(f'\n  OVER TIME (n words): ' + ''.join((f'{n:>8}' for n in snaps)))
    for t in track:
        print(f'    {t:<12} ' + ''.join((f'{v:>8.3f}' for v in ot[t])))
    var_mlp = min((k for k in cons if k.startswith('mlp')), key=lambda k: cons[k])
    li = int(var_mlp[3:])
    a_mean = nact[li] / nrun
    a_msq = nact2[li] / nrun
    ncons = np.where(a_msq > 0.05, a_mean ** 2 / np.maximum(a_msq, 1e-12), 1.0)
    cproj = npd(model.transformer.h[li].mlp.c_proj.weight)
    act_idx = [j for j in range(len(ncons)) if a_msq[j] > 0.05]
    act_idx.sort(key=lambda j: ncons[j])
    print(f'\n  FINER GRAIN — per-neuron in the most-variable MLP ({var_mlp}): most VARIABLE neurons + what each writes:')
    for j in act_idx[:6]:
        tt = ', '.join((repr(tok.decode([int(t)]).strip()) for t in np.argsort(cproj[j] @ U.T)[::-1][:5]))
        print(f'    neuron {j:<5} conservation {ncons[j]:.3f}  -> {tt}')
    if out_json:
        with open(out_json, 'w') as f:
            json.dump({'n': nrun, 'conservation': cons, 'over_time': {'snaps': snaps, 'tracked': ot}}, f)
        print(f'\n  saved {out_json}')
    return cons

class InjectedConservation(tuple):
    """The `conservation_injected` return: unpacks as the historical 3-tuple (comp, ncons, act); `.evidence` carries
    the TYPED record (this is an INTERVENTION — a planted embedding row — not primary native-read evidence)."""

    def __new__(cls, comp, ncons, act, evidence):
        obj = super().__new__(cls, (comp, ncons, act))
        obj.evidence = evidence
        return obj

def conservation_injected(model, states, dev=50, layer=0):
    """The INJECT-STATE front-end — for nets that set wte[dev] to a STATE vector and read position 0 (the AFFECT-ATLAS
    planted/discovered tiny nets), rather than tokenizing words.

    EVIDENCE TYPE: **INTERVENTION (a plant), not a read.** It WRITES the live embedding row `wte[dev]` for every
    supplied state. The per-state statistics are then genuine from-weights reads *of the planted program* — but the
    program is not the one you were handed, so this is admissible only as a plant/construct (`construct/plant.py`'s
    class: put structure there, then read it), never as primary native-read evidence about the original model. The
    returned record says so (`.evidence`).

    RESTORE (2026-07-13): the original `wte[dev]` row is cloned before the first write and restored **bit-exactly in a
    `finally`**, with an assert. Until this fix the row was left overwritten by the LAST state — so every subsequent
    use of the same model object in the same process was silently reading a MUTATED program (and on a tied model, a
    mutated readout row too, since `lm_head.weight` shares storage with `wte.weight`). The restore covers both.

    `states` = a corpus of [d] state vectors. Streams the same conservation statistics (write-invariance per component;
    per-neuron activation-invariance for `layer`) via `recon_forward([dev])`.
    Returns InjectedConservation(comp, ncons, act) — unpacks as the historical 3-tuple; `.evidence` is the typed record.
    A component with zero write energy, or a dead neuron, gets a typed VOID (None), never an epsilon-regularised 1.0."""
    _t = _wb_import_optional('torch', extra='torch')
    d = model.config.n_embd
    n_inner = model.config.n_inner or 4 * d
    sw, ssq = ({}, {})
    sa = np.zeros(n_inner)
    sa2 = np.zeros(n_inner)
    wte = model.transformer.wte.weight
    tied = model.lm_head.weight.data_ptr() == wte.data_ptr()
    orig = wte[dev].detach().clone()
    try:
        for st in states:
            with _t.no_grad():
                wte[dev] = _t.tensor(np.asarray(st, np.float64), dtype=wte.dtype)
            _l, _r, writes, internals = recon_forward(model, [dev])
            for k, wr in writes.items():
                v = np.asarray(wr[0], np.float64)
                if k not in sw:
                    sw[k] = np.zeros(d)
                    ssq[k] = 0.0
                sw[k] += v
                ssq[k] += float((v * v).sum())
            a = np.asarray(internals[layer]['act'][0], np.float64)
            sa += a
            sa2 += a * a
    finally:
        with _t.no_grad():
            wte[dev] = orig
        if not _t.equal(wte[dev].detach(), orig):
            raise RuntimeError(f'conservation_injected FAILED to restore wte[{dev}] — the process now holds a mutated program. Reload the model; do not trust any read taken after this call.')
    n = len(states)
    comp = {_name(k): float(sw[k] / n @ (sw[k] / n)) / (ssq[k] / n) if ssq[k] > 0.0 else None for k in sw}
    act = sa2 / n
    mean = sa / n
    ncons = np.array([float(mean[j] ** 2 / act[j]) if act[j] > 0.0 else np.nan for j in range(n_inner)])
    evidence = {'type': 'INTERVENTION', 'operation': 'planted embedding row wte[%d]' % dev, 'restored': True, 'tied_readout_row_also_written': bool(tied), 'n_states': n, 'admissible_as': 'plant/construct', 'not_admissible_as': 'primary native-read evidence about the unmutated model', 'void': {'components': sorted((k for k, v in comp.items() if v is None)), 'n_dead_neurons': int(np.isnan(ncons).sum())}}
    return InjectedConservation(comp, ncons, act, evidence)

def conservation_demo(out_dir=None, every=40):
    """Read the conservation map over an UNCURATED dictionary sweep (gpt2's own whole-word vocab, every Nth — we do NOT
    choose the words). SINGLE words, no frame (a frame imposes a task = a preconception about the output; the bare word
    is the honest input and the net still outputs). What's CONSERVED (input-invariant machinery) vs VARIABLE (word-specific
    content), three grains: component -> over-time stabilization -> per-neuron. The high overall conservation is the
    FINDING (isolated-word processing is mostly input-invariant), not an artifact."""
    from .native_compiler import load_gpt2
    import tempfile
    out_dir = out_dir or tempfile.mkdtemp()
    model, tok = load_gpt2()
    words = dictionary_words(tok, every)
    if not os.path.exists(os.path.join(out_dir, 'runs.jsonl')):
        print(f'=== collecting {len(words)} UNCURATED dictionary words (gpt2 vocab, every {every}th — random sweep, single words) -> {out_dir} ===')
        for w in words:
            save_run(collect_run(model, tok, w), out_dir)
    cm = conservation_map(out_dir)
    rows = cm['components']
    print(f"\n=== THE CONSERVATION MAP over {cm['n_runs']} single words — write-invariance ||E[w]||^2/E[||w||^2] per component ===\n")
    print('  MOST CONSERVED (input-invariant machinery — same output for every word):')
    for r in rows[:8]:
        print(f"    {r['component']:<10} invariance {r['invariance']:.3f}   write-norm {r['write_norm']}")
    print('  MOST VARIABLE (word-specific content):')
    for r in [r for r in rows if r['component'] != 'embed'][-8:]:
        print(f"    {r['component']:<10} invariance {r['invariance']:.3f}   write-norm {r['write_norm']}")
    heads = [r['invariance'] for r in rows if r['component'].startswith('h')]
    mlps = [r['invariance'] for r in rows if r['component'].startswith('mlp')]
    print(f'  heads median invariance {np.median(heads):.3f}; MLPs median {np.median(mlps):.3f} (MLPs carry more word-specific content)')
    sizes, tr = conservation_over_time(out_dir)
    print(f"\n  OVER TIME (as the corpus grows) — the conserved set stabilizes ('essential sequences emerge'):")
    print('    n words:          ' + ''.join((f'{n:>7}' for n in sizes)))
    print('    |conserved>0.9|:  ' + ''.join((f'{v:>7}' for v in tr['_conserved_set'])))
    for t in ('h3.0', 'mlp10', 'h0.3', 'h11.0'):
        print(f'    {t:<13} inv: ' + ''.join((f'{v:>7.3f}' for v in tr[t])))
    mlp_rows = sorted([r for r in rows if r['component'].startswith('mlp')], key=lambda r: r['invariance'])
    layer = int(mlp_rows[0]['component'][3:])
    active, cons, cproj, U = neuron_conservation(out_dir, layer, model)
    print(f'\n  FINER GRAIN — per-NEURON conservation inside the most-variable MLP (mlp{layer}, {len(active)} active neurons):')
    print('    most VARIABLE neurons (word-gated content) — and what each writes (top tokens of its c_proj row):')
    for j in active[:6]:
        topt = ', '.join((repr(tok.decode([int(t)]).strip()) for t in np.argsort(cproj[j] @ U.T)[::-1][:5]))
        print(f'      neuron {j:<5} conservation {cons[j]:.3f}  -> {topt}')
    print('    most CONSERVED active neurons (always-fire machinery):  ' + ', '.join((f'n{j}({cons[j]:.2f})' for j in active[::-1][:6])))
    print('  -> single words, no frame, no preconceived output. The exact grain: component map -> over-time stabilization ->')
    print('     per-neuron content inside a variable MLP. Conserved = essential machinery; variable = the word-specific content.')
    return cm

def self_check():
    """The slab-fan must reproduce the engine's native fan EXACTLY (same kernel, sourced from the persisted slab).
    On gpt2-small IOI: build the slab, compute the fan toward (IO − S) offline, compare to from_weights_fan."""
    from .native_compiler import load_gpt2
    print('=== fullnet_collect --self-check: the slab-fan reproduces native from_weights_fan (gpt2-small IOI) ===\n')
    model, tok = load_gpt2()
    prompt = 'When Mary and John went to the store, John gave a drink to'
    ids = tok(prompt, return_tensors='pt').input_ids[0].tolist()
    rp = len(ids) - 1
    io = tok(' Mary', add_special_tokens=False).input_ids[0]
    s = tok(' John', add_special_tokens=False).input_ids[0]
    U = npd(model.lm_head.weight)
    slab, logits = capture_slab(model, ids, rp)
    con_slab = fan_toward(slab, U, io, s)
    con_eng, ld_eng, res_eng = from_weights_fan(model, ids, rp, io, s)
    worst = max((abs(con_slab[k] - con_eng[k]) for k in con_eng))
    ld_slab = float(logits[io] - logits[s])
    res_slab = ld_slab - sum(con_slab.values())
    print(f'  IO−S logit_diff: engine {ld_eng:+.4f}  slab {ld_slab:+.4f}')
    print(f'  fan residual:    engine {res_eng:.1e}  slab(from disk-able slab) {res_slab:.1e}  (-> 0 by construction)')
    print(f'  worst |slab_con − engine_con| over {len(con_eng)} components: {worst:.1e}   (the slab IS the fan, no forward)')
    rec = collect_run(model, tok, prompt, readouts=[(io, s)])
    import tempfile
    d = tempfile.mkdtemp()
    rid = save_run(rec, d)
    slab2 = load_slab(d, rid)
    con2 = fan_toward(slab2, U, io, s)
    worst2 = max((abs(con2[k] - con_eng[k]) for k in con_eng))
    print(f'  round-trip (save_run -> load_slab -> fan): worst |Δ| {worst2:.1e}   (the persisted slab re-queries exact)')
    keys, M, _ = whole_vocab_fan(slab, U)
    print(f'  whole-vocab fan: [{M.shape[0]} components × {M.shape[1]} tokens] computed from the slab (the Axis-2 frontier, free)')
    ok = worst < 1e-09 and worst2 < 1e-09 and (abs(res_slab) < 1e-06)
    print(f"\n  -> {('PASS' if ok else 'FAIL')}: the collector's slab reproduces the native fan to machine-zero; the substrate is")
    print('     never persisted (regenerable from the key), the ~1 MB slab makes any output-side question free.')
    return ok

def collect_corpus(corpus_path, out_dir, model=None, tok=None, heavy=False):
    """Automate full-net collection over a prompt corpus (one prompt per line). Per run: the key + the ~1 MB slab +
    the eager projections (default readout = argmax vs vocab-mean); heavy=True adds the circuit structure (extra
    forwards). The substrate is never persisted."""
    from .native_compiler import load_gpt2
    if model is None:
        model, tok = load_gpt2()
    prompts = [ln.strip() for ln in open(corpus_path, encoding='utf-8') if ln.strip()]
    tier = 'key + ~1 MB slab + eager projections + STRUCTURE (account+roles)' if heavy else 'key + ~1 MB slab + eager projections'
    print(f'=== fullnet_collect: {len(prompts)} prompts -> {out_dir} ({tier}) ===')
    total = 0
    for p in prompts:
        rec = collect_run(model, tok, p, heavy=heavy)
        rid = save_run(rec, out_dir)
        sz = os.path.getsize(os.path.join(out_dir, f'{rid}.slab.npz'))
        total += sz
        pr = rec['projections'][0]
        extra = ''
        if heavy and 'structure' in pr:
            nmov = sum((1 for r in pr['structure']['roles'] if 'MOVER' in r.get('role', '')))
            extra = f"  | account resid {pr['structure']['account_residual']:.0e}, {nmov} movers, minimal {pr['coverage']['minimal_k']}"
        print(f"  {rid}  slab {sz / 1024:.0f} KB  | '{p[:38]}' -> argmax fan resid {pr['fan_residual']:.0e} commit@L{pr['trajectory']['commit_layer']}{extra}")
    print(f'  -> {len(prompts)} runs, {total / 1024 / 1024:.1f} MB of slabs ({total / 1024 / max(len(prompts), 1):.0f} KB/run); projections in {out_dir}/runs.jsonl. Substrate NOT persisted (regenerable from each key).')
if __name__ == '__main__':
    import sys
    if '--self-check' in sys.argv:
        self_check()
    elif '--calibrate' in sys.argv:
        calibrate()
    elif '--conservation-full' in sys.argv:
        ev = int(sys.argv[sys.argv.index('--every') + 1]) if '--every' in sys.argv else 1
        oj = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else None
        conservation_stream(every=ev, out_json=oj)
    elif '--conservation' in sys.argv:
        i = sys.argv.index('--conservation')
        d = sys.argv[i + 1] if i + 1 < len(sys.argv) and (not sys.argv[i + 1].startswith('--')) else None
        ev = int(sys.argv[sys.argv.index('--every') + 1]) if '--every' in sys.argv else 40
        conservation_demo(d, every=ev)
    elif '--query-demo' in sys.argv:
        query_demo()
    elif '--vocab-demo' in sys.argv:
        vocab_demo()
    elif '--edge-demo' in sys.argv:
        edge_demo()
    elif '--redundancy-demo' in sys.argv:
        redundancy_demo()
    elif '--aggregate' in sys.argv:
        aggregate_demo(sys.argv[sys.argv.index('--aggregate') + 1])
    elif '--collect' in sys.argv:
        corpus = sys.argv[sys.argv.index('--collect') + 1]
        out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'collect_fullnet'
        collect_corpus(corpus, out, heavy='--heavy' in sys.argv)
    else:
        print('usage: python fullnet_collect.py --self-check | --query-demo | --collect <corpus.txt> [--out <dir>] [--heavy]')

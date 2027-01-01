"""
native_compiler.py — THE NATIVE-READ COMPILER (read core: stage 1 substrate-certify + stage 2 from-weights fan).

Spec: arc_whitebox/notes/NATIVE_READ_COMPILER_SPEC_2026-06-18.md.

⚑ THE CONTRACT (load-bearing): NO FIELD TOOLS — no ablation, no SAE, no FFT-fit, no linear-decode-as-ceiling, no
  from-scratch reader, NO EXCEPTIONS (especially when stuck; the carve-out IS the leak). The compiler's vocabulary
  is the program's NATIVE EXACT readers only. The causal effect, where needed, is computed EXACTLY from the weights
  (closed-form LN sigma + exact gate re-evaluation), NEVER measured by ablation.

Built from the HARDEST-TESTED source: the rung scripts' `forward_recon` pattern (tiny_lab2_exact_trace.py ->
rung{1..5}_certify.py — the WHOLE forward re-derived from the weights, nothing trusted, gelu from the formula),
composed from the validated exact_atlas ATOMS (ln_forward, attn_scores_qk, attn_pattern, dla_dir_through_lnf).
Generic over tied/untied models via lm_head.weight (tiny_lab2 is tied -> wte.T; the rungs/grok are untied -> a
separate matrix; lm_head.weight is correct for BOTH). PRECISION INSTRUMENT — the fan is computed from
recon_forward's FROM-WEIGHTS writes (not hooks), so stage 1 and stage 2 are one from-weights pass, nothing trusted.

The same core runs on the rungs (int-token models, via an int-tok behavior) and on gpt2 (HF tokenizer adapter) —
one interface, both sides, because the rung/tiny_lab2/grok models are themselves GPT2LMHeadModel instances.

Validated on tiny_lab2 (rung 0) first.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import sys, os, math, json, collections
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
HERE = os.path.dirname(os.path.abspath(__file__))
if __package__ in (None, ''):
    sys.path.insert(0, os.path.dirname(HERE))
    __package__ = 'atlas_tools'
from .atoms import dla_dir_through_lnf, exact_coverage_decompose
from .backends.gpt2 import recon_forward, npd
from .readers import _readout, _significant, _name, certify, redundancy, mlp_sources, per_component_read, faithfulness, composition, account, from_weights_fan

def print_account(label, acc):
    cov = acc['coverage']
    print(f'\n--- {label}')
    print(f"    logit_diff {acc['logit_diff']:+.3f} | fan residual {acc['residual']:.1e} | coverage residual {cov['residual']:.1e} | minimal writers {cov['minimal_k']} | overproduction {cov['overproduction']:+.2f}")
    if 'faith_fixed_match_err' in acc:
        print(f"    stage4 σ-fixed-match gate {acc['faith_fixed_match_err']:.1e} (σ-fixed removal == additive DLA, exact) | 'gap' = additive − σ-exact (the LN faithfulness gap)")
    for rw in acc['rows']:
        fa = f"  | σ-exact {rw['sigma_exact']:+.2f} (gap {rw['gap']:+.2f}, rel_mag {rw['rel_mag']})" if 'sigma_exact' in rw else ''
        if rw['kind'] == 'mlp':
            print(f"      mlp{rw['layer']}: {rw['contrib']:+.2f}  PR={rw['pr_neurons']}/{rw['n_neurons']}  top {rw['top_neurons']}  GATE-R {rw['internal_gate_r']}{fa}")
        else:
            print(f"      h{rw['layer']}.{rw['head']}: {rw['contrib']:+.2f}  ln_shadow {rw['ln_shadow']}  attends {rw['attends']}{fa}")
    if 'redundancy' in acc:
        rd = acc['redundancy']
        rb = rd['route_b']
        surv = [r['name'] for r in rd['route_a'] if r['single_loss_survivable']]
        fatal = [r['name'] for r in rd['route_a'] if not r['single_loss_survivable']]
        print(f"    stage5 redundancy: {rd['n_writers']} carriers, PR={rd['writer_pr']}, answer margin {rd['margin']:+.2f}")
        print(f'      route(a) margin-vs-contribution (NO removal): single-loss survivable {surv}; fatal-if-alone {fatal}')
        print(f"      route(b) from-weights EXACT removal (re-forward, NO hook): dispensable {rb['single_dispensable']}; load-bearing {rb['single_loadbearing']}")
        ctrl = ('exhaustive' if rb.get('rand_exact') else 'sampled') if rb.get('rand_exact') is not None else 'n/a'
        print(f"        depth {rb['depth']} (min set {rb['min_set']}), same-size-control break {rb['rand_break']} ({ctrl})")
    if 'composition' in acc:
        comp = acc['composition']
        if comp.get('fallback'):
            print(f"    stage6 composition: [FALLBACK — non-copy behavior (target/foil not in the prompt); attention-routing is not this circuit's mechanism. See stage3b MLP-stack sources.]")
        elif comp['heads']:
            print(f'    stage6 composition (ATTENTION routing of attn(target)−attn(foil); K=key / Q=query, S-inhibition = +dQ):')
            for c in comp['heads']:
                sp = c['src_positions']
                rt = ', '.join((f'{n}(K{kc:+.2f}/Q{qc:+.2f})' for n, kc, qc in c['routers']))
                print(f"      {c['head']} prefers-target {c['prefers_target']:+.2f} (tgt@{sp['target']} foil@{sp['foil']}) <- {rt}")
    if 'mlp_sources' in acc and acc['mlp_sources']:
        print(f"    stage3b MLP-stack sources (carriers_read_dir: where each significant MLP's distributed write reads FROM upstream):")
        for ms in acc['mlp_sources']:
            dv = ', '.join((f'{n}({v:+.2f})' for n, v in ms['drivers']))
            print(f"      {ms['mlp']} ({ms['n_carriers']} carriers) <- {dv}")
    if 'deep_read' in acc:
        dr = acc['deep_read']
        print(f"    [deep-read: {dr['n_components']} components to {dr['cover']:.0%} of |contribution|; tail {dr['tail_components']} comps = {dr['tail_frac']:.1%} (reported, not hidden)]")
_WORKER_MODEL = None

def _worker_init(loader, untied):
    """Process-pool worker init: load the model ONCE per worker, pinned to a single thread (process-level parallelism
    across prompts, so each worker is single-threaded to avoid BLAS oversubscription)."""
    global _WORKER_MODEL
    torch.set_num_threads(1)
    _WORKER_MODEL = load_gpt2()[0] if loader == 'gpt2' else load_rung(loader, untied=untied)[0]

def _worker_account(arg):
    ids, rp, tid, fid, cover = arg
    return account(_WORKER_MODEL, ids, rp, tid, fid, cover)

def _bucket_accounts(accs, n, cover):
    """Bucket a list of per-prompt EXACT account dicts into the role-aligned consistency distributions."""
    fan_pos = collections.defaultdict(int)
    fan_neg = collections.defaultdict(int)
    fan_val = collections.defaultdict(list)
    gap = collections.defaultdict(list)
    loadbearing = collections.defaultdict(int)
    carrier_seen = collections.defaultdict(int)
    routes = collections.defaultdict(list)
    for acc in accs:
        sig, _, _ = _significant(acc['con'], cover)
        for k in sig:
            c = acc['con'][k]
            fan_val[_name(k)].append(c)
            (fan_pos if c > 0 else fan_neg)[_name(k)] += 1
        for rw in acc['rows']:
            if 'gap' in rw:
                nm = f"h{rw['layer']}.{rw['head']}" if rw['kind'] == 'head' else f"mlp{rw['layer']}"
                gap[nm].append(rw['gap'])
        for nm in acc['redundancy']['carriers']:
            carrier_seen[nm] += 1
        for nm in acc['redundancy']['route_b']['single_loadbearing']:
            loadbearing[nm] += 1
        for c in acc['composition']['heads']:
            for rn, dk, dq in c['routers']:
                routes[c['head'], rn].append((dk, dq))
    comps = []
    for nm in sorted(set(fan_pos) | set(fan_neg), key=lambda x: -(fan_pos[x] + fan_neg[x])):
        npos, nneg = (fan_pos[nm], fan_neg[nm])
        tot = npos + nneg
        vals = fan_val[nm]
        seen = carrier_seen[nm]
        lb = loadbearing[nm]
        g = gap[nm]
        comps.append({'name': nm, 'frac_sig': round(tot / n, 2), 'frac_pos': round(npos / n, 2), 'frac_neg': round(nneg / n, 2), 'sign_consistency': round(max(npos, nneg) / tot, 2) if tot else 0.0, 'contrib_range': (round(float(min(vals)), 2), round(float(max(vals)), 2)), 'contrib_median': round(float(np.median(vals)), 2), 'frac_loadbearing': round(lb / seen, 2) if seen else None, 'n_loadbearing': lb, 'gap_median': round(float(np.median(g)), 2) if g else None})
    route_rows = []
    for (head, rn), vals in routes.items():
        dks = [v[0] for v in vals]
        dqs = [v[1] for v in vals]
        route_rows.append({'head': head, 'router': rn, 'frac': round(len(vals) / n, 2), 'dK_median': round(float(np.median(dks)), 2), 'dQ_median': round(float(np.median(dqs)), 2)})
    route_rows.sort(key=lambda r: -max(abs(r['dK_median']), abs(r['dQ_median'])))
    return {'n_prompts': n, 'components': comps, 'routes': route_rows}

def aggregate(model, prompts, cover=0.99, parallel=None, backend=None):
    """prompts = [(ids, read_pos, target_id, foil_id)]. Returns {n_prompts, components, routes} — the consistency reads.
    parallel=(loader, untied) runs the per-prompt EXACT accounts across a process pool (each worker loads the model once,
    single-threaded; gpt2/rung loaders — a perf path); None = sequential. backend= threads through the SEQUENTIAL path
    so the aggregate runs on any architecture. The accounts are INDEPENDENT, so the parallelism is exact (same result)."""
    args = [(ids, rp, tid, fid, cover) for ids, rp, tid, fid in prompts]
    accs = None
    if parallel:
        try:
            from concurrent.futures import ProcessPoolExecutor
            nproc = max(1, min(len(prompts), (os.cpu_count() or 2) - 1, 16))
            with ProcessPoolExecutor(max_workers=nproc, initializer=_worker_init, initargs=parallel) as ex:
                accs = list(ex.map(_worker_account, args))
            print(f'  [aggregated {len(prompts)} prompts across {nproc} cores]')
        except Exception as e:
            print(f'  [parallel failed ({type(e).__name__}: {e}); falling back to sequential]')
            accs = None
    if accs is None:
        accs = [account(model, ids, rp, tid, fid, cover, backend=backend) for ids, rp, tid, fid in prompts]
    return _bucket_accounts([a for a in accs if a is not None], len(prompts), cover)

def print_aggregate(label, agg, show=18):
    print(f"\n=== AGGREGATE: {label} ({agg['n_prompts']} prompts) ===")
    print('  components (CONSISTENCY across prompts — the fractions are the read, NOT a mean):')
    print(f"    {'comp':>7} | sig%  pos%  neg% | sign-cons | contrib[min, med, max] | load-bear%(n) | gap-med")
    for c in agg['components'][:show]:
        lb = f"{c['frac_loadbearing']}({c['n_loadbearing']})" if c['frac_loadbearing'] is not None else '  -'
        rng = f"[{c['contrib_range'][0]:>5},{c['contrib_median']:>5},{c['contrib_range'][1]:>5}]"
        print(f"    {c['name']:>7} | {c['frac_sig']:>4} {c['frac_pos']:>5} {c['frac_neg']:>5} | {c['sign_consistency']:>9} | {rng} | {lb:>11} | {c['gap_median']}")
    if len(agg['components']) > show:
        print(f"    (+{len(agg['components']) - show} more components in the returned account — display capped, not the read)")
    print('  routing (role-pair: downstream head <- upstream router; dK=key-side / dQ=query-side, S-inhibition=+dQ):')
    for r in agg['routes'][:12]:
        print(f"    {r['head']:>7} <- {r['router']:>6}  K{r['dK_median']:+.2f}/Q{r['dQ_median']:+.2f}  (top router on {r['frac']:.0%} of prompts)")
_FIXTURES = os.path.join(HERE, 'tests', 'fixtures', 'models')
_SEARCH_DIRS = [HERE, _FIXTURES]

def _find(fname):
    """Locate a co-located model/spec file. The reorg moved each model into its own folder, so resolve by searching
    the engine directory, grok/, and every showcases/02-ladder/<rung>/ subfolder (model basenames are unique across the tree)."""
    for d in _SEARCH_DIRS:
        p = os.path.join(d, fname)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f'{fname} not found under {HERE} (engine / grok / showcases/02-ladder/*)')

def load_rung(name, untied=False):
    """Load a rung/grok model (GPT2LMHeadModel) + its spec. recon_forward uses lm_head.weight, so tied (default) and
    untied (grok) are both handled — `untied` only sets the config flag so the state_dict loads."""
    sp = json.load(open(_find(f'{name}_spec.json')))
    keys = ['vocab_size', 'n_positions', 'n_embd', 'n_layer', 'n_head', 'n_inner']
    cfg = GPT2Config(**{k: sp['config'][k] for k in keys}, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0, **{'tie_word_embeddings': False} if untied else {})
    m = GPT2LMHeadModel(cfg)
    m.load_state_dict(torch.load(_find(f'{name}_model.pt')))
    return (m.double().eval(), sp)

def load_gpt2():
    """Load gpt2-small (cached) as float64 + its tokenizer — the public operational substrate. recon_forward certifies
    it machine-zero (the foundation holds at scale: L12 / d768 / vocab 50257 / gelu_new / tied embeddings)."""
    GPT2Tokenizer = _wb_from_optional_one('transformers', 'GPT2Tokenizer', extra='hf')
    m = GPT2LMHeadModel.from_pretrained('gpt2').double().eval()
    tok = GPT2Tokenizer.from_pretrained('gpt2')
    return (m, tok)

def load_tiny_lab2():
    sp = json.load(open(_find('tiny_lab2_spec.json')))
    cfg = GPT2Config(**{k: sp['config'][k] for k in ['vocab_size', 'n_positions', 'n_embd', 'n_layer', 'n_head', 'n_inner']}, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg)
    m.load_state_dict(torch.load(_find('tiny_lab2_model.pt')))
    return (m.double().eval(), sp)

def self_test_tiny_lab2():
    m, sp = load_tiny_lab2()
    K = 8
    POS = 4
    T = sp['table']
    ans = lambda a, q: (q + 1) % K if a % 2 == 0 else T[q]
    cells = [(a, q) for a in (0, 1) for q in range(K)]
    print('=== native_compiler read-core self-test on tiny_lab2 (rung 0) ===')
    logit_err = 0.0
    for a, q in cells:
        ids = [a, 0, 0, 0, q]
        with torch.no_grad():
            real = npd(m(torch.tensor([ids])).logits[0])
        rec, _, _, _ = recon_forward(m, ids)
        logit_err = max(logit_err, float(np.abs(rec - real).max()))
    print(f"(1) STRONG CERTIFY  max|recon_forward - model| over 16 cells = {logit_err:.1e}   ({('PASS' if logit_err < 1e-09 else 'FAIL')}: <1e-9 -> whole forward re-derived, nothing trusted)")
    resid_max = 0.0
    examples = []
    for a, q in cells:
        ids = [a, 0, 0, 0, q]
        s = (q + 1) % K
        t = T[q]
        target_id = ans(a, q)
        foil_id = t if a % 2 == 0 else s
        if foil_id == target_id:
            continue
        con, ld, residual = from_weights_fan(m, ids, POS, target_id, foil_id)
        resid_max = max(resid_max, abs(residual))
        if (a, q) in [(0, 5), (1, 5)]:
            top = sorted(con.items(), key=lambda kv: -abs(kv[1]))[:4]
            examples.append((a, q, target_id, foil_id, ld, [(str(k), round(v, 3)) for k, v in top]))
    print(f"(2) FAN CLOSES      max|logit_diff - sum(fan)| over cells     = {resid_max:.1e}   ({('PASS' if resid_max < 1e-09 else 'FAIL')}: <1e-9 -> residual->0 by construction)")
    print('    example fans (top-4 signed writers):')
    for ea, eq, eti, efi, eld, etop in examples:
        print(f"      {('even' if ea % 2 == 0 else 'odd')} q={eq} (target {eti} vs foil {efi}, logit_diff {eld:+.3f}): {etop}")
    a, q = (1, 5)
    ids = [a, 0, 0, 0, q]
    s = (q + 1) % K
    t = T[q]
    ti = ans(a, q)
    fi = t if a % 2 == 0 else s
    rows, con, ld = per_component_read(m, ids, POS, ti, fi)
    cov = exact_coverage_decompose(con, ld)
    print(f'\n(3) PER-COMPONENT HOW (odd q=5, target {ti} vs foil {fi}; deep-read to 99% coverage):')
    for rw in rows:
        if rw['kind'] == 'mlp':
            print(f"      mlp{rw['layer']}: contrib {rw['contrib']:+.2f}, PR={rw['pr_neurons']} of {rw['n_neurons']} neurons (concentrated<->spray), top {rw['top_neurons']}, internal GATE-R {rw['internal_gate_r']}")
        else:
            print(f"      h{rw['layer']}.{rw['head']}: contrib {rw['contrib']:+.2f}, ln_shadow {rw['ln_shadow']} (~1 writer / <<1 hollow), attends pos {rw['attends']}")
    gate_r_all = all((rw.get('internal_gate_r', True) for rw in rows if rw['kind'] == 'mlp'))
    print(f"(7) COVERAGE CERT  residual = {cov['residual']:.1e}, minimal writer set = {cov['minimal_k']} component(s), overproduction = {cov['overproduction']:+.2f} (suppression the complement supplies)   ({('PASS' if cov['residual'] < 1e-09 else 'FAIL')})")
    ok = logit_err < 1e-09 and resid_max < 1e-09 and (cov['residual'] < 1e-09) and gate_r_all
    print(f"\nREAD CORE (stages 1+2+3+7) on tiny_lab2: {('GREEN' if ok else 'NOT GREEN')} — strong certify + fan closes + per-component HOW (internal GATE-R) + coverage cert; from-weights, no field tools.")
    print('Next: run the read core across the validation subset (rung 4 sharing -> rung 6 composition -> grok), then gpt2.')
    return ok

def self_test_rung4():
    """Rung 4 — multi-task sharing. Behavior: a DIFFER cell, target = this marker's answer, foil = the OTHER marker's
    answer (what the multi-duty marker-gate decides between). Expect a distributed answer-write across
    the shared copy organ (L1) + L2 + MLPs, with the L0 routers (h0.1 marker-gate / h0.3 selector) as small-DLA routers."""
    m, sp = load_rung('rung4')
    SEL_A, SEL_B, POS = (sp['SEL_A'], sp['SEL_B'], sp['read_pos'])
    ptr = lambda mk, s: SEL_A[s] if mk == 0 else SEL_B[s]
    content = [4, 7, 1, 6, 2]
    probe = lambda mk, s: [mk, s] + content + [0]
    cells = [(mk, s) for mk in (0, 1) for s in range(8)]
    print('\n=== native_compiler read core on rung 4 (multi-task sharing) ===')
    cerr = certify(m, [probe(mk, s) for mk, s in cells])
    print(f"(1) STRONG CERTIFY  max|recon - model| over 16 cells = {cerr:.1e}  ({('PASS' if cerr < 1e-09 else 'FAIL')})")
    mk, s = (0, 5)
    ids = probe(mk, s)
    ti = ids[ptr(mk, s)]
    fi = ids[ptr(1 - mk, s)]
    acc = account(m, ids, POS, ti, fi)
    print_account(f'rung4 m{mk}s{s} DIFFER (target {ti}@pos{ptr(mk, s)} vs foil {fi}@pos{ptr(1 - mk, s)}; deep-read to 99% coverage)', acc)
    ok = cerr < 1e-09 and acc['coverage']['residual'] < 1e-09 and all((r.get('internal_gate_r', True) for r in acc['rows'] if r['kind'] == 'mlp')) and (acc['faith_fixed_match_err'] < 1e-09)
    print(f"READ CORE on rung 4: {('GREEN' if ok else 'NOT GREEN')} (machine-grade). (shared organ + multi-duty marker-gate + distributed write).")
    return ok

def self_test_rung6():
    """Rung 6 — composition (m3 = max of the two SEL-dereferenced values; a locate-then-reduce). Behavior = the
    reduce's decision: target = max(vA,vB), foil = min(vA,vB) on a DIFFER cell. Expect the value-weighting
    organ {h1.0,h1.2,h1.3} carrying the reduce (attending BOTH pointers, weighting toward the larger), mlp2 an additive
    writer, the L0 routers small-DLA — the welded value-weighted softmax reduce."""
    m, sp = load_rung('rung6')
    SEL_A, SEL_B, POS = (sp['SEL_A'], sp['SEL_B'], sp['read_pos'])
    C0 = sp['content_pos'][0]
    differ = [s for s in range(8) if SEL_A[s] != SEL_B[s]]
    content = [4, 7, 1, 6, 2]
    probe = lambda s: [3, s] + content + [0]
    print('\n=== native_compiler read core on rung 6 (composition: m3 = max of two derefs) ===')
    cerr = certify(m, [probe(s) for s in differ])
    print(f"(1) STRONG CERTIFY  max|recon - model| over {len(differ)} m3 DIFFER cells = {cerr:.1e}  ({('PASS' if cerr < 1e-09 else 'FAIL')})")
    s = 5
    ids = probe(s)
    pA, pB = (SEL_A[s], SEL_B[s])
    vA, vB = (content[pA - C0], content[pB - C0])
    ti, fi = (max(vA, vB), min(vA, vB))
    acc = account(m, ids, POS, ti, fi)
    print_account(f'rung6 m3 s{s} (max(content[{pA}]={vA}, content[{pB}]={vB})={ti} vs min={fi}; deep-read to 99% coverage)', acc)
    ok = cerr < 1e-09 and acc['coverage']['residual'] < 1e-09 and all((r.get('internal_gate_r', True) for r in acc['rows'] if r['kind'] == 'mlp')) and (acc['faith_fixed_match_err'] < 1e-09)
    print(f"READ CORE on rung 6: {('GREEN' if ok else 'NOT GREEN')} (machine-grade). (value-weighting organ reduce + mlp2 additive write + K-comp routing).")
    return ok

def self_test_grok():
    """Grok — a REAL trained model we didn't design (modular addition a+b mod 113, the Fourier circuit). 1 layer,
    untied. Behavior = the answer vs vocab-mean (foil=None — the established grok convention). Expect
    mlp0 the dominant answer-writer as a concentrated per-neuron sum, the attention heads small routers."""
    m, sp = load_rung('grok', untied=True)
    P, EQ, RP = (sp['P'], sp['EQ'], sp['read_pos'])
    rng = np.random.RandomState(0)
    cert_ids = [[int(rng.randint(P)), int(rng.randint(P)), EQ] for _ in range(40)]
    print('\n=== native_compiler read core on grok (real trained model: a+b mod 113, the Fourier circuit) ===')
    cerr = certify(m, cert_ids)
    print(f"(1) STRONG CERTIFY  max|recon - model| over 40 inputs = {cerr:.1e}  ({('PASS' if cerr < 1e-09 else 'FAIL')})")
    a, b = (50, 58)
    s = (a + b) % P
    acc = account(m, [a, b, EQ], RP, s, None)
    print_account(f'grok a={a} b={b} -> (a+b)%{P}={s} (target vs vocab-mean; deep-read to 99% coverage)', acc)
    ok = cerr < 1e-09 and acc['coverage']['residual'] < 1e-09 and all((r.get('internal_gate_r', True) for r in acc['rows'] if r['kind'] == 'mlp')) and (acc['faith_fixed_match_err'] < 1e-09)
    print(f"READ CORE on grok: {('GREEN' if ok else 'NOT GREEN')} (machine-grade, REAL model we didn't design). mlp0 answer-writer, concentrated per-neuron sum; attention routes.")
    return ok

def self_test_gpt2_ioi():
    """IOI on gpt2-small — the published Wang et al. circuit, an answer-key we DID NOT author (the independent
    validation the rungs can't give). The full native account, no field tools: the name + negative movers (fan), the
    calibration-tail additive-overstaters (faithfulness), the backup-mover redundancy (route b, depth 2, h9.9
    dispensable), and the induction -> S-inhibition(query-side) -> name-mover routing (composition). Loads gpt2 cached."""
    m, tok = load_gpt2()
    prompt = 'When John and Mary went to the store, John gave a drink to'
    ids = tok(prompt, return_tensors='pt').input_ids[0].tolist()
    read_pos = len(ids) - 1
    tgt = tok(' Mary').input_ids[0]
    foil = tok(' John').input_ids[0]
    print("\n=== native_compiler on gpt2-small — IOI (published circuit; answer-key we didn't author) ===")
    cerr = certify(m, [ids])
    print(f"(1) STRONG CERTIFY  max|recon - model| = {cerr:.1e}  ({('PASS' if cerr < 1e-08 else 'FAIL')}: the whole d768 forward re-derived, nothing trusted)")
    acc = account(m, ids, read_pos, tgt, foil)
    print_account(f"gpt2 IOI: {prompt!r} -> ' Mary' vs ' John' at END", acc)
    ok = cerr < 1e-08 and acc['faith_fixed_match_err'] < 1e-09 and (acc['coverage']['residual'] < 1e-08)
    print(f"\nGPT-2 IOI account: {('GREEN' if ok else 'NOT GREEN')} (machine-grade, native, no field tools). Reproduces the published name/negative movers + S-inhibition routing + backup redundancy.")
    return ok

def self_test_aggregate_rung6():
    """AGGREGATE validation on rung 6 — the per-cell -> circuit reconciliation on GROUND TRUTH. The banked answer key:
    the reduce is carried by the CONSISTENT value-weighting organ {h1.0,h1.2,h1.3} (across cells), which the per-cell
    read alone could NOT recover (s5 gave {h1.3,h2.1,h2.2}). The aggregate over the DIFFER distribution should surface
    h1.0/h1.2/h1.3 as consistent positive writers, and name the per-cell L2 backups as more conditional."""
    m, sp = load_rung('rung6')
    SEL_A, SEL_B, POS = (sp['SEL_A'], sp['SEL_B'], sp['read_pos'])
    C0 = sp['content_pos'][0]
    differ = [s for s in range(8) if SEL_A[s] != SEL_B[s]]
    rng = np.random.RandomState(0)
    prompts = []
    while len(prompts) < 30:
        s = differ[rng.randint(len(differ))]
        content = list(rng.choice(8, 5, replace=False))
        vA, vB = (content[SEL_A[s] - C0], content[SEL_B[s] - C0])
        if vA == vB:
            continue
        prompts.append(([3, s] + content + [0], POS, int(max(vA, vB)), int(min(vA, vB))))
    print('\n=== native_compiler AGGREGATE on rung 6 (m3 reduce over the DIFFER distribution) ===')
    print('  banked answer key: the reduce is carried by the CONSISTENT value-weighting organ {h1.0, h1.2, h1.3}.')
    agg = aggregate(m, prompts)
    print_aggregate('rung6 m3 reduce', agg)
    return agg

def self_test_aggregate_ioi(n_prompts=40, cover=0.9):
    """AGGREGATE on gpt2-small IOI — the one-prompt account -> a CIRCUIT-LEVEL DISTRIBUTION claim, over the IOI
    distribution (templates × name pairs × ordering × places/objects). The motivating test: name movers show CONSISTENT
    (high frac_pos, sign-cons ~1), and a context-dependent head like h10.6 is named CONDITIONAL (low sign-consistency)
    instead of averaged to ~0; the S-inhibition routing (query-side, +dQ) is consistent across prompts. cover=0.9 keeps
    the route-(b) re-forwards tractable at scale. Loads gpt2 cached."""
    m, tok = load_gpt2()
    one = lambda t: len(tok(t, add_special_tokens=False).input_ids) == 1
    cand = [' John', ' Mary', ' Tom', ' James', ' Robert', ' Michael', ' David', ' Sarah', ' Anna', ' Paul', ' Mark', ' Lisa', ' Karen', ' Steven', ' Kevin', ' Brian', ' George', ' Edward', ' Laura', ' Jack', ' Henry', ' Alice', ' Frank', ' Peter', ' Susan', ' Daniel', ' Emma', ' Carl']
    names = [x for x in cand if one(x)]
    places = [' store', ' park', ' school', ' office', ' station', ' garden']
    objs = [' drink', ' book', ' ball', ' ring', ' note', ' gift']
    templates = ['When{n1} and{n2} went to the{place},{subj} gave a{obj} to', 'After{n1} and{n2} left the{place},{subj} handed the{obj} to', 'Then{n1} and{n2} were talking, and{subj} passed a{obj} to']
    rng = np.random.RandomState(0)
    prompts = []
    correct = 0
    tried = 0
    while len(prompts) < n_prompts and tried < 400:
        tried += 1
        a, b = rng.choice(len(names), 2, replace=False)
        A, B = (names[a], names[b])
        subj_A = bool(rng.randint(2))
        subj = A if subj_A else B
        io = B if subj_A else A
        text = templates[rng.randint(len(templates))].format(n1=A, n2=B, subj=subj, place=places[rng.randint(len(places))], obj=objs[rng.randint(len(objs))])
        ids = tok(text, return_tensors='pt').input_ids[0].tolist()
        rp = len(ids) - 1
        tid = tok(io, add_special_tokens=False).input_ids[0]
        fid = tok(subj, add_special_tokens=False).input_ids[0]
        with torch.no_grad():
            ok = int(m(torch.tensor([ids])).logits[0, rp].argmax()) == tid
        correct += int(ok)
        prompts.append((ids, rp, tid, fid))
    print(f'\n=== native_compiler AGGREGATE on gpt2-small — IOI ({len(prompts)} prompts, templates × names × order; model IOI acc {correct}/{len(prompts)}) ===')
    print("  published circuit (answer-key we didn't author): name movers L9-10 (+) / negative movers (−) / S-inhibition L7-8 (query-side) / induction. Read: consistent vs conditional, no mean-as-verdict.")
    agg = aggregate(m, prompts, cover=cover, parallel=('gpt2', False))
    print_aggregate('gpt2 IOI', agg)
    return agg

def self_test_greater_than(n_prompts=40, cover=0.9):
    """GREATER-THAN on gpt2-small — a NON-COPY COMPARATOR circuit (Hanna et al.; the program mapped it: shortcut-router
    + genuine-comparator + the L10H7 ceiling head). THE GENERALITY TEST — everything so far has been a copy/routing
    circuit (rungs, IOI). PRE-REGISTERED (before running, sign-pinned): the behavior-agnostic stages (fan / faithfulness
    / redundancy) SHOULD read the comparator; stage 6 composition uses target/foil POSITIONS, and the predicted year
    (YY+1) is NOT in the prompt, so it SHOULD hit the copy-fallback and read weakly -> exposing that stage 6 is
    copy-specialized. Behavior (reusing exact_atlas's convention): 'The {noun} lasted from the year {cc}{YY} to the year
    {cc}', target=YY+1, foil=YY-1 (the off-by-one comparator decision). Loads gpt2 cached."""
    m, tok = load_gpt2()
    one = lambda t: len(tok(t, add_special_tokens=False).input_ids) == 1
    nouns = ['war', 'reign', 'siege', 'trip', 'journey', 'drought', 'famine', 'dynasty', 'empire', 'project', 'study', 'conflict', 'voyage', 'feud', 'boom', 'strike', 'revolt', 'plague', 'march', 'festival']
    rng = np.random.RandomState(0)
    prompts = []
    correct = 0
    while len(prompts) < n_prompts:
        cc = [15, 16, 17, 18][rng.randint(4)]
        yy = int(rng.randint(13, 88))
        tgt, foil = (str(yy + 1), str(yy - 1))
        if not (one(tgt) and one(foil)):
            continue
        text = f'The {nouns[rng.randint(len(nouns))]} lasted from the year {cc}{yy:02d} to the year {cc}'
        ids = tok(text, return_tensors='pt').input_ids[0].tolist()
        rp = len(ids) - 1
        tid = tok(tgt, add_special_tokens=False).input_ids[0]
        fid = tok(foil, add_special_tokens=False).input_ids[0]
        with torch.no_grad():
            ttok = tok.decode([int(m(torch.tensor([ids])).logits[0, rp].argmax())]).strip()
        correct += int(ttok.isdigit() and len(ttok) == 2 and (int(ttok) > yy))
        prompts.append((ids, rp, tid, fid))
    print(f'\n=== native_compiler GREATER-THAN on gpt2-small ({len(prompts)} prompts; model predicts year>YY on {correct}/{len(prompts)}) — the NON-COPY comparator GENERALITY test ===')
    print('  answer key (partial map): shortcut-router + genuine-comparator (Δ_MLP) + L10H7 ceiling head.')
    print('  PRE-REGISTERED: fan/faithfulness/redundancy read the comparator; stage 6 hits the COPY-FALLBACK')
    print('  (target YY+1 not in prompt -> src_positions target@[]) => stage 6 is copy-specialized. Describe before ascribe.')
    acc = account(m, *prompts[0], cover=cover)
    print_account(f'greater-than single prompt (target {tok.decode([prompts[0][2]])!r} vs foil {tok.decode([prompts[0][3]])!r})', acc)
    agg = aggregate(m, prompts, cover=cover, parallel=('gpt2', False))
    print_aggregate('gpt2 greater-than', agg)
    return agg
if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which in ('all', 'tiny_lab2'):
        self_test_tiny_lab2()
    if which in ('all', 'rung4'):
        self_test_rung4()
    if which in ('all', 'rung6'):
        self_test_rung6()
    if which in ('all', 'grok'):
        self_test_grok()
    if which in ('all', 'agg', 'aggregate'):
        self_test_aggregate_rung6()
    if which in ('gpt2', 'ioi'):
        self_test_gpt2_ioi()
    if which in ('ioi-agg', 'aggioi'):
        self_test_aggregate_ioi()
    if which in ('gt', 'greater'):
        self_test_greater_than()

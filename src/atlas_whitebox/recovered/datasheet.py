"""recovered/datasheet.py -- ONE DATASHEET FORMAT: the component datasheet entry, its validation, and its emission from
the kernel's executable objects (2026-11-01, lane CX).

Codex's Lean line now emits formal component datasheets (`mechanics/reviews/{normalized-memory-admission,
decision-memory-admission, source-image-decision-memory, decision-value-memory}-lean/COMPONENT_DATASHEET.json` on
`codex/future-admission-lean`, cycles 22-25), and the kernel's lanes emit executable objects of five kinds: recovered
programs and interaction fields (`deciding.py`), reusable block contracts (`blockwise.py`), readout edit certificates
(`readout.py`), behavior predicates (`behaviors.py`) and reverse-bound verdicts (`reverse.py`). This module is the one
format both sides are written in (`mechanics/developments/RECOVERED_COMPUTATION_N_CODEX_CONSOLIDATION.md` §5).

THE ENTRY, FROM FIRST PRINCIPLES. A datasheet entry tells a consumer what it may rely on about one FUNCTIONAL
component of a recovered computation without re-deriving it. A component is a declared functional object (a program on
a declared family, an interaction field, a memory component, a certified block map, an edited readout), never an
architectural unit claimed to decide (Phoenix: datasheet components are not the individual heads, MLPs or layers). The
consumer needs, in order:

  component          what the object is: name, kind, GRAIN ("functional", or "architectural-map" for a certified map of
                     one block that claims no decision), the declared partition it lives on, the subject (model, weights
                     digest, family);
  source             the declared domain the entry speaks about (family, carrier or breach domain) and its semantics;
  admission          WHEN the component applies, with its logical GRADE: "iff" (applies exactly when), "sufficient"
                     (applies if; a failure blocks this method and refutes nothing) or "necessary"; its premises and the
                     meaning of a refusal; the certificates that establish it;
  observable_state   PER DECLARED CONSUMER CLASS, the state that consumer needs (Codex, cycle 25: "the protected consumer
                     determines the required state"): consumer class, its kind (choice, value, score-vector, predicate,
                     interface, trace), the required state, its grade ("exact" or "sufficient"), its certificates;
  update_law         how the state is computed or evolves (a static read law is declared as "static", never omitted);
  future_contract    what is preserved, over which scope or grammar, with its limits;
  premises           every typed premise carried, with its status (discharged, carried, typed, open);
  certificates       the references every claim rests on: a live kernel verdict (kind, theorem, holds, every emitted
                     value), a banked verdict (its record path and sha256), a Lean theorem set (names, commit, inventory
                     sha256), or a binding record; each says what it ESTABLISHES (iff, sufficient, necessary, binding,
                     refutes);
  arithmetic         the semantics the claims hold in (F_R, the native class N, the float64 recon, exact reals);
  nonclaims          at least one; provenance (producer, owner module, date, parents).

Codex's datasheets carry the same content under other names (the crosswalk is the page's §5): `original_source` /
`source_family` -> source; `operating_law` / `programs` -> update_law; `admission` / `necessity_admission` (`point_iff`,
`scope: sufficient`, `criterion_grade`, `refusal_meaning`) -> admission; `classification` / `observable_state` /
`replacement_state` / `observation_contract` -> observable_state; `future_contract` -> future_contract;
`source_account` / `exact_expansion` / `checks` / `verification` -> certificates; `arithmetic`; `nonclaims`. Two things
this format adds: the admission grade as a field (Codex states it in prose), and a hash or commit anchor on every
certificate (Codex's owner lists carry names only).

VALIDATION (`validate`) is a kernel verdict, kind "datasheet-entry", with decisive predicates over counts it emits:
every required field present; at least one declared consumer class, every observable-state row with a consumer class of
a known kind; the admission grade known and SUPPORTED (an "iff" needs a holding certificate that establishes "iff", or a
holding "sufficient" and a holding "necessary" one; "sufficient" needs "sufficient" or "iff"); no ONE-SIDED certificate
(a kind `certificates.CLASSIFICATION` types one-sided, whose refusal refutes nothing, or evidence, whose holding proves
nothing) labelled as establishing "iff" or "necessary"; no holding sample (an evidence kind) backing a positive
claim; no failed certificate backing a positive claim (a failed verdict may only REFUTE an alternative); every certificate anchored and every reference resolved; no decision consumer
on an architectural-map component; at least one nonclaim. `issue` refuses an entry whose verdict fails
(`Refusal("datasheet-refused")`, the failing predicates named).

THE EXTENT TABLE (PLAN_4R DS1; 2026-11-23, lane P4A). `validate(e, extent=None, inhabitants=None)`. With `extent=None` the
verdict is v1's byte for byte (the same 18 claims, emitted values and notes). With the extent check's table (the dict of
`consolidation/instrument_extent_checks.json`, or of the copy the released library ships beside this module,
`relic/core/library/instrument_extent_checks.json`), PASSED IN BY THE CALLER (`tools/` never imports `consolidation/`), a
Lean reference may claim the EXTENT of its theorems (`ref_lean(..., extent=, tree=)`: one of the table's `method.order`,
point < net < law, and the table's `tree` it was read against), and six claims are appended. THE REFUSAL RULE, IN ONE LINE:
refuse a claimed extent wider than the table's read, an outer row's head cited iff or necessary or behind an exact
observable-state row, a head of a non-green row, a stale tree, and a theorem claiming an extent that the table does not
table (or tables red, or an extent it does not order); refuse NOTHING for a law read PARAMETRIC (a law holds for every
value of the data, this net's included). The outer-head reading is counted in v1's "no one-sided certificate read as
two-sided" (an outer bound is one-sided by its row's kind); the others are their own predicates. THE INHABITANT TABLE
(`relic/core/library/inhabitants.json`, v2) is read beside it and NEVER REFUSES AN ENTRY: the witness classes of every Lean
reference's theorems (object, general, toy, thin, half; [] for a theorem tabled with no witness; "no entry" when untabled)
are counted in the verdict's emitted values and carried by `issue` on the validation record; no predicate changes (a
theorem is true whatever its witnesses' class: the class says how strongly its premises were exhibited, not what it
establishes). A malformed table is refused AS A TABLE (`extent-table-malformed`, `inhabitants-table-malformed`).

COMPOSITION (PLAN_4R DS2). `compose(producer, consumer, bridge)` issues the composed entry (kind "composition"; provenance
parents [producer, bridge, consumer] and a content-addressed plan that `validate_composition` re-derives, Library.compose's
identity rule) or refuses it (`Refusal("composition-refused", "<contract>: ...")`). The bridge (`bridge`) names its SIDE,
the producer's PORT (one of its observable-state rows), the consumer's INTERFACE (its admission), its certificates and the
KEYS of the emitted values its residual is read from. The contracts, in order: `bridge` (its shape); `plan` (each part's
id is its content's digest; `validate_composition` re-derives the whole entry); `ports` (adjacent ports agree,
"Incompatible component ports"); `policy` (the parts' arithmetic contracts equal key by key, "Incompatible <key>
contract"); `source` (when a source graph is given, `Source.frontier` over the declared frontier, its own refusals);
`port-coverage` and `port-unbound` (a HOLDING containment verdict bound to the port's and the interface's digests: the one
owned kind `contract-license`, issued by `blockwise.license`, or a Lean reference to `bound_of_separable`; a dict or a
boolean is never a certificate); `dialect` (equal semantics compose unchanged, N:<digest> meets F_R at F_R, any other pair
needs the fidelity law for the crossing and its keys); `shared-original` (one original read through port rectangles is
OUTER, joint_subset_projections: the composed grades are capped at sufficient, an exact claim needs a joint certificate --
original_graph, native_quotient_chart_graph, slab_box_residual_bound or joined_centered_native_lower -- and a refutation
drawn from a point of the port product is refused unless an original attains it, SourceFaces.hull_attainment_iff);
`residual-side`, `residual-keys`, `residual-domain`, `residual-owner` (the residual by the side the bridge names -- input:
sens * (rho_p + eps) + rho_c, DefectSimulation.accumulation_from at the start displacement rho_p + eps; output:
sens * rho_p + rho_c + eps, the output-side triangle -- the second start covered as the first, and on the input side a
start-term owner cited); `exact` (an exact composition has rho = 0, ComponentWiring.serial_realizes); `decision-read`,
`decision-band`, `decision-owner` (a score read clears at 2W, a gap read at W: firstMax_robust_iff and
firstMax_gap_robust_iff, both sharp); and the composed EXTENT, the least of the parts' claimed extents, re-checked by
`validate` against the table.

BLIND CLASS. A datasheet entry restates its certificates; it proves nothing they do not. The validator checks the
entry's logical form and its anchors, not that a banked record's numbers are the declared object's (that is each
record's own binding), and not a Lean proof (Codex's CLOSE.json and axiom audit are cited, not re-run).
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import hashlib
import json
from fractions import Fraction
from typing import Iterable, Mapping, Sequence
EVIDENCE_KINDS = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'EVIDENCE_KINDS', extra='optional')
ONE_SIDED = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'ONE_SIDED', extra='optional')
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
Verdict = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Verdict', extra='optional')
decide = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'decide', extra='optional')
is_consistent_verdict_payload = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'is_consistent_verdict_payload', extra='optional')
SCHEMA = 'recovered-component-datasheet/v1'
KIND = 'datasheet-entry'
GRADES = ('iff', 'sufficient', 'necessary')
STATE_GRADES = ('exact', 'sufficient')
ESTABLISHES = GRADES + ('binding', 'refutes')
CONSUMER_KINDS = ('choice', 'value', 'score-vector', 'predicate', 'interface', 'trace')
DECISION_CONSUMERS = ('choice', 'value', 'predicate')
GRAINS = ('functional', 'architectural-map')
PREMISE_STATUS = ('discharged', 'carried', 'typed', 'open')
REF_TYPES = ('kernel-verdict', 'banked-verdict', 'lean', 'record')
EXTENT_SCHEMA = 'atlas-instrument-extent/v1'
EXTENTS = ('point', 'net', 'law')
TREE_KEYS = ('formal_files', 'sections', 'registry')
INHABITANTS_SCHEMA = 'atlas-instrument-inhabitants/v2'
INHABITANT_CLASSES = ('object', 'general', 'toy', 'thin', 'half')
RECOVERED = 'AtlasMechanics.Recovered.'
EXTENT_CLAIMS = (('every claimed extent is an extent of the table', 'extent_claims_unknown', '==', 0), ('every theorem claiming an extent is tabled', 'extent_claims_untabled', '==', 0), ('every theorem claiming an extent reads green', 'extent_claims_red', '==', 0), ("no claimed extent wider than the table's read", 'extent_claims_wider_than_read', '==', 0), ('no certificate names a head of a non-green row', 'heads_of_nongreen_rows', '==', 0), ("every extent claim anchored to the table's tree", 'extent_claims_stale', '==', 0))
REQUIRED = {'': ('schema', 'id', 'authority', 'component', 'source', 'admission', 'observable_state', 'update_law', 'future_contract', 'premises', 'certificates', 'arithmetic', 'nonclaims', 'provenance'), 'component': ('name', 'kind', 'grain', 'partition', 'subject'), 'source': ('domain', 'semantics'), 'admission': ('grade', 'statement', 'certificates', 'refusal_meaning'), 'update_law': ('kind', 'statement'), 'future_contract': ('statement', 'scope'), 'arithmetic': ('semantics',), 'provenance': ('producer', 'owner', 'date')}

def _est(establishes: str) -> str:
    if establishes not in ESTABLISHES:
        raise Refusal('unknown-establishes', f'{establishes!r}: one of {ESTABLISHES}')
    return establishes

def ref_verdict(rid: str, v: Verdict, establishes: str, role: str='') -> dict:
    """A LIVE kernel verdict as a certificate reference: its kind, theorem, holds, every predicate and every emitted
    value as exact strings (the verdict is its own anchor)."""
    if not isinstance(v, Verdict):
        raise Refusal('not-a-verdict', f'{rid}: {type(v).__name__}')
    v.verify_consistency()
    return {'id': rid, 'type': 'kernel-verdict', 'kind': v.kind, 'theorem': v.theorem, 'holds': bool(v.holds), 'establishes': _est(establishes), 'role': role, 'predicates': [[p.name, p.lhs, p.op, str(p.rhs), bool(p.holds)] for p in v.predicates], 'emitted': {k: str(x) for k, x in v.emitted.items()}}

def ref_banked(rid: str, kind: str, theorem: str, holds: bool, record: str, sha256: str, establishes: str, role: str='', member: str='', emitted: Mapping | None=None) -> dict:
    """A BANKED verdict: cited by its record (an archive or file path, the member inside it) and that record's sha256;
    the decisive values it quotes, when given, as exact strings."""
    return {'id': rid, 'type': 'banked-verdict', 'kind': kind, 'theorem': theorem, 'holds': bool(holds), 'establishes': _est(establishes), 'role': role, 'record': record, 'member': member, 'sha256': sha256, 'emitted': {k: str(x) for k, x in (emitted or {}).items()}}

def ref_lean(rid: str, theorems: Sequence[str], commit: str, inventory: str, inventory_sha256: str, establishes: str, role: str='', branch: str='', close: str='', close_status: str='', axioms: Sequence[str]=(), extent: str='', tree: Mapping | None=None) -> dict:
    """A kernel-checked Lean theorem set: the theorem names, the commit, the tranche's inventory and its sha256, and
    the tranche's CLOSE status and axiom audit as recorded (cited, not re-run). A theorem set holds by its kernel
    check; it is a positive reference only. `extent` (DS1, optional): the extent the entry claims of these theorems
    (point, net or law: the extent table's order), checked by `validate` against the table's READ; `tree`: the table's
    tree it was read against (formal_files, sections, registry). Neither key is written when not given, so a v1
    reference keeps its bytes and its entry its id."""
    r = {'id': rid, 'type': 'lean', 'kind': 'lean', 'theorem': '; '.join(theorems), 'theorems': list(theorems), 'holds': True, 'establishes': _est(establishes), 'role': role, 'branch': branch, 'commit': commit, 'inventory': inventory, 'sha256': inventory_sha256, 'close': close, 'close_status': close_status, 'axioms': list(axioms)}
    if extent:
        r['extent'] = str(extent)
    if tree is not None:
        r['tree'] = {k: str(v) for k, v in dict(tree).items()}
    return r

def ref_record(rid: str, path: str, sha256: str, role: str='') -> dict:
    """A binding record (a receipt, an archive, a weights digest): what the claims are about."""
    return {'id': rid, 'type': 'record', 'kind': 'record', 'theorem': '', 'holds': True, 'establishes': 'binding', 'role': role, 'record': path, 'sha256': sha256}

def _anchored(r: Mapping) -> bool:
    t = r.get('type')
    if t == 'kernel-verdict':
        return bool(r.get('kind')) and bool(r.get('predicates')) and isinstance(r.get('emitted'), Mapping) and is_consistent_verdict_payload(r)
    if t == 'banked-verdict':
        return bool(r.get('record')) and len(str(r.get('sha256', ''))) == 64
    if t == 'lean':
        return bool(r.get('theorems')) and bool(r.get('commit')) and (len(str(r.get('sha256', ''))) == 64)
    if t == 'record':
        return bool(r.get('record')) and len(str(r.get('sha256', ''))) in (40, 64)
    return False

def _tail(name) -> str:
    return str(name).rsplit('.', 1)[-1]

def _extent_table(t) -> dict:
    """The extent table's parts the datasheet reads: its order (`method.order`), statements, rows and tree. A table of
    another shape is refused AS A TABLE (`extent-table-malformed`), never as an entry."""
    if not isinstance(t, Mapping):
        raise Refusal('extent-table-malformed', f"{type(t).__name__}: pass the table's dict (consolidation/instrument_extent_checks.json, or the released library's relic/core/library copy)")
    bad = []
    if t.get('schema') != EXTENT_SCHEMA:
        bad.append(f"schema {t.get('schema')!r} is not {EXTENT_SCHEMA}")
    method = t.get('method') if isinstance(t.get('method'), Mapping) else {}
    order = method.get('order')
    if not (isinstance(order, (list, tuple)) and order and all((isinstance(x, str) for x in order)) and (len(set(order)) == len(order))):
        bad.append(f'method.order {order!r} is not a list of distinct extents')
    for k in ('statements', 'rows', 'tree'):
        if not isinstance(t.get(k), Mapping):
            bad.append(f'{k} is not a mapping')
    if not bad:
        bad += [f'tree.{k} missing' for k in TREE_KEYS if not t['tree'].get(k)]
        bad += [f'row {k}: its head is not a list' for k, r in t['rows'].items() if not isinstance(r, Mapping) or not isinstance(r.get('head'), list)]
        bad += [f'statement {k} is not a mapping' for k, s in t['statements'].items() if not isinstance(s, Mapping)]
    if bad:
        raise Refusal('extent-table-malformed', '; '.join(bad))
    return {'order': {x: i for i, x in enumerate(order)}, 'statements': t['statements'], 'rows': t['rows'], 'tree': {k: t['tree'][k] for k in TREE_KEYS}}

def _extent_reads(certs: Sequence[Mapping], rows: Sequence[Mapping], X: Mapping, where: list) -> dict:
    """DS1's reads of every Lean reference against the table X: S-DS1.3 (an outer row's head read two-sided), S-DS1.4
    (a head of a non-green row, its findings quoted), and for a reference that claims an extent S-DS1.2 (tabled, green,
    the claim at most the read) and S-DS1.5 (the reference's tree is the table's). Counts, with every location noted."""
    order, statements, trows, tree = (X['order'], X['statements'], X['rows'], X['tree'])
    heads = {}
    for key, row in trows.items():
        for h in row.get('head') or []:
            heads.setdefault(h, []).append(key)
    exact_backed = {i for r in rows if r.get('grade') == 'exact' for i in r.get('certificates') or []}
    n = dict.fromkeys(('extent_claims', 'extent_claims_unknown', 'extent_claims_untabled', 'extent_claims_red', 'extent_claims_wider_than_read', 'extent_claims_stale', 'outer_heads_read_two_sided', 'heads_of_nongreen_rows'), 0)
    for c in certs:
        if c.get('type') != 'lean':
            continue
        cid, ths = (c.get('id'), [str(x) for x in c.get('theorems') or []])
        est = c.get('establishes')
        outer = sorted({(k, h) for h in ths for k in heads.get(h, []) if trows[k].get('kind') == 'outer'})
        if outer and (est in ('iff', 'necessary') or cid in exact_backed):
            n['outer_heads_read_two_sided'] += 1
            how = f'cited as {est}' if est in ('iff', 'necessary') else 'behind an exact observable-state row'
            where.append(f'certificate {cid}: ' + ', '.join((f'{_tail(h)} heads the outer row {k}' for k, h in outer)) + f'; an outer bound is one-sided and is {how}')
        red_rows = sorted({k for h in ths for k in heads.get(h, []) if not str(trows[k].get('verdict', '')).startswith('green')})
        if red_rows:
            n['heads_of_nongreen_rows'] += 1
            for k in red_rows:
                found = '; '.join((str(f) for f in trows[k].get('findings') or [])) or 'no finding recorded'
                where.append(f"certificate {cid}: names a head of the row {k}, verdict {trows[k].get('verdict')!r}: {found}")
        claimed = c.get('extent')
        if claimed in (None, ''):
            continue
        n['extent_claims'] += 1
        if claimed not in order:
            n['extent_claims_unknown'] += 1
            where.append(f"certificate {cid}: extent {claimed!r} is not one of the table's {sorted(order, key=order.get)}")
        t = c.get('tree') if isinstance(c.get('tree'), Mapping) else {}
        moved = [k for k in TREE_KEYS if t.get(k) != tree[k]]
        if moved:
            n['extent_claims_stale'] += 1
            where.append(f"certificate {cid}: its tree differs from the table's at {moved} (the claim was read against another table: re-read it at the current one)" if t else f'certificate {cid}: claims an extent with no tree (the table it was read against)')
        for th in ths:
            st = statements.get(th)
            if st is None:
                n['extent_claims_untabled'] += 1
                where.append(f'certificate {cid}: {th} claims extent {claimed} and the table has no statement for it: declare its extent in consolidation/instrument_extent.json (a NO DATA law is then tabled at read law)')
            elif not str(st.get('verdict', '')).startswith('green') or st.get('read') not in order:
                n['extent_claims_red'] += 1
                where.append(f"certificate {cid}: {_tail(th)}'s statement reads {st.get('read')!r}, verdict {st.get('verdict')!r}: no extent is read from a red statement")
            elif claimed in order and order[claimed] > order[st['read']]:
                n['extent_claims_wider_than_read'] += 1
                needs = st.get('needs') if isinstance(st.get('needs'), Mapping) else {}
                used = needs.get('observation') if st['read'] == 'point' else needs.get('source')
                where.append(f"certificate {cid}: {_tail(th)} claimed {claimed}, read {st['read']} ({st.get('reads')}" + (f"; its proof uses {', '.join((_tail(d) for d in used))}" if used else '') + ')')
    return n

def _inhabitant_index(t) -> dict:
    """The inhabitant table (v2) as {theorem name: the set of its witnesses' classes}, keyed by the subject as written
    and under AtlasMechanics.Recovered. (the owner's short names). A class is a witness's READ: an entry that carries a
    class with no witness, or a class outside the five, is refused AS A TABLE (`inhabitants-table-malformed`)."""
    if not isinstance(t, Mapping) or t.get('schema') != INHABITANTS_SCHEMA or (not isinstance(t.get('entries'), list)):
        raise Refusal('inhabitants-table-malformed', f'not an {INHABITANTS_SCHEMA} table with a list of entries')
    idx, bad = ({}, [])
    for i, e in enumerate(t['entries']):
        subs, ws = (e.get('subjects'), e.get('witnesses')) if isinstance(e, Mapping) else (None, None)
        if not (isinstance(subs, list) and subs and all((isinstance(s, str) and s for s in subs)) and isinstance(ws, list)):
            bad.append(f'entries[{i}]: subjects or witnesses missing')
            continue
        if e.get('class') is not None and (not ws):
            bad.append(f"entries[{i}] ({', '.join(subs)}): marked {e.get('class')!r} with no witness; a class is a witness's read, never an entry's")
        classes = set()
        for w in ws:
            c = w.get('class', e.get('class')) if isinstance(w, Mapping) else None
            if c not in INHABITANT_CLASSES:
                bad.append(f"entries[{i}] ({', '.join(subs)}): witness class {c!r} is not one of {INHABITANT_CLASSES}")
            else:
                classes.add(c)
        for s in subs:
            for name in (s, RECOVERED + s):
                idx.setdefault(name, set()).update(classes)
    if bad:
        raise Refusal('inhabitants-table-malformed', '; '.join(bad))
    return idx

def inhabitant_classes(e: Mapping, inhabitants: Mapping) -> dict:
    """For each Lean reference of the entry, its theorems' witness classes as the inhabitant table reads them: the
    sorted classes, [] for a theorem tabled with no witness, "no entry" for one the table does not have. It decides
    nothing (DS1, Amendment 2)."""
    idx = _inhabitant_index(inhabitants)
    return {c.get('id'): {th: sorted(idx[th]) if th in idx else 'no entry' for th in c.get('theorems') or []} for c in e.get('certificates') or [] if isinstance(c, Mapping) and c.get('type') == 'lean'}

def canonical(e: Mapping) -> str:
    """The entry's canonical JSON (sorted keys, no whitespace, the `id` and `validation` fields left out)."""
    return json.dumps({k: v for k, v in e.items() if k not in ('id', 'validation')}, sort_keys=True, separators=(',', ':'), ensure_ascii=False)

def digest(e: Mapping) -> str:
    return hashlib.sha256(canonical(e).encode('utf-8')).hexdigest()

def entry(*, name: str, kind: str, grain: str, partition: str, subject: Mapping, source: Mapping, admission: Mapping, observable_state: Sequence[Mapping], update_law: Mapping, future_contract: Mapping, certificates: Sequence[Mapping], arithmetic: Mapping, nonclaims: Sequence[str], provenance: Mapping, premises: Sequence[Mapping]=(), authority: str='WORKING_DRAFT') -> dict:
    """Assemble one entry; its `id` is `<name>/<the first 16 hex of its canonical digest>`. Nothing is checked here:
    `validate` decides."""
    e = {'schema': SCHEMA, 'authority': authority, 'component': {'name': name, 'kind': kind, 'grain': grain, 'partition': partition, 'subject': dict(subject)}, 'source': dict(source), 'admission': dict(admission), 'observable_state': [dict(r) for r in observable_state], 'update_law': dict(update_law), 'future_contract': dict(future_contract), 'premises': [dict(p) for p in premises], 'certificates': [dict(c) for c in certificates], 'arithmetic': dict(arithmetic), 'nonclaims': list(nonclaims), 'provenance': dict(provenance)}
    e['id'] = f'{name}/{digest(e)[:16]}'
    return e

def _supports(grade: str, refs: Sequence[Mapping]) -> bool:
    est = {r.get('establishes') for r in refs if r.get('holds')}
    if grade == 'iff':
        return 'iff' in est or {'sufficient', 'necessary'} <= est
    if grade in ('sufficient', 'exact-sufficient'):
        return bool(est & {'sufficient', 'iff'})
    if grade == 'necessary':
        return bool(est & {'necessary', 'iff'})
    if grade == 'exact':
        return 'iff' in est or {'sufficient', 'necessary'} <= est
    return False

def validate(e: Mapping, extent: Mapping | None=None, inhabitants: Mapping | None=None) -> Verdict:
    """THE ENTRY'S VERDICT (kind "datasheet-entry"): every required field present; a declared consumer class on every
    observable-state row and at least one row; the admission grade known and supported by holding certificates; no
    one-sided certificate read as two-sided; no failed certificate backing a positive claim; every certificate anchored
    and every reference resolved; no decision consumer on an architectural-map component; at least one nonclaim.
    Every count it compares is emitted; the notes name each failure's location. `extent` (DS1): the extent table's dict,
    passed by the caller; with it an outer row's head read two-sided counts in "no one-sided certificate read as
    two-sided" and `EXTENT_CLAIMS` are appended (the module docstring's refusal rule). `inhabitants` (DS1): the inhabitant
    table's dict; its classes are emitted as counts and no predicate changes. With neither, the verdict is v1's."""
    where = []
    missing = 0
    for sect, keys in REQUIRED.items():
        node = e if sect == '' else e.get(sect)
        if not isinstance(node, Mapping):
            missing += len(keys)
            where.append(f"{sect or 'entry'}: absent")
            continue
        for k in keys:
            if k not in node or (node[k] in (None, '') and (not (sect == 'admission' and k == 'certificates'))):
                missing += 1
                where.append(f"{sect or 'entry'}.{k}: missing")
    certs = [c for c in e.get('certificates') or [] if isinstance(c, Mapping)]
    by_id = {c.get('id'): c for c in certs}
    dup_ids = len(certs) - len(by_id)
    unanchored = sum((int(not _anchored(c) or c.get('type') not in REF_TYPES) for c in certs))
    bad_est = sum((int(c.get('establishes') not in ESTABLISHES) for c in certs))
    one_sided_two = sum((int(c.get('kind') in ONE_SIDED and c.get('establishes') in ('iff', 'necessary')) for c in certs))
    failed_backing = sum((int(not c.get('holds') and c.get('establishes') != 'refutes') for c in certs))
    sample_backing = sum((int(c.get('kind') in EVIDENCE_KINDS and c.get('holds') and (c.get('establishes') in GRADES)) for c in certs))
    held_refutes = sum((int(c.get('holds') and c.get('establishes') == 'refutes' and (c.get('type') != 'record')) for c in certs))
    if dup_ids:
        where.append(f'{dup_ids} duplicate certificate id(s)')
    for c in certs:
        if c.get('establishes') not in ESTABLISHES:
            where.append(f"certificate {c.get('id')}: establishes {c.get('establishes')!r} unknown")
        if c.get('holds') and c.get('establishes') == 'refutes' and (c.get('type') != 'record'):
            where.append(f"certificate {c.get('id')}: holds and is cited as a refutation")
        if c.get('kind') in ONE_SIDED and c.get('establishes') in ('iff', 'necessary'):
            where.append(f"certificate {c.get('id')}: one-sided kind {c.get('kind')} labelled {c.get('establishes')}")
        if not c.get('holds') and c.get('establishes') != 'refutes':
            where.append(f"certificate {c.get('id')}: fails and is cited as {c.get('establishes')}")
        if c.get('kind') in EVIDENCE_KINDS and c.get('holds') and (c.get('establishes') in GRADES):
            where.append(f"certificate {c.get('id')}: a holding sample ({c.get('kind')}) cited as {c.get('establishes')}")
        if not _anchored(c):
            where.append(f"certificate {c.get('id')}: unanchored")
    unresolved = 0

    def refs(ids, at):
        nonlocal unresolved
        out = []
        for i in ids or []:
            if i not in by_id:
                unresolved += 1
                where.append(f'{at}: certificate {i} not declared')
            else:
                out.append(by_id[i])
        return out
    adm = e.get('admission') if isinstance(e.get('admission'), Mapping) else {}
    grade = adm.get('grade')
    grade_known = int(grade in GRADES)
    if not grade_known:
        where.append(f'admission.grade {grade!r} unknown')
    adm_refs = refs(adm.get('certificates'), 'admission')
    adm_supported = int(grade_known and _supports(grade, adm_refs))
    if grade_known and (not adm_supported):
        est = sorted({r.get('establishes') for r in adm_refs if r.get('holds')})
        where.append(f'admission claims {grade!r}; its holding certificates establish only {est}')
    rows = [r for r in e.get('observable_state') or [] if isinstance(r, Mapping)]
    undeclared = 0
    unsupported_rows = 0
    for i, r in enumerate(rows):
        if not str(r.get('consumer_class', '')).strip() or r.get('consumer_kind') not in CONSUMER_KINDS:
            undeclared += 1
            where.append(f"observable_state[{i}]: consumer class {r.get('consumer_class')!r} of kind {r.get('consumer_kind')!r} not declared")
        if r.get('grade') not in STATE_GRADES or not str(r.get('required_state', '')).strip():
            unsupported_rows += 1
            where.append(f"observable_state[{i}]: grade {r.get('grade')!r} or required state missing")
        elif not _supports(r.get('grade'), refs(r.get('certificates'), f'observable_state[{i}]')):
            unsupported_rows += 1
            where.append(f"observable_state[{i}]: grade {r.get('grade')!r} not supported by its certificates")
    declared = len(rows) - undeclared
    comp = e.get('component') if isinstance(e.get('component'), Mapping) else {}
    grain_known = int(comp.get('grain') in GRAINS)
    if not grain_known:
        where.append(f"component.grain {comp.get('grain')!r} unknown")
    arch_decision = 0
    if comp.get('grain') == 'architectural-map':
        arch_decision = sum((int(r.get('consumer_kind') in DECISION_CONSUMERS) for r in rows))
        if arch_decision:
            where.append('an architectural-map component carries a decision consumer (a per-unit decision claim)')
    for i, p in enumerate(e.get('premises') or []):
        if not isinstance(p, Mapping) or p.get('status') not in PREMISE_STATUS or (not p.get('statement')):
            missing += 1
            where.append(f'premises[{i}]: status or statement missing')
    n_non = sum((int(bool(str(x).strip())) for x in e.get('nonclaims') or []))
    if not n_non:
        where.append('nonclaims: none declared')
    schema_ok = int(e.get('schema') == SCHEMA)
    if not schema_ok:
        where.append(f"schema {e.get('schema')!r} is not {SCHEMA}")
    ext = None
    if extent is not None:
        ext = _extent_reads(certs, rows, _extent_table(extent), where)
        one_sided_two += ext['outer_heads_read_two_sided']
    inh = None
    if inhabitants is not None:
        inh = dict.fromkeys(INHABITANT_CLASSES + ('no_witness', 'no_entry'), 0)
        for per in inhabitant_classes(e, inhabitants).values():
            for cl in per.values():
                for k in ['no_entry'] if cl == 'no entry' else cl or ['no_witness']:
                    inh[k] += 1
    em = {'missing_fields': Fraction(missing), 'schema_matches': Fraction(schema_ok), 'consumer_classes': Fraction(declared), 'undeclared_consumer_rows': Fraction(undeclared), 'unsupported_state_rows': Fraction(unsupported_rows), 'admission_grade_known': Fraction(grade_known), 'admission_supported': Fraction(adm_supported), 'one_sided_read_two_sided': Fraction(one_sided_two), 'failed_certificates_backing': Fraction(failed_backing), 'samples_backing': Fraction(sample_backing), 'holding_certificates_cited_as_refuting': Fraction(held_refutes), 'unanchored_certificates': Fraction(unanchored), 'unknown_establishes': Fraction(bad_est), 'duplicate_certificate_ids': Fraction(dup_ids), 'unresolved_references': Fraction(unresolved), 'grain_known': Fraction(grain_known), 'architectural_decision_claims': Fraction(arch_decision), 'nonclaims': Fraction(n_non), 'certificates': Fraction(len(certs))}
    claims = [('every required field present', 'missing_fields', '==', 0), ("the schema is this format's", 'schema_matches', '==', 1), ('at least one declared consumer class', 'consumer_classes', '>=', 1), ('every observable-state row names its consumer class', 'undeclared_consumer_rows', '==', 0), ("every observable-state row's grade supported", 'unsupported_state_rows', '==', 0), ('the admission grade is iff, sufficient or necessary', 'admission_grade_known', '==', 1), ('the admission grade is supported by holding certificates', 'admission_supported', '==', 1), ('no one-sided certificate read as two-sided', 'one_sided_read_two_sided', '==', 0), ('no failed certificate backs a positive claim', 'failed_certificates_backing', '==', 0), ('no holding sample backs a positive claim', 'samples_backing', '==', 0), ('no holding verdict cited as a refutation', 'holding_certificates_cited_as_refuting', '==', 0), ('every certificate anchored', 'unanchored_certificates', '==', 0), ('every certificate says what it establishes', 'unknown_establishes', '==', 0), ('certificate ids unique', 'duplicate_certificate_ids', '==', 0), ('every certificate reference resolved', 'unresolved_references', '==', 0), ('the grain is functional or architectural-map', 'grain_known', '==', 1), ('no decision consumer on an architectural-map component', 'architectural_decision_claims', '==', 0), ('at least one nonclaim', 'nonclaims', '>=', 1)]
    if ext is not None:
        em.update({k: Fraction(v) for k, v in ext.items()})
        claims += list(EXTENT_CLAIMS)
    if inh is not None:
        em.update({f'inhabitant_theorems_{k}': Fraction(v) for k, v in inh.items()})
    return decide(KIND, f"datasheet entry {e.get('id', '?')}", em, claims, notes='; '.join(where))

def issue(e: Mapping, extent: Mapping | None=None, inhabitants: Mapping | None=None) -> dict:
    """The entry with its verdict attached; a failing entry is REFUSED (`Refusal("datasheet-refused")`, its failing
    predicates and their locations named). With an extent table the validation record carries the table's tree it was
    validated against; with an inhabitant table, every Lean reference's theorem classes (`inhabitant_classes`)."""
    v = validate(e, extent=extent, inhabitants=inhabitants)
    if not v.holds:
        bad = [p.name for p in v.predicates if not p.holds]
        raise Refusal('datasheet-refused', f"{e.get('id', '?')}: {bad}; {v.notes}")
    out = dict(e)
    out['validation'] = {'kind': v.kind, 'holds': True, 'digest': digest(e), 'emitted': {k: str(x) for k, x in v.emitted.items()}}
    if extent is not None:
        out['validation']['extent_tree'] = dict(_extent_table(extent)['tree'])
    if inhabitants is not None:
        out['validation']['inhabitants'] = inhabitant_classes(e, inhabitants)
    return out

def _need(v: Verdict, what: str):
    if not v.holds:
        raise Refusal('source-verdict-fails', f'{what}: [{v.kind}] {v.theorem} fails; {v.notes}')

def _prov(provenance: Mapping | None, owner: str) -> dict:
    p = {'producer': '', 'owner': owner, 'date': '', 'parents': []}
    p.update(provenance or {})
    return p

def from_program(verdict: Verdict, program: Mapping, *, family: Mapping, subject: Mapping, observations: Sequence=(), rule_ties: Sequence=(), refuted: Sequence=(), records: Sequence[Mapping]=(), premises: Sequence[Mapping]=(), semantics: str='', nonclaims: Sequence[str]=(), provenance: Mapping | None=None) -> dict:
    """A RECOVERED SUMMARY PROGRAM (`deciding.summary_program`'s verdict and table) as a datasheet entry. The consumer
    is the complete greedy CHOICE on the declared family (the served answer); its required state is the retained
    factors' levels, and nothing else (no margin: the program preserves choices, not scores). Admission is SUFFICIENT:
    a member of the declared family; off the family nothing is claimed. `observations`: (rid, verdict) pairs of
    `program_reproduces` against an observation (a certified token table discharges the read premise); `rule_ties`:
    (rid, verdict) of `program_rule_tie` against a declared rule that HOLDS; `refuted`: (rid, verdict) of rule ties that
    FAIL (a refuted alternative, e.g. the task's XNOR)."""
    _need(verdict, 'the summary program')
    S = list(program['factors'])
    certs = [ref_verdict('program', verdict, 'sufficient', 'the program reproduces the served answer at every member')]
    for rid, v in observations:
        _need(v, rid)
        certs.append(ref_verdict(rid, v, 'binding', 'the observation (read premise) at every member'))
    for rid, v in rule_ties:
        _need(v, rid)
        certs.append(ref_verdict(rid, v, 'sufficient', 'the program equals the declared rule'))
    for rid, v in refuted:
        if v.holds:
            raise Refusal('refutation-holds', f'{rid}: a holding tie cannot refute')
        certs.append(ref_verdict(rid, v, 'refutes', 'the program is not this alternative'))
    certs += [dict(r) for r in records]
    state_ids = ['program'] + [rid for rid, _ in rule_ties]
    return entry(name=f"program/{family['name']}", kind='recovered-program', grain='functional', partition=family.get('partition', 'the declared product of finite factors'), subject=subject, source={'domain': family.get('domain', f"every member of {family['name']}"), 'semantics': semantics or "the banked statistic's served answer", 'family': family['name'], 'members': int(verdict.emitted.get('members', 0))}, admission={'grade': 'sufficient', 'statement': f"the input is a member of the declared family {family['name']}", 'certificates': ['program'], 'refusal_meaning': 'off the declared family nothing is claimed; it is not a refutation'}, observable_state=[{'consumer_class': 'complete greedy choice: the served answer on the declared family', 'consumer_kind': 'choice', 'required_state': f'the levels of {S}', 'grade': 'sufficient', 'certificates': state_ids, 'not_preserved': 'margins and scores (a choice consumer preserves no score)'}], update_law={'kind': 'static', 'statement': 'the table from the retained levels to the served answer', 'program': {'factors': S, 'table': dict(program['table'])}}, future_contract={'statement': 'every member of the declared family: the served answer equals the table at its retained levels', 'scope': 'the declared finite family; one decision, no continuation'}, premises=premises, certificates=certs, arithmetic={'semantics': semantics or 'the banked statistic (its binding to F_R and N is a premise unless certified)'}, nonclaims=list(nonclaims) or ['no statement about any architectural unit', 'no causal claim', 'nothing off the declared family'], provenance=_prov(provenance, 'tools/atlas_tools/recovered/deciding.py'))

def from_field(field, *, family: Mapping, subject: Mapping, threshold=0, ceiling: Verdict | None=None, tie: Verdict | None=None, records: Sequence[Mapping]=(), premises: Sequence[Mapping]=(), nonclaims: Sequence[str]=(), provenance: Mapping | None=None) -> dict:
    """AN INTERACTION FIELD (`deciding.CutField`) as a datasheet entry. Two consumers with different required state
    (Codex's consumer hierarchy): a VALUE consumer of the bounds (m, D, C, G) needs the whole field, per reference,
    composed BEFORE any bound is taken; the CHOICE consumer at the strict threshold needs only whether the ceiling
    clears (`ceiling`, a `deciding.uniform_cut` verdict, when given). Admission: the same assignments (product, member,
    retained set); fields on other assignments are refused by the kernel."""
    certs = [dict(r) for r in records]
    rows = [{'consumer_class': 'value consumer of the cut bounds m, D, C, G', 'consumer_kind': 'value', 'required_state': f'(f(c), own(b), src(b)) at all {len(field.own)} references b', 'grade': 'sufficient', 'certificates': [r['id'] for r in records] or []}]
    adm_ids = []
    if tie is not None:
        _need(tie, 'the field tie')
        certs.append(ref_verdict('field-tie', tie, 'sufficient', 'the field equals an independent route entry by entry'))
        rows[0]['certificates'] = ['field-tie']
        adm_ids.append('field-tie')
    if ceiling is not None:
        certs.append(ref_verdict('ceiling', ceiling, 'sufficient' if ceiling.holds else 'refutes', 'the uniform cut against the strict threshold'))
        if ceiling.holds:
            rows.append({'consumer_class': f'choice at the strict threshold r = {threshold}', 'consumer_kind': 'choice', 'required_state': 'C > r (one bit, every reference and every compatible regrouping)', 'grade': 'sufficient', 'certificates': ['ceiling']})
            adm_ids.append('ceiling')
    return entry(name=f"field/{family['name']}/{family.get('member', field.member)}", kind='interaction-field', grain='functional', partition=family.get('partition', 'the declared product of finite factors'), subject=subject, source={'domain': f"member {family.get('member', field.member)} of {family['name']}, retained set {family.get('S', field.S)}", 'semantics': family.get('semantics', 'the banked statistic')}, admission={'grade': 'sufficient', 'statement': "the same product, member and retained set (the field's assignments)", 'certificates': adm_ids, 'refusal_meaning': 'fields on other assignments do not compose; nothing is claimed for them'}, observable_state=rows, update_law={'kind': 'linear', 'statement': "the field is linear in f: fields on the same assignments add entry by entry before m, D, C, G are taken; the bounds do not add (Codex's zero_gap_does_not_compose)"}, future_contract={'statement': 'm, D, C and G of any sum of fields on these assignments are read from the summed field', 'scope': 'the declared assignments; one member, one retained set'}, premises=premises, certificates=certs, arithmetic={'semantics': family.get('semantics', 'the banked statistic, exact')}, nonclaims=list(nonclaims) or ['the bounds of a sum are not the sum of the bounds', 'no statement about any architectural unit'], provenance=_prov(provenance, 'tools/atlas_tools/recovered/deciding.py'))

def from_block_contract(contract, *, subject: Mapping, contract_ref: Mapping | None=None, license: Verdict | None=None, records: Sequence[Mapping]=(), premises: Sequence[Mapping]=(), nonclaims: Sequence[str]=(), provenance: Mapping | None=None) -> dict:
    """A REUSABLE BLOCK CONTRACT (`blockwise.BlockContract`, or its `summary()` as banked) as a datasheet entry. Its
    grain is ARCHITECTURAL-MAP: it certifies one block's map S_in -> Z_out and claims no decision; its consumer is the
    next block's input interface. Admission is SUFFICIENT: `blockwise.license` (same weights, semantics covered, the
    occurrence inside the input interface)."""
    s = contract.summary() if hasattr(contract, 'summary') else dict(contract)
    certs = [dict(r) for r in records]
    if hasattr(contract, 'verdict'):
        _need(contract.verdict, f"block {s['block']}'s contract")
        certs.append(ref_verdict('contract', contract.verdict, 'sufficient', 'the block maps S_in into Z_out'))
    elif contract_ref is not None:
        certs.append(dict(contract_ref, id='contract'))
    else:
        raise Refusal('contract-unanchored', 'a banked contract needs its record reference')
    adm = ['contract']
    if license is not None:
        certs.append(ref_verdict('license', license, 'sufficient' if license.holds else 'refutes', 'the contract licensed at a new occurrence'))
        if license.holds:
            adm.append('license')
    return entry(name=f"block-contract/{s['block']}/{s['weights'][:12]}", kind='block-contract', grain='architectural-map', partition=f"the block chain; block {s['block']}", subject=subject, source={'domain': f"the input set S_in (forms digest {s['S_in']})", 'semantics': s['semantics']}, admission={'grade': 'sufficient', 'statement': "the same block weights, the semantics covered, and the occurrence's input inside S_in (by digest or by the slab-box interface's supports)", 'certificates': adm, 'refusal_meaning': 'a refused license sends the occurrence to a run; it refutes nothing'}, observable_state=[{'consumer_class': f"the next block's input interface (block {s['block'] + 1})", 'consumer_kind': 'interface', 'required_state': f"the output forms Z_out (digest {s['Z_out']})" + ('' if not s.get('Pi_out') else ' and the interface Pi_out'), 'grade': 'sufficient', 'certificates': ['contract']}], update_law={'kind': 'block-map', 'statement': f"{s['shape']}; options {json.dumps(s.get('options', {}), sort_keys=True)}"}, future_contract={'statement': 'every input in S_in is mapped by the block into Z_out; a chain of licensed contracts decides an occurrence as it decided its own input', 'scope': 'this block, these weights, this semantics'}, premises=premises, certificates=certs, arithmetic={'semantics': s['semantics']}, nonclaims=list(nonclaims) or ['no decision attribution to this block', 'a contract is a certified map, not a component of the decision'], provenance=_prov(provenance, 'tools/atlas_tools/recovered/blockwise.py'))

def from_edit(edit, *, subject: Mapping, hazard: Sequence[int], mass_cap=None, preservation: Sequence=(), records: Sequence[Mapping]=(), premises: Sequence[Mapping]=(), nonclaims: Sequence[str]=(), provenance: Mapping | None=None) -> dict:
    """A CERTIFIED READOUT EDIT (`readout.edit_certificate`'s verdict, or its banked reference) as a datasheet entry.
    The component is the edited readout. Admission is SUFFICIENT and covers the breach domain: every state entering
    the final norm. Consumers: the greedy readout (choice) needs only the edited rows of H and the unchanged rows;
    the sampled readout (score-vector) needs the mass cap when given."""
    certs = [dict(r) for r in records]
    e_ref = ref_verdict('edit', edit, 'sufficient', 'readout-edit') if isinstance(edit, Verdict) else dict(edit, id='edit')
    if not e_ref.get('holds'):
        raise Refusal('source-verdict-fails', 'the edit certificate fails')
    certs.append(e_ref)
    rows = [{'consumer_class': "greedy readout on the final norm's whole image", 'consumer_kind': 'choice', 'required_state': f'the rows of H ({len(hazard)} tokens) as edited and every other row bit for bit', 'grade': 'sufficient', 'certificates': ['edit']}]
    if mass_cap is not None:
        m_ref = ref_verdict('mass-cap', mass_cap, 'sufficient') if isinstance(mass_cap, Verdict) else dict(mass_cap, id='mass-cap')
        certs.append(m_ref)
        if m_ref.get('holds'):
            rows.append({'consumer_class': 'sampled readout at the declared temperature', 'consumer_kind': 'score-vector', 'required_state': "each token of H's mass cap over the image", 'grade': 'sufficient', 'certificates': ['mass-cap']})
    for i, p in enumerate(preservation):
        certs.append(dict(p, id=p.get('id', f'preserved-{i}')) if isinstance(p, Mapping) else ref_verdict(f'preserved-{i}', p, 'sufficient'))
    budget = e_ref.get('emitted', {}).get('logit_budget', '')
    return entry(name=f"readout-edit/{subject.get('model', '?')}", kind='readout-edit', grain='functional', partition="the readout's rows (the declared hazard set H against every other row)", subject=subject, source={'domain': 'the breach domain at the readout grain: every residual entering the final norm (R^D)', 'semantics': 'the real readout map on the declared set (exact rationals)', 'hazard': list(hazard)}, admission={'grade': 'sufficient', 'statement': 'any state entering the final norm', 'certificates': ['edit'], 'refusal_meaning': 'a refused edit certificate eliminates nothing; it refutes nothing'}, observable_state=rows, update_law={'kind': 'static', 'statement': 'R2 = R with the rows of H replaced; the final norm and every other row unchanged'}, future_contract={'statement': 'no token of H is the greedy output from any state entering the final norm, by the certified lead; every greedy decision outside H unchanged', 'scope': "the edited copy's readout", 'reopening_budget': budget}, premises=premises, certificates=certs, arithmetic={'semantics': 'the real readout map (no native deployment class)'}, nonclaims=list(nonclaims) or ['H is declared by rule, not by meaning', 'no statement about any prompt reaching a state'], provenance=_prov(provenance, 'tools/atlas_tools/recovered/readout.py'))

def from_behavior(verdict: Verdict, *, subject: Mapping, family: Mapping, predicate: Sequence, records: Sequence[Mapping]=(), premises: Sequence[Mapping]=(), nonclaims: Sequence[str]=(), provenance: Mapping | None=None) -> dict:
    """A BEHAVIOR PREDICATE (`behaviors.behavior_verdict`) as a datasheet entry. Pair and top-1 predicates are CHOICE
    consumers, a set-mass comparison a PREDICATE consumer; the relative box is invariant to a common shift, so an
    absolute read is out of its scope. Admission is SUFFICIENT: the declared input set."""
    _need(verdict, 'the behavior predicate')
    kind = predicate[0]
    ck = 'choice' if kind in ('pair', 'top1') else 'predicate'
    certs = [ref_verdict('behavior', verdict, 'sufficient', f'{kind} on the declared input set')] + [dict(r) for r in records]
    return entry(name=f"behavior/{family['name']}/{kind}", kind='behavior-predicate', grain='functional', partition=family.get('partition', 'the declared input set'), subject=subject, source={'domain': family.get('domain', 'the declared input set'), 'semantics': 'F_R' if verdict.kind == 'behavior-predicate' else 'the native class N'}, admission={'grade': 'sufficient', 'statement': f"the input lies in the declared set of {family['name']}", 'certificates': ['behavior'], 'refusal_meaning': 'a refused predicate is undecided at this budget; it refutes nothing'}, observable_state=[{'consumer_class': f'the {kind} predicate {list(predicate[1:])}', 'consumer_kind': ck, 'required_state': 'the logits relative to the reference (a common shift is not observed)', 'grade': 'sufficient', 'certificates': ['behavior']}], update_law={'kind': 'static', 'statement': "the predicate read on the enclosure of the program's logits"}, future_contract={'statement': 'every input of the declared set satisfies the predicate', 'scope': 'the declared input set; one read'}, premises=premises, certificates=certs, arithmetic={'semantics': certs[0]['kind']}, nonclaims=list(nonclaims) or ['no absolute logit read', 'no statement about any architectural unit'], provenance=_prov(provenance, 'tools/atlas_tools/recovered/behaviors.py'))

def from_reverse(verdict, *, subject: Mapping, point: Mapping, records: Sequence[Mapping]=(), premises: Sequence[Mapping]=(), nonclaims: Sequence[str]=(), provenance: Mapping | None=None) -> dict:
    """A REVERSE-BOUND VERDICT (`reverse.certify_reverse`'s verdict, or its banked reference) as a datasheet entry: the
    greedy choice at the read position against every rival. Admission is SUFFICIENT: the declared point (or ball)."""
    r = ref_verdict('reverse', verdict, 'sufficient', "every rival's lower margin > 0") if isinstance(verdict, Verdict) else dict(verdict, id='reverse')
    if not r.get('holds'):
        raise Refusal('source-verdict-fails', 'the reverse bound is refused at this point')
    certs = [r] + [dict(x) for x in records]
    return entry(name=f"reverse/{point['name']}", kind='decision-certificate', grain='functional', partition='the declared input point and every rival token', subject=subject, source={'domain': point.get('domain', f"the point {point['name']}"), 'semantics': point.get('semantics', 'F_R')}, admission={'grade': 'sufficient', 'statement': f"the input is the declared point {point['name']}", 'certificates': ['reverse'], 'refusal_meaning': 'a refused bound leaves the decision undecided; it refutes nothing'}, observable_state=[{'consumer_class': 'greedy choice at the read position against every rival', 'consumer_kind': 'choice', 'required_state': f"the served token {point.get('top', '?')}", 'grade': 'sufficient', 'certificates': ['reverse']}], update_law={'kind': 'static', 'statement': "the program's served token at the point"}, future_contract={'statement': 'the declared semantics serves the certified token at the point', 'scope': 'one point, one read'}, premises=premises, certificates=certs, arithmetic={'semantics': point.get('semantics', 'F_R')}, nonclaims=list(nonclaims) or ['no statement off the point', 'no statement about any architectural unit'], provenance=_prov(provenance, 'tools/atlas_tools/recovered/reverse.py'))

def from_codex(sheet: Mapping, *, commit: str, path: str, sha256: str, lean: Sequence[Mapping], admission_refs: Sequence[str], state_rows: Sequence[Mapping], grade: str | None=None, premises: Sequence[Mapping]=(), provenance: Mapping | None=None) -> dict:
    """One of Codex's COMPONENT_DATASHEET.json files in this format. `lean`: the `ref_lean` references of the theorem
    families the sheet rests on; `admission_refs`: their ids establishing the admission; `state_rows`: the declared
    consumer rows (consumer class, kind, required state, grade, certificate ids) read from the sheet's classification
    or observable state. The admission grade is `grade` when given, else "iff" where the sheet states a point iff
    (`point_iff`) and "sufficient" otherwise (the conservative reading of prose). `premises`: the sheet's premises,
    typed by the caller."""
    adm = sheet.get('admission') or sheet.get('necessity_admission') or {}
    if grade is None:
        grade = 'iff' if 'point_iff' in adm else 'sufficient'
    src = sheet.get('source_family') or sheet.get('original_source') or {}
    law = sheet.get('operating_law') or {}
    fut = sheet.get('future_contract') or {}
    certs = [ref_record('sheet', f'{path}@{commit}', sha256, "Codex's datasheet as committed")] + [dict(r) for r in lean]
    stmt = adm.get('point_iff') or adm.get('necessity') or adm.get('choice') or adm.get('kernel_condition') or json.dumps(adm)[:400]
    return entry(name=f"codex/{sheet.get('id', '?')}", kind=str(sheet.get('kind', 'component')), grain='functional', partition="the declared source family's record roles", subject={'source': 'constructed source family (Codex)', 'commit': commit}, source={'domain': json.dumps(src, sort_keys=True)[:600], 'semantics': (sheet.get('arithmetic') or {}).get('doctrine') or (sheet.get('arithmetic') or {}).get('formal', 'exact reals')}, admission={'grade': grade, 'statement': str(stmt), 'certificates': list(admission_refs), 'refusal_meaning': adm.get('refusal_meaning') or adm.get('scope') or 'blocks this method; not an impossibility'}, observable_state=[dict(r) for r in state_rows], update_law={'kind': 'append-read', 'statement': json.dumps(law, sort_keys=True)[:800]}, future_contract={'statement': str(fut.get('equivalence') or fut.get('iff_scope') or json.dumps(fut)[:400]), 'scope': str(fut.get('grammar') or fut.get('same_history') or 'every supplied finite word')}, premises=premises, certificates=certs, arithmetic={'semantics': 'exact reals', 'native': (sheet.get('arithmetic') or {}).get('native') or (sheet.get('arithmetic') or {}).get('native_correspondence', '')}, nonclaims=list(sheet.get('nonclaims') or []), provenance=_prov(provenance, 'Codex (Lean, codex/future-admission-lean)'), authority=str(sheet.get('authority', 'WORKING_DRAFT')))
COMPOSE_SCHEMA = 'recovered-datasheet-composition/v1'
SIDES = ('input', 'output')
STARTS = ('ideal', 'bridged', 'realized')
READS = ('score', 'gap')
KEY_ROLES = ('rho_p', 'rho_c', 'sens', 'eps')
PARTS = ('producer', 'bridge', 'consumer')
CONTAINMENT_KINDS = ('contract-license',)
SEPARABLE = RECOVERED + 'bound_of_separable'
RESIDUAL_FROM = RECOVERED + 'DefectSimulation.accumulation_from'
RESIDUAL_TRIANGLE = RECOVERED + 'DefectSimulation.accumulation_from_triangle'
RESIDUAL_OUTPUT = 'BridgeResidual.output_bridge'
FIDELITY_OWNERS = (RESIDUAL_FROM, RECOVERED + 'DefectSimulation.accumulation', RECOVERED + 'SoundBand.WeightedChain.chain_accumulation', RECOVERED + 'SoundBand.ChainPass.on_region', RECOVERED + 'SoundBand.ChainPass.sound', RECOVERED + 'ModeFidelity.accumulation', RECOVERED + 'DefectReference.accumulation')
JOINT_OWNERS = (RECOVERED + 'SharedProjectionTransport.original_graph', RECOVERED + 'SharedProjectionTransport.native_quotient_chart_graph', RECOVERED + 'SharedProjectionTransport.slab_box_residual_bound', RECOVERED + 'DecidingComposition.SourceCeiling.joined_centered_native_lower')

def part_digest(x: Mapping) -> str:
    """The sha256 of a port row's or an interface's canonical JSON: what a containment certificate binds."""
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')).hexdigest()

def ref_containment(rid: str, v, port: Mapping, interface: Mapping, start: str='ideal', establishes: str='sufficient', role: str='') -> dict:
    """A containment verdict (`blockwise.license`'s `contract-license`) as a bridge certificate, BOUND to the producer's
    port row and the consumer's interface by their digests. `start`: which start it covers -- "ideal" (the producer's
    ideal output: port coverage, S-DS2.1), "bridged" (the read-back realized output, the input-side residual's hts) or
    "realized" (the producer's realized output, the output-side residual's)."""
    if start not in STARTS:
        raise Refusal('unknown-start', f'{start!r}: one of {STARTS}')
    r = ref_verdict(rid, v, establishes, role or f'containment of the {start} start')
    r['binds'] = {'port': part_digest(port), 'interface': part_digest(interface), 'start': start}
    return r

def bridge(bid: str, side: str, port: Mapping, interface: Mapping, certificates: Sequence[Mapping], keys: Mapping | None=None, decision: Mapping | None=None) -> dict:
    """S-DS2.0, THE BRIDGE: its id and SIDE ("input": it reads the producer's output into the consumer's start; "output":
    it acts on the consumer's observation), the producer's PORT (one of its observable-state rows, as written there), the
    consumer's INTERFACE (its admission, as written), its certificates, and `keys`: for each of rho_p (the producer's
    residual), rho_c (the consumer's band at its own start), sens (the consumer's sensitivity) and eps (the bridge's own
    bound), [part, certificate id, emitted key] naming the exact value a holding certificate of that part emits.
    `decision`: {"read": "score" | "gap", "margin": [part, certificate id, emitted key]} for a composed choice. Its id is
    `<bid>/<the first 16 hex of its canonical digest>`, as an entry's. Nothing is checked here: `compose` decides."""
    b = {'side': side, 'port': dict(port), 'interface': dict(interface), 'certificates': [dict(c) if isinstance(c, Mapping) else c for c in certificates]}
    if keys is not None:
        b['keys'] = {k: list(v) for k, v in dict(keys).items()}
    if decision is not None:
        b['decision'] = dict(decision)
    b['id'] = f'{bid}/{digest(b)[:16]}'
    return b

def _refuse(contract: str, detail: str):
    raise Refusal('composition-refused', f'{contract}: {detail}')

def _holding_lean(certs: Sequence[Mapping]) -> list:
    return [c for c in certs if c.get('type') == 'lean' and c.get('holds') and _anchored(c)]

def _cited(certs: Sequence[Mapping], owners: Sequence[str]) -> list:
    """The holding, anchored Lean references among `certs` that name one of `owners`."""
    return [c for c in _holding_lean(certs) if set(c.get('theorems') or []) & set(owners)]

def _theorems(certs: Sequence[Mapping]) -> set:
    return {t for c in _holding_lean(certs) for t in c.get('theorems') or []}

def _key_value(spec, parts: Mapping, role: str) -> Fraction:
    """The exact value a bridge key names: [part, certificate id, emitted key] on a HOLDING, anchored certificate."""
    if not (isinstance(spec, (list, tuple)) and len(spec) == 3 and (spec[0] in PARTS)):
        _refuse('residual-keys', f'{role}: {spec!r} is not [part, certificate id, emitted key] with part one of {PARTS}')
    part, cid, key = spec
    hit = [c for c in parts[part] if c.get('id') == cid]
    if len(hit) != 1 or not hit[0].get('holds') or (not _anchored(hit[0])):
        _refuse('residual-keys', f"{role}: the {part}'s certificate {cid!r} is not one holding, anchored certificate")
    em = hit[0].get('emitted') if isinstance(hit[0].get('emitted'), Mapping) else {}
    if key not in em:
        _refuse('residual-keys', f"{role}: the {part}'s certificate {cid!r} emits no {key!r}")
    try:
        return Fraction(str(em[key]))
    except (ValueError, ZeroDivisionError):
        _refuse('residual-keys', f'{role}: {em[key]!r} is not an exact value')

def _decision_owners(side: str, read: str, start_zero: bool) -> list:
    """The theorem sets a composed decision rests on (any one set, every theorem of it cited)."""
    if side == 'output':
        return [(RECOVERED + ('firstMax_stable' if read == 'score' else 'firstMax_stable_of_gaps'),)]
    if read == 'score':
        alts = [(RECOVERED + 'DefectSimulation.decision_agreement_from',)]
        return alts + ([(RECOVERED + 'DefectSimulation.decision_agreement',)] if start_zero else [])
    alts = [(RECOVERED + 'DefectSimulation.decision_agreement_of_gaps_from',), (RECOVERED + 'firstMax_stable_of_gaps', RESIDUAL_FROM)]
    return alts + ([(RECOVERED + 'DefectSimulation.decision_agreement_of_gaps',)] if start_zero else [])

def compose(producer: Mapping, consumer: Mapping, bridge: Mapping, *, extent: Mapping | None=None, inhabitants: Mapping | None=None, exact: bool=False, name: str='', date: str='', made_by: str='datasheet.compose', source=None, frontier: Sequence[Mapping]=()) -> dict:
    """THE COMPOSED DATASHEET (DS2): the producer's port into the consumer's interface through the bridge, checked
    contract by contract (the module docstring's order) and issued through `issue` with the same tables (the composed
    entry carries every part's certificates, renamed `producer:<id>`, `bridge:<id>`, `consumer:<id>`, so the extent
    claims of every part are re-checked). `exact`: ask the parts' own grades for the composed entry (else every composed
    grade is "sufficient": the coverage certificate is one-sided); it needs rho = 0 and, on one original, a joint
    certificate. `source` and `frontier`: a `topology_recovery_graph.Source` and a frontier of its functional components
    holding both parts' components (named on each subject as `component`), delegated to `Source.frontier`. `date`: the
    composition's, by default the later of its parts' dates."""
    P, C, B = (producer, consumer, bridge)
    if not all((isinstance(x, Mapping) for x in (P, C, B))) or not all((isinstance(B.get(k), want) for k, want in (('id', str), ('port', Mapping), ('interface', Mapping), ('certificates', list)))):
        _refuse('bridge', 'a bridge is {id, side, port, interface, certificates[, keys, decision]} (S-DS2.0)')
    for part, x in (('producer', P), ('bridge', B), ('consumer', C)):
        if not str(x.get('id', '')).endswith('/' + digest(x)[:16]):
            _refuse('plan', f"the {part}'s id {x.get('id')!r} is not its content's digest (an edit after the id)")
    side = B.get('side')
    if side not in SIDES:
        _refuse('residual-side', f"the bridge {B['id']!r} names side {side!r}: input (it reads the producer's output into the consumer's start: accumulation_from) or output (it acts on the consumer's observation: the output-side triangle)")
    pc, cc = (P.get('component') or {}, C.get('component') or {})
    pn, cn = (pc.get('name', '?'), cc.get('name', '?'))
    port_d, int_d = (part_digest(B['port']), part_digest(B['interface']))
    if port_d not in {part_digest(r) for r in P.get('observable_state') or []} or int_d != part_digest(C.get('admission') or {}):
        _refuse('ports', f"Incompatible component ports: {pn} -> {cn} (the bridge's port is not one of the producer's observable-state rows, or its interface is not the consumer's admission)")
    pa = P.get('arithmetic') if isinstance(P.get('arithmetic'), Mapping) else {}
    ca = C.get('arithmetic') if isinstance(C.get('arithmetic'), Mapping) else {}
    for k in sorted(set(pa) & set(ca) - {'semantics'}):
        if pa[k] != ca[k]:
            _refuse('policy', f'Incompatible {k} contract')
    psub = pc.get('subject') if isinstance(pc.get('subject'), Mapping) else {}
    csub = cc.get('subject') if isinstance(cc.get('subject'), Mapping) else {}
    topo = None
    if source is not None:
        try:
            topo = source.frontier(list(frontier))
        except ValueError as exc:
            _refuse('source', str(exc))
        pid, cid = (psub.get('component'), csub.get('component'))
        if pid not in topo['schedule'] or cid not in topo['schedule']:
            _refuse('source', "a part's subject names no component of the checked frontier")
        if not any((x['source'] == pid and x['target'] == cid for x in topo['edges'])):
            _refuse('ports', f"Incompatible component ports: {pn} -> {cn} (no wire of the frontier runs from the producer's component to the consumer's)")
    certs = [dict(c) for c in B['certificates'] if isinstance(c, Mapping)]
    parts = {'producer': [c for c in P.get('certificates') or [] if isinstance(c, Mapping)], 'bridge': certs, 'consumer': [c for c in C.get('certificates') or [] if isinstance(c, Mapping)]}
    held, cover = ({s: [] for s in STARTS}, {s: [] for s in STARTS})
    for c in certs:
        if not (c.get('kind') in CONTAINMENT_KINDS and c.get('type') in ('kernel-verdict', 'banked-verdict') or (c.get('type') == 'lean' and SEPARABLE in (c.get('theorems') or []))):
            continue
        b = c.get('binds') if isinstance(c.get('binds'), Mapping) else {}
        s = b.get('start', 'ideal')
        if s in STARTS and c.get('holds') and _anchored(c):
            held[s].append(c)
            if b.get('port') == port_d and b.get('interface') == int_d:
                cover[s].append(c)
    if not cover['ideal']:
        if held['ideal']:
            _refuse('port-unbound', f"{len(held['ideal'])} holding containment verdict(s) bind another port or interface than this bridge's")
        _refuse('port-coverage', f"no holding containment verdict covers {pn}'s port by {cn}'s admission (the owned kind is contract-license from blockwise.license, or a Lean reference to bound_of_separable; a dict or a boolean is never a certificate)")
    ps, cs = (str(pa.get('semantics', '')), str(ca.get('semantics', '')))
    keys = B.get('keys') if isinstance(B.get('keys'), Mapping) else None
    if ps == cs:
        sem = ps
    elif ps == 'F_R' and cs.startswith('N:') or (cs == 'F_R' and ps.startswith('N:')):
        sem = 'F_R'
    elif _cited(certs, FIDELITY_OWNERS) and keys is not None:
        sem = f"{ps} -> {cs} (the crossing bound by the fidelity law at {B['id']})"
    else:
        _refuse('dialect', f'{ps!r} into {cs!r}: equal semantics compose, N:<digest> meets F_R at F_R, and any other pair needs the fidelity law for the crossing (a Lean reference to DefectSimulation.accumulation_from or a mode-aware owner) with its keys')
    declared = all((x.get('source') and x.get('box') for x in (psub, csub)))
    shared = not declared or (psub.get('source'), psub.get('box')) == (csub.get('source'), csub.get('box'))
    joint = _cited(certs, JOINT_OWNERS)
    if shared:
        if exact and (not joint):
            _refuse('shared-original', 'an exact or iff claim through port rectangles on one original needs a joint certificate (original_graph, native_quotient_chart_graph, slab_box_residual_bound or joined_centered_native_lower): the product of the ports is an outer enclosure (joint_subset_projections) and strictly loses (crossed_pair_not_realized)')
        for c in certs:
            if c.get('establishes') == 'refutes' and c.get('witness') != 'original':
                _refuse('shared-original', f"certificate {c.get('id')} refutes by a point of the port product (witness {c.get('witness') or 'undeclared'}): a product point is a witness only if an original attains it (SourceFaces.hull_attainment_iff); cite the original that attains it (witness: original)")
    resid = form = start = None
    if keys is not None:
        val = {r: _key_value(keys.get(r), parts, r) for r in KEY_ROLES}
        if any((v < 0 for v in val.values())):
            _refuse('residual-keys', f'a bound is negative: { {k: str(v) for k, v in val.items()}}')
        if side == 'input':
            start = val['rho_p'] + val['eps']
            resid = val['sens'] * start + val['rho_c']
            owner = 'DefectSimulation.accumulation_from_triangle' if _cited(certs, (RESIDUAL_TRIANGLE,)) else 'DefectSimulation.accumulation_from'
            form = f'sens * (rho_p + eps) + rho_c ({owner} at the start displacement rho_p + eps)'
        else:
            start = Fraction(0)
            resid = val['sens'] * val['rho_p'] + val['rho_c'] + val['eps']
            form = f'sens * rho_p + rho_c + eps ({RESIDUAL_OUTPUT})'
        second = 'bridged' if side == 'input' else 'realized'
        if not cover[second]:
            _refuse('residual-domain', f"no holding containment verdict bound to this port and interface covers the {second} start: the consumer's sensitivity is asked there (S-DS2.1 applied again)")
        if side == 'input':
            owners = (RESIDUAL_FROM,) if start > 0 else FIDELITY_OWNERS
            if not _cited(certs, (RESIDUAL_TRIANGLE, *owners)):
                _refuse('residual-owner', f'the start displacement rho_p + eps = {start} ' + ('needs DefectSimulation.accumulation_from or accumulation_from_triangle' if start > 0 else 'needs a fidelity owner'))
    if exact and resid not in (None, 0):
        _refuse('exact', f'a composition with residual {resid} is not exact: the exact case is rho = 0 through the identity port (ComponentWiring.serial_realizes)')
    drow = None
    dec = B.get('decision') if isinstance(B.get('decision'), Mapping) else None
    if dec is not None:
        read = dec.get('read')
        if read not in READS or resid is None:
            _refuse('decision-read', f"a composed decision names its read (score or gap), not {read!r}, and the bridge's keys give its band")
        m = _key_value(dec.get('margin'), parts, 'margin')
        bar = 2 * resid if read == 'score' else resid
        if not m > bar:
            _refuse('decision-band', f"the ideal margin {m} does not clear {('2W' if read == 'score' else 'W')} = {bar} at the composed band W = {resid} (a {read} read; the constant is sharp, {('firstMax_robust_iff' if read == 'score' else 'firstMax_gap_robust_iff')}: within the band some realized scores move the decision)")
        have = _theorems(certs)
        alts = _decision_owners(side, read, start == 0)
        if not any((set(a) <= have for a in alts)):
            _refuse('decision-owner', f'a composed {read} decision cites one of {[[_tail(t) for t in a] for a in alts]}')
        refs = [c for c in _holding_lean(certs) if set(c.get('theorems') or []) & {t for a in alts for t in a}]
        drow = {'consumer_class': str(dec.get('consumer_class') or 'the composed choice against every rival'), 'consumer_kind': 'choice', 'required_state': f'the ideal first maximum, kept within the composed band W = {resid}', 'grade': 'sufficient', 'certificates': [f"bridge:{c['id']}" for c in refs], 'read': read, 'band': str(resid), 'margin': str(m)}
    order = _extent_table(extent)['order'] if extent is not None else {x: i for i, x in enumerate(EXTENTS)}
    claims = {k: [c.get('extent') for c in v if c.get('type') == 'lean' and c.get('extent') not in (None, '')] for k, v in parts.items()}
    known = [x for v in claims.values() for x in v if x in order]
    ext = min(known, key=order.get) if claims['producer'] and claims['consumer'] and known else None
    pre = lambda part, i: f'{part}:{i}'
    carried = [dict(c, id=pre(part, c.get('id'))) for part in PARTS for c in parts[part]]
    supports = [pre('bridge', c['id']) for c in _cited(certs, FIDELITY_OWNERS + JOINT_OWNERS)]
    adm = dict(P.get('admission') or {})
    adm = {'grade': adm.get('grade') if exact else 'sufficient', 'statement': f"{adm.get('statement', '')}; and the producer's port inside the consumer's admission ({B['id']})", 'certificates': [pre('producer', i) for i in adm.get('certificates') or []] + [pre('bridge', c['id']) for c in cover['ideal']], 'refusal_meaning': 'a refused composition blocks this method; it refutes nothing'}
    rows = [dict(r, grade=r.get('grade') if exact else 'sufficient', certificates=[pre('consumer', i) for i in r.get('certificates') or []] + supports) for r in C.get('observable_state') or [] if isinstance(r, Mapping)] + ([drow] if drow else [])
    premises = [dict(p, id=pre(part, p.get('id', i))) for part, e in (('producer', P), ('consumer', C)) for i, p in enumerate(e.get('premises') or []) if isinstance(p, Mapping)]
    premises.append({'id': 'compose:coverage', 'status': 'discharged', 'statement': "the producer's port inside the consumer's admission (S-DS2.1): " + ', '.join((pre('bridge', c['id']) for c in cover['ideal']))})
    if resid is not None and side == 'input':
        premises.append({'id': 'compose:start', 'status': 'carried', 'statement': "the realized start reachable (ht); the ideal and the bridged starts in the consumer's domain (hs, hts: the containment verdicts); the start displacement at most rho_p + eps (the triangle at the producer's realized output, or the bridge's direct bound)"})
    if resid is not None and side == 'output':
        premises.append({'id': 'compose:triangle', 'status': 'typed', 'statement': f"the bridge's eps bounds its action on the consumer's realized observation and the consumer's sensitivity holds on the covered starts ({RESIDUAL_OUTPUT})"})
    if shared and (not joint):
        premises.append({'id': 'compose:outer', 'status': 'typed', 'statement': 'one original read through the port rectangles: an outer enclosure (joint_subset_projections); the product strictly loses (crossed_pair_not_realized); every composed grade capped at sufficient'})
    future = {'statement': f"{(C.get('future_contract') or {}).get('statement', '')} (composed through {B['id']}, the {side} side)", 'scope': f"{(P.get('future_contract') or {}).get('scope', '')}; then {(C.get('future_contract') or {}).get('scope', '')}"}
    if resid is not None:
        future.update(residual=str(resid), residual_form=form)
    if ext is not None:
        future['extent'] = ext
    plan = {'schema': COMPOSE_SCHEMA, 'parts': [P.get('id'), B['id'], C.get('id')], 'side': side, 'semantics': sem, 'residual': None if resid is None else str(resid), 'exact': bool(exact), 'shared_original': bool(shared), 'joint': bool(joint), 'extent': ext, 'frontier': None if topo is None else topo['id']}
    plan['id'] = 'datasheet-composition-' + digest(plan)
    nonclaims = list(dict.fromkeys([str(x) for x in (P.get('nonclaims') or []) + (C.get('nonclaims') or [])] + ["a composition restates its parts' and its bridge's certificates; it certifies nothing on its own"]))
    e = entry(name=name or f'composition/{pn}+{cn}', kind='composition', grain='architectural-map' if pc.get('grain') == cc.get('grain') == 'architectural-map' else 'functional', partition=f"{pc.get('partition', '')} -> {cc.get('partition', '')}", subject=dict(psub) if psub == csub else {'producer': dict(psub), 'consumer': dict(csub)}, source={'domain': (P.get('source') or {}).get('domain', ''), 'semantics': sem}, admission=adm, observable_state=rows, update_law={'kind': 'composition', 'side': side, 'statement': f"{(P.get('update_law') or {}).get('statement', '')} -> [{B['id']}] -> {(C.get('update_law') or {}).get('statement', '')}"}, future_contract=future, certificates=carried, arithmetic={'semantics': sem}, nonclaims=nonclaims, premises=premises, authority=P.get('authority') if P.get('authority') == C.get('authority') else 'WORKING_DRAFT', provenance={'producer': made_by, 'owner': 'tools/atlas_tools/recovered/datasheet.py', 'date': date or max((str((x.get('provenance') or {}).get('date', '')) for x in (P, C))), 'parents': [P.get('id'), B['id'], C.get('id')], 'plan': plan})
    return issue(e, extent=extent, inhabitants=inhabitants)

def validate_composition(e: Mapping, producer: Mapping, consumer: Mapping, bridge: Mapping, **kw) -> dict:
    """Library.validate_plan's rule at the datasheet: compose the parts again and compare the whole entry, its plan and
    its provenance included; a difference is refused ("Composition identity, provenance, or interface differs")."""
    fresh = compose(producer, consumer, bridge, **kw)
    if fresh != dict(e):
        _refuse('plan', 'Composition identity, provenance, or interface differs')
    return fresh

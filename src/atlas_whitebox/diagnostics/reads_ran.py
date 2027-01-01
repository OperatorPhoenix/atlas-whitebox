"""diagnostics/reads_ran.py -- THE READS-RAN COUNTER, as a toolbox capability.

WHAT IT IS FOR. A residual bar of the form `worst = max(worst, res)` is only a certificate over the
reads whose residual actually reached it. Two things silently defeat it, and both print 0.0:

  (a) NO READ RAN.  `route_forces` (constraints.py l.257-269) initializes `out, worst = {}, 0.0` and
      fans once per peer; an EMPTY peer set returns `worst = 0.0` having fanned nothing. This is the
      OWED_SURFACES cycle-52 F2 row.
  (b) READS RAN AND THEIR RESIDUALS WERE DISCARDED.  A caller that catches a refusal after some reads
      have already happened, and returns a record whose `worst` field still holds its initializer,
      contributes a SUBSTITUTED zero to the caller's max. `max` can never be raised by a zero, so the
      bar quietly narrows to the stratum that did not refuse. Measured instance: [313]'s
      `run_with_return` (return_plant.py l.784-793) -- see this module's `residual_coverage`.

In both cases 0.0 is the most reassuring number the code could possibly print. The counter below makes
the read count an OBSERVATION rather than an inference from call-site arithmetic, and
`residual_coverage` makes the bar's DENOMINATOR explicit beside the residual.

THE IDIOM, generalized. The e153 rung (`LIVING-ATLAS/e153_derived_reason.py` l.197-222) scoped a
counter over `reasoner.rules`'s module-global `recon_forward` / `from_weights_fan` for exactly one
pass, ad hoc. This is that instrument with the scope DECLARED rather than assumed: the caller names
the modules, the record prints which sites were instrumented, and a counter that found nothing to
patch REFUSES instead of reporting zero -- because "0 reads" and "0 sites" are the same number and
only one of them is a finding.

Restoration is unconditional (`finally`), single-threaded, and the wrappers call through unchanged --
nothing observed here alters what is computed.

ASCII only. Model-free: this module touches no weights and performs no forward of its own.
"""
from __future__ import annotations
import importlib
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Dict, Mapping, Sequence, Tuple, Union
from ..refusal import AtlasRefusal
RECON_NAME = 'recon_forward'
FAN_NAME = 'from_weights_fan'
DEFAULT_READ_NAMES: Tuple[str, ...] = (RECON_NAME, FAN_NAME)
SCOPE_COVERED = 'COVERED'
SCOPE_PARTIAL = 'PARTIAL_COVERAGE'
SCOPE_UNCOVERED = 'UNCOVERED'
SCOPE_VACUOUS_NO_READ = 'VACUOUS_NO_READ'
SCOPE_RESIDUAL_OPEN = 'RESIDUAL_OPEN'
SCOPE_STATUSES: Tuple[str, ...] = (SCOPE_COVERED, SCOPE_PARTIAL, SCOPE_UNCOVERED, SCOPE_VACUOUS_NO_READ, SCOPE_RESIDUAL_OPEN)

class ReadsRanRefusal(AtlasRefusal):
    """A reads-ran observation that could not be made, DECLINED with public fields rather than
    reported as a count of zero. The whole value of this instrument is that zero means something; a
    misdirected counter that returned zero would destroy exactly the distinction it exists to draw."""
    code = 'READS_RAN_NO_SITE'

@dataclass(frozen=True)
class ReadsRan:
    """An observed read count together with THE SCOPE IT WAS OBSERVED OVER. `sites` is the list of
    `module:attribute` targets that were actually instrumented -- a consumer comparing this against a
    derived count needs to know what was watched, not merely what was seen."""
    recons: int
    fans: int
    counts: Mapping[str, int]
    sites: Tuple[str, ...]

    def total(self) -> int:
        return int(sum(self.counts.values()))

    def matches(self, recons: int, fans: int) -> bool:
        """Exact agreement with a DERIVED pair. Exact, not approximate: a read either ran or not."""
        return self.recons == int(recons) and self.fans == int(fans)

def _resolve(target: Union[str, ModuleType]) -> ModuleType:
    if isinstance(target, ModuleType):
        return target
    if isinstance(target, str):
        try:
            return importlib.import_module(target)
        except ImportError as exc:
            raise ReadsRanRefusal(f'the read-counting target {target!r} is not importable ({exc}) -- a target that cannot be resolved would silently observe nothing', target=target) from exc
    raise ReadsRanRefusal(f'a read-counting target must be a module or a dotted module name, got {type(target).__name__}', target=repr(target))

class NativeReadCounter:
    """Count native reads by scoping counters over the toolbox's own read names in the DECLARED
    modules. Use as a context manager; the counts are readable during the block and are frozen into a
    `ReadsRan` by `record()`.

        with NativeReadCounter(rules_module) as counter:
            ...
        observed = counter.record()

    Wrapping is per (module, attribute): a module that binds the name at import time (`from ...
    import recon_forward`) resolves it through its own globals at call time, so patching the module
    the CALL LIVES IN is what counts that call. Patching the defining module instead would miss it --
    which is why the site list is printed on the record.

    A target with none of the names is a REFUSAL, not a zero."""

    def __init__(self, *targets: Union[str, ModuleType], names: Sequence[str]=DEFAULT_READ_NAMES) -> None:
        if not targets:
            raise ReadsRanRefusal('a read counter with no target observes nothing; name the module(s) whose calls should be counted', n_targets=0)
        self._targets = tuple((_resolve(t) for t in targets))
        self._names = tuple(names)
        if not self._names:
            raise ReadsRanRefusal('a read counter with no names observes nothing', n_names=0)
        self._saved: list = []
        self._sites: Tuple[str, ...] = ()
        self.counts: Dict[str, int] = {n: 0 for n in self._names}
        self._active = False

    @property
    def recons(self) -> int:
        return int(self.counts.get(RECON_NAME, 0))

    @property
    def fans(self) -> int:
        return int(self.counts.get(FAN_NAME, 0))

    @property
    def sites(self) -> Tuple[str, ...]:
        return self._sites

    def record(self) -> ReadsRan:
        return ReadsRan(self.recons, self.fans, dict(self.counts), self._sites)

    def __enter__(self) -> 'NativeReadCounter':
        if self._active:
            raise ReadsRanRefusal('this counter is already active; a re-entered counter would double-wrap its own wrappers and count each call twice', sites=self._sites)
        self.counts = {n: 0 for n in self._names}
        self._saved = []
        sites = []
        for module in self._targets:
            found = [n for n in self._names if hasattr(module, n)]
            if not found:
                raise ReadsRanRefusal(f'module {module.__name__!r} binds none of the read names {list(self._names)} -- counting it would report zero reads for a module that performs none of the calls being counted, which is indistinguishable from a pass that read nothing', module_name=module.__name__, names=tuple(self._names))
            for name in found:
                original = getattr(module, name)
                self._saved.append((module, name, original))
                setattr(module, name, self._make_wrapper(name, original))
                sites.append(f'{module.__name__}:{name}')
        self._sites = tuple(sites)
        self._active = True
        return self

    def _make_wrapper(self, name: str, original):
        counts = self.counts

        def wrapper(*a: Any, **k: Any):
            counts[name] = counts.get(name, 0) + 1
            return original(*a, **k)
        wrapper.__name__ = getattr(original, '__name__', name)
        wrapper.__doc__ = getattr(original, '__doc__', None)
        return wrapper

    def __exit__(self, *exc: Any) -> bool:
        for module, name, original in reversed(self._saved):
            setattr(module, name, original)
        self._saved = []
        self._active = False
        return False

@dataclass(frozen=True)
class ResidualCoverage:
    """A residual bar reported WITH its denominator.

    `reads_ran` is what the counter observed. `residuals_admitted` is how many of those reads had
    their residual folded into `worst` -- the caller's own count, because only the caller knows which
    of its records carried a measured residual and which carried an initializer. `substituted` is the
    gap, and a nonzero gap is the finding: the bar is a certificate over `residuals_admitted` reads,
    never over `reads_ran`."""
    status: str
    reads_ran: int
    residuals_admitted: int
    substituted: int
    worst: float
    bar: float

    @property
    def covered(self) -> bool:
        return self.status == SCOPE_COVERED

    @property
    def coverage(self) -> float:
        """The fraction of performed reads the bar actually saw. 0.0 when nothing ran (never 1.0 --
        a bar over nothing is not a bar met)."""
        return 0.0 if self.reads_ran == 0 else self.residuals_admitted / self.reads_ran

def residual_coverage(*, reads_ran: int, residuals_admitted: int, worst: float, bar: float=1e-09) -> ResidualCoverage:
    """Type a residual bar against the reads that were actually performed."""
    ran, admitted = (int(reads_ran), int(residuals_admitted))
    if ran < 0 or admitted < 0:
        raise ReadsRanRefusal(f'read counts must be non-negative, got reads_ran={ran} residuals_admitted={admitted}', reads_ran=ran, residuals_admitted=admitted)
    if admitted > ran:
        raise ReadsRanRefusal(f'{admitted} residuals were admitted to the bar but only {ran} reads ran -- a bar cannot see more residuals than there were reads; one of the two counts is wrong', reads_ran=ran, residuals_admitted=admitted)
    if ran == 0:
        status = SCOPE_VACUOUS_NO_READ
    elif admitted == 0:
        status = SCOPE_UNCOVERED
    elif admitted < ran:
        status = SCOPE_PARTIAL
    elif abs(float(worst)) >= float(bar):
        status = SCOPE_RESIDUAL_OPEN
    else:
        status = SCOPE_COVERED
    return ResidualCoverage(status, ran, admitted, ran - admitted, float(worst), float(bar))

def coverage_blind_verdict(worst: float, *, bar: float=1e-09) -> bool:
    """THE IMPOSTOR, kept here so a gate can plant it: the residual-alone verdict, which returns True
    on a vacuous bar, on a fully substituted bar, and on a genuinely closed one alike. It exists to be
    shown blind (napkin 20c proof-by-poison) and is never a verdict a consumer should trust."""
    return abs(float(worst)) < float(bar)

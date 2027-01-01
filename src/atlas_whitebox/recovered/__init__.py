"""recovered/ -- THE RECOVERED-COMPUTATION CERTIFICATE KERNEL (2026-10-31).

The executable side of the recovered-computation formalization (`mechanics/developments/
RECOVERED_COMPUTATION_FORMALIZATION.md`): exact, typed certificate methods with decisive predicates and emitted
values. Gated by `--recovered-certificates-check`; the transformer-primitive enclosures (`enclosures.py`) by
`--recovered-enclosures-check`; the box composer (`composer.py`) and the native contact bound (`native_bounds.py`) by
`--recovered-composer-check`; the free-algebra identity method (`noncommutative.py`) by
`--recovered-noncommutative-check`; the affine-form (zonotope) composer, its js32 native contacts and the
margin-Jacobian reader (`affine.py`) by `--recovered-affine-check` (`_check_recovered_affine.py`); the convolutional
composer (`convnet.py`: a declared residual convolutional program over boxes and affine forms, the native binary32
class N32 of `native_bounds.py`) by the same gate's cells 9-11; the deciding-set verdicts (FM.308-310) and their gauge
family, the selectope of the path dividends (`deciding.py`), by `--recovered-deciding-check`
(`_check_recovered_deciding.py`); the native premises -- the binary32 kernels discharged by exhaustion, the summation
premise checked by values, the float64 kernels typed as evidence (`native_premises.py`) -- by
`--recovered-premises-check` (`_check_recovered_premises.py`); the GPT-NeoX and Llama programs through the box and
affine backends, with RMSNorm, RoPE, GQA, SiLU/SwiGLU, the erf GELU and the lean projected merge (`archs.py`), by
`--recovered-archs-check` (`_check_recovered_archs.py`). The declared input lattice and its deciding switch sets
(`deciding.Lattice`, `deciding.CoalitionGame`) ride `--recovered-deciding-check`. The behavior predicates and certificate (`behaviors.py`) by
`--recovered-behaviors-check` (`_check_recovered_behaviors.py`). Streamed Llama-form programs and their depth
diagnostics (`streaming.py`) by `--recovered-streaming-check`. The blockwise compositional certificate and its
reusable contracts (`blockwise.py`) by `--recovered-blockwise-check`. Readout elimination over the final norm's
image (`readout.py`) by `--recovered-readout-check`. The decision-direction reverse bound at a point
(`reverse.py`) by `--recovered-reverse-check`.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
KINDS = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'KINDS', extra='optional')
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
Verdict = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Verdict', extra='optional')
decide = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'decide', extra='optional')
q = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'q', extra='optional')
from .enclosures import erf_enclosure, exp_enclosure, gelu_erf_enclosure, gelu_tanh_enclosure, logistic_enclosure, rsqrt_enclosure, softmax_row_enclosure, tanh_enclosure
from .composer import Ledger, Program, bisect_cover, certify_tokens, decide_tokens_exact, embed_float, enclose, enclose_float, margin_verdict, measure_contacts
NATIVE_DEFAULT = _wb_from_optional_one('atlas_whitebox.recovered.native_bounds', 'DEFAULT', extra='optional')
NATIVE_JS32 = _wb_from_optional_one('atlas_whitebox.recovered.native_bounds', 'JS32', extra='optional')
NATIVE_F32 = _wb_from_optional_one('atlas_whitebox.recovered.native_bounds', 'F32', extra='optional')
NativeClass = _wb_from_optional_one('atlas_whitebox.recovered.native_bounds', 'NativeClass', extra='optional')
platform_check = _wb_from_optional_one('atlas_whitebox.recovered.native_bounds', 'platform_check', extra='optional')
from .affine import Form, affine_verdict, enclose_affine
from .deciding import Product, product_engine, summary_program, string_correspondence, nuisance_count, program_agreement, program_agreement_n
from .readout import plan_edit, edit_certificate, destination_witness, projected_witnesses, routing_check, routing_obstruction, funnel_ball, funnel_landing, prompt_reachable_ball, Readout, elimination as readout_elimination, witness as readout_witness, tie_elimination as readout_tie_elimination, mass_bound as readout_mass_bound
from .reverse_llama import certify_reverse_llama
from .behaviors import behavior_from_reverse, family_verdict as behavior_family_verdict, RelBox, behavior_verdict, set_mass, top1
from .datasheet import validate as datasheet_validate, entry as datasheet_entry
from .reverse import certify_reverse
from .archs import ArchProgram
from . import deciding, archs, behaviors, streaming, blockwise, readout, reverse, datasheet
native_premises = _wb_import_optional('atlas_whitebox.recovered.native_premises', extra='optional')
__all__ = ['KINDS', 'Refusal', 'Verdict', 'decide', 'q', 'erf_enclosure', 'exp_enclosure', 'gelu_erf_enclosure', 'gelu_tanh_enclosure', 'logistic_enclosure', 'rsqrt_enclosure', 'softmax_row_enclosure', 'tanh_enclosure', 'Ledger', 'Program', 'bisect_cover', 'certify_tokens', 'decide_tokens_exact', 'embed_float', 'enclose', 'enclose_float', 'margin_verdict', 'measure_contacts', 'NATIVE_DEFAULT', 'NATIVE_JS32', 'NATIVE_F32', 'NativeClass', 'platform_check', 'Form', 'affine_verdict', 'enclose_affine', 'Product', 'product_engine', 'summary_program', 'string_correspondence', 'nuisance_count', 'program_agreement', 'program_agreement_n', 'plan_edit', 'edit_certificate', 'destination_witness', 'projected_witnesses', 'routing_check', 'routing_obstruction', 'funnel_ball', 'funnel_landing', 'prompt_reachable_ball', 'Readout', 'readout_elimination', 'readout_witness', 'readout_tie_elimination', 'readout_mass_bound', 'certify_reverse_llama', 'behavior_from_reverse', 'behavior_family_verdict', 'RelBox', 'behavior_verdict', 'set_mass', 'top1', 'datasheet_validate', 'datasheet_entry', 'certify_reverse', 'ArchProgram', 'deciding', 'archs', 'behaviors', 'streaming', 'blockwise', 'readout', 'reverse', 'datasheet', 'native_premises']

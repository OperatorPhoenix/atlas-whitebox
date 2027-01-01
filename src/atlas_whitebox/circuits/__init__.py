"""circuits/ — specialized circuit readers (Stage 3, ATLAS_TOOLS_MANIFEST §3.5).

Readers for specific established circuits, recovered with the native exact tools (the establishment-ties):
  - `fourier.py` — the EXACT Fourier-mode logit decompose (grok modular addition): Parseval-complete, residual 0 BY
    CONSTRUCTION (not an R²/fit); the power on the cos(ω(a+b−c)) modes read exactly.
  - `fan_edit.py` (TODO) — the minimal-depth fan-correction edit (grok/fan4).
  - `compiled-circuit.py` — the compiled-circuit establishment-tie: hand-build the compiled `make_frac_prevs` circuit (self-contained, no
    JAX/fixtures) + verify it computes frac_prevs exactly + DISASSEMBLE the RASP program from the weights (each variable
    in a disjoint orthogonal subspace, recovered component-for-component vs the compiler's ground truth).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
fourier_logit_decompose = _wb_from_optional_one('atlas_whitebox.circuits.fourier', 'fourier_logit_decompose', extra='optional')
build_logit_tensor = _wb_from_optional_one('atlas_whitebox.circuits.fourier', 'build_logit_tensor', extra='optional')
build_frac_prevs = _wb_from_optional_one('atlas_whitebox.circuits.compiled-circuit', 'build_frac_prevs', extra='optional')
verify_circuit = _wb_from_optional_one('atlas_whitebox.circuits.compiled-circuit', 'verify_circuit', extra='optional')
disassemble = _wb_from_optional_one('atlas_whitebox.circuits.compiled-circuit', 'disassemble', extra='optional')

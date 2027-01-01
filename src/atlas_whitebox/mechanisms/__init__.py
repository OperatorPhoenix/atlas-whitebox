"""mechanisms/ — MECHANISM-atom certification breadboards (the atom-swarm run-3 scout finds), each a
plant → read → residual-0 gate over EXISTING readers (no new drawer, like `dynamics/`). `common_mode`: the
common-mode write is logit-invisible (grounds the 1-orthogonal law). `ln_scale`: the numerator (read) vs
LN-scale (denominator) channels of a neuron's pre-activation (certifies `readers.preact_channels`)."""
from .common_mode import check as check_common_mode
from .ln_scale import check as check_ln_scale
from .bf16 import check as check_bf16

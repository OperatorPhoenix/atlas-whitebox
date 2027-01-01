"""graph/ — the EXACT ATTRIBUTION GRAPH drawer (FRONTIER_PLAN §H / field-parity M4).

`fan_to` lifts the signed final-logit fan onto any INTERMEDIATE pre-activation target (a neuron pre-activation, a head
OV write, or the logit), fixing the operating-point patterns + gates so every remaining map is linear and the incoming
contributions CONSERVE (residual→0). `attribution_graph` assembles the whole computation into one signed graph of
conserving nodes. See `attribution.py`; gated by `atlas_tools/_check_graph.py`.
"""
from .attribution import fan_to, attribution_graph
__all__ = ['fan_to', 'attribution_graph']

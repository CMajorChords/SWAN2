"""SWAN2: Multi-layer Soil Water Accounting Network with Saturation-Excess Runoff.

This package implements the SWAN2 model from:

    Zheng Fang et al. (2025). Modeling Multi-layer Soil and Lateral Flow
    Inside Neural Networks for Improved Extrapolation.

SWAN2 abstracts a catchment as H parallel "virtual soil columns", each with
three layers: surface ponding, upper soil, and lower soil. It uses a
saturation-excess runoff mechanism where precipitation first infiltrates into
the upper soil layer, and overflow above the storage capacity goes to surface
ponding.

Modules:
    - SWAN2Cell: Core single-step cell implementing the saturation-excess
      runoff mechanism with 3-layer soil water.
    - CapacityCurve: MLP that computes upper soil storage capacity from
      static catchment attributes.
    - SWAN2: Multi-basin Encoder-Decoder model.
"""

from .cell import SWAN2Cell
from .layers import CapacityCurve
from .swan2 import SWAN2

__all__ = ["SWAN2Cell", "CapacityCurve", "SWAN2"]

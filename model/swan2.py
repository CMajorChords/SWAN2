"""SWAN2: Multi-basin Encoder-Decoder model with saturation-excess runoff.

This module provides the complete SWAN2 model that combines the SWAN2Cell
(single-step computation) with the CapacityCurve (storage capacity from
attributes) in an Encoder-Decoder architecture for multi-basin streamflow
prediction.

Architecture::

    +---------------------------------------------------------------+
    |                Static Capacity (computed once)                 |
    |   attr --> CapacityCurve MLP --> upper_capacity                |
    +---------------------------------------------------------------+
                                        |
    +---------------------------------------------------------------+
    |                     Encoder Phase                              |
    |   [forcing, attr, precip] --> SWAN2 Cell --> (s, u, l)         |
    |       lookback_data               |               |           |
    |                          upper_capacity      final states     |
    +---------------------------------------------------------------+
                                                       |
    +---------------------------------------------------------------+
    |                     Decoder Phase                              |
    |   [forcing, attr, precip] --> SWAN2 Cell --> sum(runoff)       |
    |       horizon_data                |                            |
    |                          upper_capacity (same)                 |
    +---------------------------------------------------------------+

Reference:
    Zheng Fang et al. (2025). Modeling Multi-layer Soil and Lateral Flow
    Inside Neural Networks for Improved Extrapolation.
"""

from __future__ import annotations

from torch import Tensor, stack, zeros
from torch.nn import Module

from .cell import SWAN2Cell
from .layers import CapacityCurve

__all__ = ["SWAN2"]


class SWAN2(Module):
    """Multi-basin Encoder-Decoder SWAN2 model.

    Uses saturation-excess runoff mechanism with a CapacityCurve MLP that
    computes upper soil storage capacity from static catchment attributes.
    The Encoder processes the lookback (warm-up) period to initialize hidden
    states; the Decoder generates predictions over the forecast horizon.

    Args:
        forcing_features: Number of meteorological forcing features (excl.
            precipitation). E.g., temperature, PET, humidity.
        attribute_features: Number of static catchment attributes. E.g.,
            area, slope, soil type.
        hidden_size: Number of virtual soil columns H. Default 64.
        redistribution_rank: Rank parameter n for lateral flow matrices.
            Default 3.
        capacity_mlp_layers: Number of layers in the CapacityCurve MLP.
            Default 2.

    Example::

        >>> model = SWAN2(forcing_features=5, attribute_features=27)
        >>> # lookback: 365 days; horizon: 365 days
        >>> forcing_lb = torch.randn(32, 365, 5)   # (B, T_lb, F_forcing)
        >>> attr = torch.randn(32, 27)              # (B, F_attr)
        >>> precip_lb = torch.randn(32, 365, 1)     # (B, T_lb, 1)
        >>> forcing_hr = torch.randn(32, 365, 5)    # (B, T_hr, F_forcing)
        >>> precip_hr = torch.randn(32, 365, 1)     # (B, T_hr, 1)
        >>> pred = model(forcing_lb, attr, precip_lb, forcing_hr, precip_hr)
        >>> pred.shape  # (32, 365, 1)
    """

    def __init__(
        self,
        forcing_features: int,
        attribute_features: int,
        hidden_size: int = 64,
        redistribution_rank: int = 3,
        capacity_mlp_layers: int = 2,
    ) -> None:
        super().__init__()

        self.hidden_size = hidden_size

        # Storage capacity curve MLP (from static attributes)
        self.capacity_curve = CapacityCurve(
            attribute_features=attribute_features,
            hidden_size=hidden_size,
            num_layers=capacity_mlp_layers,
        )

        # Encoder and Decoder use separate SWAN2 Cells (same architecture)
        self.encoder_cell = SWAN2Cell(
            forcing_features=forcing_features,
            attribute_features=attribute_features,
            hidden_size=hidden_size,
            redistribution_rank=redistribution_rank,
        )
        self.decoder_cell = SWAN2Cell(
            forcing_features=forcing_features,
            attribute_features=attribute_features,
            hidden_size=hidden_size,
            redistribution_rank=redistribution_rank,
        )

    def forward(
        self,
        forcing_lookback: Tensor,
        attributes: Tensor,
        precip_lookback: Tensor,
        forcing_horizon: Tensor,
        precip_horizon: Tensor,
    ) -> Tensor:
        """Forward pass.

        Args:
            forcing_lookback: Meteorological forcing for lookback period
                (excl. precipitation), shape (B, T_lookback, F_forcing).
            attributes: Static catchment attributes, shape (B, F_attr).
            precip_lookback: Raw precipitation for lookback period,
                shape (B, T_lookback, 1). Must be unnormalized.
            forcing_horizon: Meteorological forcing for forecast horizon,
                shape (B, T_horizon, F_forcing).
            precip_horizon: Raw precipitation for forecast horizon,
                shape (B, T_horizon, 1). Must be unnormalized.

        Returns:
            Predicted streamflow, shape (B, T_horizon, 1).
        """
        batch_size = precip_lookback.size(0)
        lb_len = precip_lookback.size(1)
        hr_len = precip_horizon.size(1)
        device = precip_lookback.device

        # Compute storage capacity curve (once, outside time loop)
        upper_capacity = self.capacity_curve(attributes)  # (B, H)

        # Initialize three-layer states to zero
        surface = zeros(batch_size, self.hidden_size, device=device)
        upper = zeros(batch_size, self.hidden_size, device=device)
        lower = zeros(batch_size, self.hidden_size, device=device)

        # Encoder: process lookback sequence (warm-up)
        for t in range(lb_len):
            surface, upper, lower, _ = self.encoder_cell(
                mass_input=precip_lookback[:, t, :],
                forcing_input=forcing_lookback[:, t, :],
                attribute_input=attributes,
                surface_water=surface,
                upper_water=upper,
                lower_water=lower,
                upper_capacity=upper_capacity,
            )

        # Decoder: generate predictions over horizon
        outputs: list[Tensor] = []
        for t in range(hr_len):
            surface, upper, lower, runoff_t = self.decoder_cell(
                mass_input=precip_horizon[:, t, :],
                forcing_input=forcing_horizon[:, t, :],
                attribute_input=attributes,
                surface_water=surface,
                upper_water=upper,
                lower_water=lower,
                upper_capacity=upper_capacity,
            )
            outputs.append(runoff_t)

        # Stack outputs: list[(B, H)] -> (B, T, H) -> sum -> (B, T, 1)
        decoder_outputs = stack(outputs, dim=1)
        runoff = decoder_outputs.sum(dim=-1, keepdim=True)

        return runoff

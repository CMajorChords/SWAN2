"""SWAN2 auxiliary layers.

This module contains the CapacityCurve component that computes the upper soil
storage capacity from static catchment attributes using an MLP with residual
connections.

Reference:
    Zheng Fang et al. (2025). Modeling Multi-layer Soil and Lateral Flow
    Inside Neural Networks for Improved Extrapolation.
"""

from __future__ import annotations

from torch import Tensor
from torch.nn import Linear, Module, ReLU, Sequential
from torch.nn.functional import relu

__all__ = ["CapacityCurve"]


class CapacityCurve(Module):
    """Multi-basin storage capacity curve.

    Maps static catchment attributes to upper soil storage capacity using an
    MLP with residual connections. The capacity curve is time-invariant and
    only needs to be computed once.

    Physical Meaning
    ----------------
    The storage capacity curve C^u in R^H describes the maximum water-holding
    capacity of H virtual soil columns. When upper soil moisture exceeds the
    corresponding capacity, excess water overflows to the surface, forming
    saturation-excess runoff.

    Mathematical Formulation
    ------------------------
    C^u = ReLU(MLP(attributes) + residual) + eps

    Structure::

        input -> Linear -> ReLU -> ... -> Linear -> (+residual) -> ReLU -> output
                                                        ^
                input ----------------------------------+ (projected to match dim)
    """

    def __init__(
        self,
        attribute_features: int,
        hidden_size: int,
        *,
        num_layers: int = 3,
        eps: float = 1e-7,
    ) -> None:
        """Initialize the capacity curve module.

        Args:
            attribute_features: Number of static attribute features.
            hidden_size: Output capacity dimension (number of virtual columns H).
            num_layers: Number of MLP layers. Default 3, minimum 1.
            eps: Numerical stability term. Default 1e-7.
        """
        super().__init__()

        if attribute_features <= 0:
            raise ValueError(f"attribute_features must be positive, got {attribute_features}")
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.eps = eps

        # Build MLP: attribute_features -> hidden_size -> ... -> hidden_size
        layers: list[Module] = [Linear(attribute_features, hidden_size), ReLU()]
        for i in range(num_layers - 1):
            layers.append(Linear(hidden_size, hidden_size))
            if i < num_layers - 2:
                layers.append(ReLU())
        self.mlp = Sequential(*layers)

        # Residual projection
        self._use_identity = attribute_features == hidden_size
        self.residual_proj = None if self._use_identity else Linear(attribute_features, hidden_size)

    def forward(self, attributes: Tensor) -> Tensor:
        """Compute storage capacity curve.

        Args:
            attributes: Static attribute input, shape (B, F_attr).

        Returns:
            Storage capacity vector, shape (B, H), all elements non-negative.
        """
        out = self.mlp(attributes)
        if self._use_identity:
            out = out + attributes
        else:
            assert self.residual_proj is not None
            out = out + self.residual_proj(attributes)
        return relu(out) + self.eps

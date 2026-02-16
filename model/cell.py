"""SWAN2 single-step cell unit.

This module implements the core cell of the SWAN2 model, which uses a
saturation-excess runoff mechanism to explicitly model multi-layer soil
water processes.

Hydrological Process Order:
    Precipitation -> Upper soil (saturation) -> Overflow -> Surface ponding
    -> Percolation -> Lower soil -> Three-source runoff -> Evapotranspiration

The upper soil storage capacity C^u is time-invariant and passed in from
outside (computed once by the CapacityCurve MLP). The cell itself does not
contain capacity computation logic to avoid redundant computation inside
the time loop.

Reference:
    Zheng Fang et al. (2025). Modeling Multi-layer Soil and Lateral Flow
    Inside Neural Networks for Improved Extrapolation.
"""

from __future__ import annotations

from torch import Tensor, bmm, cat, minimum
from torch.nn import LayerNorm, Linear, Module
from torch.nn.functional import normalize, relu, sigmoid
from torch.nn.init import constant_, orthogonal_, zeros_

__all__ = ["SWAN2Cell"]


class SWAN2Cell(Module):
    r"""SWAN2 single-step cell unit.

    Explicitly models three-layer soil water (surface / upper / lower) with
    saturation-excess runoff, lateral redistribution, and consumption processes.

    Physical Model
    --------------
    SWAN2 abstracts a catchment as H parallel "virtual soil columns", each
    containing three layers:

    1. **Surface ponding** :math:`w^s`: Temporary surface storage, receives
       saturation overflow, produces surface runoff.
    2. **Upper soil** :math:`w^u`: Upper vadose zone, directly receives
       precipitation, has storage capacity constraint.
    3. **Lower soil** :math:`w^l`: Lower vadose zone, receives percolation
       from upper layer, produces baseflow.

    Saturation-Excess Process
    -------------------------
    1. Precipitation is distributed to each virtual column by learned weights.
    2. Distributed precipitation mixes with redistributed upper soil water.
    3. Mixed water is compared against storage capacity:
       - Below capacity: all stays in upper soil.
       - Above capacity: excess overflows to surface ponding.

    Mathematical Formulation
    ------------------------
    .. math::

        w^{u,mix}_t &= p_t \cdot d^p_t + M^u_t \times w^u_{t-1}

        {w^u_t}' &= \min(w^{u,mix}_t, C^u)

        w^{overflow}_t &= w^{u,mix}_t - {w^u_t}'

    Redistribution Matrix
    ---------------------
    Lateral flow between virtual soil columns is modeled by a column-stochastic
    redistribution matrix :math:`M = \text{Normalize}(\text{ReLU}(L \cdot R) + \varepsilon)`,
    where :math:`L \in \mathbb{R}^{H \times n}` and :math:`R \in \mathbb{R}^{n \times H}`.
    Column normalization ensures mass conservation.
    """

    def __init__(
        self,
        forcing_features: int,
        attribute_features: int = 0,
        hidden_size: int = 64,
        *,
        redistribution_rank: int = 3,
        mass_features: int = 1,
    ) -> None:
        """Initialize the SWAN2 cell.

        Args:
            forcing_features: Number of meteorological forcing features
                (excluding precipitation). E.g., temperature, PET, humidity.
            attribute_features: Number of static catchment attribute features.
                Default 0 (no static attributes).
            hidden_size: Number of virtual soil columns H. Default 64.
            redistribution_rank: Rank parameter n for redistribution matrices.
                Controls max rank of M = min(H, n). Default 3.
            mass_features: Number of mass input channels. Default 1 (precip).
        """
        super().__init__()

        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if redistribution_rank <= 0 or redistribution_rank > hidden_size:
            raise ValueError(f"redistribution_rank must be in [1, hidden_size], got {redistribution_rank}")

        self.hidden_size = hidden_size
        self.redistribution_rank = redistribution_rank
        self._mass_features = mass_features
        self._forcing_features = forcing_features
        self._attribute_features = attribute_features

        base_dim = forcing_features + attribute_features
        H = hidden_size
        n = redistribution_rank

        # State normalization layers
        self.norm_surface = LayerNorm(H)
        self.norm_upper = LayerNorm(H)
        self.norm_lower = LayerNorm(H)

        # Upper combined layer: precip_dist(H) + upper_redist(2*H*n)
        self._upper_combined = Linear(base_dim + H, H + 2 * H * n)

        # Surface redistribution layer
        self._surface_redist = Linear(base_dim + H, 2 * H * n)

        # Percolation gate (upper -> lower)
        self._percolation_gate = Linear(base_dim + 2 * H, H)

        # Lower redistribution layer
        self._lower_redist = Linear(base_dim + H, 2 * H * n)

        # Runoff gate group (three-source runoff)
        self._runoff_group = Linear(base_dim + 3 * H, 3 * H)

        # Evapotranspiration gate group
        self._evap_group = Linear(base_dim + 3 * H, 3 * H)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize network weights.

        Strategy:
            - Orthogonal init for stable gradient propagation.
            - Runoff/evap gate bias -1.0: small initial output, encouraging
              the model to accumulate before releasing.
            - Percolation gate bias 0.0: neutral initialization.
        """
        orthogonal_(self._upper_combined.weight)
        zeros_(self._upper_combined.bias)

        for layer in (self._surface_redist, self._lower_redist):
            orthogonal_(layer.weight)
            zeros_(layer.bias)

        orthogonal_(self._percolation_gate.weight)
        zeros_(self._percolation_gate.bias)

        for layer in (self._runoff_group, self._evap_group):
            orthogonal_(layer.weight)
            constant_(layer.bias, -1.0)

    def _build_redistribution_matrix(
        self,
        left_matrix: Tensor,
        right_matrix: Tensor,
    ) -> Tensor:
        """Build a column-stochastic redistribution matrix.

        Constructs M = Normalize(ReLU(L @ R) + eps, p=1, dim=-2) where
        L in R^{B x H x n} and R in R^{B x n x H}. Column normalization
        ensures each column sums to 1, guaranteeing mass conservation.

        Args:
            left_matrix: Shape (B, H, n).
            right_matrix: Shape (B, n, H).

        Returns:
            Redistribution matrix M of shape (B, H, H), column-stochastic.
        """
        product = bmm(left_matrix, right_matrix)
        product_positive = relu(product) + 1e-8
        return normalize(product_positive, p=1, dim=-2)

    def forward(
        self,
        mass_input: Tensor,
        forcing_input: Tensor,
        attribute_input: Tensor | None,
        surface_water: Tensor,
        upper_water: Tensor,
        lower_water: Tensor,
        upper_capacity: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Single-step forward pass.

        Executes the SWAN2 saturation-excess process in order:
        Precip distribution -> Upper mixing -> Saturation overflow ->
        Surface redistribution -> Percolation -> Lower redistribution ->
        Three-source runoff -> Evapotranspiration.

        Args:
            mass_input: Raw precipitation, shape (B, 1). Must be unnormalized.
            forcing_input: Meteorological forcing (excl. precip), shape (B, F).
            attribute_input: Static attributes, shape (B, F_attr) or None.
            surface_water: Current surface ponding, shape (B, H).
            upper_water: Current upper soil moisture, shape (B, H).
            lower_water: Current lower soil moisture, shape (B, H).
            upper_capacity: Upper soil storage capacity, shape (B, H).

        Returns:
            new_surface: Updated surface ponding, shape (B, H).
            new_upper: Updated upper soil moisture, shape (B, H).
            new_lower: Updated lower soil moisture, shape (B, H).
            runoff: Total runoff (surface + subsurface + baseflow), shape (B, H).
        """
        H = self.hidden_size
        n = self.redistribution_rank
        B = mass_input.size(0)

        # Normalize states for gate computation
        surface_norm = self.norm_surface(surface_water)
        upper_norm = self.norm_upper(upper_water)
        lower_norm = self.norm_lower(lower_water)

        # Base features (forcing + attributes)
        base_features = (
            cat((forcing_input, attribute_input), dim=-1) if attribute_input is not None else forcing_input
        )

        # =================================================================
        # 1. Upper soil: precip distribution + redistribution + saturation
        # =================================================================
        upper_features = cat((base_features, upper_norm), dim=-1)
        upper_combined = self._upper_combined(upper_features)
        precip_dist_raw = upper_combined[:, :H]
        upper_redist_raw = upper_combined[:, H:]

        # Precipitation distribution weights (non-negative, L1-normalized)
        d_p = normalize(sigmoid(precip_dist_raw) + 1e-8, p=1, dim=-1)

        # Upper redistribution matrix
        left_u_flat, right_u_flat = upper_redist_raw.split(H * n, dim=-1)
        left_u = left_u_flat.view(B, H, n)
        right_u = right_u_flat.view(B, n, H)
        redist_u = self._build_redistribution_matrix(left_u, right_u)

        # Mix precipitation with redistributed upper water
        redistributed_upper = bmm(redist_u, upper_water.unsqueeze(-1)).squeeze(-1)
        upper_mixed = mass_input * d_p + redistributed_upper

        # Saturation-excess separation
        upper_prime = minimum(upper_mixed, upper_capacity)
        overflow = upper_mixed - upper_prime

        # =================================================================
        # 2. Surface ponding: receives overflow + redistribution
        # =================================================================
        surface_features = cat((base_features, surface_norm), dim=-1)
        surface_redist_raw = self._surface_redist(surface_features)

        left_s_flat, right_s_flat = surface_redist_raw.split(H * n, dim=-1)
        left_s = left_s_flat.view(B, H, n)
        right_s = right_s_flat.view(B, n, H)
        redist_s = self._build_redistribution_matrix(left_s, right_s)

        redistributed_surface = bmm(redist_s, surface_water.unsqueeze(-1)).squeeze(-1)
        surface_prime = overflow + redistributed_surface

        # =================================================================
        # 3. Percolation: upper -> lower
        # =================================================================
        perc_features = cat((base_features, upper_prime, lower_norm), dim=-1)
        g_perc = sigmoid(self._percolation_gate(perc_features))
        percolation = upper_prime * g_perc
        upper_after_perc = upper_prime - percolation

        # =================================================================
        # 4. Lower soil: redistribution + percolation input
        # =================================================================
        lower_features = cat((base_features, lower_norm), dim=-1)
        lower_redist_raw = self._lower_redist(lower_features)

        left_l_flat, right_l_flat = lower_redist_raw.split(H * n, dim=-1)
        left_l = left_l_flat.view(B, H, n)
        right_l = right_l_flat.view(B, n, H)
        redist_l = self._build_redistribution_matrix(left_l, right_l)

        redistributed_lower = bmm(redist_l, lower_water.unsqueeze(-1)).squeeze(-1)
        lower_prime = redistributed_lower + percolation

        # =================================================================
        # 5. Three-source runoff
        # =================================================================
        runoff_features = cat((base_features, surface_prime, upper_after_perc, lower_prime), dim=-1)
        runoff_gates = sigmoid(self._runoff_group(runoff_features))

        g_qs, g_qu, g_ql = runoff_gates.split(H, dim=-1)
        q_surface = g_qs * surface_prime
        q_upper = g_qu * upper_after_perc
        q_lower = g_ql * lower_prime
        runoff = q_surface + q_upper + q_lower

        surface_temp = surface_prime - q_surface
        upper_temp = upper_after_perc - q_upper
        lower_temp = lower_prime - q_lower

        # =================================================================
        # 6. Evapotranspiration
        # =================================================================
        evap_features = cat((base_features, surface_temp, upper_temp, lower_temp), dim=-1)
        evap_gates = sigmoid(self._evap_group(evap_features))

        g_es, g_eu, g_el = evap_gates.split(H, dim=-1)
        new_surface = surface_temp * (1.0 - g_es)
        new_upper = upper_temp * (1.0 - g_eu)
        new_lower = lower_temp * (1.0 - g_el)

        return new_surface, new_upper, new_lower, runoff

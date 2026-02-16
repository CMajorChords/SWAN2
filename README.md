# SWAN2: Soil Water Accounting Network 2

Code and model artifacts for the paper:

> **Soil Water Accounting Network 2 (SWAN2): Embedding Hydrological Mathematical Architecture to Enhance Neural Network Spatial and Temporal Extrapolation**
>
> Zheng Fang et al. (2025)

## Overview

SWAN2 is a physics-informed deep learning model for multi-basin streamflow prediction. It embeds conceptual hydrological structures -- vertical three-layer soil water accounting, mass-conserving lateral redistribution, and the Variable Infiltration Capacity (VIC) curve -- into a differentiable neural network framework.

### Key Architectural Innovations

1. **Three-layer vectorized states**: Surface water, upper soil water, and lower soil water decouple fast, intermediate, and slow runoff responses.
2. **Source-Sink Decomposition**: Approximates potential-driven lateral water redistribution without explicit geographic topology by factorizing hydraulic transfer matrices into source and sink potential components.
3. **Adaptive VIC curve**: A neural network reconstructs basin-specific infiltration capacity curves from static catchment attributes.

### Hydrological Process Order

```
Precipitation -> Upper soil (saturation-excess) -> Overflow -> Surface ponding
             -> Percolation -> Lower soil -> Three-source runoff -> Evapotranspiration
```

## Repository Structure

```
SWAN2/
├── model/                  # Model source code (PyTorch)
│   ├── __init__.py         # Package exports
│   ├── cell.py             # SWAN2Cell: single-step cell with saturation-excess runoff
│   ├── layers.py           # CapacityCurve: MLP for storage capacity from attributes
│   └── swan2.py            # SWAN2: Multi-basin Encoder-Decoder model
├── predictions/            # Model predictions (NetCDF, Git LFS)
│   ├── SWAN2.nc            # Predictions on gauged basins
│   └── PUB/
│       └── SWAN2_PUB_predictions.nc  # Predictions on ungauged basins (PUB)
├── checkpoints/            # Trained model checkpoints (PyTorch Lightning, Git LFS)
│   ├── SWAN2_epoch=009-val_loss=0.196495.ckpt      # Gauged-basin model
│   └── SWAN2_PUB_epoch=006-val_loss=0.193510.ckpt  # PUB model
└── README.md
```

## Model Code

The model code is self-contained and depends only on PyTorch. It consists of three files:

- **`model/cell.py`** -- `SWAN2Cell`: The core single-step cell that implements the saturation-excess runoff mechanism with three-layer soil water (surface, upper, lower), lateral redistribution via column-stochastic matrices, and three-source runoff generation.

- **`model/layers.py`** -- `CapacityCurve`: An MLP with residual connections that maps static catchment attributes to upper soil storage capacity vectors, implementing the adaptive VIC curve.

- **`model/swan2.py`** -- `SWAN2`: The complete multi-basin Encoder-Decoder model that combines `SWAN2Cell` and `CapacityCurve`. The Encoder processes the lookback (warm-up) period; the Decoder generates predictions.

### Usage Example

```python
import torch
from model import SWAN2

# Initialize model
model = SWAN2(
    forcing_features=5,      # e.g., temperature, PET, humidity, radiation, wind
    attribute_features=27,   # static catchment attributes
    hidden_size=64,          # number of virtual soil columns
    redistribution_rank=3,   # rank of lateral flow matrices
    capacity_mlp_layers=2,   # layers in VIC curve MLP
)

# Prepare inputs
batch_size = 32
lookback = 365   # warm-up period (days)
horizon = 365    # forecast horizon (days)

forcing_lb = torch.randn(batch_size, lookback, 5)   # meteorological forcing
attributes = torch.randn(batch_size, 27)             # static attributes
precip_lb  = torch.randn(batch_size, lookback, 1)   # precipitation (lookback)
forcing_hr = torch.randn(batch_size, horizon, 5)    # forcing (horizon)
precip_hr  = torch.randn(batch_size, horizon, 1)    # precipitation (horizon)

# Forward pass
prediction = model(forcing_lb, attributes, precip_lb, forcing_hr, precip_hr)
# prediction.shape: (32, 365, 1)
```

## Predictions & Checkpoints

The prediction (`.nc`) and checkpoint (`.ckpt`) files are tracked with [Git LFS](https://git-lfs.github.com/). After cloning, run:

```bash
git lfs pull
```

Prediction files are in NetCDF format and can be loaded with `xarray`:

```python
import xarray as xr

# Gauged basins
ds = xr.open_dataset("predictions/SWAN2.nc")

# Prediction in Ungauged Basins (PUB)
ds_pub = xr.open_dataset("predictions/PUB/SWAN2_PUB_predictions.nc")
```

## Requirements

- Python >= 3.10
- PyTorch >= 2.0

## Dataset

The model was trained and evaluated on the [CAMELS-US](https://ral.ucar.edu/solutions/products/camels) dataset (Catchment Attributes and Meteorology for Large-sample Studies).

## License

This code is provided for academic and research purposes accompanying the paper.

## Citation

If you use this code or model in your research, please cite:

```bibtex
@article{fang2025swan2,
  title={Soil Water Accounting Network 2 (SWAN2): Embedding Hydrological Mathematical Architecture to Enhance Neural Network Spatial and Temporal Extrapolation},
  author={Fang, Zheng and others},
  year={2025}
}
```

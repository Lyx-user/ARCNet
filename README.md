# ARC-Net: Adaptive Reference-Conditioned Network for SWOT Flood Mapping

This repository contains the core PyTorch implementation of ARC-Net for flood inundation mapping from SWOT observations. ARC-Net combines multi-reference feature aggregation with multi-scale current–reference interaction.

## ARC-Net code

Core network entry point: [`models/arc_net.py`](models/arc_net.py)

The implementation is organized into the following modules:

- `models/arc_encoder.py` and `models/arc_encoder_lite.py`: shared multi-scale encoders;
- `models/arc_mrea.py` and `models/mrea.py`: masked reference ensemble aggregation (MREA);
- `models/arc_interaction.py`: multi-scale reference-change interaction (MRCI);
- `models/arc_decoder.py`: hierarchical prediction decoder.

## Requirements

- Python 3.10 or later
- PyTorch 2.x

Install a PyTorch build compatible with your system and CUDA version using the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/).

## Minimal example

```python
import torch
from models import ARCNet

model = ARCNet(
    input_channels=4,
    num_references=4,
    backbone="convnext",
    reference_mode="mrea",
    use_mrci=True,
    use_condition=True,
)

x_current = torch.randn(1, 4, 64, 64)
x_references = torch.randn(1, 4, 4, 64, 64)
reference_masks = torch.ones(1, 4, 1, 64, 64, dtype=torch.bool)
reference_condition = torch.randn(1, 4, 2, 64, 64)
logits = model(
    x_current,
    x_references,
    reference_masks,
    reference_condition=reference_condition,
)
print(logits.shape)  # [1, 1, 64, 64]
```

Inputs are tensors with shapes `[B,C,H,W]` for the current scene, `[B,K,C,H,W]` for references, `[B,K,1,H,W]` for validity masks, and `[B,K,2,H,W]` for reference-condition features when conditioned MREA is enabled.

## Data and training code

This repository currently releases the core network modules only. Dataset loaders, training/evaluation pipelines, study data, trained weights, and result files are not included.

## Citation

Citation information will be added when the associated paper publication details are available.

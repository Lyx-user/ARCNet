# ARC-Net for SWOT Flood Inundation Mapping

This repository is a focused, model-centric release of ARC-Net. It provides the core PyTorch architecture, the main building blocks (shared encoder, MREA, MRCI, and decoder), and a minimal example that uses synthetic tensors to document the input shapes and model interface. The example is intended to make the architecture easy to inspect, instantiate, and integrate into a larger pipeline.

[Model implementation](models/arc_net.py) · [MREA](models/arc_mrea.py) · [MRCI](models/arc_interaction.py)

## Network overview

![ARC-Net architecture](ARCNet.png)

1. **Inputs.** Each scene contains four rasterized SWOT PIXC channels: total coherence, SNR coherence, coherent power, and normalized radar cross section. The four reference scenes provide complementary snapshots of background conditions.
2. **Shared encoding and reference construction.** The same encoder extracts features at three scales from each scene. At each location, Masked Reference Ensemble Aggregation (MREA) weights the valid references using their features, SNR coherence, and incidence angle.
3. **Change modeling.** Multi-scale Reference-Change Interaction (MRCI) compares the current features with the aggregated reference. Signed differences capture the direction of change and absolute differences capture its magnitude. The module fuses these changes with current features, retaining the current features wherever reference support is missing.
4. **Decoding.** A coarse-to-fine decoder combines the three scales and returns one flood logit per pixel. Applying a sigmoid yields the flood probability map. For evaluation, the probabilities can be thresholded to produce a binary mask.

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

## Acknowledgements

We thank the authors of [`swot_for_flood`](https://github.com/quentinbns/swot_for_flood) for making their SWOT flood-mapping code publicly available. Their work provided a useful reference for engaging with SWOT observations and flood mapping. 

## Citation

Citation information for ARC-Net will be added when the associated paper publication details are available.


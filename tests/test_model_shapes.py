"""
Shape tests for the SAMRBNET model.
"""

import torch

from samrbnet.models import SAMRBNET


def test_samrbnet_output_shape():
    """
    The model should preserve spatial resolution and channel count:
    input:  (1, 3, 256, 256)
    output: (1, 3, 256, 256)
    """
    model = SAMRBNET(in_channels=3, base_channels=64, use_batchnorm=True)
    x = torch.randn(1, 3, 256, 256)
    y = model(x)
    assert y.shape == x.shape

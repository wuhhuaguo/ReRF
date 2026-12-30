"""Stage (a): Pivoted-QR channel selection and physical DenseLayer bottleneck slicing."""
from typing import List, Sequence, Tuple
import numpy as np
from scipy.linalg import qr
import torch
from torch import nn


def select_channels_pivoted_qr(activations_nc: np.ndarray, keep_channels: int) -> List[int]:
    """Select informative channel indices using column-pivoted QR factorization.

    Args:
        activations_nc: 2D array of shape (N_samples, C_in) collected from training sites.
        keep_channels: Target number of retained internal bottleneck channels.

    Returns:
        Sorted list of retained channel indices.
    """
    _, _, pivot = qr(activations_nc, mode="economic", pivoting=True, check_finite=False)
    return sorted(int(i) for i in pivot[:keep_channels])


def slice_dense_layer_bottleneck(layer: nn.Module, selected: Sequence[int]) -> None:
    """Physically prune internal bottleneck channels (conv1 -> norm2 -> conv2) of a DenseLayer."""
    idx = torch.as_tensor(selected, dtype=torch.long, device=layer.conv1.weight.device)
    new_c = len(selected)

    new_conv1 = nn.Conv2d(
        layer.conv1.in_channels,
        new_c,
        kernel_size=layer.conv1.kernel_size,
        stride=layer.conv1.stride,
        padding=layer.conv1.padding,
        bias=layer.conv1.bias is not None,
    ).to(layer.conv1.weight.device)
    with torch.no_grad():
        new_conv1.weight.copy_(layer.conv1.weight.index_select(0, idx))
        if layer.conv1.bias is not None:
            new_conv1.bias.copy_(layer.conv1.bias.index_select(0, idx))

    new_norm2 = nn.BatchNorm2d(
        new_c,
        eps=layer.norm2.eps,
        momentum=layer.norm2.momentum,
        affine=layer.norm2.affine,
        track_running_stats=layer.norm2.track_running_stats,
    ).to(layer.conv1.weight.device)
    with torch.no_grad():
        if layer.norm2.affine:
            new_norm2.weight.copy_(layer.norm2.weight.index_select(0, idx))
            new_norm2.bias.copy_(layer.norm2.bias.index_select(0, idx))
        if layer.norm2.track_running_stats:
            new_norm2.running_mean.copy_(layer.norm2.running_mean.index_select(0, idx))
            new_norm2.running_var.copy_(layer.norm2.running_var.index_select(0, idx))
            new_norm2.num_batches_tracked.copy_(layer.norm2.num_batches_tracked)

    new_conv2 = nn.Conv2d(
        new_c,
        layer.conv2.out_channels,
        kernel_size=layer.conv2.kernel_size,
        stride=layer.conv2.stride,
        padding=layer.conv2.padding,
        bias=layer.conv2.bias is not None,
    ).to(layer.conv2.weight.device)
    with torch.no_grad():
        new_conv2.weight.copy_(layer.conv2.weight.index_select(1, idx))
        if layer.conv2.bias is not None:
            new_conv2.bias.copy_(layer.conv2.bias)

    layer.conv1 = new_conv1
    layer.norm2 = new_norm2
    layer.conv2 = new_conv2


def sample_spatial_sites(height: int, width: int, seed: int, n_fit: int = 64, n_holdout: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Sample disjoint spatial coordinates for fitting and holdout MSE gating."""
    rng = np.random.default_rng(seed)
    total = height * width
    perm = rng.permutation(total)
    fit_n = min(n_fit, max(1, total - min(n_holdout, total // 4)))
    hold_n = min(n_holdout, max(1, total - fit_n))
    return perm[:fit_n], perm[fit_n : fit_n + hold_n]

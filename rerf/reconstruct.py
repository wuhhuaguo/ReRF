"""Stage (b): Sequential feature reconstruction via FP64 anchored ridge regression."""
import copy
from typing import Dict, Tuple
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .pruning import sample_spatial_sites, select_channels_pivoted_qr, slice_dense_layer_bottleneck


def solve_anchored_ridge_fp64(
    x_in: torch.Tensor,
    y_target: torch.Tensor,
    w0: torch.Tensor,
    lam_scale: float = 1e-3,
    mode: str = "anchored",
) -> torch.Tensor:
    """Closed-form FP64 normal-equation solver for anchored ridge reconstruction.

    Solves: argmin_W || X W - Y ||_F^2 + lam * || W - W0 ||_F^2
    where lam = max(lam_scale * mean(diag(X^T X)), 1e-12).
    """
    x64 = x_in.double()
    y64 = y_target.double()
    w064 = w0.double()
    gram = x64.T @ x64
    diag_mean = float(torch.diagonal(gram).mean().item()) if gram.numel() else 1.0

    if mode == "ols":
        lam = 1e-12
        rhs = x64.T @ y64
    elif mode == "std_ridge":
        lam = max(lam_scale * diag_mean, 1e-12)
        rhs = x64.T @ y64
    else:  # "anchored" (ReRF default)
        lam = max(lam_scale * diag_mean, 1e-12)
        rhs = x64.T @ y64 + lam * w064

    eye = torch.eye(gram.shape[0], dtype=torch.float64, device=gram.device)
    w_star = torch.linalg.solve(gram + lam * eye, rhs)
    return w_star.to(dtype=w0.dtype)


def _unfold_patches_at(feat: torch.Tensor, sites: np.ndarray, kernel_size: int = 3, padding: int = 1) -> torch.Tensor:
    """Extract unfolded 3x3 input patches at selected spatial positions."""
    n, c, h, w = feat.shape
    patches = F.unfold(feat, kernel_size=kernel_size, padding=padding)  # [N, C*k*k, H*W]
    idx = torch.as_tensor(sites, dtype=torch.long, device=feat.device)
    sel = patches.index_select(2, idx).permute(0, 2, 1).reshape(-1, c * kernel_size * kernel_size)
    return sel


def _targets_at(feat: torch.Tensor, sites: np.ndarray) -> torch.Tensor:
    """Extract channel vectors at selected spatial positions."""
    n, c, h, w = feat.shape
    flat = feat.reshape(n, c, h * w)
    idx = torch.as_tensor(sites, dtype=torch.long, device=feat.device)
    return flat.index_select(2, idx).permute(0, 2, 1).reshape(-1, c)


@torch.no_grad()
def prune_and_reconstruct_densenet(
    source_dense: nn.Module,
    frozen_teacher: nn.Module,
    images: torch.Tensor,
    target_widths: Dict[str, int],
    fit_count: int = 48,
    lam_scale: float = 1e-3,
    mode: str = "anchored",
    seed: int = 2026,
) -> Tuple[nn.Module, int]:
    """Execute pivoted-QR pruning followed by sequential anchored ridge reconstruction.

    Args:
        source_dense: Unpruned student starting checkpoint.
        frozen_teacher: Validation-selected frozen dense teacher f_T.
        images: Tensor of shape (fit_count + holdout_images, C, H, W) from training split.
        target_widths: Mapping from layer name (e.g., 'features.denseblock1.denselayer1') to kept channels.
        fit_count: Number of images used for fitting (remaining images serve as image holdout gate).
        lam_scale: Anchor regularization scale c_lambda selected on validation splits.
        mode: One of {'anchored', 'std_ridge', 'ols', 'oneshot', 'none'}.
        seed: Random seed for spatial site sampling.

    Returns:
        (reconstructed_student, num_accepted_layers)
    """
    student = copy.deepcopy(source_dense).eval()
    teacher = frozen_teacher.eval()
    s_modules = dict(student.named_modules())

    tx, sx = images, images
    accepted, layer_idx = 0, 0

    for mod_name, tm in teacher.features.named_children():
        sm = getattr(student.features, mod_name)
        if not mod_name.startswith("denseblock"):
            tx, sx = tm(tx), sm(sx)
            continue

        tf, sf = [tx], [sx]
        for layer_name, tl in tm.named_children():
            full_name = f"features.{mod_name}.{layer_name}"
            sl = s_modules[full_name]
            tin, sin = torch.cat(tf, dim=1), torch.cat(sf, dim=1)

            th = tl.relu2(tl.norm2(tl.conv1(tl.relu1(tl.norm1(tin)))))
            ty = tl.conv2(th)

            fit_sites, hold_sites = sample_spatial_sites(ty.shape[-2], ty.shape[-1], seed + layer_idx)
            qr_mat = _targets_at(th[:fit_count], fit_sites).cpu().numpy()
            keep_c = target_widths.get(full_name, sl.conv1.out_channels)
            selected = select_channels_pivoted_qr(qr_mat, keep_c)
            slice_dense_layer_bottleneck(sl, selected)

            sh = sl.relu2(sl.norm2(sl.conv1(sl.relu1(sl.norm1(sin)))))
            if mode != "none":
                src_h = th[:, selected] if mode == "oneshot" else sh
                x_fit = _unfold_patches_at(src_h[:fit_count], fit_sites)
                y_fit = _targets_at(ty[:fit_count], fit_sites)
                w0 = sl.conv2.weight.flatten(1).T.contiguous()
                solve_mode = "anchored" if mode == "oneshot" else mode
                w_star = solve_anchored_ridge_fp64(x_fit, y_fit, w0, lam_scale=lam_scale, mode=solve_mode)

                # Dual-holdout MSE gate: spatial holdout + disjoint image holdout
                x_sp, y_sp = _unfold_patches_at(src_h[:fit_count], hold_sites), _targets_at(ty[:fit_count], hold_sites)
                sp_ok = float(F.mse_loss(x_sp @ w_star, y_sp)) < float(F.mse_loss(x_sp @ w0, y_sp))

                if images.shape[0] > fit_count:
                    x_im, y_im = _unfold_patches_at(src_h[fit_count:], fit_sites), _targets_at(ty[fit_count:], fit_sites)
                    im_ok = float(F.mse_loss(x_im @ w_star, y_im)) < float(F.mse_loss(x_im @ w0, y_im))
                else:
                    im_ok = True

                if torch.isfinite(w_star).all() and sp_ok and im_ok:
                    sl.conv2.weight.copy_(w_star.T.reshape_as(sl.conv2.weight))
                    accepted += 1

            sy = sl.conv2(sh)
            tf.append(ty)
            sf.append(sy)
            layer_idx += 1

        tx, sx = torch.cat(tf, dim=1), torch.cat(sf, dim=1)

    return student.requires_grad_(True), accepted

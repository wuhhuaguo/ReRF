"""Stage (c): Per-label Bernoulli knowledge distillation and cross-architecture feature alignment."""
import torch
from torch import nn
from torch.nn import functional as F


def compute_pos_weights(y_train: torch.Tensor, min_w: float = 1.0, max_w: float = 10.0) -> torch.Tensor:
    """Compute clipped inverse-prevalence positive weights strictly from training label counts."""
    pos = y_train.sum(dim=0).clamp(min=1.0)
    neg = (y_train.shape[0] - pos).clamp(min=1.0)
    return torch.clamp(neg / pos, min=min_w, max=max_w)


def rerf_recovery_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: torch.Tensor,
    alpha: float = 1.0,
    temperature: float = 2.0,
    student_feat: torch.Tensor = None,
    teacher_feat: torch.Tensor = None,
    feat_weight: float = 0.0,
) -> torch.Tensor:
    """Compute L_rec = L_sup + alpha * T^2 * L_KD (+ optional normalized penultimate alignment)."""
    l_sup = F.binary_cross_entropy_with_logits(student_logits, targets, pos_weight=pos_weight)
    if alpha > 0.0:
        q_t = torch.sigmoid(teacher_logits / temperature)
        l_kd = F.binary_cross_entropy_with_logits(student_logits / temperature, q_t)
        loss = l_sup + (alpha * (temperature ** 2)) * l_kd
    else:
        loss = l_sup

    if feat_weight > 0.0 and student_feat is not None and teacher_feat is not None:
        loss = loss + feat_weight * F.mse_loss(
            F.normalize(student_feat, dim=-1), F.normalize(teacher_feat, dim=-1)
        )
    return loss


class CrossArchLinearAdapter(nn.Module):
    """Training-only linear feature projection for DeiT-Tiny recovery (discarded before inference)."""

    def __init__(self, student_dim: int = 192, teacher_dim: int = 1024):
        super().__init__()
        self.proj = nn.Linear(student_dim, teacher_dim, bias=False)
        self.ln_s = nn.LayerNorm(teacher_dim, elementwise_affine=False)
        self.ln_t = nn.LayerNorm(teacher_dim, elementwise_affine=False)

    def forward(self, h_s: torch.Tensor, h_t: torch.Tensor):
        ps = self.ln_s(self.proj(h_s))
        pt = self.ln_t(h_t)
        l_feat = F.mse_loss(ps, pt)
        ns = F.normalize(ps, dim=-1)
        nt = F.normalize(pt, dim=-1)
        l_gram = F.mse_loss(ns @ ns.T, nt @ nt.T)
        return l_feat, l_gram

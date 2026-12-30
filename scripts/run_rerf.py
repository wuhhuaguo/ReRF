"""End-to-end CLI entrypoint and synthetic smoke test for ReRF."""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision.models import densenet121

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rerf.distill import compute_pos_weights, rerf_recovery_loss
from rerf.metrics import evaluate_predictions
from rerf.reconstruct import prune_and_reconstruct_densenet


def build_xray_densenet121(num_classes: int = 4) -> nn.Module:
    model = densenet121(weights=None)
    model.features.conv0 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


def run_smoke_test() -> None:
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = build_xray_densenet121(num_classes=4).to(device).eval().requires_grad_(False)
    dense_init = build_xray_densenet121(num_classes=4).to(device).eval()
    dense_init.load_state_dict(teacher.state_dict())

    orig_params = sum(p.numel() for p in teacher.parameters())
    # Prune 33% of internal DenseLayer bottleneck channels across all 58 DenseLayers
    widths = {
        name: max(16, int(round(mod.conv1.out_channels * 0.67)))
        for name, mod in dense_init.named_modules()
        if hasattr(mod, "conv1") and hasattr(mod, "conv2")
    }

    # Synthetic calibration/fitting batch (8 fit + 4 holdout images for fast CPU/GPU test)
    images = torch.randn(12, 1, 64, 64, device=device)
    student, accepted = prune_and_reconstruct_densenet(
        dense_init, teacher, images, widths, fit_count=8, lam_scale=1e-3, mode="anchored", seed=2026
    )
    pruned_params = sum(p.numel() for p in student.parameters())

    # One step of per-label Bernoulli KD + positive-weighted BCE
    y_train = (torch.rand(12, 4, device=device) > 0.75).float()
    pos_w = compute_pos_weights(y_train)
    opt = torch.optim.AdamW(student.parameters(), lr=5e-5, weight_decay=1e-4)
    student.train()
    opt.zero_grad()
    loss = rerf_recovery_loss(student(images), teacher(images), y_train, pos_weight=pos_w, alpha=1.0, temperature=2.0)
    loss.backward()
    opt.step()

    # Calibration & metric verification
    y_cal = np.random.default_rng(0).binomial(1, 0.2, size=(40, 4))
    p_cal = np.random.default_rng(1).uniform(0, 1, size=(40, 4))
    y_tst = np.random.default_rng(2).binomial(1, 0.2, size=(40, 4))
    p_tst = np.random.default_rng(3).uniform(0, 1, size=(40, 4))
    m = evaluate_predictions(y_cal, p_cal, y_tst, p_tst, tail_indices=[2, 3])

    print(f"[ReRF Smoke Test OK] params: {orig_params/1e6:.3f}M -> {pruned_params/1e6:.3f}M "
          f"(-{(1 - pruned_params/orig_params)*100:.1f}%), accepted_layers={accepted}/58, "
          f"kd_loss={loss.item():.4f}, tail_recall={m['tail_recall']:.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="ReRF reference implementation")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast end-to-end synthetic verification")
    args = parser.parse_args()
    if args.smoke_test:
        run_smoke_test()
    else:
        print("Use --smoke-test for quick verification, or import rerf.{pruning,reconstruct,distill,metrics}.")


if __name__ == "__main__":
    main()

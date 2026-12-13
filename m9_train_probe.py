"""
Fully controlled training-trajectory probe.

Forward, loss and backward were verified identical across machines and devices
(CPU and GPU, torch 2.4 / 2.8) -- but 15 epochs of real training reach loss
0.058 on the 5080 and 0.124 on 4090d. Those probes all ran in eval() mode, so
they never exercised dropout or the cuDNN *training* kernels.

This trains the real model on a FIXED synthetic batch, same seed, same
optimiser, in train() mode, and prints the loss trajectory. No dataset, no
dataloader, no file I/O: if the trajectories diverge, the cause is inside the
training computation; if they match, the cause is in data loading or ordering.
"""
import argparse, os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval_mode", action="store_true",
                    help="train with dropout disabled, to isolate whether dropout "
                         "is what diverges")
    a = ap.parse_args()

    import yaml
    from train import create_cleaned_model
    cfg = yaml.safe_load(open("configs/seqlen_whu.yaml", encoding="utf-8"))

    torch.manual_seed(a.seed)
    model = create_cleaned_model(cfg, "cmce", "bge1").to(a.device)

    # fixed synthetic batch, drawn from a dedicated generator so the model-init
    # RNG stream is not disturbed
    g = torch.Generator().manual_seed(1234)
    x = torch.randn(a.bs, 3, a.size, a.size, generator=g).to(a.device)
    t = torch.nn.functional.normalize(
        torch.randn(a.bs, 768, generator=g), dim=-1).to(a.device)
    y = torch.zeros(a.bs, 1, a.size, a.size)
    y[..., ::4, ::4] = 1.0
    y = y.to(a.device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=2.5e-4)
    lossf = torch.nn.BCEWithLogitsLoss()
    model.eval() if a.eval_mode else model.train()

    torch.manual_seed(a.seed + 1)          # fixes the dropout stream
    print(f"torch {torch.__version__}  device={a.device}  "
          f"mode={'eval' if a.eval_mode else 'train'}")
    traj = []
    for i in range(a.steps):
        logit = model.forward(x, t, return_intermediate=False)
        if logit.shape[-2:] != y.shape[-2:]:
            logit = torch.nn.functional.interpolate(
                logit, size=y.shape[-2:], mode="bilinear", align_corners=False)
        l = lossf(logit, y)
        opt.zero_grad(); l.backward(); opt.step()
        traj.append(float(l))
        if i % 10 == 0 or i == a.steps - 1:
            print(f"  step {i:>3}  loss={float(l):.6f}")
    print(f"first={traj[0]:.6f}  last={traj[-1]:.6f}  "
          f"drop={traj[0] - traj[-1]:.6f}")


if __name__ == "__main__":
    main()

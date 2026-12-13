"""
Locate the 5080-vs-peers divergence: is it the FORWARD PASS or TRAINING?

Runs one deterministic forward pass of a given checkpoint on a fixed synthetic
input, on CPU, and prints a fingerprint of the output. Run it with the SAME
checkpoint on two machines:

  * fingerprints agree  -> the forward pass is portable; the machines diverge
    during TRAINING (optimiser / cudnn kernel / nondeterminism), and each
    machine's own numbers are internally valid but not comparable across.
  * fingerprints differ -> torch itself computes this model differently, so no
    checkpoint and no number transfers between these stacks at all.

CPU-only and tiny, so it never competes with a training job for the GPU.
"""
import argparse, hashlib, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--device", default="cpu",
                    help="cpu or cuda. Running the SAME checkpoint on both and "
                         "comparing tells you whether that machine's GPU agrees "
                         "with its own CPU reference.")
    ap.add_argument("--grad", action="store_true",
                    help="also run one backward pass and report per-block gradient "
                         "norms. The forward pass can match across machines while "
                         "the BACKWARD differs -- that would explain identical "
                         "inference but divergent training.")
    a = ap.parse_args()

    import yaml
    from train import create_cleaned_model
    cfg = yaml.safe_load(open("configs/seqlen_whu.yaml", encoding="utf-8"))
    torch.manual_seed(0)
    model = create_cleaned_model(cfg, "cmce", "bge1")
    if a.ckpt:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
    model = model.to(a.device)
    model.eval()

    g = torch.Generator().manual_seed(1234)
    x = torch.randn(2, 3, a.size, a.size, generator=g).to(a.device)
    t = torch.randn(2, 768, generator=g).to(a.device)
    t = torch.nn.functional.normalize(t, dim=-1)

    with torch.no_grad():
        out = model.forward(x, t, return_intermediate=False)
    o = out.float().flatten().cpu()
    h = hashlib.sha256(np.ascontiguousarray(
        o.numpy().round(4))).hexdigest()[:16]
    print(f"torch      : {torch.__version__}  device={a.device}")
    print(f"ckpt       : {os.path.basename(a.ckpt) if a.ckpt else '(fresh init, seed 0)'}")
    print(f"out shape  : {tuple(out.shape)}")
    print(f"mean       : {o.mean():+.6f}")
    print(f"std        : {o.std():.6f}")
    print(f"min / max  : {o.min():+.6f} / {o.max():+.6f}")
    print(f"sum        : {o.sum():+.4f}")
    print(f"sha256(4dp): {h}")

    if a.grad:
        model.zero_grad(set_to_none=True)
        for prm in model.parameters():
            prm.requires_grad_(True)
        out2 = model.forward(x, t, return_intermediate=False)
        y = torch.zeros_like(out2)
        y[..., ::4, ::4] = 1.0            # deterministic synthetic target
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out2, y)
        loss.backward()
        tot, nz, none = 0.0, 0, 0
        groups = {}
        for n, prm in model.named_parameters():
            if prm.grad is None:
                none += 1
                continue
            gn = float(prm.grad.float().pow(2).sum())
            tot += gn
            if gn > 0:
                nz += 1
            groups.setdefault(n.split(".")[0], 0.0)
            groups[n.split(".")[0]] += gn
        print(f"loss       : {float(loss):.6f}")
        print(f"grad L2    : {tot ** 0.5:.6f}")
        print(f"params with grad : {nz} nonzero, {none} None")
        for k in sorted(groups):
            print(f"   {k:<28} |g|={groups[k] ** 0.5:.6f}")


if __name__ == "__main__":
    main()

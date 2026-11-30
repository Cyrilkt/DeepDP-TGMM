"""Create a small, deterministic, unit-sphere fixture; no dataset download."""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    dest = Path(a.output)
    dest.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(20)
    centers = torch.eye(8)[:3]
    for split, n in (("train", 80), ("test", 20)):
        y = torch.arange(3).repeat_interleave(n)
        x = F.normalize(centers[y] + 0.08 * torch.randn(len(y), 8, generator=g), dim=1)
        torch.save(x, dest / f"{split}_data.pt")
        torch.save(y, dest / f"{split}_labels.pt")
    print(f"Smoke fixture saved to {dest}")

if __name__ == "__main__":
    main()

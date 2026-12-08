"""PyTorch test models: TorchScript (.pt), pickled module (.pth) and state_dict (.pth + --model-class).
Usage: make_torch.py OUTDIR"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(8, 8, 3, padding=1, groups=8), nn.ReLU6(),
                               nn.Conv2d(8, 16, 1), nn.Tanh(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                               nn.Linear(16, 6))

    def forward(self, x):
        return self.f(x)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)
    m = TinyNet().eval()
    torch.jit.save(torch.jit.trace(m, torch.zeros(1, 1, 16, 16)), os.path.join(out, "tiny_ts.pt"))
    torch.save(m, os.path.join(out, "tiny_module.pth"))
    torch.save(m.state_dict(), os.path.join(out, "tiny_state.pth"))
    np.save(os.path.join(out, "tiny_calib.npy"), np.random.default_rng(0).normal(0, 1, (64, 1, 16, 16)).astype(np.float32))
    print("saved")

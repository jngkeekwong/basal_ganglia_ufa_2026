import os
import random
import numpy as np
import torch
import torch.nn as nn


def to_np(x):
    return x.cpu().detach().numpy()


def to_torch(x, device):
    return torch.from_numpy(x).to(device, torch.float32)


class Tanh(nn.Module):
    def forward(self, inp):
        return torch.tanh(inp)

    def deriv(self, inp):
        return 1.0 - torch.tanh(inp) ** 2.0


class Linear(nn.Module):
    def forward(self, inp):
        return inp

    def deriv(self, inp):
        return torch.ones((1,)).to(inp.device)

class ReLU(nn.Module):
    def forward(self, inp):
        return torch.relu(inp)

    def deriv(self, inp):
        out = self(inp)
        out[out > 0] = 1.0
        return out
    
class Sigmoid(nn.Module):
    def forward(self, inp):
        return 1 / (1 + torch.exp(-inp))

    def deriv(self, inp):
        sigmoid_output = self.forward(inp)
        return sigmoid_output * (1 - sigmoid_output)


# One-hot encoding for state representation
def state_to_onehot(idx, num_states):
    x = torch.zeros(num_states)
    x[idx] = 1.0
    return x


def set_seed(seed: int = 42, deterministic: bool = True, cuda: bool = True) -> None:
    """Set random seeds for Python, NumPy and PyTorch for reproducibility.

    Args:
        seed: Integer seed to set.
        deterministic: If True, enable PyTorch deterministic flags (may slow down
            some operations or be unsupported for certain ops).
        cuda: If True, also set CUDA seeds when CUDA is available.

    Notes:
        - Deterministic behaviour depends on PyTorch/CUDA versions and may not
          guarantee bitwise reproducibility across different environments.
    """
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        # cuDNN deterministic setting — helps reproducibility but can slow things
        # down and may not be supported for all ops.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            # Newer PyTorch versions expose this helper; if it's unavailable or
            # some ops don't support it, it may raise — ignore in that case.
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass

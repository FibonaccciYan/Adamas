import math
import torch

_HADAMARD_CACHE = {}


def _get_normalized_hadamard(dim: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (dim, dtype, device)
    mat = _HADAMARD_CACHE.get(key)
    if mat is None:
        if dim <= 0 or (dim & (dim - 1)) != 0:
            raise ValueError(f"Hadamard transform requires power-of-2 dim, got {dim}")
        h = torch.tensor([[1.0]], dtype=torch.float32)
        while h.shape[0] < dim:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        h = (h / math.sqrt(dim)).to(device=device, dtype=dtype).contiguous()
        _HADAMARD_CACHE[key] = h
        mat = h
    return mat


def hadamard_transform(x: torch.Tensor, scale: float = 1.0, inplace: bool = False) -> torch.Tensor:
    """Normalized Walsh-Hadamard transform matching Applied-AI faster_hadamard_transform.

    Computes out = (x @ H_d / sqrt(d)) * scale using Cube GEMM on Ascend NPU.
    """
    dim = x.shape[-1]
    h = _get_normalized_hadamard(dim, x.dtype, x.device)
    out = torch.matmul(x, h)
    if scale != 1.0:
        out = out * scale
    if inplace:
        x.copy_(out)
        return x
    return out

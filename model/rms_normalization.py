import torch
from typing import List

class Solution:
    def rms_norm(self, x: List[float], gamma: List[float], eps: float) -> List[float]:
        x_t = torch.tensor(x, dtype=torch.float64)
        gamma_t = torch.tensor(gamma, dtype=torch.float64)
        
        rms_inv = torch.rsqrt(torch.mean(x_t.square()) + eps)
        out = x_t * rms_inv * gamma_t
        
        return torch.round(out, decimals=4).tolist()

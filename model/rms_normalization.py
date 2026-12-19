import numpy as np
from typing import List
import torch

class Solution:
    def rms_norm(self, x: List[float], gamma: List[float], eps: float) -> List[float]:
        # Implement RMS Normalization (similar to LayerNorm but without mean centering or beta)
        # Normalize x, then scale by gamma
        # Return result rounded to 4 decimal places as a list
        x_tensor = torch.tensor(x)
        eps = 1e-5
        
        mean = torch.mean(x_tensor * x_tensor, dim=0)
        rms = torch.sqrt(mean + eps)
        x_tensor /= rms
        x_hat_1 = x_tensor.numpy()
        
        out = gamma * x_hat_1
        return np.round(out, 4) 

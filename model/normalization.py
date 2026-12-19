import numpy as np
from numpy.typing import NDArray
import torch

class Solution:
    def forward(self, x: NDArray[np.float64], gamma: NDArray[np.float64], beta: NDArray[np.float64]) -> NDArray[np.float64]:
        # x: 1D feature vector
        # gamma: 1D scale parameter (same length as x)
        # beta: 1D shift parameter (same length as x)
        x_tensor = torch.tensor(x)
        eps = 1e-5
        
        mean = torch.mean(x_tensor, dim=0)
        var = torch.var(x_tensor, dim=0, correction=0)
        
        x_hat = (x_tensor - mean) / torch.sqrt(var + eps)
        x_hat_1 = x_hat.numpy()
        
        out = gamma * x_hat_1 + beta
        return np.round(out, 5)

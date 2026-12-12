import numpy as np
from numpy.typing import NDArray


class Solution:
    def forward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, activation: str) -> float:
        np.transpose(w)
        y = np.matmul(w, x)
        z = y + b
        # activation: "sigmoid" or "relu"
        #
        # Pre-activation: z = dot(x, w) + b
        if(activation == "sigmoid"):
            return round(1/(1 + np.exp(-z)), 5)
        else:
            return round(np.maximum(0, z), 5)
        # Sigmoid: σ(z) = 1 / (1 + exp(-z))
        # ReLU: max(0, z)
        pass

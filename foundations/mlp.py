import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def forward(self, x: NDArray[np.float64], weights: List[NDArray[np.float64]], biases: List[NDArray[np.float64]]) -> NDArray[np.float64]:
        # x: 1D input array
        # weights: list of 2D weight matrices
        # biases: list of 1D bias vectors
        temp = x
        n = len(weights)
        for i in range(n):
            temp = np.matmul(temp, weights[i]) + biases[i]
            if(i < n - 1):
                temp = np.maximum(0, temp)
        # Apply ReLU after each hidden layer, no activation on output layer
        return np.round(temp, 5)

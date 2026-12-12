import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def backward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, y_true: float) -> Tuple[NDArray[np.float64], float]:
        # x: 1D input array
        # w: 1D weight array
        # b: scalar bias
        # y_true: true target value
        #
        y = np.dot(w, x)
        z = y + b
        y_hat = (1.0/(1.0 + np.exp(-z)))
        # Forward: z = dot(x, w) + b, y_hat = sigmoid(z)
        # Loss: L = 0.5 * (y_hat - y_true)^2
        l = 0.5 * np.power((y_hat - y_true), 2)
        dl_dy_hat = y_hat - y_true
        dl_dz = dl_dy_hat * y_hat * (1.0 - y_hat)
        dl_dw = x * dl_dz
        dl_db = dl_dz
        return np.round(dl_dw, 5), float(np.round(dl_db, 5))
        # Return: (dL_dw rounded to 5 decimals, dL_db rounded to 5 decimals)
        pass

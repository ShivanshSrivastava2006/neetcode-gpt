import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def train(self, X: NDArray[np.float64], y: NDArray[np.float64], epochs: int, lr: float) -> Tuple[NDArray[np.float64], float]:
        # X: (n_samples, n_features)
        # y: (n_samples,) targets
        # epochs: number of training iterations
        # lr: learning rate
        m = X.shape[0]
        n = X.shape[1]
        weight = np.zeros(n)
        bias = 0.0
        for _ in range(epochs):
            y_pred = X @ weight + bias
            loss = np.mean(np.square(y - y_pred))
            dl_dy = 2 * (y_pred - y) / m
            dl_dw = np.dot(dl_dy, X)
            dl_db = np.sum(dl_dy)
            w_new = weight - lr * dl_dw
            b_new = bias - lr*dl_db
            weight = w_new
            bias = b_new
        return (np.round(weight, 5), round(bias, 5))
        # Model: y_hat = X @ w + b
        # Loss: MSE = (1/n) * sum((y_hat - y)^2)
        # Initialize w = zeros, b = 0
        # return (np.round(w, 5), round(b, 5))
        pass

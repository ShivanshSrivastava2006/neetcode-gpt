from typing import List
import numpy as np


class Solution:

  def forward_and_backward(
      self,
      x: List[float],
      W1: List[List[float]],
      b1: List[float],
      W2: List[List[float]],
      b2: List[float],
      y_true: List[float],
  ) -> dict:
    # Convert inputs to NumPy arrays
    x = np.array(x, dtype=float)
    W1 = np.array(W1, dtype=float)
    b1 = np.array(b1, dtype=float)
    W2 = np.array(W2, dtype=float)
    b2 = np.array(b2, dtype=float)
    y_true = np.array(y_true, dtype=float)

    # Forward pass
    y1 = np.dot(W1, x) + b1
    y1_hat = np.maximum(0, y1)
    y2 = np.dot(W2, y1_hat) + b2

    # Loss: MSE = mean((predictions - y_true)^2)
    loss = np.mean((y2 - y_true) ** 2)

    # Backward pass
    n = y_true.shape[0]
    dl_dy2 = (2.0 / n) * (y2 - y_true)

    dl_dw2 = np.outer(dl_dy2, y1_hat)
    dl_db2 = dl_dy2

    dl_y1_hat = np.dot(W2.T, dl_dy2)
    dl_y1 = dl_y1_hat * (y1 > 0)  # Element-wise ReLU derivative

    dl_dw1 = np.outer(dl_y1, x)
    dl_db1 = dl_y1

    return {
        'loss': round(float(loss), 4),
        'dW1': np.round(dl_dw1, 4).tolist(),
        'db1': np.round(dl_db1, 4).tolist(),
        'dW2': np.round(dl_dw2, 4).tolist(),
        'db2': np.round(dl_db2, 4).tolist(),
    }

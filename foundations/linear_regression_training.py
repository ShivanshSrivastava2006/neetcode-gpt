import numpy as np
from numpy.typing import NDArray


class Solution:
    def get_derivative(self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64], N: int, X: NDArray[np.float64], desired_weight: int) -> float:
        return -2 * np.dot(ground_truth - model_prediction, X[:, desired_weight]) / N

    def get_model_prediction(self, X: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.squeeze(np.matmul(X, weights))

    learning_rate = 0.01

    def train_model(
        self,
        X: NDArray[np.float64],
        Y: NDArray[np.float64],
        num_iterations: int,
        initial_weights: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        # Make a copy so we don't mutate the original input array directly
        weights = initial_weights.copy()
        N = len(X)
        num_weights = len(weights)

        for _ in range(num_iterations):
            # 1. Get predictions using the current weights (do not overwrite Y!)
            predictions = self.get_model_prediction(X, weights)

            # 2. Calculate gradients and update each weight
            # Store new weights temporarily or update simultaneously so gradients use the same prediction step
            new_weights = weights.copy()
            for j in range(num_weights):
                gradient = self.get_derivative(predictions, Y, N, X, j)
                new_weights[j] -= self.learning_rate * gradient
            
            weights = new_weights

        # 3. Return rounded weights
        return np.round(weights, 5)

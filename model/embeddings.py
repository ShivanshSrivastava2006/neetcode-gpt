import numpy as np
from numpy.typing import NDArray


class Solution:
    def lookup(self, embeddings: NDArray[np.float64], token_ids: NDArray[np.int64]) -> NDArray[np.float64]:
        # embeddings: (vocab_size, embed_dim) matrix
        # token_ids: 1D array of integer token IDs
        # Return the embedding vectors for the given token IDs
        # return np.round(your_answer, 5)
        #Pseudocode
        # answer is a 2D NDARRAY, made of embeddings[token_ids[i]] i goes from 0 to size of token_ids
        n = token_ids.shape[0]
        m = embeddings.shape[1]
        answer = np.zeros((n, m), dtype = float)
        for i in range(n):
            answer[i] = embeddings[token_ids[i]]  
        return np.round(answer, 5)

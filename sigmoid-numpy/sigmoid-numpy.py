import numpy as np

def sigmoid(x):
    """
    Vectorized sigmoid function.
    Works for scalar, list, and numpy array.
    """
    x = np.array(x, dtype=float)
    return 1 / (1 + np.exp(-x))
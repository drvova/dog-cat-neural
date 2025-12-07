# Package initialization file
# Export the NeuralNetwork class to make it accessible via src package

from .nn_backprop import NeuralNetwork

__all__ = ["NeuralNetwork"]
